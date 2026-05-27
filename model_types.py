"""Type definitions for the Delta-Forcing Reactor model.

Declares the output track, the client-facing state, and every outbound
message the model can emit. Imported by ``reactor_pipeline.py``.

The model is text-to-video only: clients drive it by scheduling prompts
on a timeline (``schedule_prompt``), arming a seed (``set_seed``), and
issuing lifecycle commands (``start`` / ``pause`` / ``resume`` / ``reset``).
The runtime emits a continuous video stream and a ``state`` snapshot
message after every state change so frontends can render UIs from a single
source of truth.
"""

from dataclasses import dataclass
from typing import Any, Dict, Optional

from reactor_runtime.interface import (
    InputField,
    InputState,
    MessageField,
    ModelMessage,
    Output,
    Video,
)


# --- Output tracks -----------------------------------------------------------


@dataclass
class DeltaForcingOutput(Output):
    main_video: Video


# --- Client state ------------------------------------------------------------


@dataclass
class DeltaForcingState(InputState):
    """Session state for one connected client.

    Public fields auto-generate ``set_<field>`` events. We override
    ``set_seed`` in the pipeline so the runtime rejects the command once
    generation has started; everything else flows through custom
    ``@event`` handlers (``schedule_prompt``, ``start``, ``pause``,
    ``resume``, ``reset``).

    Private (``_``-prefixed) fields are hidden from clients and are used
    to cache encoded prompt embeddings, drive the inference generator,
    and back the ``state`` snapshot message.
    """

    seed: int = InputField(
        default=0,
        ge=-1,
        description=(
            "Seed for the random generator that samples the per-block "
            "noise. Use `-1` to draw a fresh random seed when generation "
            "begins. Read once at `start`; later changes require a "
            "`reset`. The runtime rejects `set_seed` while generation "
            "is active."
        ),
    )

    # --- private / derived -----------------------------------------------------

    # Schedule maps chunk_idx -> {"prompt": str, "cond": dict}. The cond
    # dict is the precomputed text-encoder output and is reused at switch
    # time so prompt switches do not pay for encoding latency.
    _prompt_schedule: Any = None

    _started: bool = False
    _paused: bool = False
    _do_reset: bool = False
    _clear_schedule_on_reset: bool = True
    _current_chunk_idx: int = 0
    _frames_emitted: int = 0
    _active_prompt: Optional[str] = None


# --- Outbound messages -------------------------------------------------------


@dataclass
class PromptScheduled(ModelMessage):
    """Emitted after ``schedule_prompt`` accepts a new entry."""

    prompt: str = MessageField(
        description="The prompt text that will become active at the given chunk.",
    )
    chunk: int = MessageField(
        description=(
            "Zero-based chunk index at which this prompt takes effect. "
            "Echoes the value the client passed to `schedule_prompt`. "
            "`state.scheduled_prompts` uses this same integer as its key."
        ),
    )


@dataclass
class PromptUnscheduled(ModelMessage):
    """Emitted after ``schedule_prompt`` removes an existing entry.

    Sent when the client calls ``schedule_prompt`` with `prompt=null` (or
    an empty string) at a chunk that previously had a scheduled prompt.
    Not sent if there was nothing scheduled at that chunk.
    """

    chunk: int = MessageField(
        description="Chunk index whose scheduled prompt was removed.",
    )


@dataclass
class GenerationStarted(ModelMessage):
    """Emitted once when ``start`` succeeds and the model begins emitting frames."""

    prompt: str = MessageField(
        description="The prompt active at video time 0.",
    )
    seed: int = MessageField(
        description=(
            "The seed actually used for this run. Equal to the value of "
            "`seed` at the moment of `start`, or a freshly drawn random "
            "seed if `seed` was `-1`."
        ),
    )


@dataclass
class ChunkComplete(ModelMessage):
    """Emitted once per generated chunk, after the frames have been yielded."""

    chunk_index: int = MessageField(
        description="Zero-based index of the chunk that just completed.",
    )
    frames_emitted: int = MessageField(
        description=(
            "Number of pixel frames emitted as part of this chunk. The "
            "first chunk emits one fewer frame than subsequent chunks "
            "because the causal VAE consumes its first latent as the "
            "sequence anchor."
        ),
    )
    total_frames: int = MessageField(
        description=(
            "Running total of pixel frames emitted on `main_video` since "
            "the last `reset` (or session connect), including this chunk."
        ),
    )
    active_prompt: Optional[str] = MessageField(
        description="Prompt that drove generation for this chunk.",
    )
    fps: float = MessageField(
        description=(
            "Measured pixel-frames-per-second for this chunk. Computed "
            "as `frames_emitted / elapsed`, where `elapsed` covers the "
            "full chunk pipeline (denoise + VAE decode + post-processing) "
            "up to the moment the chunk's frames are yielded."
        ),
    )
    width: int = MessageField(
        description=(
            "Width in pixels of the frames emitted for this chunk, read "
            "directly from the decoded frame batch's shape "
            "(`frames.shape[2]`)."
        ),
    )
    height: int = MessageField(
        description=(
            "Height in pixels of the frames emitted for this chunk, read "
            "directly from the decoded frame batch's shape "
            "(`frames.shape[1]`)."
        ),
    )


@dataclass
class GenerationPaused(ModelMessage):
    """Emitted in response to ``pause``, after the in-flight chunk completes."""

    chunk_index: int = MessageField(
        description="Index of the last completed chunk before pausing.",
    )


@dataclass
class GenerationResumed(ModelMessage):
    """Emitted in response to ``resume`` when leaving the paused state."""

    chunk_index: int = MessageField(
        description="Index of the next chunk to be generated.",
    )


@dataclass
class GenerationReset(ModelMessage):
    """Emitted in response to ``reset`` once the inference loop has torn down.

    The client should treat this as the signal that the next ``start``
    will begin a fresh run.
    """

    cleared_schedule: bool = MessageField(
        description=(
            "True when the prompt timeline was wiped as part of the "
            "reset; false when the schedule was preserved so the client "
            "can replay it on the next `start`."
        ),
    )


@dataclass
class GenerationComplete(ModelMessage):
    """Emitted whenever a run ends — for any reason.

    Two triggers, with the same shape:

    * The configured ``max_chunks`` cap is reached. Schedule and seed
      are preserved; the session returns to the waiting state with
      ``started=False``, ``current_chunk=0``, ``total_frames=0``.
    * The client issues ``reset``. The same soft-reset of run state
      applies. ``generation_complete`` fires first, immediately
      followed by ``generation_reset`` which adds the
      schedule-wiping bit (``cleared_schedule``).

    Clients that only care about "the run is over, you can `start`
    again" can listen exclusively to this message.
    """

    total_chunks: int = MessageField(
        description=(
            "Number of chunks generated in the completed run. `0` "
            "when `reset` is called from a session that never started."
        ),
    )
    total_frames: int = MessageField(
        description=(
            "Total pixel frames emitted on `main_video` over the "
            "completed run."
        ),
    )


@dataclass
class CommandError(ModelMessage):
    """Emitted when a command is rejected because preconditions are not met."""

    command: str = MessageField(
        description="Name of the command that was rejected.",
    )
    reason: str = MessageField(
        description="Human-readable explanation of why the command was rejected.",
    )


@dataclass
class State(ModelMessage):
    """Snapshot of the session's observable state.

    Emitted after every state-mutating command (``schedule_prompt``,
    ``set_seed``, ``start``, ``pause``, ``resume``, ``reset``) and after
    every completed chunk. Clients can drive their UI off of this single
    message instead of reconstructing state from individual events.
    """

    running: bool = MessageField(
        description=(
            "True while the chunk loop is actively producing frames. "
            "Equivalent to `started and not paused`."
        ),
    )
    started: bool = MessageField(
        description=(
            "True once `start` has been accepted. Stays true while "
            "paused; reset to false by `reset`. Together with `paused` "
            "this distinguishes 'paused mid-run' from 'never started'."
        ),
    )
    paused: bool = MessageField(
        description="True while generation is paused via `pause`.",
    )
    current_chunk: int = MessageField(
        description=(
            "Zero-based index of the chunk the model is currently working "
            "on. `0` for a fresh session or after `reset`."
        ),
    )
    total_frames: int = MessageField(
        description=(
            "Running total of pixel frames emitted on `main_video` since "
            "the last `reset` (or session connect). Resets to `0` on "
            "`reset`."
        ),
    )
    current_prompt: Optional[str] = MessageField(
        description=(
            "Prompt currently driving generation, or `null` if no prompt "
            "has been applied yet (e.g. before `start`)."
        ),
    )
    scheduled_prompts: Dict[int, str] = MessageField(
        description=(
            "Full prompt timeline, keyed by the zero-based chunk index "
            "at which each prompt becomes active. Past entries (those "
            "with chunk <= `current_chunk`) stay in the map after they "
            "have been applied so clients can render the entire history. "
            "An entry only leaves the map when the client explicitly "
            "removes it via `schedule_prompt(prompt=\"\", chunk=N)` or "
            "wipes the schedule via `reset`."
        ),
    )
    seed: int = MessageField(
        description=(
            "Current value of the `seed` field. While generation is "
            "running this reflects the seed that was actually used at "
            "`start`; before `start` it reflects the next seed to be "
            "used."
        ),
    )
