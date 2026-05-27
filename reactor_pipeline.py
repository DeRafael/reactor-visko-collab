"""Delta-Forcing Reactor model — ``ReactorPipeline`` implementation.

Drives the vendored ``InteractiveCausalInferencePipeline`` (the Wan-based
diffusion core in ``pipeline/``) as a real-time, interactive video stream.
The diffusion math itself is unchanged; this module:

* Loads weights once in ``load()`` (Wan T2V backbone + the project's
  generator checkpoint, plus optional LoRA adapter).
* Exposes a clean client contract — clients schedule prompts on a
  timeline (``schedule_prompt``), arm a seed (``set_seed``), and drive
  the lifecycle (``start`` / ``pause`` / ``resume`` / ``reset``).
* Emits a continuous video track plus a ``state`` snapshot message after
  every state change so frontends can be built declaratively.

The ``inference()`` generator runs block-by-block, decoding latents to
pixels through the streaming VAE so the first frames reach the client
quickly instead of waiting for a full clip.
"""

from __future__ import annotations

import logging
import random
import time
from typing import Any, Dict, Optional

import numpy as np
import torch
from einops import rearrange
from omegaconf import OmegaConf

from reactor_runtime.interface import (
    Idle,
    InputField,
    ReactorPipeline,
    connected,
    event,
)

from model_types import (
    ChunkComplete,
    CommandError,
    DeltaForcingOutput,
    DeltaForcingState,
    GenerationComplete,
    GenerationPaused,
    GenerationReset,
    GenerationResumed,
    GenerationStarted,
    PromptScheduled,
    PromptUnscheduled,
    State,
)
from pipeline.interactive_causal_inference import InteractiveCausalInferencePipeline
from utils.misc import set_seed
from utils.memory import DynamicSwapInstaller, get_cuda_free_memory_gb

logger = logging.getLogger(__name__)


class DeltaForcingModel(ReactorPipeline):
    """Real-time interactive port of the Delta-Forcing video model.

    The model generates in **chunks** of ``num_frame_per_block`` latent
    frames. Each chunk decodes through a streaming VAE to a small batch
    of pixel frames; the first chunk emits one fewer frame than later
    chunks because the causal decoder consumes its first latent as the
    sequence anchor. The runtime measures actual throughput and paces
    emission accordingly — we do not assert a fixed FPS here.

    Clients drive generation by scheduling prompts on chunk boundaries
    (``schedule_prompt(prompt=..., chunk=N)``); the chunk index is the
    natural unit for this model since prompt switches happen at chunk
    boundaries and switch cost is paid once per chunk.
    """

    state: DeltaForcingState

    # Each block is num_frame_per_block (3) latents → ~12 pixel frames.
    # 2× the per-block batch comfortably absorbs jitter.
    buffer_size: int = 32

    # =========================================================================
    # load() — runs once at startup, before any client connects.
    # =========================================================================

    def load(self, config: dict[str, Any]) -> None:
        # ---- 1. Resolve config and device ----
        self._config = OmegaConf.create(dict(config))
        cfg = self._config

        device_id = int(cfg.get("device_id", 0))
        self.device = torch.device(f"cuda:{device_id}")
        torch.cuda.set_device(device_id)

        self.dtype = getattr(torch, str(cfg.get("dtype", "bfloat16")))
        set_seed(int(cfg.get("seed", 1)))

        # ---- 2. Geometry ----
        self.latent_h = int(cfg.get("latent_height", 60))
        self.latent_w = int(cfg.get("latent_width", 104))
        self.num_channels_latents = int(cfg.get("num_channels_latents", 16))
        self.vae_spatial_scale = 8
        self.vae_temporal_scale = 4
        self.height = self.latent_h * self.vae_spatial_scale
        self.width = self.latent_w * self.vae_spatial_scale

        # ---- 3. Build the diffusion pipeline ----
        # InteractiveCausalInferencePipeline expects an `args` namespace with
        # all the fields the original CLI script wired up; we hand it the
        # config dict, which OmegaConf has already wrapped above.
        logger.info("Building Delta-Forcing diffusion pipeline...")
        self.diff = InteractiveCausalInferencePipeline(cfg, device=self.device)

        # ---- 4. Load generator checkpoint ----
        generator_ckpt = cfg.get("generator_ckpt", None)
        if generator_ckpt:
            logger.info("Loading generator checkpoint: %s", generator_ckpt)
            state_dict = torch.load(
                generator_ckpt, map_location="cpu", weights_only=False
            )
            use_ema = bool(cfg.get("use_ema", False))
            raw = state_dict["generator_ema" if use_ema else "generator"]
            if use_ema:
                raw = {k.replace("_fsdp_wrapped_module.", ""): v for k, v in raw.items()}
                missing, unexpected = self.diff.generator.load_state_dict(
                    raw, strict=False
                )
                if missing:
                    logger.warning(
                        "Generator EMA checkpoint missing %d params: %s ...",
                        len(missing),
                        missing[:8],
                    )
                if unexpected:
                    logger.warning(
                        "Generator EMA checkpoint unexpected %d params: %s ...",
                        len(unexpected),
                        unexpected[:8],
                    )
            else:
                self.diff.generator.load_state_dict(raw)

        # ---- 5. Optional LoRA adapter ----
        self.is_lora_enabled = False
        if cfg.get("adapter") is not None:
            from utils.lora_utils import configure_lora_for_model
            import peft

            logger.info("Applying LoRA adapter to generator: %s", cfg.adapter)
            self.diff.generator.model = configure_lora_for_model(
                self.diff.generator.model,
                model_name="generator",
                lora_config=cfg.adapter,
                is_main_process=True,
            )
            lora_ckpt = cfg.get("lora_ckpt", None)
            if lora_ckpt:
                logger.info("Loading LoRA checkpoint: %s", lora_ckpt)
                lora_blob = torch.load(
                    lora_ckpt, map_location="cpu", weights_only=False
                )
                if isinstance(lora_blob, dict) and "generator_lora" in lora_blob:
                    peft.set_peft_model_state_dict(
                        self.diff.generator.model, lora_blob["generator_lora"]
                    )
                else:
                    peft.set_peft_model_state_dict(
                        self.diff.generator.model, lora_blob
                    )
            self.is_lora_enabled = True

        # ---- 6. Cast and move ----
        self.diff = self.diff.to(dtype=self.dtype)
        self.diff.generator.to(device=self.device)
        self.diff.vae.to(device=self.device)

        # Optional CPU-offloaded text encoder for low-VRAM hosts. The text
        # encoder is the heaviest single component on idle and only runs
        # inside event handlers, so swapping it out trades a few hundred
        # ms per prompt encode for several GB of headroom.
        if get_cuda_free_memory_gb(self.device) < 40:
            DynamicSwapInstaller.install_model(
                self.diff.text_encoder, device=self.device
            )
        else:
            self.diff.text_encoder.to(device=self.device)

        # ---- 7. Cadence + length cap ----
        # Each chunk denoises this many latent frames; the streaming VAE
        # then expands them to a small batch of pixel frames per chunk.
        self.num_frame_per_block = int(self.diff.num_frame_per_block)

        # Hard cap on generation length per `start`. See config.yml for
        # rationale (RoPE table cap upstream + training horizon limit).
        # Clamp below 1024 / num_frame_per_block to stay safely under
        # the RoPE positional-embedding table size.
        rope_safe_chunks = (1024 // self.num_frame_per_block) - 1
        configured = int(cfg.get("max_chunks", 80))
        if configured > rope_safe_chunks:
            logger.warning(
                "max_chunks=%d would overrun upstream's 1024-position "
                "RoPE table (safe limit=%d chunks at "
                "num_frame_per_block=%d); clamping",
                configured,
                rope_safe_chunks,
                self.num_frame_per_block,
            )
            configured = rope_safe_chunks
        self.max_chunks = configured

        logger.info(
            "Delta-Forcing loaded: %dx%d, %d latent frames/chunk, "
            "max_chunks=%d (~%.1fs at 16 fps)",
            self.width,
            self.height,
            self.num_frame_per_block,
            self.max_chunks,
            self.max_chunks * self.num_frame_per_block * 4 / 16.0,
        )

    # =========================================================================
    # Lifecycle and event handlers — client-driven state mutations.
    # =========================================================================

    @connected
    async def on_connect(self) -> None:
        logger.info("Client connected")
        # Reset mutable defaults that don't survive dataclass machinery
        # (Python 3.10 limitation: ``field(default_factory=)`` after
        # ``InputField`` doesn't work on ``InputState``).
        self.state._prompt_schedule = {}
        await self._send_state_update()

    @event(
        name="schedule_prompt",
        description=(
            "Place a prompt on the timeline at a specific chunk. The "
            "prompt becomes the active scene description from `chunk` "
            "onward and stays active until a later scheduled prompt "
            "takes over. Calling this with `prompt=null` (or an empty "
            "string) at a chunk that has a scheduled entry removes that "
            "entry. Prompt encoding (UMT5) runs inside this handler so "
            "switches at runtime are instant. A prompt at `chunk=0` is "
            "required before `start` will succeed."
        ),
    )
    async def schedule_prompt(
        self,
        prompt: str = InputField(
            default="",
            description=(
                "Natural-language scene description that should become "
                "active at the given chunk. Pass an empty string (or "
                "`null` over the wire) to remove the entry currently "
                "scheduled at that chunk."
            ),
        ),
        chunk: int = InputField(
            default=0,
            ge=0,
            description=(
                "Zero-based chunk index at which this prompt takes "
                "effect. `0` schedules the prompt for the very first "
                "chunk (i.e. the initial prompt). Each chunk decodes "
                "`num_frame_per_block * vae_temporal_scale` pixel "
                "frames; consult `chunk_complete` events for the "
                "running chunk index."
            ),
        ),
    ) -> None:
        if self.state._prompt_schedule is None:
            self.state._prompt_schedule = {}

        is_delete = not prompt
        if is_delete:
            if chunk in self.state._prompt_schedule:
                del self.state._prompt_schedule[chunk]
                logger.info("Prompt unscheduled at chunk %d", chunk)
                await self.send(PromptUnscheduled(chunk=chunk))
                await self._send_state_update()
            return

        # Encode the prompt now so prompt switches at runtime are free of
        # text-encoder latency.
        with torch.no_grad():
            cond = self.diff.text_encoder(text_prompts=[prompt])

        self.state._prompt_schedule[chunk] = {
            "prompt": prompt,
            "cond": cond,
        }
        logger.info("Prompt scheduled at chunk %d: %.60s", chunk, prompt)
        await self.send(PromptScheduled(prompt=prompt, chunk=chunk))
        await self._send_state_update()

    @event(
        name="set_seed",
        description=(
            "Set the seed for the per-block noise sampler. Use `-1` for a "
            "freshly drawn random seed at `start`. Only valid before "
            "`start` — once generation is active the seed is locked, and "
            "calling this returns `command_error`. Reset first to change "
            "the seed mid-session."
        ),
    )
    async def set_seed(
        self,
        seed: int = InputField(
            default=0,
            ge=-1,
            description=(
                "Integer seed, or `-1` to draw a fresh random seed when "
                "generation begins."
            ),
        ),
    ) -> None:
        if self.state._started:
            await self.send(
                CommandError(
                    command="set_seed",
                    reason=(
                        "Seed is locked while generation is active. "
                        "Issue `reset` first to unlock."
                    ),
                )
            )
            return
        self.state.seed = seed
        logger.info("Seed armed: %d", seed)
        await self._send_state_update()

    @event(
        name="start",
        description=(
            "Begin generating video on `main_video`. Requires that a "
            "prompt has been scheduled at `chunk=0` via "
            "`schedule_prompt` — otherwise the call is rejected with "
            "`command_error`. The current value of `seed` is captured "
            "at this moment and becomes the seed for the run; further "
            "`set_seed` calls are rejected until `reset`. Has no effect "
            "(also a `command_error`) if generation is already running."
        ),
    )
    async def start(self) -> None:
        if self.state._started:
            await self.send(
                CommandError(command="start", reason="Already generating.")
            )
            return
        if not self.state._prompt_schedule or 0 not in self.state._prompt_schedule:
            await self.send(
                CommandError(
                    command="start",
                    reason=(
                        "No prompt scheduled at chunk=0. Call "
                        "schedule_prompt(prompt=..., chunk=0) first."
                    ),
                )
            )
            return

        self.state._started = True
        self.state._paused = False
        self.state._do_reset = False

        # Resolve the seed that will actually be used. We surface it back
        # via GenerationStarted so a caller using seed=-1 can record the
        # value that produced the run.
        resolved_seed = self.state.seed
        if resolved_seed < 0:
            resolved_seed = random.randint(0, 2**31 - 1)
        self._resolved_seed = resolved_seed

        first_prompt = self.state._prompt_schedule[0]["prompt"]
        logger.info(
            "Generation started (seed=%d, first_prompt=%.60s)",
            resolved_seed,
            first_prompt,
        )
        await self.send(GenerationStarted(prompt=first_prompt, seed=resolved_seed))
        await self._send_state_update()

    @event(
        name="pause",
        description=(
            "Pause generation after the current chunk completes. While "
            "paused no frames are emitted on `main_video`; clients can "
            "still call `schedule_prompt` (entries take effect on resume) "
            "and `reset`. Rejected with `command_error` if generation is "
            "not active or is already paused."
        ),
    )
    async def pause(self) -> None:
        if not self.state._started:
            await self.send(
                CommandError(command="pause", reason="Not generating.")
            )
            return
        if self.state._paused:
            await self.send(
                CommandError(command="pause", reason="Already paused.")
            )
            return
        self.state._paused = True
        logger.info("Generation paused at chunk %d", self.state._current_chunk_idx)
        await self.send(GenerationPaused(chunk_index=self.state._current_chunk_idx))
        await self._send_state_update()

    @event(
        name="resume",
        description=(
            "Resume generation from the chunk at which `pause` was issued. "
            "Rejected with `command_error` if the session is not currently "
            "paused."
        ),
    )
    async def resume(self) -> None:
        if not self.state._paused:
            await self.send(
                CommandError(command="resume", reason="Not currently paused.")
            )
            return
        self.state._paused = False
        logger.info("Generation resumed at chunk %d", self.state._current_chunk_idx)
        await self.send(GenerationResumed(chunk_index=self.state._current_chunk_idx))
        await self._send_state_update()

    @event(
        name="reset",
        description=(
            "Stop generation, tear down the model's KV / VAE caches, and "
            "return the session to the waiting state. Valid in any state "
            "(running, paused, or already waiting). After `reset` a new "
            "`start` is required to begin generating again. By default "
            "the prompt timeline is also wiped; pass "
            "`clear_schedule=false` to preserve it so the next run can "
            "replay the same schedule."
        ),
    )
    async def reset(
        self,
        clear_schedule: bool = InputField(
            default=True,
            description=(
                "If true (default), every entry in the prompt timeline is "
                "removed as part of the reset. If false, the schedule is "
                "kept verbatim and will drive the next `start`."
            ),
        ),
    ) -> None:
        # Snapshot the run totals BEFORE we zero them so the
        # `generation_complete` we emit below carries accurate counts.
        completed_chunks = int(self.state._current_chunk_idx or 0)
        completed_frames = int(self.state._frames_emitted or 0)

        self.state._started = False
        self.state._paused = False
        self.state._current_chunk_idx = 0
        self.state._frames_emitted = 0
        self.state._active_prompt = None
        if clear_schedule:
            self.state._prompt_schedule = {}
        # Setting _do_reset closes the generator on its next iteration.
        # The runtime then calls inference() again with the same state,
        # which sits in the `yield Idle` waiting loop until the next
        # `start`. Emitting both messages here (rather than from the
        # generator) keeps the client→server→client round-trip tight:
        # the confirmation arrives in the same async tick as the command.
        self.state._do_reset = True

        logger.info(
            "Reset requested (clear_schedule=%s, completed_chunks=%d, "
            "completed_frames=%d)",
            clear_schedule,
            completed_chunks,
            completed_frames,
        )
        # `generation_complete` is the canonical "the run has ended"
        # signal — it fires both when `max_chunks` is reached and when
        # `reset` is issued, so clients can listen to one event for
        # end-of-run handling. `generation_reset` carries the
        # reset-specific bit (whether the schedule was wiped).
        await self.send(
            GenerationComplete(
                total_chunks=completed_chunks,
                total_frames=completed_frames,
            )
        )
        await self.send(GenerationReset(cleared_schedule=bool(clear_schedule)))
        await self._send_state_update()

    # =========================================================================
    # inference() — async generator producing DeltaForcingOutput frames.
    # =========================================================================

    async def inference(self):
        # ---- Wait for `start`. ----
        # The reset handler emits GenerationReset itself, so any
        # `_do_reset` we see here is just a leftover flag from a reset
        # issued while we were already idle (or from a teardown that just
        # returned). Drain it so the next `start` arms cleanly.
        while not self.state._started:
            if self.state._do_reset:
                self.state._do_reset = False
            yield Idle

        # ---- Generation loop locals (auto-collected when the generator
        #      returns; nothing of session scope leaks onto self) ----
        seed = getattr(self, "_resolved_seed", self.state.seed)
        rng = torch.Generator(device=self.device).manual_seed(int(seed))

        chunk_idx = 0
        current_start_frame = 0  # in latent units

        # Sliding window of the last `local_attn_size` latent frames; the
        # recache path replays the tail of this buffer with the new
        # prompt.
        history_window: Optional[torch.Tensor] = None
        history_capacity = max(self.diff.local_attn_size, 0) if self.diff.local_attn_size != -1 else 0

        # Initial active prompt (guaranteed by start()'s precondition).
        first_entry = self.state._prompt_schedule[0]
        active_prompt: str = first_entry["prompt"]
        active_cond: Dict[str, Any] = first_entry["cond"]
        self.state._active_prompt = active_prompt

        # Initialize KV / cross-attn / VAE caches for a fresh stream.
        self.diff.init_streaming(
            batch_size=1, dtype=self.dtype, device=self.device
        )

        logger.info("Inference loop entered (seed=%d)", seed)

        with torch.inference_mode():
            while True:
                # ---- (a) Reset signal — leave the generator. The runtime
                #          re-enters inference() with the same state, now
                #          in the waiting branch. The reset handler has
                #          already announced GenerationReset to the
                #          client; we just have to tear down cleanly. ----
                if self.state._do_reset:
                    self.state._do_reset = False
                    self.output_buffer.flush()
                    return

                # ---- (a') Length cap — emit GenerationComplete and
                #           soft-reset the session so the client can
                #           re-`start` (replays the schedule) or `reset`. ----
                if chunk_idx >= self.max_chunks:
                    total_frames = int(self.state._frames_emitted)
                    logger.info(
                        "Generation reached max_chunks=%d (total_frames=%d); "
                        "completing run",
                        self.max_chunks,
                        total_frames,
                    )
                    await self.send(
                        GenerationComplete(
                            total_chunks=chunk_idx,
                            total_frames=total_frames,
                        )
                    )
                    self.state._started = False
                    self.state._paused = False
                    self.state._current_chunk_idx = 0
                    self.state._frames_emitted = 0
                    self.state._active_prompt = None
                    await self._send_state_update()
                    self.output_buffer.flush()
                    return

                # ---- (b) Pause — Idle until resume / reset. ----
                while self.state._paused and not self.state._do_reset:
                    yield Idle
                if self.state._do_reset:
                    self.state._do_reset = False
                    self.output_buffer.flush()
                    return

                # Time the full chunk pipeline (prompt switch + denoise +
                # history append + VAE decode + post-processing + outbound
                # messages) up to the moment we yield. `time.perf_counter()`
                # is monotonic and high-resolution which is what we want
                # for short (~tens of ms) per-chunk windows.
                t_chunk_start = time.perf_counter()

                self.state._current_chunk_idx = chunk_idx

                # ---- (c) Apply the latest due scheduled prompt. ----
                # We keep applied entries in the schedule (clients use
                # this map to render their full timeline; an entry only
                # leaves when the client explicitly removes it via
                # `schedule_prompt(prompt="", chunk=N)` or `reset`).
                # The `new_prompt != active_prompt` guard makes the
                # recheck idempotent — no recache on chunks where
                # nothing actually changed.
                schedule = self.state._prompt_schedule
                if schedule:
                    due = [c for c in schedule if c <= chunk_idx]
                    if due:
                        latest = max(due)
                        new_prompt = schedule[latest]["prompt"]
                        new_cond = schedule[latest]["cond"]

                        if new_prompt != active_prompt:
                            if (
                                current_start_frame > 0
                                and history_window is not None
                            ):
                                self.diff.recache_for_switch(
                                    history_window,
                                    current_start_frame,
                                    new_cond,
                                )
                            active_prompt = new_prompt
                            active_cond = new_cond
                            self.state._active_prompt = active_prompt

                # ---- (d) Sample noise for this block. ----
                noise = torch.randn(
                    [
                        1,
                        self.num_frame_per_block,
                        self.num_channels_latents,
                        self.latent_h,
                        self.latent_w,
                    ],
                    device=self.device,
                    dtype=self.dtype,
                    generator=rng,
                )

                # ---- (e) Denoise + clean-context rerun. ----
                denoised = self.diff.denoise_block(
                    noisy_input=noise,
                    conditional_dict=active_cond,
                    current_start_frame=current_start_frame,
                )

                # ---- (f) Update the sliding history window. ----
                history_window = _append_window(
                    history_window, denoised, capacity=history_capacity
                )

                # ---- (g) Streaming VAE decode -> pixel frames. ----
                video = self.diff.decode_block_to_pixel(denoised)
                frames = _to_uint8_rgb_numpy(video)

                # ---- (h) Bookkeeping + outbound messages. ----
                # `frames` is shaped (T, H, W, 3); read T/H/W straight off
                # the decoded batch so the client always gets the actual
                # pixel dimensions even if config geometry drifts.
                num_frames = int(frames.shape[0])
                frame_height = int(frames.shape[1])
                frame_width = int(frames.shape[2])
                self.state._frames_emitted += num_frames

                # FPS for this chunk. Captures everything from the timer
                # start above through the message sends below — i.e. the
                # full window between the last yield and this one's
                # immediate predecessor work. Guard against the (unlikely)
                # zero-elapsed case so we never divide by zero.
                elapsed = time.perf_counter() - t_chunk_start
                fps = float(num_frames) / elapsed if elapsed > 0 else 0.0

                await self.send(
                    ChunkComplete(
                        chunk_index=chunk_idx,
                        frames_emitted=num_frames,
                        total_frames=self.state._frames_emitted,
                        active_prompt=active_prompt,
                        fps=fps,
                        width=frame_width,
                        height=frame_height,
                    )
                )
                await self._send_state_update()

                # ---- (i) Yield the entire batch in one go (NEVER split). ----
                yield DeltaForcingOutput(main_video=frames)

                # ---- (j) Advance counters. ----
                chunk_idx += 1
                current_start_frame += self.num_frame_per_block

    # =========================================================================
    # Internal helpers.
    # =========================================================================

    async def _send_state_update(self) -> None:
        await self.send(self._build_state_message())

    def _build_state_message(self) -> State:
        st = self.state
        scheduled = st._prompt_schedule or {}
        scheduled_by_chunk = {
            int(c): entry["prompt"] for c, entry in scheduled.items()
        }
        return State(
            running=bool(st._started and not st._paused),
            started=bool(st._started),
            paused=bool(st._paused),
            current_chunk=int(st._current_chunk_idx or 0),
            total_frames=int(st._frames_emitted or 0),
            current_prompt=st._active_prompt,
            scheduled_prompts=scheduled_by_chunk,
            seed=int(st.seed),
        )


# =============================================================================
# Module-level helpers (no implicit `self` capture, easier to unit-test).
# =============================================================================


def _append_window(
    window: Optional[torch.Tensor],
    new_block: torch.Tensor,
    capacity: int,
) -> torch.Tensor:
    """Append `new_block` to a sliding history window of latent frames.

    `window` and `new_block` are both ``[B, T, C, H, W]``; the result is
    truncated to the trailing `capacity` frames when `capacity > 0`. If
    `capacity == 0` (e.g. global attention) the window grows unbounded
    — the caller is responsible for ensuring that's appropriate for
    their attention policy.
    """
    if window is None:
        new_block = new_block.detach()
    else:
        new_block = torch.cat([window, new_block.detach()], dim=1)
    if capacity > 0 and new_block.shape[1] > capacity:
        new_block = new_block[:, -capacity:]
    return new_block


def _to_uint8_rgb_numpy(video: torch.Tensor) -> np.ndarray:
    """Convert a VAE-decoded ``[B=1, T, C, H, W]`` tensor in [-1, 1] to
    ``(T, H, W, 3)`` uint8 RGB numpy.

    All arithmetic stays on the GPU; only the final array crosses to the
    CPU.
    """
    frames = rearrange(video[0], "T C H W -> T H W C").float()
    frames = ((frames + 1.0) * 127.5).clamp(0.0, 255.0).to(torch.uint8)
    return frames.cpu().numpy()
