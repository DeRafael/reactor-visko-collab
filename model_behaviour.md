# Delta-Forcing — Client API Reference

## Overview

Delta-Forcing is a real-time, interactive long-form text-to-video model
based on Wan2.1-T2V-1.3B with causal blockwise diffusion, sliding-window
KV attention, and a streaming VAE decoder. Clients drive it by placing
prompts at chunk indices on a timeline; the model produces a continuous
video stream that morphs as new prompts arrive.

## Tracks

| Direction      | Track        | Type  | Format                        |
| -------------- | ------------ | ----- | ----------------------------- |
| Model → Client | `main_video` | Video | `(H, W, 3)` uint8 RGB         |

Default resolution is **832×480** (configurable via `latent_width` /
`latent_height` in `config.yml`). No audio, no inbound media. The runtime
adapts emission rate to the model's measured throughput — there is no
fixed output FPS.

## Session Lifecycle

```
  connect
     ↓
  ┌──────────────────────────────────────────────────────────────┐
  │ WAITING                                                      │
  │ Valid: schedule_prompt, set_seed, start, reset               │
  │ Frames: none. Generator yields Idle.                         │
  │ Messages: prompt_scheduled, prompt_unscheduled,              │
  │           generation_reset, command_error, state             │
  └──────────────────────────┬───────────────────────────────────┘
                              ↓ start (requires prompt @ chunk=0)
  ┌──────────────────────────────────────────────────────────────┐
  │ GENERATING                                                   │
  │ Valid: schedule_prompt, pause, reset                         │
  │       (set_seed rejected — seed is locked)                   │
  │ Frames: streaming on main_video.                             │
  │ Messages: chunk_complete per chunk, prompt_scheduled,        │
  │           prompt_unscheduled, state                          │
  └────────────┬───────────────┬─────────────┬───────────────────┘
                ↓ pause         ↓ reset       ↓ chunk_idx == max_chunks
   ┌─────────────────┐     (WAITING)    ┌──────────────────────┐
   │ PAUSED          │                  │ generation_complete  │
   │ Valid:          │                  │ → soft-reset to      │
   │  schedule_prompt│                  │   WAITING; schedule  │
   │  resume, reset  │                  │   and seed preserved │
   │ Frames: none.   │                  └──────────┬───────────┘
   └────────┬────────┘                              ↓
            ↓ resume                            (back to WAITING)
    (back to GENERATING)
```

A `state` snapshot message is emitted after every command that mutates
session state and after every completed chunk. Frontends should treat
that snapshot as the canonical source of truth — every other message is
a notification of *what changed*, while `state` carries the full picture.

## Chunks and the Schedule

The model generates in **chunks** — the natural quantum of this model.
Each chunk denoises `num_frame_per_block` (default 3) latent frames and
decodes them through the streaming VAE to a small batch of pixel frames.
Prompt switches always happen on chunk boundaries, and the cost of a
switch (re-priming the KV cache) is paid once per chunk.

`schedule_prompt(prompt=…, chunk=N)` accepts an integer chunk index.
`chunk=0` is the very first chunk (the initial prompt — required before
`start`). The `state.scheduled_prompts` map is keyed by the same integer
chunk index; `prompt_scheduled.chunk` echoes the value the client sent.

`state.scheduled_prompts` carries the **full** prompt timeline — past
entries are not removed once applied. Clients can render the whole
history (and the active prompt at any chunk index) directly off this
map. The only ways an entry leaves the map are an explicit
`schedule_prompt(prompt="", chunk=N)` removal or a `reset` (with
`clear_schedule` left at its `true` default).

Pixel-frame counts are reported in `state.total_frames` (running total)
and `chunk_complete.frames_emitted` (per chunk). The first chunk emits
one fewer pixel frame than later chunks because the causal VAE consumes
its first latent as the sequence anchor.

## Run length

Each `start` produces at most `max_chunks` chunks (configured in
`config.yml`, default `80` to match upstream's
`num_output_frames=240, num_frame_per_block=3`). When the cap is
reached the model emits a `generation_complete` message and the
session goes back to the WAITING state with `started=False`,
`current_chunk=0` and `total_frames=0`. The schedule and seed are
preserved, so a subsequent `start` replays the same timeline with a
fresh run; `reset` wipes them.

The cap exists because (a) the upstream RoPE positional-embedding
table only covers 1024 frame positions and inference crashes past
that horizon, and (b) the model was trained on horizons up to ~80
chunks and quality degrades past that even before the RoPE limit.

`generation_complete` is the **canonical "run over" signal** — it
fires both when `max_chunks` is reached *and* when the client issues
`reset`. In the reset case it carries the totals as of the moment
reset was called and is followed immediately by `generation_reset`
which adds the schedule-wiped bit. Clients that only need to react
to "the run ended, you can start a new one" can subscribe to
`generation_complete` alone.

## Commands (Client → Model)

| Command           | Parameters                                | Preconditions                            | Effect                                                                                          |
| ----------------- | ----------------------------------------- | ---------------------------------------- | ----------------------------------------------------------------------------------------------- |
| `schedule_prompt` | `prompt: str \| null`, `chunk: int = 0`   | None                                     | Schedules / replaces a prompt at the given chunk. `prompt=null` removes the entry at that chunk. |
| `set_seed`        | `seed: int` (`-1` for random)             | Not currently generating                 | Arms the seed for the next `start`.                                                             |
| `start`           | —                                         | A prompt has been scheduled at `chunk=0` | Begins generation. The current `seed` is captured and locked.                                    |
| `pause`           | —                                         | Currently generating, not already paused | Pauses after the in-flight chunk completes.                                                     |
| `resume`          | —                                         | Currently paused                         | Resumes generation from the next chunk.                                                         |
| `reset`           | `clear_schedule: bool = true`             | Any state                                | Tears down generation, returns to WAITING. Wipes the schedule unless told otherwise.             |

`schedule_prompt` runs the prompt through the UMT5 text encoder inside
the handler, so prompt switches at runtime are free of encoding latency.

## Messages (Model → Client)

| Message               | Fields                                                                                         | When Sent                                                |
| --------------------- | ---------------------------------------------------------------------------------------------- | -------------------------------------------------------- |
| `prompt_scheduled`    | `prompt: str`, `chunk: int`                                                                    | After `schedule_prompt` accepts a new entry              |
| `prompt_unscheduled`  | `chunk: int`                                                                                   | After `schedule_prompt` removes an existing entry        |
| `generation_started`  | `prompt: str`, `seed: int`                                                                     | After `start` succeeds                                   |
| `chunk_complete`      | `chunk_index: int`, `frames_emitted: int`, `total_frames: int`, `active_prompt: str`           | After each generated chunk                               |
| `generation_paused`   | `chunk_index: int`                                                                             | After `pause` succeeds                                   |
| `generation_resumed`  | `chunk_index: int`                                                                             | After `resume` succeeds                                  |
| `generation_complete` | `total_chunks: int`, `total_frames: int`                                                       | After **any** run end — `max_chunks` reached, or `reset` issued (fires immediately before `generation_reset`) |
| `generation_reset`    | `cleared_schedule: bool`                                                                       | After `reset` is accepted (announced before teardown)    |
| `command_error`       | `command: str`, `reason: str`                                                                  | When a command fails preconditions                       |
| `state`               | `running, started, paused, current_chunk, total_frames, current_prompt, scheduled_prompts, seed` | After every state change and every chunk           |

## Usage Sequences

### Single-prompt session

```
schedule_prompt(prompt="A wizard's chamber lit by torchlight…", chunk=0)  → prompt_scheduled
start()                                                                   → generation_started
[chunks stream on main_video]
[chunk_complete + state after each chunk]
```

### Multi-prompt timeline (the original "switch" use case)

```
schedule_prompt(prompt="A wizard's chamber lit by torchlight…", chunk=0)   → prompt_scheduled
schedule_prompt(prompt="A dragon flies into the chamber…",      chunk=14)  → prompt_scheduled
schedule_prompt(prompt="The wizard pats the dragon's head…",    chunk=27)  → prompt_scheduled
start()                                                                     → generation_started
[chunks 0–13  use prompt 1]
[chunks 14–26 use prompt 2 — KV cache re-primed at the boundary]
[chunks 27+   use prompt 3]
```

### Live steering during generation

```
schedule_prompt(prompt="A calm meadow",  chunk=0)   → prompt_scheduled
start()                                              → generation_started
[generating… current_chunk arriving on every state]
schedule_prompt(prompt="A thunderstorm", chunk=current_chunk + 1)  → prompt_scheduled
[the next chunk takes over with the new prompt]
```

### Removing a scheduled prompt

```
schedule_prompt(prompt="…",  chunk=10)  → prompt_scheduled
schedule_prompt(prompt=null, chunk=10)  → prompt_unscheduled
```

### Pause and resume

```
[generating…]
pause()                         → generation_paused
[no frames; client can still call schedule_prompt]
resume()                        → generation_resumed
[frames resume from the next chunk]
```

### Reset (replay schedule with a different seed)

```
[generating…]
reset(clear_schedule=false)     → generation_reset (cleared_schedule=false)
set_seed(42)                    → state (seed=42)
start()                         → generation_started (seed=42)
[same prompt timeline, fresh noise]
```

### Reset (start over)

```
[generating…]
reset()                         → generation_reset (cleared_schedule=true)
schedule_prompt(prompt="…", chunk=0)
set_seed(-1)                    → state (seed=-1)
start()                         → generation_started (seed=<random>)
```

## Building Frontends with `state`

The simplest UI loop is:

1. Connect; render an empty timeline UI.
2. On every `state` message, replace the local snapshot wholesale.
3. Render from the snapshot:
   - Timeline strip — bars at every key in `scheduled_prompts` (chunk indices).
   - Playhead at `current_chunk`.
   - "Now playing" label = `current_prompt`.
   - Disable/enable controls from `running`, `started`, `paused`.
   - Show the seed used for the current run (`seed` while `started`).

Granular messages (`prompt_scheduled`, `chunk_complete`, etc.) are useful
for animating transitions, but the data they carry is always already in
the matching `state` message. A frontend that only listens to `state`
will be correct — just a hair less responsive in the milliseconds
between two state changes.
