"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Pause, Play, RotateCcw, Send, Square } from "lucide-react";

import {
  useDeltaForcing,
  useDeltaForcingChunkComplete,
  useDeltaForcingCommandError,
  useDeltaForcingGenerationComplete,
  useDeltaForcingGenerationReset,
  useDeltaForcingState,
  type DeltaForcingStateMessage,
} from "@/lib/types";
import { Button } from "@/components/ui/button";
import { OutputQualityChips } from "./OutputQualityChips";
import { PromptSchedule } from "./PromptSchedule";
import { PromptSuggestions } from "./PromptSuggestions";
import { cn } from "@/lib/utils";
import type { StoryPrompt } from "@/lib/prompts";

/**
 * Delta-Forcing's `state` snapshot reaches the client with `current_prompt`
 * typed as `unknown` (the codegen can't narrow Optional[str] → string | null
 * automatically). Same for `scheduled_prompts: Record<string, unknown>`.
 * These helpers do the narrowing in one place.
 */
function getCurrentPrompt(s: DeltaForcingStateMessage | null): string | null {
  return typeof s?.current_prompt === "string" && s.current_prompt.length > 0
    ? s.current_prompt
    : null;
}

function getScheduledPrompts(s: DeltaForcingStateMessage | null): Record<number, string> {
  if (!s?.scheduled_prompts) return {};
  const out: Record<number, string> = {};
  for (const [k, v] of Object.entries(s.scheduled_prompts)) {
    if (typeof v === "string") out[Number(k)] = v;
  }
  return out;
}

interface DeltaForcingControllerProps {
  className?: string;
  hasEnhancement?: boolean;
  /**
   * The model's configured `max_chunks` cap. Hardcoded here because the
   * runtime doesn't expose it on the wire — keep in sync with config.yml.
   */
  maxChunks?: number;
  /**
   * How many chunks ahead of `current_chunk` a "live" prompt should be
   * scheduled at when the user submits during generation. Two chunks of
   * lookahead is enough for the model to apply the recache by the time
   * we reach that chunk and avoids racing the in-flight chunk.
   */
  liveScheduleLookahead?: number;
}

export function DeltaForcingController({
  className,
  hasEnhancement = false,
  maxChunks = 80,
  liveScheduleLookahead = 2,
}: DeltaForcingControllerProps) {
  // ----------------------------------------------------------------
  // Wired-up state from the SDK
  // ----------------------------------------------------------------
  const {
    status,
    schedulePrompt,
    start,
    pause,
    resume,
    reset,
  } = useDeltaForcing();

  // Latest snapshot of the model's `state` message — single source of
  // truth for everything the UI renders below.
  const [snapshot, setSnapshot] = useState<DeltaForcingStateMessage | null>(null);
  useDeltaForcingState((msg) => setSnapshot(msg));

  // Last completed run summary, surfaced after a generation_complete.
  // The server emits `generation_complete` for two reasons:
  //   1. Natural end-of-run (chunk_idx hit max_chunks) — surface it.
  //   2. The user issued `reset` mid-run — DON'T surface it. The
  //      "Run complete · The schedule is preserved" card is misleading
  //      when the user explicitly asked to wipe the run.
  // `generation_reset` only fires after a reset, never after natural
  // completion, so it's the right discriminator: clear `lastRun` on
  // any reset.
  const [lastRun, setLastRun] = useState<{ chunks: number; frames: number } | null>(null);
  useDeltaForcingGenerationComplete((msg) => {
    if (msg.total_chunks > 0) {
      setLastRun({ chunks: msg.total_chunks, frames: msg.total_frames });
    }
  });
  useDeltaForcingGenerationReset(() => {
    setLastRun(null);
  });

  // Latest measured generation throughput for the current run. Cleared on
  // reset so a stale readout doesn't linger between runs.
  const [chunkStats, setChunkStats] = useState<{ fps: number; width: number; height: number } | null>(null);
  useDeltaForcingChunkComplete((msg) => {
    setChunkStats({ fps: msg.fps, width: msg.width, height: msg.height });
  });
  useDeltaForcingGenerationReset(() => {
    setChunkStats(null);
  });

  // Server-side rejections shown briefly to the user.
  const [errorBanner, setErrorBanner] = useState<{ command: string; reason: string } | null>(null);
  useDeltaForcingCommandError((msg) => {
    setErrorBanner({ command: msg.command, reason: msg.reason });
    const id = setTimeout(() => setErrorBanner(null), 4000);
    return () => clearTimeout(id);
  });

  // ----------------------------------------------------------------
  // Local UI state
  // ----------------------------------------------------------------
  const [draft, setDraft] = useState("");
  const [isUpsampling, setIsUpsampling] = useState(false);
  const [selectedStoryId, setSelectedStoryId] = useState<string | null>(null);
  const [storyStep, setStoryStep] = useState(0);
  const skipUpsampleRef = useRef(false);
  const textareaRef = useRef<HTMLTextAreaElement>(null);

  const isReady = status === "ready";
  const started = !!snapshot?.started;
  const paused = !!snapshot?.paused;
  const running = !!snapshot?.running;
  const currentChunk = snapshot?.current_chunk ?? 0;
  const currentPrompt = getCurrentPrompt(snapshot);
  const schedule = useMemo(() => getScheduledPrompts(snapshot), [snapshot]);
  const promptAtZero = schedule[0];

  // Reset local UI state when the SDK socket is gone (server tore down
  // session, user disconnected) so the next connection looks fresh.
  useEffect(() => {
    if (status === "disconnected") {
      setDraft("");
      setSelectedStoryId(null);
      setStoryStep(0);
      setSnapshot(null);
      setLastRun(null);
    }
  }, [status]);

  // Auto-resize textarea on draft changes.
  useEffect(() => {
    const el = textareaRef.current;
    if (el) {
      el.style.height = "auto";
      el.style.height = Math.min(el.scrollHeight, 200) + "px";
    }
  }, [draft]);

  // ----------------------------------------------------------------
  // Server-side prompt enhancement (optional)
  // ----------------------------------------------------------------
  const upsamplePrompt = useCallback(
    async (text: string): Promise<string> => {
      if (!hasEnhancement) return text;
      try {
        setIsUpsampling(true);
        const res = await fetch("/api/upsample", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            prompt: text,
            previousPrompt: currentPrompt ?? undefined,
          }),
        });
        if (!res.ok) return text;
        const data = (await res.json()) as { upsampledPrompt?: string };
        return data.upsampledPrompt ?? text;
      } catch {
        return text;
      } finally {
        setIsUpsampling(false);
      }
    },
    [hasEnhancement, currentPrompt],
  );

  // ----------------------------------------------------------------
  // Submit handlers
  // ----------------------------------------------------------------

  /**
   * Schedule a prompt at the appropriate chunk:
   *   - not started yet  → chunk 0 (replaces any existing entry there)
   *   - generating       → currentChunk + lookahead so the model has
   *                        time to apply the recache before reaching it
   *   - paused           → currentChunk + lookahead (will apply on resume)
   */
  const submitPrompt = useCallback(
    async (text: string, opts: { autoStart?: boolean } = {}) => {
      const trimmed = text.trim();
      if (!trimmed) return;

      const chunk = started ? currentChunk + liveScheduleLookahead : 0;
      await schedulePrompt({ prompt: trimmed, chunk });

      if (!started && opts.autoStart) {
        try {
          await start();
        } catch {
          // start() may throw if seed locking races — the server will
          // also send us a command_error which surfaces in the banner.
        }
      }
    },
    [started, currentChunk, liveScheduleLookahead, schedulePrompt, start],
  );

  const handleManualSubmit = useCallback(
    async (e: React.FormEvent) => {
      e.preventDefault();
      if (!draft.trim()) return;
      const shouldSkip = skipUpsampleRef.current;
      skipUpsampleRef.current = false;
      const text = shouldSkip ? draft.trim() : await upsamplePrompt(draft.trim());
      await submitPrompt(text, { autoStart: true });
      setDraft("");
    },
    [draft, upsamplePrompt, submitPrompt],
  );

  const handleStorySelect = useCallback(
    async (storyId: string, story: StoryPrompt, step: number) => {
      setSelectedStoryId(storyId);
      setStoryStep(step);
      // Step 0 = "begin a new story". Always wipe any in-flight run so
      // we never end up mixing prompts across stories. The reset
      // handler clears the prompt schedule (clear_schedule: true) and
      // soft-resets state to WAITING; we then schedule the story's
      // start prompt at chunk 0 and `start()` it as a fresh run.
      if (step === 0) {
        const hasActiveRun =
          started || paused || Object.keys(schedule).length > 0;
        if (hasActiveRun) {
          await reset({ clear_schedule: true });
        }
        await schedulePrompt({ prompt: story.prompt, chunk: 0 });
        await start();
      } else {
        // Follow-up step in the same story — schedule at the next
        // upcoming chunk, no reset.
        await submitPrompt(story.prompt, { autoStart: true });
      }
    },
    [started, paused, schedule, reset, schedulePrompt, start, submitPrompt],
  );

  // ----------------------------------------------------------------
  // Lifecycle button handlers
  // ----------------------------------------------------------------
  const handleStart = useCallback(async () => {
    await start();
  }, [start]);

  const handlePause = useCallback(async () => {
    await pause();
  }, [pause]);

  const handleResume = useCallback(async () => {
    await resume();
  }, [resume]);

  /**
   * Reset, optionally preserving the schedule. The `clear_schedule`
   * default (true) wipes everything; pass false to keep the timeline
   * around for replay.
   */
  const handleReset = useCallback(
    async (clearSchedule: boolean = true) => {
      await reset({ clear_schedule: clearSchedule });
      setSelectedStoryId(null);
      setStoryStep(0);
      setLastRun(null);
    },
    [reset],
  );

  // ----------------------------------------------------------------
  // Derived display values
  // ----------------------------------------------------------------
  const phase: "waiting" | "running" | "paused" | "complete" = !started
    ? lastRun
      ? "complete"
      : "waiting"
    : paused
      ? "paused"
      : "running";

  const canStart = isReady && !!promptAtZero && !started;
  const canPause = isReady && started && !paused;
  const canResume = isReady && started && paused;
  const canReset = isReady && (started || Object.keys(schedule).length > 0);

  return (
    <div className={cn("w-full space-y-3", className)}>
      {/* ----------------------------------------------------------- */}
      {/* Run-summary header: phase pill + chunk counter + reset      */}
      {/* ----------------------------------------------------------- */}
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <PhasePill phase={phase} />
          {chunkStats && (
            <span className="text-xs tabular-nums text-muted-foreground">
              {chunkStats.fps.toFixed(1)} fps · {chunkStats.width}×{chunkStats.height}
            </span>
          )}
        </div>
        <div className="flex items-center gap-1.5">
          <ChunkCounter
            currentChunk={currentChunk}
            maxChunks={maxChunks}
            running={running}
          />
          <Button
            size="xs"
            variant="ghost"
            onClick={() => handleReset(true)}
            disabled={!canReset}
            title="Reset and clear the schedule"
          >
            <RotateCcw className="h-3 w-3" />
          </Button>
        </div>
      </div>

      {/* ----------------------------------------------------------- */}
      {/* Output-quality chips (SR backend/scale + VFI toggle)        */}
      {/* ----------------------------------------------------------- */}
      {isReady && <OutputQualityChips />}

      {/* ----------------------------------------------------------- */}
      {/* Active prompt and last-run summary                          */}
      {/* ----------------------------------------------------------- */}
      {currentPrompt && (
        <ActivePromptCard prompt={currentPrompt} chunk={currentChunk} />
      )}

      {phase === "complete" && lastRun && (
        <CompleteCard
          chunks={lastRun.chunks}
          frames={lastRun.frames}
          onStartAgain={handleStart}
          onClear={() => handleReset(true)}
          canStartAgain={!!promptAtZero}
        />
      )}

      {/* ----------------------------------------------------------- */}
      {/* Lifecycle buttons (start / pause / resume)                  */}
      {/* ----------------------------------------------------------- */}
      <div className="grid grid-cols-2 gap-2">
        {!started ? (
          <Button
            size="sm"
            variant="default"
            onClick={handleStart}
            disabled={!canStart}
            className="col-span-2"
            title={!promptAtZero ? "Schedule a prompt at chunk 0 first" : undefined}
          >
            <Play className="h-3.5 w-3.5 mr-1.5" /> Start
          </Button>
        ) : paused ? (
          <Button
            size="sm"
            variant="default"
            onClick={handleResume}
            disabled={!canResume}
          >
            <Play className="h-3.5 w-3.5 mr-1.5" /> Resume
          </Button>
        ) : (
          <Button
            size="sm"
            variant="secondary"
            onClick={handlePause}
            disabled={!canPause}
          >
            <Pause className="h-3.5 w-3.5 mr-1.5" /> Pause
          </Button>
        )}
        {started && (
          <Button
            size="sm"
            variant="destructive"
            onClick={() => handleReset(true)}
            disabled={!canReset}
          >
            <Square className="h-3.5 w-3.5 mr-1.5" /> Stop
          </Button>
        )}
      </div>

      {/* ----------------------------------------------------------- */}
      {/* Schedule timeline                                           */}
      {/* ----------------------------------------------------------- */}
      <PromptSchedule
        schedule={schedule}
        currentChunk={currentChunk}
        maxChunks={maxChunks}
        canEdit={isReady}
        onRemove={async (chunk) => {
          await schedulePrompt({ prompt: "", chunk });
        }}
      />

      {/* ----------------------------------------------------------- */}
      {/* Story suggestions                                           */}
      {/* ----------------------------------------------------------- */}
      <PromptSuggestions
        selectedStoryId={selectedStoryId}
        currentStep={storyStep}
        onPromptSelect={handleStorySelect}
        disabled={!isReady || isUpsampling}
        nextChunk={started ? currentChunk + liveScheduleLookahead : 0}
      />

      {/* ----------------------------------------------------------- */}
      {/* Free-form prompt input                                      */}
      {/* ----------------------------------------------------------- */}
      <form onSubmit={handleManualSubmit} className="space-y-1.5">
        <textarea
          ref={textareaRef}
          value={draft}
          onChange={(e) => {
            setDraft(e.target.value);
            e.target.style.height = "auto";
            e.target.style.height = Math.min(e.target.scrollHeight, 200) + "px";
          }}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey) {
              e.preventDefault();
              handleManualSubmit(e);
            }
          }}
          placeholder={
            started
              ? `Schedule next prompt (chunk ${currentChunk + liveScheduleLookahead})...`
              : "Describe the opening scene..."
          }
          disabled={!isReady || isUpsampling}
          rows={2}
          className="w-full rounded-md border border-border bg-card px-3 py-2 text-sm text-foreground placeholder:text-muted-foreground resize-none focus:outline-none focus:ring-1 focus:ring-ring disabled:opacity-50 disabled:cursor-not-allowed"
          style={{ maxHeight: 200, overflow: "auto" }}
        />
        <div className="flex items-center justify-between gap-2">
          <span className="text-[10px] text-muted-foreground">
            {started
              ? `Will activate at chunk ${currentChunk + liveScheduleLookahead}`
              : "Will be the opening prompt (chunk 0)"}
          </span>
          <Button
            type="submit"
            size="sm"
            variant="default"
            disabled={!draft.trim() || !isReady || isUpsampling}
          >
            <Send className="h-3.5 w-3.5 mr-1.5" />
            {isUpsampling ? "Enhancing…" : started ? "Schedule" : "Send"}
          </Button>
        </div>
      </form>

      {/* ----------------------------------------------------------- */}
      {/* Server-side rejection banner                                */}
      {/* ----------------------------------------------------------- */}
      {errorBanner && (
        <div className="rounded-md border border-destructive/40 bg-destructive/10 px-2.5 py-2 text-[11px] text-destructive">
          <span className="font-mono">{errorBanner.command}</span> rejected:{" "}
          {errorBanner.reason}
        </div>
      )}

      {/* Enhancement hint */}
      {!hasEnhancement && (
        <p className="text-[10px] text-muted-foreground">
          Add ANTHROPIC_API_KEY or OPENAI_API_KEY to .env.local for automatic prompt enhancement.
        </p>
      )}
    </div>
  );
}

// ----------------------------------------------------------------
// Sub-components
// ----------------------------------------------------------------

function PhasePill({ phase }: { phase: "waiting" | "running" | "paused" | "complete" }) {
  const cfg = {
    waiting: { label: "Waiting", color: "bg-muted text-muted-foreground" },
    running: { label: "Running", color: "bg-green-500/15 text-green-400" },
    paused: { label: "Paused", color: "bg-yellow-500/15 text-yellow-400" },
    complete: { label: "Complete", color: "bg-blue-500/15 text-blue-400" },
  }[phase];
  return (
    <span
      className={cn(
        "inline-flex items-center gap-1.5 px-2 py-0.5 rounded text-[10px] font-mono uppercase tracking-wide",
        cfg.color,
      )}
    >
      <span
        className={cn(
          "w-1.5 h-1.5 rounded-full",
          phase === "running" && "bg-green-400 animate-pulse",
          phase === "paused" && "bg-yellow-400",
          phase === "complete" && "bg-blue-400",
          phase === "waiting" && "bg-muted-foreground",
        )}
      />
      {cfg.label}
    </span>
  );
}

function ChunkCounter({
  currentChunk,
  maxChunks,
  running,
}: {
  currentChunk: number;
  maxChunks: number;
  running: boolean;
}) {
  return (
    <div
      className={cn(
        "flex items-center gap-1.5 px-2 py-0.5 rounded bg-muted",
        running && "ring-1 ring-green-500/40",
      )}
      title={`Chunk ${currentChunk} of ${maxChunks}`}
    >
      <span className="text-[10px] text-muted-foreground">Chunk</span>
      <span
        className={cn(
          "text-[10px] font-mono tabular-nums",
          running ? "text-green-500" : "text-foreground",
        )}
      >
        {currentChunk}
        <span className="text-muted-foreground">/{maxChunks}</span>
      </span>
    </div>
  );
}

function ActivePromptCard({ prompt, chunk }: { prompt: string; chunk: number }) {
  const [expanded, setExpanded] = useState(false);
  return (
    <button
      type="button"
      onClick={() => setExpanded((e) => !e)}
      className="w-full text-left bg-muted/50 rounded px-2.5 py-2 border border-border hover:border-border/80 transition-colors cursor-pointer"
    >
      <div className="flex items-start justify-between gap-2">
        <div className="min-w-0 flex-1">
          <span className="text-[10px] text-muted-foreground uppercase tracking-wide block mb-0.5">
            Now playing · chunk {chunk}
          </span>
          <p
            className={cn(
              "text-[11px] text-foreground/80 break-words",
              !expanded && "line-clamp-2",
            )}
          >
            {prompt}
          </p>
        </div>
        <span className="text-[10px] text-muted-foreground shrink-0 mt-3">
          {expanded ? "\u25B2" : "\u25BC"}
        </span>
      </div>
    </button>
  );
}

function CompleteCard({
  chunks,
  frames,
  onStartAgain,
  onClear,
  canStartAgain,
}: {
  chunks: number;
  frames: number;
  onStartAgain: () => void;
  onClear: () => void;
  canStartAgain: boolean;
}) {
  return (
    <div className="rounded-md border border-blue-500/30 bg-blue-500/5 p-2.5 space-y-2">
      <div>
        <p className="text-xs font-medium text-foreground">Run complete</p>
        <p className="text-[11px] text-muted-foreground">
          Generated {chunks} chunks, {frames} frames. The schedule is preserved.
        </p>
      </div>
      <div className="flex gap-1.5">
        <Button
          size="xs"
          variant="default"
          onClick={onStartAgain}
          disabled={!canStartAgain}
          className="flex-1"
        >
          Start again
        </Button>
        <Button
          size="xs"
          variant="ghost"
          onClick={onClear}
          className="flex-1"
        >
          Clear schedule
        </Button>
      </div>
    </div>
  );
}
