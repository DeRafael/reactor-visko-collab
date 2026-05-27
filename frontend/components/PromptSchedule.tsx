"use client";

import { useMemo, useState } from "react";
import { X } from "lucide-react";

import { cn } from "@/lib/utils";

interface PromptScheduleProps {
  /**
   * Mirror of `state.scheduled_prompts` after narrowing — keys are
   * chunk indices (numbers), values are prompt strings. The model
   * keeps applied entries in this map so the timeline shows the
   * full history, not just future entries.
   */
  schedule: Record<number, string>;
  currentChunk: number;
  maxChunks: number;
  /** Disabled while the SDK socket is not ready. */
  canEdit?: boolean;
  /**
   * Called when the user removes an entry. Clients implement this by
   * sending `schedule_prompt({ prompt: "", chunk })` over the wire.
   */
  onRemove: (chunk: number) => void | Promise<void>;
}

/**
 * Horizontal timeline of scheduled prompts.
 *
 * - The bar runs from chunk 0 to `maxChunks`.
 * - One dot per scheduled entry; hovering a dot pops a small tooltip
 *   with the chunk index and the full prompt.
 * - Clicking a dot opens an inline detail panel underneath the bar
 *   with a remove button (works on touch where hover doesn't exist).
 * - A vertical playhead marks `currentChunk` and the played region
 *   is shaded.
 */
export function PromptSchedule({
  schedule,
  currentChunk,
  maxChunks,
  canEdit = true,
  onRemove,
}: PromptScheduleProps) {
  const entries = useMemo(
    () =>
      Object.entries(schedule)
        .map(([chunk, prompt]) => ({ chunk: Number(chunk), prompt }))
        .sort((a, b) => a.chunk - b.chunk),
    [schedule],
  );
  const [activeChunk, setActiveChunk] = useState<number | null>(null);
  const [hoveredChunk, setHoveredChunk] = useState<number | null>(null);

  const playheadPct = clamp01((currentChunk / Math.max(1, maxChunks)) * 100);

  const activeEntry =
    activeChunk !== null
      ? entries.find((e) => e.chunk === activeChunk) ?? null
      : null;

  return (
    <div className="space-y-1.5">
      <div className="flex items-center justify-between">
        <span className="text-[11px] text-muted-foreground uppercase">
          Schedule
        </span>
        <span className="text-[10px] text-muted-foreground">
          {entries.length === 0
            ? "No prompts scheduled"
            : entries.length === 1
              ? "1 prompt"
              : `${entries.length} prompts`}
        </span>
      </div>

      {/* Timeline bar.  Padded vertically so hover tooltips above the
          dots don't get clipped by the parent's overflow. */}
      <div className="relative pt-8 pb-4 select-none">
        <div
          className="relative h-7 rounded border border-border bg-muted/40"
          role="presentation"
        >
          {/* Played-region overlay */}
          <div
            className="absolute inset-y-0 left-0 bg-green-500/15 rounded-l"
            style={{ width: `${playheadPct}%` }}
            aria-hidden
          />

          {/* Playhead */}
          <div
            className="absolute top-0 bottom-0 w-px bg-green-500"
            style={{ left: `${playheadPct}%` }}
            aria-label={`Current chunk ${currentChunk}`}
          >
            <span className="absolute -top-3 left-1/2 -translate-x-1/2 text-[9px] font-mono text-green-400 whitespace-nowrap">
              {currentChunk}
            </span>
          </div>

          {/* Markers */}
          {entries.map(({ chunk, prompt }) => {
            const left = clamp01((chunk / Math.max(1, maxChunks)) * 100);
            const isPast = chunk < currentChunk;
            const isActive = activeChunk === chunk;
            const isHovered = hoveredChunk === chunk;
            return (
              <div
                key={chunk}
                className="absolute top-1/2 -translate-x-1/2 -translate-y-1/2"
                style={{ left: `${left}%` }}
              >
                <button
                  type="button"
                  onClick={() =>
                    setActiveChunk((c) => (c === chunk ? null : chunk))
                  }
                  onMouseEnter={() => setHoveredChunk(chunk)}
                  onMouseLeave={() =>
                    setHoveredChunk((c) => (c === chunk ? null : c))
                  }
                  onFocus={() => setHoveredChunk(chunk)}
                  onBlur={() =>
                    setHoveredChunk((c) => (c === chunk ? null : c))
                  }
                  aria-label={`Chunk ${chunk}: ${prompt.slice(0, 80)}`}
                  className="block p-1 -m-1"
                >
                  <span
                    className={cn(
                      "block w-2.5 h-2.5 rounded-full border transition-all",
                      isActive || isHovered
                        ? "scale-125 bg-foreground border-foreground"
                        : isPast
                          ? "bg-muted-foreground/60 border-muted-foreground/60"
                          : "bg-foreground/80 border-foreground/80",
                    )}
                  />
                </button>

                {/* Hover tooltip */}
                {isHovered && (
                  <div
                    className="pointer-events-none absolute bottom-full left-1/2 -translate-x-1/2 mb-2 z-10 w-56 rounded-md border border-border bg-card shadow-lg p-2 text-left"
                    role="tooltip"
                  >
                    <div className="text-[9px] font-mono uppercase text-muted-foreground mb-0.5">
                      Chunk {chunk}
                      {chunk < currentChunk
                        ? " · applied"
                        : chunk === currentChunk
                          ? " · active"
                          : " · pending"}
                    </div>
                    <p className="text-[11px] text-foreground/90 leading-snug line-clamp-5 break-words">
                      {prompt}
                    </p>
                  </div>
                )}
              </div>
            );
          })}

          {/* Bookend labels */}
          <span className="absolute -bottom-3.5 left-0 text-[9px] font-mono text-muted-foreground">
            0
          </span>
          <span className="absolute -bottom-3.5 right-0 text-[9px] font-mono text-muted-foreground">
            {maxChunks}
          </span>
        </div>
      </div>

      {/* Selected-marker detail panel — kept as the touch-friendly path
          for the remove action (hover doesn't exist on touch). */}
      {activeEntry && (
        <div className="rounded-md border border-border bg-card p-2.5 space-y-1.5">
          <div className="flex items-start justify-between gap-2">
            <div className="min-w-0">
              <span className="text-[10px] text-muted-foreground uppercase tracking-wide block mb-0.5">
                Chunk {activeEntry.chunk}
                {activeEntry.chunk < currentChunk && " · applied"}
                {activeEntry.chunk === currentChunk && " · active"}
                {activeEntry.chunk > currentChunk && " · pending"}
              </span>
              <p className="text-[11px] text-foreground/80 break-words">
                {activeEntry.prompt}
              </p>
            </div>
            <button
              type="button"
              onClick={async () => {
                await onRemove(activeEntry.chunk);
                setActiveChunk(null);
              }}
              disabled={!canEdit}
              className="shrink-0 p-1 rounded text-muted-foreground hover:text-destructive hover:bg-destructive/10 disabled:opacity-40 transition-colors"
              title="Remove this scheduled prompt"
            >
              <X className="w-3 h-3" />
            </button>
          </div>
        </div>
      )}
    </div>
  );
}

function clamp01(v: number): number {
  if (!Number.isFinite(v)) return 0;
  if (v < 0) return 0;
  if (v > 100) return 100;
  return v;
}
