"use client";

import { useCallback } from "react";
import { Popover } from "radix-ui";
import { ChevronDown } from "lucide-react";

import {
  useOutputQuality,
  SR_BACKENDS,
  SR_SCALES,
  type SRBackend,
  type SRScale,
} from "@/lib/output-quality";
import { cn } from "@/lib/utils";

const BACKEND_LABELS: Record<SRBackend, string> = {
  esrgan: "ESRGAN",
  span48: "SPAN48",
  span52: "SPAN52",
};

const SCALE_LABELS: Record<SRScale, string> = {
  off: "Off",
  "2x": "×2",
  "4x": "×4",
};

function RadioRow<T extends string>({
  label,
  options,
  value,
  onChange,
  formatOption,
}: {
  label: string;
  options: readonly T[];
  value: T;
  onChange: (next: T) => void;
  formatOption: (opt: T) => string;
}) {
  return (
    <div className="flex items-center justify-between gap-3">
      <span className="text-[11px] uppercase tracking-wide text-muted-foreground">
        {label}
      </span>
      <div className="flex gap-1">
        {options.map((opt) => {
          const selected = opt === value;
          return (
            <button
              key={opt}
              type="button"
              onClick={() => onChange(opt)}
              className={cn(
                "h-6 rounded border px-2 text-[11px] uppercase tracking-wide transition-colors",
                selected
                  ? "border-foreground bg-foreground/10 text-foreground"
                  : "border-border text-muted-foreground hover:bg-foreground/5",
              )}
            >
              {formatOption(opt)}
            </button>
          );
        })}
      </div>
    </div>
  );
}

function SRChip({
  srBackend,
  srScale,
  setSR,
}: {
  srBackend: SRBackend;
  srScale: SRScale;
  setSR: (backend: SRBackend, scale: SRScale) => void;
}) {
  const handleBackendChange = useCallback(
    (next: SRBackend) => setSR(next, srScale === "off" ? "2x" : srScale),
    [setSR, srScale],
  );
  const handleScaleChange = useCallback(
    (next: SRScale) => setSR(srBackend, next),
    [setSR, srBackend],
  );

  const isActive = srScale !== "off";
  const label = isActive
    ? `SR: ${BACKEND_LABELS[srBackend]} ${SCALE_LABELS[srScale]}`
    : "SR: Off";

  return (
    <Popover.Root>
      <Popover.Trigger asChild>
        <button
          type="button"
          className={cn(
            "inline-flex h-6 items-center gap-1 rounded border px-2 text-[11px] uppercase tracking-wide transition-colors",
            "hover:bg-foreground/5 active:bg-foreground/10",
            isActive
              ? "border-foreground/40 text-foreground"
              : "border-border text-muted-foreground",
          )}
        >
          {label}
          <ChevronDown className="h-3 w-3 opacity-60" />
        </button>
      </Popover.Trigger>
      <Popover.Portal>
        <Popover.Content
          align="end"
          sideOffset={6}
          className="z-50 w-64 rounded-md border border-border bg-popover p-3 text-popover-foreground shadow-lg outline-none"
        >
          <div className="space-y-2">
            <RadioRow
              label="Backend"
              options={SR_BACKENDS}
              value={srBackend}
              onChange={handleBackendChange}
              formatOption={(o) => BACKEND_LABELS[o]}
            />
            <RadioRow
              label="Scale"
              options={SR_SCALES}
              value={srScale}
              onChange={handleScaleChange}
              formatOption={(o) => SCALE_LABELS[o]}
            />
          </div>
        </Popover.Content>
      </Popover.Portal>
    </Popover.Root>
  );
}

function VFIChip({
  enabled,
  setVFI,
}: {
  enabled: boolean;
  setVFI: (enabled: boolean) => void;
}) {
  return (
    <button
      type="button"
      onClick={() => setVFI(!enabled)}
      className={cn(
        "inline-flex h-6 items-center gap-1.5 rounded border px-2 text-[11px] uppercase tracking-wide transition-colors",
        "hover:bg-foreground/5 active:bg-foreground/10",
        enabled
          ? "border-foreground/40 text-foreground"
          : "border-border text-muted-foreground",
      )}
      title="Toggle RIFE frame interpolation (doubles frame rate)"
    >
      <span
        className={cn(
          "h-1.5 w-1.5 rounded-full",
          enabled ? "bg-green-500" : "bg-muted-foreground/50",
        )}
      />
      VFI {enabled ? "On" : "Off"}
    </button>
  );
}

export function OutputQualityChips({ className }: { className?: string }) {
  const { srBackend, srScale, vfiEnabled, error, setSR, setVFI } = useOutputQuality();

  return (
    <div className={cn("flex flex-wrap items-center gap-1.5", className)}>
      <SRChip srBackend={srBackend} srScale={srScale} setSR={setSR} />
      <VFIChip enabled={vfiEnabled} setVFI={setVFI} />
      {error && (
        <span className="text-[11px] text-destructive" title={error.reason}>
          {error.command} failed
        </span>
      )}
    </div>
  );
}
