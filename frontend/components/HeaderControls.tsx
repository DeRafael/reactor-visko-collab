"use client";

import { cn } from "@/lib/utils";

interface HeaderControlsProps {
  className?: string;
}

export function HeaderControls({ className }: HeaderControlsProps) {
  return (
    <header className={cn("flex items-center px-4 py-2 border-b border-border bg-card", className)}>
      <div className="flex items-center gap-3">
        <h1 className="text-lg font-semibold text-foreground">
          Visko Sculp-0.1
        </h1>
        <span className="text-xs text-muted-foreground px-2 py-0.5 bg-muted rounded hidden sm:inline-block">
          Long-Form Interactive Video Generation
        </span>
      </div>
    </header>
  );
}
