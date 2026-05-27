"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { useReactor, useReactorMessage } from "@reactor-team/js-sdk";

export type SRBackend = "esrgan" | "span48" | "span52";
export type SRScale = "off" | "2x" | "4x";

export const SR_BACKENDS: readonly SRBackend[] = ["esrgan", "span48", "span52"] as const;
export const SR_SCALES: readonly SRScale[] = ["off", "2x", "4x"] as const;

// Initial values match models/delta-forcing/config.yml on the runtime image
// (sr_backend: span48, sr_scale: 2x, enable_vfi: false). There is no `state`
// snapshot field for these today, so the UI seeds from config and reconciles
// from `sr_changed` / `vfi_changed` once the user toggles anything.
const DEFAULT_SR_BACKEND: SRBackend = "span48";
const DEFAULT_SR_SCALE: SRScale = "2x";
const DEFAULT_VFI_ENABLED = false;

export interface OutputQualityError {
  command: "set_sr" | "set_vfi";
  reason: string;
}

export function useOutputQuality() {
  const sendCommand = useReactor((s) => s.sendCommand);

  const [srBackend, setSrBackend] = useState<SRBackend>(DEFAULT_SR_BACKEND);
  const [srScale, setSrScale] = useState<SRScale>(DEFAULT_SR_SCALE);
  const [vfiEnabled, setVfiEnabled] = useState<boolean>(DEFAULT_VFI_ENABLED);
  const [error, setError] = useState<OutputQualityError | null>(null);

  // Snapshot the last server-confirmed values so a command_error can roll
  // back the optimistic local state.
  const lastGoodSR = useRef({ backend: DEFAULT_SR_BACKEND, scale: DEFAULT_SR_SCALE });
  const lastGoodVFI = useRef(DEFAULT_VFI_ENABLED);

  useReactorMessage((raw: unknown) => {
    // SDK envelope: `{ type, data: { ...fields } }`. Flatten before reading
    // — otherwise `m.model` / `m.scale` etc. are undefined.
    const env = raw as { type?: string; data?: Record<string, unknown> } | null;
    if (!env || typeof env.type !== "string") return;
    const fields = (env.data && typeof env.data === "object" ? env.data : {}) as Record<string, unknown>;

    if (env.type === "sr_changed") {
      const model = fields.model as SRBackend | undefined;
      const scale = fields.scale as SRScale | undefined;
      if (!model || !scale) return;
      lastGoodSR.current = { backend: model, scale };
      setSrBackend(model);
      setSrScale(scale);
    } else if (env.type === "vfi_changed") {
      const enabled = fields.enabled;
      if (typeof enabled !== "boolean") return;
      lastGoodVFI.current = enabled;
      setVfiEnabled(enabled);
    } else if (env.type === "state") {
      // Hydrate from the canonical State snapshot — emitted on connect
      // and after every command. Treats absent fields as a no-op so older
      // runtimes (pre `sr_backend`/`sr_scale`/`vfi_enabled` in State)
      // still work.
      const backend = fields.sr_backend as SRBackend | undefined;
      const scale = fields.sr_scale as SRScale | undefined;
      const vfi = fields.vfi_enabled;
      if (backend && scale) {
        lastGoodSR.current = { backend, scale };
        setSrBackend(backend);
        setSrScale(scale);
      }
      if (typeof vfi === "boolean") {
        lastGoodVFI.current = vfi;
        setVfiEnabled(vfi);
      }
    } else if (env.type === "command_error") {
      const command = fields.command;
      const reason = (fields.reason as string) ?? "unknown error";
      if (command === "set_sr") {
        setSrBackend(lastGoodSR.current.backend);
        setSrScale(lastGoodSR.current.scale);
        setError({ command: "set_sr", reason });
      } else if (command === "set_vfi") {
        setVfiEnabled(lastGoodVFI.current);
        setError({ command: "set_vfi", reason });
      }
    }
  });

  useEffect(() => {
    if (!error) return;
    const id = setTimeout(() => setError(null), 4000);
    return () => clearTimeout(id);
  }, [error]);

  const setSR = useCallback(
    (backend: SRBackend, scale: SRScale) => {
      setSrBackend(backend);
      setSrScale(scale);
      void sendCommand("set_sr", { model: backend, scale });
    },
    [sendCommand],
  );

  const setVFI = useCallback(
    (enabled: boolean) => {
      setVfiEnabled(enabled);
      void sendCommand("set_vfi", { enabled });
    },
    [sendCommand],
  );

  return { srBackend, srScale, vfiEnabled, error, setSR, setVFI };
}
