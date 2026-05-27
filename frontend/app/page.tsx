"use client";

import { useEffect, useState } from "react";

import {
  DeltaForcingMainVideoView,
  DeltaForcingProvider,
} from "@/lib/types";
import { HeaderControls } from "@/components/HeaderControls";
import { StatusBar } from "@/components/StatusBar";
import { DeltaForcingController } from "@/components/DeltaForcingController";

/**
 * Resolved at build time from env. Two modes:
 *
 *   • Cloud (default) — `NEXT_PUBLIC_REACTOR_LOCAL` unset or "0".
 *     The frontend fetches a JWT from `/api/token` (server route hits
 *     `api.reactor.inc/tokens` with `REACTOR_API_KEY`) and the SDK
 *     connects to the cloud coordinator at `api.reactor.inc`.
 *
 *   • Local — `NEXT_PUBLIC_REACTOR_LOCAL=1`.
 *     The frontend skips the token fetch entirely and hands `local`
 *     to the SDK, which routes to the local `reactor run` instance.
 *     Override the host/port via `NEXT_PUBLIC_REACTOR_API_URL` if
 *     you started the runtime on a non-default port (e.g.
 *     `--port 8090`).
 *
 * `NEXT_PUBLIC_REACTOR_API_URL` also works in cloud mode for pointing
 * at a staging coordinator without a code change.
 */
const IS_LOCAL = process.env.NEXT_PUBLIC_REACTOR_LOCAL === "1";
const API_URL_OVERRIDE = process.env.NEXT_PUBLIC_REACTOR_API_URL || undefined;

export default function Home() {
  const [jwtToken, setJwtToken] = useState<string | undefined>(undefined);
  const [tokenError, setTokenError] = useState<string | null>(null);
  const [hasEnhancement, setHasEnhancement] = useState(false);

  useEffect(() => {
    document.documentElement.classList.add("dark");
  }, []);

  // Fetch a cloud JWT only in cloud mode. Local mode uses the local
  // runtime's open HTTP coordinator and doesn't validate JWTs.
  useEffect(() => {
    if (IS_LOCAL) return;
    fetch("/api/token", { method: "POST" })
      .then((res) => {
        if (!res.ok) throw new Error();
        return res.json();
      })
      .then(({ jwt }: { jwt: string }) => setJwtToken(jwt))
      .catch(() => {
        setTokenError(
          "Set REACTOR_API_KEY in .env.local, then restart the dev server",
        );
      });
  }, []);

  useEffect(() => {
    fetch("/api/config")
      .then((res) => res.json())
      .then(({ hasEnhancement }: { hasEnhancement: boolean }) =>
        setHasEnhancement(hasEnhancement),
      )
      .catch(() => {});
  }, []);

  return (
    <div className="h-screen flex flex-col bg-background text-foreground overflow-hidden">
      <DeltaForcingProvider
        local={IS_LOCAL}
        apiUrl={API_URL_OVERRIDE}
        jwtToken={IS_LOCAL ? undefined : jwtToken}
        connectOptions={{ autoConnect: false }}
      >
        <HeaderControls />

        <main className="flex-1 min-h-0 flex flex-col md:flex-row">
          {/* Left: Control panel */}
          <aside className="md:w-80 lg:w-96 md:h-full overflow-y-auto border-b md:border-b-0 md:border-r border-border shrink-0 flex flex-col">
            <div className="px-3 md:px-4 py-3 border-b border-border space-y-3">
              <StatusBar tokenError={tokenError} />
              {tokenError ? (
                <a
                  href="https://www.reactor.inc/dashboard"
                  target="_blank"
                  rel="noopener noreferrer"
                  className="text-[11px] text-primary hover:underline"
                >
                  Get your API key
                </a>
              ) : (
                <div className="flex items-center gap-3 text-xs text-muted-foreground">
                  <span className="inline-flex items-center gap-1.5">
                    <span
                      className={`w-2 h-2 rounded-full ${
                        IS_LOCAL ? "bg-blue-500" : "bg-green-500"
                      }`}
                    />
                    {IS_LOCAL ? "Local runtime" : "Cloud runtime"}
                  </span>
                  <span className="inline-flex items-center gap-1.5">
                    <span
                      className={`w-2 h-2 rounded-full ${
                        hasEnhancement ? "bg-green-500" : "bg-muted-foreground"
                      }`}
                    />
                    Enhancement {hasEnhancement ? "on" : "off"}
                  </span>
                </div>
              )}
            </div>

            <div className="flex-1 overflow-y-auto p-3 md:p-4">
              <DeltaForcingController hasEnhancement={hasEnhancement} />
            </div>
          </aside>

          {/* Right: video — model emits a single recvonly track called
              `main_video`; DeltaForcingMainVideoView is a thin wrapper
              around <ReactorView> with that track name pre-bound. */}
          <div className="flex-1 min-h-0 min-w-0 p-3 md:p-4 flex items-center justify-center">
            <div className="relative bg-black rounded-lg overflow-hidden border border-border w-full h-full max-h-full">
              <DeltaForcingMainVideoView
                className="absolute inset-0 w-full h-full"
                videoObjectFit="cover"
              />
            </div>
          </div>
        </main>
      </DeltaForcingProvider>
    </div>
  );
}
