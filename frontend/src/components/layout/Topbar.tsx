"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { Activity, Wifi, WifiOff } from "lucide-react";
import { MobileNav } from "./Sidebar";
import { API_BASE, getHealth } from "@/lib/api";
import { cn } from "@/lib/utils";
import type { HealthResponse } from "@/lib/types";

const TITLES: Record<string, { title: string; parent?: string }> = {
  "/overview": { title: "Overview" },
  "/dataset": { title: "Dataset Explorer", parent: "Data" },
  "/architecture": { title: "Model Architecture", parent: "Model" },
  "/experiments": { title: "Experiments & Tuning", parent: "Model" },
  "/evaluation": { title: "Model Evaluation", parent: "Model" },
  "/prediction": { title: "Prediction Lab", parent: "Inference" },
  "/about": { title: "About Project" },
};

type BackendState =
  | { kind: "checking" }
  | { kind: "online"; health: HealthResponse }
  | { kind: "offline"; message: string };

/** Polls GET /health of the FastAPI service. */
function useBackendStatus(): BackendState {
  const [state, setState] = useState<BackendState>({ kind: "checking" });
  useEffect(() => {
    let alive = true;
    const check = () =>
      getHealth()
        .then((health) => alive && setState({ kind: "online", health }))
        .catch((err: Error) => alive && setState({ kind: "offline", message: err.message }));
    check();
    const t = setInterval(check, 30_000);
    return () => {
      alive = false;
      clearInterval(t);
    };
  }, []);
  return state;
}

function BackendChip({ state }: { state: BackendState }) {
  const base = (
    <span className="flex items-center gap-1.5">
      <span
        className={cn(
          "pulse-dot h-2 w-2 rounded-full",
          state.kind === "online" ? "bg-emerald-400" : state.kind === "checking" ? "bg-amber-400" : "bg-rose-400",
        )}
      />
      {state.kind === "online"
        ? "API online"
        : state.kind === "checking"
          ? "Checking API…"
          : "API offline"}
    </span>
  );
  const tip =
    state.kind === "online"
      ? `Model ${state.health.model_loaded ? "loaded" : "not loaded"} · scaler ${state.health.scaler_loaded ? "loaded" : "not loaded"} · ${API_BASE}`
      : state.kind === "offline"
        ? `${state.message} (${API_BASE})`
        : `Contacting ${API_BASE}…`;
  return (
    <span
      title={tip}
      className={cn(
        "flex items-center gap-2 rounded-full border px-3 py-1.5 text-[11px] font-medium",
        state.kind === "online"
          ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-300"
          : state.kind === "checking"
            ? "border-amber-500/30 bg-amber-500/10 text-amber-300"
            : "border-rose-500/30 bg-rose-500/10 text-rose-300",
      )}
    >
      {state.kind === "online" ? <Wifi className="h-3.5 w-3.5" /> : <WifiOff className="h-3.5 w-3.5" />}
      {base}
    </span>
  );
}

export function Topbar() {
  const pathname = usePathname();
  const meta = TITLES[pathname] ?? { title: "CosmicWatch" };
  const backend = useBackendStatus();
  return (
    <header className="sticky top-0 z-40 flex h-14 items-center gap-3 border-b border-slate-800/60 bg-[#0a0f1d]/85 px-4 backdrop-blur lg:px-6">
      <MobileNav />
      <div className="min-w-0 flex-1">
        <p className="flex items-baseline gap-2 text-[10px] uppercase tracking-[0.16em] text-slate-600">
          {meta.parent && (
            <>
              <Link href="/overview" className="hover:text-slate-400">
                Deep Learning Lab
              </Link>
              <span>/</span>
              <span>{meta.parent}</span>
            </>
          )}
          {!meta.parent && <span>Deep Learning Lab</span>}
        </p>
        <h1 className="truncate text-[15px] font-bold text-slate-100">{meta.title}</h1>
      </div>
      <span className="hidden items-center gap-1.5 rounded-full border border-slate-800/70 px-3 py-1.5 text-[11px] text-slate-500 md:flex">
        <Activity className="h-3.5 w-3.5 text-cyan-400" />
        PyTorch · 9,345 params
      </span>
      <BackendChip state={backend} />
    </header>
  );
}
