import { cn } from "@/lib/utils";
import type { LucideIcon } from "lucide-react";

/* ---------- Panel ---------- */
export function Panel({
  title,
  subtitle,
  icon: Icon,
  right,
  children,
  className,
  bodyClassName,
}: {
  title?: string;
  subtitle?: string;
  icon?: LucideIcon;
  right?: React.ReactNode;
  children: React.ReactNode;
  className?: string;
  bodyClassName?: string;
}) {
  return (
    <section className={cn("panel overflow-hidden rise", className)}>
      {(title || right) && (
        <div className="flex items-start justify-between gap-3 border-b border-slate-800/50 px-5 py-3.5">
          <div className="flex min-w-0 items-center gap-2.5">
            {Icon && <Icon className="h-4 w-4 shrink-0 text-blue-400" />}
            <div className="min-w-0">
              {title && <h2 className="truncate text-[13.5px] font-bold text-slate-100">{title}</h2>}
              {subtitle && <p className="mt-0.5 text-[11.5px] leading-snug text-slate-500">{subtitle}</p>}
            </div>
          </div>
          {right && <div className="shrink-0">{right}</div>}
        </div>
      )}
      <div className={cn("p-5", bodyClassName)}>{children}</div>
    </section>
  );
}

/* ---------- KPI card ---------- */
export function KpiCard({
  label,
  value,
  unit,
  description,
  icon: Icon,
  tone = "blue",
}: {
  label: string;
  value: string;
  unit?: string;
  description: string;
  icon: LucideIcon;
  tone?: "blue" | "cyan" | "violet" | "amber" | "emerald";
}) {
  const toneMap: Record<string, string> = {
    blue: "text-blue-300 border-blue-500/25 bg-blue-500/10",
    cyan: "text-cyan-300 border-cyan-500/25 bg-cyan-500/10",
    violet: "text-violet-300 border-violet-500/25 bg-violet-500/10",
    amber: "text-amber-300 border-amber-500/25 bg-amber-500/10",
    emerald: "text-emerald-300 border-emerald-500/25 bg-emerald-500/10",
  };
  return (
    <div className="panel panel-hover p-5 rise">
      <div className="flex items-center justify-between gap-2">
        <p className="text-[10.5px] font-semibold uppercase tracking-[0.14em] text-slate-500">{label}</p>
        <span className={cn("flex h-8 w-8 items-center justify-center rounded-lg border", toneMap[tone])}>
          <Icon className="h-4 w-4" />
        </span>
      </div>
      <p className="mt-2 font-display text-[26px] font-bold leading-none tracking-tight text-slate-50 tabular">
        {value}
        {unit && <span className="ml-1.5 text-sm font-medium text-slate-400">{unit}</span>}
      </p>
      <p className="mt-2 text-[11.5px] leading-snug text-slate-500">{description}</p>
    </div>
  );
}

/* ---------- Stat tile ---------- */
export function StatTile({
  label,
  value,
  sub,
  tone = "blue",
}: {
  label: string;
  value: string;
  sub?: string;
  tone?: "blue" | "cyan" | "violet" | "amber" | "emerald" | "rose" | "slate";
}) {
  const toneMap: Record<string, string> = {
    blue: "text-blue-300",
    cyan: "text-cyan-300",
    violet: "text-violet-300",
    amber: "text-amber-300",
    emerald: "text-emerald-300",
    rose: "text-rose-300",
    slate: "text-slate-300",
  };
  return (
    <div className="rounded-xl border border-slate-800/60 bg-slate-900/40 p-4">
      <p className="text-[10px] font-semibold uppercase tracking-[0.12em] text-slate-500">{label}</p>
      <p className={cn("mt-1.5 font-display text-lg font-bold tabular", toneMap[tone])}>{value}</p>
      {sub && <p className="mt-0.5 text-[10.5px] leading-snug text-slate-500">{sub}</p>}
    </div>
  );
}

/* ---------- Badge ---------- */
export function Badge({
  children,
  tone = "blue",
}: {
  children: React.ReactNode;
  tone?: "blue" | "cyan" | "violet" | "amber" | "emerald" | "rose" | "slate";
}) {
  const toneMap: Record<string, string> = {
    blue: "border-blue-500/30 bg-blue-500/10 text-blue-300",
    cyan: "border-cyan-500/30 bg-cyan-500/10 text-cyan-300",
    violet: "border-violet-500/30 bg-violet-500/10 text-violet-300",
    amber: "border-amber-500/30 bg-amber-500/10 text-amber-300",
    emerald: "border-emerald-500/30 bg-emerald-500/10 text-emerald-300",
    rose: "border-rose-500/30 bg-rose-500/10 text-rose-300",
    slate: "border-slate-600/40 bg-slate-700/20 text-slate-300",
  };
  return (
    <span className={cn("inline-flex items-center rounded-full border px-2 py-0.5 text-[9.5px] font-bold uppercase tracking-[0.08em]", toneMap[tone])}>
      {children}
    </span>
  );
}

/* ---------- States ---------- */
export function LoadingBlock({ label = "Loading data…" }: { label?: string }) {
  return (
    <div className="panel flex min-h-64 items-center justify-center p-10">
      <div className="text-center">
        <div className="mx-auto h-9 w-9 animate-spin rounded-full border-2 border-slate-700 border-t-blue-400" />
        <p className="mt-3 text-[12.5px] text-slate-500">{label}</p>
      </div>
    </div>
  );
}

export function EmptyState({ title, hint }: { title: string; hint?: string }) {
  return (
    <div className="rounded-xl border border-dashed border-slate-700/60 bg-slate-900/30 p-8 text-center">
      <p className="text-[13px] font-semibold text-slate-300">{title}</p>
      {hint && <p className="mt-1 text-[11.5px] text-slate-500">{hint}</p>}
    </div>
  );
}

export function UnavailableState({ title, reason }: { title: string; reason: string }) {
  return (
    <div className="rounded-xl border border-amber-500/25 bg-amber-500/5 p-6 text-center">
      <p className="text-[13px] font-semibold text-amber-300">{title}</p>
      <p className="mx-auto mt-1 max-w-md text-[11.5px] leading-relaxed text-slate-500">{reason}</p>
    </div>
  );
}

/* ---------- Page header ---------- */
export function PageHeader({
  eyebrow,
  title,
  description,
}: {
  eyebrow: string;
  title: string;
  description: string;
}) {
  return (
    <div className="rise">
      <p className="text-[10.5px] font-bold uppercase tracking-[0.2em] text-blue-400">{eyebrow}</p>
      <h1 className="mt-1 font-display text-2xl font-bold tracking-tight text-slate-50 sm:text-3xl">{title}</h1>
      <p className="mt-2 max-w-3xl text-[13px] leading-relaxed text-slate-400">{description}</p>
    </div>
  );
}
