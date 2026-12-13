import { clsx, type ClassValue } from "clsx";
import { twMerge } from "tailwind-merge";

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs));
}

/** Fixed-decimal formatter that never emits NaN/undefined. */
export function fmt(v: number | string | null | undefined, digits = 4): string {
  const n = typeof v === "string" ? Number(v) : v;
  if (n === null || n === undefined || Number.isNaN(n)) return "—";
  return n.toLocaleString("en-US", { minimumFractionDigits: digits, maximumFractionDigits: digits });
}

/** Compact big-number formatter (1,234 → 1,234; 1234567 → 1.23M). */
export function fmtCompact(n: number): string {
  return n.toLocaleString("en-US");
}

export const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

export function monthName(m: number): string {
  return MONTHS[m - 1] ?? String(m);
}

/** Feature metadata for forms and architecture diagrams. */
export const FEATURE_META: Record<string, { label: string; unit: string; hint: string }> = {
  dist: { label: "Close-approach distance", unit: "AU", hint: "nominal distance at closest approach" },
  dist_min: { label: "Minimum distance", unit: "AU", hint: "lower 3σ bound" },
  dist_max: { label: "Maximum distance", unit: "AU", hint: "upper 3σ bound" },
  h: { label: "Absolute magnitude", unit: "mag", hint: "size proxy — smaller H = larger object" },
  year: { label: "Approach year", unit: "", hint: "calendar year" },
  month: { label: "Approach month", unit: "", hint: "1–12" },
  day: { label: "Approach day", unit: "", hint: "1–31" },
  v_rel: { label: "Relative velocity", unit: "km/s", hint: "target variable" },
};
