"use client";

import { useEffect, useState } from "react";
import {
  Rocket,
  Loader2,
  CheckCircle2,
  AlertTriangle,
  RotateCcw,
  Lightbulb,
  WifiOff,
  Layers,
} from "lucide-react";
import { PageHeader, Panel, StatTile, Badge, UnavailableState } from "@/components/ui/primitives";
import { API_BASE, postPredict, postPredictBatch, getHealth } from "@/lib/api";
import { FEATURE_META, fmt } from "@/lib/utils";
import type { AsteroidInput, HealthResponse, ModelInfoResponse } from "@/lib/types";

const EMPTY: AsteroidInput = { dist: "", dist_min: "", dist_max: "", h: "", year: "", month: "", day: "" } as unknown as AsteroidInput;

const EXAMPLE: AsteroidInput = {
  dist: 0.0204,
  dist_min: 0.0199,
  dist_max: 0.0209,
  h: 26.3,
  year: 2025,
  month: 6,
  day: 15,
};

const RANGES: Record<string, [number, number]> = {
  dist: [0.000044, 0.05],
  dist_min: [0.000044, 0.05],
  dist_max: [0.000044, 0.291989],
  h: [15.93, 34.06],
  year: [2024, 2025],
  month: [1, 12],
  day: [1, 31],
};

function validate(form: Record<string, string>): string | null {
  for (const k of Object.keys(RANGES)) {
    if (!form[k]?.trim()) return `All seven features are required (missing: ${k}).`;
    const v = Number(form[k]);
    if (!Number.isFinite(v)) return `${k} must be a number.`;
  }
  const dist = Number(form.dist);
  const dmin = Number(form.dist_min);
  const dmax = Number(form.dist_max);
  if (dmin < 0 || dmax < 0 || dist < 0) return "Distances must be non-negative (API requires ge=0).";
  if (dist > 0.05) return `dist must be ≤ 0.05 AU — the close-approach window the model was trained on (trained max 0.05).`;
  if (dmin > dist || dist > dmax) return "Bounds must satisfy dist_min ≤ dist ≤ dist_max.";
  const h = Number(form.h);
  if (h < 0 || h > 40) return "h (absolute magnitude) must be between 0 and 40.";
  const year = Number(form.year);
  if (!Number.isInteger(year) || year < 1900 || year > 2200) return "year must be an integer between 1900 and 2200 (API constraint).";
  const month = Number(form.month);
  if (!Number.isInteger(month) || month < 1 || month > 12) return "month must be an integer 1–12.";
  const day = Number(form.day);
  if (!Number.isInteger(day) || day < 1 || day > 31) return "day must be an integer 1–31.";
  return null;
}

type Conn = { kind: "checking" } | { kind: "online"; health: HealthResponse } | { kind: "offline" };

function useConn(): Conn {
  const [c, setC] = useState<Conn>({ kind: "checking" });
  useEffect(() => {
    let alive = true;
    getHealth()
      .then((h) => alive && setC({ kind: "online", health: h }))
      .catch(() => alive && setC({ kind: "offline" }));
    return () => {
      alive = false;
    };
  }, []);
  return c;
}

const inputCls =
  "w-full rounded-lg border border-slate-700/50 bg-slate-900/60 px-3 py-2 font-mono text-[13px] text-slate-100 outline-none transition focus:border-blue-500/50 focus:ring-1 focus:ring-blue-500/30";

export default function PredictionPage() {
  const conn = useConn();
  const [tab, setTab] = useState<"single" | "batch">("single");

  // single
  const [form, setForm] = useState<Record<string, string>>({});
  const [result, setResult] = useState<{ prediction: number; model: string } | null>(null);
  const [submitted, setSubmitted] = useState<AsteroidInput | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [fieldErr, setFieldErr] = useState<string | null>(null);

  // batch
  const [batchText, setBatchText] = useState("");
  const [batchBusy, setBatchBusy] = useState(false);
  const [batchResult, setBatchResult] = useState<{ total: number; rows: { input: AsteroidInput; prediction: number }[] } | null>(null);
  const [batchError, setBatchError] = useState<string | null>(null);

  const set = (k: string) => (e: React.ChangeEvent<HTMLInputElement>) =>
    setForm((f) => ({ ...f, [k]: e.target.value }));

  async function submitSingle(e: React.FormEvent) {
    e.preventDefault();
    setFieldErr(null);
    setError(null);
    setResult(null);
    const invalid = validate(form);
    if (invalid) {
      setFieldErr(invalid);
      return;
    }
    const payload: AsteroidInput = {
      dist: Number(form.dist),
      dist_min: Number(form.dist_min),
      dist_max: Number(form.dist_max),
      h: Number(form.h),
      year: Number(form.year),
      month: Number(form.month),
      day: Number(form.day),
    };
    setBusy(true);
    try {
      const res = await postPredict(payload);
      setResult({ prediction: res.prediction, model: res.model });
      setSubmitted(payload);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Prediction failed.");
    } finally {
      setBusy(false);
    }
  }

  function parseBatch(text: string): AsteroidInput[] | string {
    const lines = text.split("\n").map((l) => l.trim()).filter(Boolean);
    if (lines.length === 0) return "Paste at least one record.";
    if (lines.length > 500) return "The API accepts at most 500 records per batch.";
    const out: AsteroidInput[] = [];
    for (const [i, line] of lines.entries()) {
      const parts = line.split(",").map((s) => s.trim());
      if (parts.length !== 7) return `Line ${i + 1}: expected 7 comma-separated values, got ${parts.length}.`;
      const [dist, dist_min, dist_max, h, year, month, day] = parts.map(Number);
      if ([dist, dist_min, dist_max, h].some((v) => !Number.isFinite(v)) || ![year, month, day].every(Number.isInteger)) {
        return `Line ${i + 1}: numeric parse failed — check the format.`;
      }
      out.push({ dist, dist_min, dist_max, h, year, month, day });
    }
    return out;
  }

  async function submitBatch() {
    setBatchError(null);
    setBatchResult(null);
    const parsed = parseBatch(batchText);
    if (typeof parsed === "string") {
      setBatchError(parsed);
      return;
    }
    setBatchBusy(true);
    try {
      const res = await postPredictBatch(parsed);
      setBatchResult({
        total: res.total_records,
        rows: res.predictions.map((p) => ({
          input: { dist: p.dist, dist_min: p.dist_min, dist_max: p.dist_max, h: p.h, year: p.year, month: p.month, day: p.day },
          prediction: p.predicted_v_rel,
        })),
      });
    } catch (err) {
      setBatchError(err instanceof Error ? err.message : "Batch prediction failed.");
    } finally {
      setBatchBusy(false);
    }
  }

  const offline = conn.kind === "offline";

  return (
    <div className="space-y-5">
      <PageHeader
        eyebrow="Inference"
        title="Prediction Lab"
        description="Submit an approach scenario to the project's real FastAPI service (src/api/main.py). Every prediction is computed by the saved PyTorch model on the Python side — nothing is reimplemented or faked in the browser."
      />

      {offline && (
        <UnavailableState
          title="Backend not reachable"
          reason={`The dashboard could not reach ${API_BASE}/health. Start the FastAPI service (uvicorn src.api.main:app --port 8000) or set NEXT_PUBLIC_API_URL to the hosted URL. All other pages work without the backend.`}
        />
      )}

      <div className="flex gap-2">
        {(["single", "batch"] as const).map((t) => (
          <button
            key={t}
            onClick={() => setTab(t)}
            className={`rounded-lg border px-4 py-2 text-[12.5px] font-semibold transition ${tab === t ? "border-blue-500/40 bg-blue-500/15 text-cyan-200" : "border-slate-700/60 text-slate-400 hover:text-slate-200"}`}
          >
            {t === "single" ? "Single prediction" : "Batch prediction"}
          </button>
        ))}
        <span className="ml-auto hidden items-center text-[11px] text-slate-500 md:flex">
          POST <span className="mx-1 font-mono text-slate-400">{tab === "single" ? "/predict" : "/predict/batch"}</span> · {API_BASE}
        </span>
      </div>

      {tab === "single" ? (
        <div className="grid grid-cols-1 gap-4 xl:grid-cols-5">
          <Panel title="Input features" subtitle="All seven features the model was trained on." icon={Rocket} className="xl:col-span-3">
            <form onSubmit={submitSingle}>
              <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3">
                {Object.keys(RANGES).map((k) => (
                  <div key={k}>
                    <label htmlFor={`pl-${k}`} className="mb-1 block text-[11px] font-semibold uppercase tracking-[0.1em] text-slate-400">
                      {FEATURE_META[k].label} {FEATURE_META[k].unit && <span className="text-slate-500">({FEATURE_META[k].unit})</span>}
                    </label>
                    <input
                      id={`pl-${k}`}
                      className={inputCls}
                      value={form[k] ?? ""}
                      onChange={set(k)}
                      placeholder={k === "month" || k === "day" || k === "year" ? String(RANGES[k][0]) : String(Number(((RANGES[k][0] + RANGES[k][1]) / 2).toFixed(4)))}
                      inputMode={["year", "month", "day"].includes(k) ? "numeric" : "decimal"}
                    />
                    <p className="mt-1 text-[10px] text-slate-500">
                      trained range {RANGES[k][0]} – {RANGES[k][1]} · {FEATURE_META[k].hint}
                    </p>
                  </div>
                ))}
              </div>

              <div className="mt-5 flex flex-wrap items-center gap-3">
                <button
                  type="submit"
                  disabled={busy || offline}
                  className="inline-flex items-center gap-2 rounded-lg border border-blue-500/40 bg-blue-500/15 px-5 py-2.5 text-[13px] font-bold text-cyan-200 transition hover:bg-blue-500/25 disabled:cursor-not-allowed disabled:opacity-50"
                >
                  {busy ? <Loader2 className="h-4 w-4 animate-spin" /> : <Rocket className="h-4 w-4" />}
                  {busy ? "Running inference…" : "Predict velocity"}
                </button>
                <button
                  type="button"
                  onClick={() => { setForm(Object.fromEntries(Object.entries(EXAMPLE).map(([k, v]) => [k, String(v)]))); setFieldErr(null); setError(null); setResult(null); }}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700/60 px-4 py-2.5 text-[12.5px] font-medium text-slate-300 transition hover:border-slate-500 hover:text-slate-100"
                >
                  <Lightbulb className="h-4 w-4" /> Example
                </button>
                <button
                  type="button"
                  onClick={() => { setForm({}); setFieldErr(null); setError(null); setResult(null); setSubmitted(null); }}
                  className="inline-flex items-center gap-1.5 rounded-lg px-3 py-2.5 text-[12.5px] text-slate-500 transition hover:text-slate-300"
                >
                  <RotateCcw className="h-4 w-4" /> Reset
                </button>
              </div>

              {fieldErr && (
                <div className="mt-4 flex items-start gap-2 rounded-lg border border-rose-500/30 bg-rose-500/10 p-3 text-[12.5px] text-rose-200">
                  <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" /> <span>{fieldErr}</span>
                </div>
              )}
              {error && (
                <div className="mt-4 rounded-lg border border-amber-500/30 bg-amber-500/10 p-3 text-[12.5px] leading-relaxed text-amber-200">
                  <span className="flex items-start gap-2">
                    <WifiOff className="mt-0.5 h-4 w-4 shrink-0" /> <span>{error}</span>
                  </span>
                </div>
              )}
            </form>
          </Panel>

          <div className="space-y-4 xl:col-span-2">
            <Panel title="Prediction result" icon={Layers}>
              {busy ? (
                <div className="flex min-h-44 items-center justify-center">
                  <div className="text-center">
                    <Loader2 className="mx-auto h-8 w-8 animate-spin text-blue-400" />
                    <p className="mt-3 text-[12.5px] text-slate-400">Sending the scenario to {API_BASE}…</p>
                  </div>
                </div>
              ) : result ? (
                <div>
                  <p className="flex items-center gap-2 text-[11px] font-semibold uppercase tracking-[0.12em] text-emerald-300">
                    <CheckCircle2 className="h-4 w-4" /> Prediction complete
                  </p>
                  <p className="mt-3 font-display text-4xl font-bold tabular text-cyan-300">
                    {fmt(result.prediction, 4)}
                    <span className="ml-2 text-base font-medium text-slate-400">km/s</span>
                  </p>
                  <p className="mt-1 text-[11px] text-slate-500">predicted relative velocity · {result.model}</p>
                  {submitted && (
                    <div className="mt-4 space-y-1.5 border-t border-slate-800/60 pt-4">
                      <p className="text-[10.5px] font-semibold uppercase tracking-[0.12em] text-slate-500">Submitted values</p>
                      <div className="grid grid-cols-2 gap-x-4 gap-y-1">
                        {Object.entries(submitted).map(([k, v]) => (
                          <p key={k} className="flex justify-between font-mono text-[11.5px] text-slate-300">
                            <span className="text-slate-500">{k}</span>
                            <span className="tabular">{v}</span>
                          </p>
                        ))}
                      </div>
                    </div>
                  )}
                </div>
              ) : (
                <div className="flex min-h-44 flex-col items-center justify-center text-center">
                  <Rocket className="h-8 w-8 text-slate-600" />
                  <p className="mt-3 text-[13px] font-medium text-slate-300">No prediction yet</p>
                  <p className="mt-1 max-w-xs text-[11.5px] leading-relaxed text-slate-500">
                    Fill the seven features (or load the example) and run inference against the live model.
                  </p>
                </div>
              )}
            </Panel>

            <Panel title="Interpret with care" icon={AlertTriangle}>
              <p className="text-[11.5px] leading-relaxed text-amber-200/90">
                This is a statistical estimate from an MLP with <strong>R² ≈ 0.18</strong> — not an
                orbital-dynamics simulation and not a hazard assessment. Predictions are most reliable
                inside the trained ranges (near-typical geometry, 2024–2025 dates); outliers will
                regress toward ~10 km/s.
              </p>
            </Panel>
          </div>
        </div>
      ) : (
        <Panel
          title="Batch prediction"
          subtitle="One record per line: dist, dist_min, dist_max, h, year, month, day — max 500 records per request."
          icon={Layers}
        >
          <textarea
            value={batchText}
            onChange={(e) => setBatchText(e.target.value)}
            rows={6}
            spellCheck={false}
            placeholder={"0.0204,0.0199,0.0209,26.3,2025,6,15\n0.0102,0.0101,0.0104,27.1,2024,11,3"}
            className="w-full rounded-lg border border-slate-700/50 bg-slate-900/60 p-3 font-mono text-[12.5px] text-slate-100 outline-none focus:border-blue-500/50"
          />
          <div className="mt-3 flex flex-wrap items-center gap-3">
            <button
              onClick={submitBatch}
              disabled={batchBusy || offline}
              className="inline-flex items-center gap-2 rounded-lg border border-blue-500/40 bg-blue-500/15 px-5 py-2.5 text-[13px] font-bold text-cyan-200 transition hover:bg-blue-500/25 disabled:cursor-not-allowed disabled:opacity-50"
            >
              {batchBusy ? <Loader2 className="h-4 w-4 animate-spin" /> : <Rocket className="h-4 w-4" />}
              {batchBusy ? "Running batch…" : "Predict batch"}
            </button>
            <button
              onClick={() => setBatchText("0.0204,0.0199,0.0209,26.3,2025,6,15\n0.0102,0.0101,0.0104,27.1,2024,11,3\n0.0049,0.0048,0.0050,25.0,2025,3,20")}
              className="rounded-lg border border-slate-700/60 px-4 py-2.5 text-[12.5px] text-slate-300 transition hover:border-slate-500"
            >
              Load example rows
            </button>
            <button onClick={() => { setBatchText(""); setBatchResult(null); setBatchError(null); }} className="rounded-lg px-3 py-2.5 text-[12.5px] text-slate-500 hover:text-slate-300">
              Clear
            </button>
          </div>

          {batchError && (
            <div className="mt-4 flex items-start gap-2 rounded-lg border border-rose-500/30 bg-rose-500/10 p-3 text-[12.5px] text-rose-200">
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" /> <span>{batchError}</span>
            </div>
          )}

          {batchResult && (
            <div className="mt-4">
              <div className="flex items-center gap-3 pb-3">
                <Badge tone="emerald">{batchResult.total} predictions</Badge>
                <span className="text-[11px] text-slate-500">from POST /predict/batch</span>
              </div>
              <div className="max-h-96 overflow-auto rounded-lg border border-slate-800/60">
                <table className="w-full min-w-[640px] text-left text-[11.5px]">
                  <thead className="sticky top-0 bg-slate-900/95">
                    <tr className="border-b border-slate-800 text-[10px] uppercase tracking-[0.1em] text-slate-500">
                      <th className="px-3 py-2 font-semibold">#</th>
                      {Object.keys(RANGES).map((k) => <th key={k} className="px-3 py-2 font-mono font-semibold">{k}</th>)}
                      <th className="px-3 py-2 font-semibold">v_rel (km/s)</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/50 font-mono tabular">
                    {batchResult.rows.map((r, i) => (
                      <tr key={i}>
                        <td className="px-3 py-1.5 text-slate-600">{i + 1}</td>
                        {Object.values(r.input).map((v, j) => <td key={j} className="px-3 py-1.5 text-slate-300">{v}</td>)}
                        <td className="px-3 py-1.5 font-bold text-cyan-200">{fmt(r.prediction, 4)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </Panel>
      )}

      <Panel title="Model & service info" subtitle="GET /health and GET /model-info from the live backend." icon={Layers}>
        {conn.kind === "online" ? (
          <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
            <StatTile label="Service" value="healthy" sub={API_BASE} tone="emerald" />
            <StatTile label="Model" value={conn.health.model_loaded ? "loaded" : "not loaded"} sub="final_model.pth" tone="cyan" />
            <StatTile label="Scaler" value={conn.health.scaler_loaded ? "loaded" : "not loaded"} sub="final_scaler.joblib" tone="blue" />
            <StatTile label="Architecture" value="7–128–64–1" sub="PyTorch MLP · Adam · MSE" tone="violet" />
          </div>
        ) : conn.kind === "checking" ? (
          <p className="text-[12.5px] text-slate-500">Checking backend…</p>
        ) : (
          <p className="text-[12.5px] text-slate-500">
            Backend offline — start it with <span className="font-mono text-slate-300">uvicorn src.api.main:app --port 8000</span> in the project root, or point NEXT_PUBLIC_API_URL at the hosted service.
          </p>
        )}
      </Panel>
    </div>
  );
}
