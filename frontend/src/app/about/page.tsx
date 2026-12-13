"use client";

import {
  BookOpen,
  Target,
  Database,
  BrainCircuit,
  Workflow,
  BarChart3,
  Layers,
  Gauge,
  AlertTriangle,
  TrendingUp,
  Server,
  ListChecks,
} from "lucide-react";
import { PageHeader, Panel, StatTile, Badge } from "@/components/ui/primitives";
import { dataset, model, testMetrics, mlflow, optuna, yearRange } from "@/lib/data";
import { fmt } from "@/lib/utils";

const WORKFLOW = [
  { title: "Dataset", body: "3,461 close approaches from NASA/JPL SBDB CAD — 7 features + v_rel, no missing values." },
  { title: "Preprocessing", body: "Integrity checks (no nulls, required columns), StandardScaler fitted on the training split only." },
  { title: "Train/Val/Test split", body: "Random 70/15/15 (sklearn, random_state 42): 2,422 / 519 / 520 records." },
  { title: "Neural network", body: "MLP 7→128→64→1, ReLU + Dropout(0.1), Adam(lr 0.001), MSE loss, 100 epochs, batch 32." },
  { title: "Evaluation", body: "Test MAE 3.4639 · RMSE 4.6241 · R² 0.1755 — modest, honestly reported." },
  { title: "Saved model", body: "final_model.pth + final_scaler.joblib + metadata JSON, 9,345 parameters." },
  { title: "FastAPI", body: "src/api/main.py — /health, /predict, /predict/batch, /model-info; loads artifacts once." },
  { title: "Dashboard", body: "This Next.js 16 app — build-time analytics JSON + live inference via NEXT_PUBLIC_API_URL." },
];

export default function AboutPage() {
  return (
    <div className="space-y-5">
      <PageHeader
        eyebrow="Documentation"
        title="About the Project"
        description="CosmicWatch Deep Learning Lab — an end-to-end machine-learning product on NASA/JPL close-approach data: PyTorch regression pipeline, tracked experiments, a served inference API and this analytics dashboard."
      />

      <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
        <Panel title="Introduction & objectives" icon={Target}>
          <p className="text-[12.5px] leading-relaxed text-slate-300">
            The project asks a simple scientific question: <span className="text-slate-100">how well can an
            asteroid&apos;s relative velocity at close approach be inferred from its approach geometry —
            distance, size proxy and calendar date?</span> A multilayer perceptron was trained on{" "}
            {dataset.rows.toLocaleString("en-US")} NASA/JPL SBDB close-approach records to predict{" "}
            <span className="font-mono text-cyan-200">v_rel</span> from seven features.
          </p>
          <p className="mt-3 text-[12.5px] leading-relaxed text-slate-400">
            The objectives were methodological as much as predictive: a leakage-free preprocessing
            pipeline, systematic architecture and regularization experiments, Bayesian hyperparameter
            search, full experiment tracking in MLflow, and a clean service boundary (FastAPI) between
            the model and this dashboard — with every displayed number traceable to a real artifact.
          </p>
          <div className="mt-4 grid grid-cols-2 gap-3">
            <StatTile label="Final test R²" value={fmt(testMetrics.R2, 4)} tone="amber" sub="modest — see limitations" />
            <StatTile label="Final test RMSE" value={`${fmt(testMetrics.RMSE, 4)} km/s`} tone="cyan" sub={`MAE ${fmt(testMetrics.MAE, 4)} km/s`} />
          </div>
        </Panel>

        <Panel title="Dataset" subtitle="data/asteroid_ml_dataset.csv" icon={Database}>
          <table className="w-full text-left text-[12px]">
            <thead>
              <tr className="border-b border-slate-800 text-[10px] uppercase tracking-[0.1em] text-slate-500">
                <th className="py-2 pr-3 font-semibold">Column</th>
                <th className="py-2 pr-3 font-semibold">Role</th>
                <th className="py-2 font-semibold">Description</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/50">
              {[
                ["dist", "feature", "Close-approach distance (AU)"],
                ["dist_min / dist_max", "features", "Lower / upper 3σ distance bounds (AU)"],
                ["h", "feature", "Absolute magnitude — size proxy (mag)"],
                ["year / month / day", "features", "Calendar date parts of the approach"],
                ["v_rel", "target", "Relative velocity w.r.t. Earth (km/s)"],
              ].map(([c, r, d]) => (
                <tr key={c}>
                  <td className="py-2 pr-3 font-mono font-semibold text-slate-200">{c}</td>
                  <td className="py-2 pr-3"><Badge tone={r === "target" ? "amber" : "blue"}>{r}</Badge></td>
                  <td className="py-2 text-[11.5px] text-slate-400">{d}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <div className="mt-3 grid grid-cols-3 gap-3">
            <StatTile label="Records" value={dataset.rows.toLocaleString("en-US")} tone="blue" />
            <StatTile label="Period" value={`${yearRange.min}–${yearRange.max}`} tone="cyan" />
            <StatTile label="Missing" value="0" tone="emerald" />
          </div>
        </Panel>
      </div>

      {/* workflow visual */}
      <Panel title="Project workflow" subtitle="Dataset → Preprocessing → Split → Neural Network → Evaluation → Saved Model → FastAPI → Dashboard" icon={Workflow}>
        <div className="flex gap-2 overflow-x-auto pb-2">
          {WORKFLOW.map((w, i) => (
            <div key={w.title} className="flex min-w-[220px] flex-1 items-center gap-2">
              <div className="w-full rounded-xl border border-slate-800/60 bg-slate-900/40 p-3.5">
                <p className="text-[10px] font-bold uppercase tracking-[0.14em] text-cyan-300">Step {i + 1}</p>
                <p className="mt-1 text-[12.5px] font-bold text-slate-100">{w.title}</p>
                <p className="mt-1 text-[11px] leading-relaxed text-slate-400">{w.body}</p>
              </div>
              {i < WORKFLOW.length - 1 && <span className="text-slate-600">→</span>}
            </div>
          ))}
        </div>
      </Panel>

      <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
        <Panel title="Deep learning methodology" icon={BrainCircuit}>
          <ul className="space-y-2.5 text-[12.5px] leading-relaxed text-slate-300">
            <li>• <span className="font-semibold text-slate-100">Architecture:</span> MLP with two hidden layers (128, 64), ReLU activations and Dropout 0.1 — {model.totalParams.toLocaleString("en-US")} trainable parameters.</li>
            <li>• <span className="font-semibold text-slate-100">Optimization:</span> Adam, learning rate {model.training.learningRate}, batch size {model.training.batchSize}, MSE loss, 100 epochs with early-best-epoch selection (epoch {model.metadata.best_epoch}).</li>
            <li>• <span className="font-semibold text-slate-100">Systematic experiments:</span> 3 architectures × 5 seeds, 5 regularization configs, feature ablation + distance variants, seed-robustness runs — all via the project&apos;s own experiment scripts.</li>
            <li>• <span className="font-semibold text-slate-100">Hyperparameter search:</span> {optuna.nTrials} Optuna (TPE) trials over hidden sizes, learning rate, batch size, dropout and weight decay.</li>
            <li>• <span className="font-semibold text-slate-100">Tracking:</span> {mlflow.nRuns} MLflow runs with params, per-epoch loss history and test metrics.</li>
            <li>• <span className="font-semibold text-slate-100">Serialization:</span> joblib scaler + torch state dict + metadata JSON — exactly what the FastAPI service loads at startup.</li>
          </ul>
        </Panel>

        <Panel title="Technology stack" icon={Server}>
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            {[
              { k: "Model", v: "PyTorch (torch.nn) — MLP regressor" },
              { k: "Data", v: "Pandas / NumPy / scikit-learn (scaler, split)" },
              { k: "Experiments", v: "Optuna (TPE) + MLflow tracking" },
              { k: "API", v: "FastAPI + Pydantic + Uvicorn" },
              { k: "Frontend", v: "Next.js 16 · React 19 · TypeScript" },
              { k: "Styling", v: "Tailwind CSS 4 · custom design system" },
              { k: "Charts", v: "Recharts · Lucide icons" },
              { k: "Deployment", v: "Vercel (frontend) + separate Python host (API)" },
            ].map((s) => (
              <div key={s.k} className="rounded-lg border border-slate-800/60 bg-slate-900/40 p-3">
                <p className="text-[10px] font-bold uppercase tracking-[0.14em] text-blue-400">{s.k}</p>
                <p className="mt-1 text-[12px] text-slate-300">{s.v}</p>
              </div>
            ))}
          </div>
        </Panel>
      </div>

      <Panel title="Evaluation results summary" subtitle="All values from reports/ and the final model metadata." icon={Gauge}>
        <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
          <StatTile label="Test MAE" value={`${fmt(testMetrics.MAE, 4)} km/s`} tone="blue" />
          <StatTile label="Test MSE" value={fmt(testMetrics.MSE, 4)} tone="violet" />
          <StatTile label="Test RMSE" value={`${fmt(testMetrics.RMSE, 4)} km/s`} tone="cyan" />
          <StatTile label="Test R²" value={fmt(testMetrics.R2, 4)} tone="amber" />
        </div>
        <p className="mt-3 text-[12.5px] leading-relaxed text-slate-400">
          Performance is concentrated in the common 5–15 km/s bands (MAE ≈ 2–3 km/s) and degrades
          sharply on the rare fast tail — the largest single test error exceeds 27 km/s. The detailed
          breakdown lives on the <span className="text-cyan-200">Model Evaluation</span> page.
        </p>
      </Panel>

      <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
        <Panel title="Limitations" icon={AlertTriangle}>
          <ul className="space-y-2.5 text-[12.5px] leading-relaxed text-slate-300">
            <li>• Modest predictive power: R² ≈ 0.18 — the seven features capture only a small fraction of velocity variance.</li>
            <li>• Rare high-velocity records are systematically under-predicted (regression toward the mean).</li>
            <li>• The test partition was inspected during exploratory experimentation and is not an untouched final holdout — metrics read optimistic.</li>
            <li>• Random (not chronological) split: temporal generalization is untested.</li>
            <li>• Scope limited to 0.05 AU approaches, 2024–2025; far-out-of-range inputs are extrapolations.</li>
            <li>• Not a hazard-assessment or live-tracking system of any kind.</li>
          </ul>
        </Panel>

        <Panel title="Future improvements" icon={TrendingUp}>
          <ul className="space-y-2.5 text-[12.5px] leading-relaxed text-slate-300">
            <li>• Add orbital elements (a, e, i, H-based diameter estimates) — the true physical drivers of v_rel.</li>
            <li>• Chronological (date-grouped) splits to test temporal generalization honestly.</li>
            <li>• Quantile or heteroscedastic heads to attach uncertainty to every prediction.</li>
            <li>• Larger and re-balanced sampling of the fast tail; weighted or two-stage models.</li>
            <li>• Fresh untouched holdout + k-fold CV reporting for publication-grade claims.</li>
            <li>• Model registry promotion flow in MLflow for versioned serving.</li>
          </ul>
        </Panel>
      </div>

      <Panel title="Repository map" icon={ListChecks}>
        <pre className="overflow-x-auto rounded-lg border border-slate-800/60 bg-slate-950/60 p-4 font-mono text-[11px] leading-relaxed text-slate-400">{`cosmicwatch-dashboard/          ← this app (Next.js 16)
├── src/app/                    overview · dataset · architecture · experiments
│                               evaluation · prediction · about
├── src/components/             layout · ui · charts
├── src/lib/                    api.ts · data.ts (build-time JSON) · types.ts · utils.ts
└── public/reports/             original pipeline figures (PNG)

<PyTorch project>               ← your existing Python project (unchanged)
├── src/api/main.py             FastAPI service (loaded by Prediction Lab)
├── src/{data,models,training,tuning,evaluation,inference,tracking}
├── models/final_model.pth      saved MLP + scaler + metadata
├── reports/                    experiment CSVs + figures
├── optuna.db · mlflow.db       tracked experiments (read by the dashboard build)
└── data/asteroid_ml_dataset.csv`}</pre>
      </Panel>
    </div>
  );
}
