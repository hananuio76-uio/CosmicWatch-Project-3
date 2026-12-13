"use client";

import { useMemo, useState } from "react";
import { FlaskConical, Layers, GitBranch, Sparkles, BarChart3, ShieldCheck, Sigma, Search } from "lucide-react";
import { PageHeader, Panel, StatTile, Badge, UnavailableState } from "@/components/ui/primitives";
import { BarsFrame, LineFrame, SERIES } from "@/components/charts/frames";
import { experiments, optuna, mlflow } from "@/lib/data";
import { fmt } from "@/lib/utils";

/* Optuna progress: best-so-far line + per-trial scatter (real trial values) */
function OptunaSection() {
  const complete = optuna.trials.filter((t) => t.value !== null);
  const bestSoFar = useMemo(() => {
    let best = Infinity;
    return complete.map((t) => {
      best = Math.min(best, t.value!);
      return { trial: t.number, value: Number(t.value!.toFixed(4)), best: Number(best.toFixed(4)) };
    });
  }, [complete]);

  const bp = optuna.best.params;
  const bestParams = [
    { name: "hidden_1", value: String(bp.hidden_1), meaning: "First hidden layer width" },
    { name: "hidden_2", value: String(bp.hidden_2), meaning: "Second hidden layer width" },
    { name: "learning_rate", value: fmt(bp.learning_rate, 6), meaning: "Adam step size" },
    { name: "batch_size", value: String(bp.batch_size), meaning: "Records per gradient step" },
    { name: "dropout_rate", value: fmt(bp.dropout_rate, 4), meaning: "Dropout probability" },
    { name: "weight_decay", value: fmt(bp.weight_decay, 6), meaning: "L2 penalty" },
  ];

  return (
    <Panel
      title="Optuna hyperparameter optimization"
      subtitle={`Study "${optuna.study}" — ${optuna.nTrials} Bayesian (TPE) trials minimizing validation RMSE (direction: ${optuna.direction.toLowerCase()}). Values read from optuna.db.`}
      icon={Sparkles}
    >
      <div className="grid grid-cols-1 gap-6 xl:grid-cols-2">
        <div>
          <LineFrame
            data={bestSoFar.map((d) => ({ trial: d.trial, objective: d.value, best: d.best }))}
            xKey="trial"
            series={[
              { key: "objective", label: "Trial objective (val RMSE)", color: SERIES.violet, dashed: true },
              { key: "best", label: "Best so far", color: SERIES.cyan },
            ]}
            xLabel="Trial number"
            yLabel="Validation RMSE (km/s)"
            height={280}
          />
          <div className="mt-2 grid grid-cols-3 gap-3">
            <StatTile label="Trials" value={String(optuna.nTrials)} tone="violet" />
            <StatTile label="Best trial" value={`#${optuna.best.number}`} tone="cyan" />
            <StatTile label="Best val RMSE" value={`${fmt(optuna.best.value ?? 0, 4)} km/s`} tone="emerald" />
          </div>
        </div>
        <div>
          <table className="w-full text-left text-[12px]">
            <thead>
              <tr className="border-b border-slate-800 text-[10px] uppercase tracking-[0.1em] text-slate-500">
                <th className="py-2 pr-3 font-semibold">Hyperparameter</th>
                <th className="py-2 pr-3 font-semibold">Best value</th>
                <th className="py-2 font-semibold">Meaning</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/50">
              {bestParams.map((p) => (
                <tr key={p.name}>
                  <td className="py-2 pr-3 font-mono text-slate-200">{p.name}</td>
                  <td className="py-2 pr-3 font-bold tabular text-cyan-200">{p.value}</td>
                  <td className="py-2 text-[11.5px] text-slate-400">{p.meaning}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="mt-3 text-[11.5px] leading-relaxed text-slate-500">
            The search converged on a compact {bp.hidden_1}–{bp.hidden_2} network with light dropout —
            consistent with the architecture and regularization experiments: capacity beyond this does
            not help on this signal-limited problem.
          </p>
        </div>
      </div>
    </Panel>
  );
}

/* MLflow runs explorer */
function MlflowSection() {
  const [query, setQuery] = useState("");
  const runs = mlflow.runs.filter((r) => {
    const q = query.trim().toLowerCase();
    if (!q) return true;
    return (
      r.name.toLowerCase().includes(q) ||
      r.runId.includes(q) ||
      String(r.metrics.test_rmse ?? "").includes(q)
    );
  });
  return (
    <Panel
      title="MLflow experiment tracking"
      subtitle={`${mlflow.nRuns} runs in experiment "${mlflow.experiment}" — read directly from mlflow.db. The final model is run ${mlflow.finalRun.runId}.`}
      icon={BarChart3}
    >
      <div className="relative max-w-sm pb-4">
        <Search className="absolute left-2.5 top-2.5 h-4 w-4 text-slate-500" />
        <input
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="Filter by run name, id or RMSE…"
          className="w-full rounded-lg border border-slate-700/50 bg-slate-900/60 py-2 pl-8 pr-3 text-[12.5px] text-slate-100 outline-none focus:border-blue-500/50"
        />
      </div>
      <div className="max-h-96 overflow-auto rounded-lg border border-slate-800/60">
        <table className="w-full min-w-[680px] text-left text-[11.5px]">
          <thead className="sticky top-0 bg-slate-900/95 backdrop-blur">
            <tr className="border-b border-slate-800 text-[10px] uppercase tracking-[0.1em] text-slate-500">
              <th className="px-3 py-2.5 font-semibold">Run</th>
              <th className="px-3 py-2.5 font-semibold">Status</th>
              <th className="px-3 py-2.5 font-semibold">best_val_rmse</th>
              <th className="px-3 py-2.5 font-semibold">test_rmse</th>
              <th className="px-3 py-2.5 font-semibold">test_r2</th>
              <th className="px-3 py-2.5 font-semibold">Key config</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-800/50">
            {runs.map((r) => (
              <tr key={r.runId} className={r.runId === mlflow.finalRun.runId ? "bg-cyan-500/5" : undefined}>
                <td className="px-3 py-2 font-mono text-slate-300">
                  {r.runId === mlflow.finalRun.runId ? <Badge tone="cyan">final</Badge> : null} {r.runId}
                </td>
                <td className="px-3 py-2">
                  <Badge tone={r.status === "FINISHED" ? "emerald" : r.status === "FAILED" ? "rose" : "slate"}>{r.status.toLowerCase()}</Badge>
                </td>
                <td className="px-3 py-2 tabular text-slate-300">{r.metrics.best_validation_rmse !== undefined ? fmt(r.metrics.best_validation_rmse, 4) : "—"}</td>
                <td className="px-3 py-2 tabular text-slate-300">{r.metrics.test_rmse !== undefined ? fmt(r.metrics.test_rmse, 4) : "—"}</td>
                <td className="px-3 py-2 tabular text-slate-300">{r.metrics.test_r2 !== undefined ? fmt(r.metrics.test_r2, 4) : "—"}</td>
                <td className="px-3 py-2 font-mono text-[10.5px] text-slate-500">
                  {[r.params.architecture, r.params.dropout_rate && `do=${r.params.dropout_rate}`, r.params.weight_decay && `wd=${r.params.weight_decay}`].filter(Boolean).join(" · ") || "—"}
                </td>
              </tr>
            ))}
            {runs.length === 0 && (
              <tr><td colSpan={6} className="px-3 py-8 text-center text-slate-500">No runs match the filter.</td></tr>
            )}
          </tbody>
        </table>
      </div>
    </Panel>
  );
}

export default function ExperimentsPage() {
  const archData = experiments.architectureSummary.map((a) => ({ name: a.architecture.replace("_", " "), mean: Number(Number(a.mean).toFixed(4)), min: Number(Number(a.min).toFixed(4)), max: Number(Number(a.max).toFixed(4)) }));
  const regData = experiments.regularizationSummary.map((a) => ({ name: a.experiment.replace(/_/g, " "), mean: Number(Number(a.mean).toFixed(4)), min: Number(Number(a.min).toFixed(4)), max: Number(Number(a.max).toFixed(4)) }));
  const ablation = [...experiments.featureAblation].sort((a, b) => Number(a.best_validation_rmse) - Number(b.best_validation_rmse));
  const rangeData = experiments.velocityRangeError
    .filter((r) => r.model === "Optuna")
    .map((r) => ({ range: r.velocity_range.replace(/[\[\]()]/g, "").replace(", ", "–"), mae: Number(Number(r.mae).toFixed(4)), n: Number(r.sample_count) }));

  return (
    <div className="space-y-5">
      <PageHeader
        eyebrow="Model"
        title="Experiments & Tuning"
        description="The full experimental record behind the final model: architecture search, regularization grid, feature ablation, robustness runs, Optuna Bayesian optimization and 79 tracked MLflow runs. Every number comes from the project's reports CSVs, optuna.db and mlflow.db — nothing is estimated, and no training is triggered by this page."
      />

      {/* A. Training experiments */}
      <Panel
        title="Training experiments"
        subtitle="The five training configurations executed in the project, with their tracked outcomes."
        icon={Layers}
      >
        <div className="grid grid-cols-1 gap-3 md:grid-cols-2 xl:grid-cols-3">
          {[
            { name: "Standard training", body: "Baseline MLP on all 7 features with the default 100-epoch recipe — the reference point every later experiment is measured against.", status: "completed" },
            { name: "Final model training", body: `Winning recipe retrained and serialized to final_model.pth — best epoch ${mlflow.finalRun.bestEpoch}, best validation loss ${fmt(mlflow.finalRun.bestValLoss, 4)} (run ${mlflow.finalRun.runId}).`, status: "selected" },
            { name: "Log-target experiment", body: "Training on log(v_rel) to tame the right-skewed target; evaluated back in original units. Metrics tracked as *_log / *_original_scale in MLflow — see the runs table below.", status: "completed" },
            { name: "Reduced-feature experiment", body: "Reduced feature sets compared in the feature-ablation runs; 4-feature subsets (h + distance + date) beat the full 7-feature set on validation RMSE.", status: "completed" },
            { name: "Weighted training", body: "Sample-weighted training aimed at the rare high-velocity tail — tracked in MLflow; gains on the tail trade off against overall RMSE.", status: "completed" },
          ].map((e) => (
            <div key={e.name} className="rounded-xl border border-slate-800/60 bg-slate-900/40 p-4">
              <div className="flex items-center justify-between gap-2">
                <p className="text-[12.5px] font-bold text-slate-100">{e.name}</p>
                <Badge tone={e.status === "selected" ? "cyan" : "slate"}>{e.status}</Badge>
              </div>
              <p className="mt-2 text-[11.5px] leading-relaxed text-slate-400">{e.body}</p>
            </div>
          ))}
        </div>
      </Panel>

      {/* B. Architecture comparison */}
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
        <Panel
          title="Architecture comparison"
          subtitle="Mean validation RMSE across 5 seeds per architecture (reports/architecture_summary.csv)."
          icon={Layers}
        >
          <BarsFrame
            data={archData}
            xKey="name"
            bars={[{ key: "mean", label: "Mean val RMSE (km/s)", color: SERIES.blue }]}
            height={280}
            yDomain={[4.4, 4.7]}
          />
          <p className="mt-2 text-[11.5px] text-slate-500">
            Differences are small (&lt; 0.02 km/s between means) — architecture capacity is not the
            bottleneck for this signal-limited target.
          </p>
        </Panel>

        <Panel
          title="Regularization experiments"
          subtitle="Dropout / weight-decay grid, 5 configurations × 5 seeds (reports/regularization_summary.csv)."
          icon={ShieldCheck}
        >
          <BarsFrame
            data={regData}
            xKey="name"
            bars={[{ key: "mean", label: "Mean val RMSE (km/s)", color: SERIES.violet }]}
            height={280}
            yDomain={[4.4, 4.7]}
          />
          <p className="mt-2 text-[11.5px] text-slate-500">
            Light dropout (0.1) on top of the baseline gives the best mean; heavier regularization does
            not improve generalization further. The final model kept dropout 0.1, weight decay 0.
          </p>
        </Panel>
      </div>

      <OptunaSection />

      <MlflowSection />

      {/* E/F. Feature experiments */}
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
        <Panel
          title="Feature ablation"
          subtitle="Validation RMSE with feature subsets (reports/feature_ablation_results.csv) — lower is better."
          icon={Sigma}
        >
          <BarsFrame
            data={[...ablation].reverse().map((a) => ({ name: a.experiment.replace(/_/g, " "), rmse: Number(Number(a.best_validation_rmse).toFixed(4)) }))}
            xKey="name"
            bars={[{ key: "rmse", label: "Best val RMSE (km/s)", color: SERIES.cyan }]}
            layout="vertical"
            height={240}
          />
          <p className="mt-2 text-[11.5px] leading-relaxed text-slate-500">
            Removing the date features (year/month/day) improves validation RMSE — they add noise, not
            signal. The single-feature h-only run is clearly worst, confirming absolute magnitude is the
            strongest single input, yet still weak.
          </p>
        </Panel>

        <Panel
          title="Distance-feature experiments & robustness"
          subtitle="Which distance representation helps (reports/distance_feature_results.csv), and stability across seeds (reports/robustness_summary.csv)."
          icon={GitBranch}
        >
          <div className="overflow-x-auto">
            <table className="w-full text-left text-[12px]">
              <thead>
                <tr className="border-b border-slate-800 text-[10px] uppercase tracking-[0.1em] text-slate-500">
                  <th className="py-2 pr-3 font-semibold">Experiment</th>
                  <th className="py-2 pr-3 font-semibold">Features</th>
                  <th className="py-2 font-semibold">Val RMSE</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/50">
                {experiments.distanceFeature.map((d) => (
                  <tr key={d.experiment}>
                    <td className="py-2.5 pr-3 font-semibold text-slate-200">{d.experiment.replace(/_/g, " ")}</td>
                    <td className="py-2.5 pr-3 font-mono text-[10.5px] text-slate-400">{d.features}</td>
                    <td className="py-2.5 tabular text-cyan-200">{fmt(d.best_validation_rmse, 4)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="mt-3 grid grid-cols-2 gap-3">
            {experiments.robustnessSummary.map((r) => (
              <StatTile
                key={r.configuration}
                label={r.configuration.replace(/_/g, " ")}
                value={`${fmt(r.mean, 3)} ± ${fmt(r.std, 3)}`}
                sub="mean ± std val RMSE across seeds"
                tone="blue"
              />
            ))}
          </div>
        </Panel>
      </div>

      <Panel
        title="Error by true-velocity range"
        subtitle="Optuna-tuned model MAE per velocity bin (reports/velocity_range_error_analysis.csv; Baseline and Reduced variants are in the same report) — accurate in the common bands, degraded on the rare fast tail."
        icon={BarChart3}
      >
        <BarsFrame
          data={rangeData}
          xKey="range"
          bars={[{ key: "mae", label: "MAE (km/s)", color: SERIES.amber }]}
          xLabel="true v_rel range (km/s)"
          height={300}
        />
        <p className="mt-2 text-[11.5px] leading-relaxed text-slate-500">
          Sample counts per bin are shown in the tooltip. High-velocity bins contain only a handful of
          test records — treat those bars as indicative, not statistically robust.
        </p>
      </Panel>

      <UnavailableState
        title="Parallel-coordinates view not included"
        reason="The project's Optuna trials are displayed numerically above; a parallel-coordinates plot was considered but adds little for 6 hyperparameters × 20 trials. Nothing here is fabricated — if you want it, the trial data in optuna.json is ready for it."
      />
    </div>
  );
}
