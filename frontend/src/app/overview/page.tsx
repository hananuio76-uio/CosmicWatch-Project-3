"use client";

import Link from "next/link";
import {
  Database,
  Sigma,
  Crosshair,
  Gauge,
  Sigma as SigmaIcon,
  BrainCircuit,
  Layers,
  FlaskConical,
  Trophy,
  GitBranch,
  ArrowRight,
  LineChart as LineChartIcon,
  ScatterChart as ScatterIcon,
} from "lucide-react";
import { PageHeader, Panel, KpiCard, StatTile, Badge } from "@/components/ui/primitives";
import { XYScatter, LineFrame, BarsFrame, SERIES } from "@/components/charts/frames";
import { dataset, model, testMetrics, mlflow, predictions, optuna, experiments, yearRange } from "@/lib/data";
import { fmt } from "@/lib/utils";

export default function OverviewPage() {
  const finalRun = mlflow.finalRun;
  const archBest = experiments.architectureSummary.reduce((a, b) => (Number(b.mean) < Number(a.mean) ? b : a));
  const regBest = experiments.regularizationSummary.reduce((a, b) => (Number(b.mean) < Number(a.mean) ? b : a));

  const highlights = [
    {
      icon: Layers,
      title: "Architecture experiments",
      body: `Three MLP depths (baseline 64–32, wide, deep) compared across 5 seeds. Winner: ${archBest.architecture.replace("_", " ")} at CV RMSE ${fmt(archBest.mean, 3)} km/s.`,
      href: "/experiments",
    },
    {
      icon: GitBranch,
      title: "Regularization experiments",
      body: `Dropout and weight-decay grid over 5 configurations × 5 seeds. Winner: ${regBest.experiment.replace(/_/g, " ")} at ${fmt(regBest.mean, 3)} km/s mean validation RMSE.`,
      href: "/experiments",
    },
    {
      icon: SigmaIcon,
      title: "Feature experiments",
      body: "Feature ablation, single-distance variants and robustness runs show h and dist_min carry most of the usable signal — dates contribute almost nothing.",
      href: "/experiments",
    },
    {
      icon: FlaskConical,
      title: "Optuna optimization",
      body: `20 Bayesian trials over hidden sizes, learning rate, batch size, dropout and weight decay. Best validation RMSE ${fmt(optuna.best.value ?? 0, 4)} km/s (trial #${optuna.best.number}).`,
      href: "/experiments",
    },
    {
      icon: Trophy,
      title: "Final model selection",
      body: `Final ${model.metadata.architecture.join("–")} MLP retrained with the winning recipe; best epoch ${model.metadata.best_epoch} (MLflow ${mlflow.finalRun.runId}).`,
      href: "/architecture",
    },
    {
      icon: Crosshair,
      title: "Honest evaluation",
      body: `R² ${fmt(testMetrics.R2, 4)} — modest. The model captures average behaviour and struggles with rare high-velocity events. See the full disclosure on Model Evaluation.`,
      href: "/evaluation",
    },
  ];

  return (
    <div className="space-y-5">
      <PageHeader
        eyebrow="Deep Learning Lab"
        title="Mission Overview"
        description={`PyTorch neural-network regression on NASA/JPL SBDB close-approach data — predicting relative velocity (v_rel) from approach geometry. ${dataset.rows.toLocaleString("en-US")} records, ${yearRange.min}–${yearRange.max}, served live by the project's FastAPI inference service.`}
      />

      {/* Hero */}
      <section className="panel relative overflow-hidden p-6 sm:p-8 rise">
        <div
          className="pointer-events-none absolute inset-0 opacity-40"
          style={{
            background:
              "radial-gradient(600px 200px at 80% 0%, rgba(59,130,246,0.16), transparent 70%), radial-gradient(500px 220px at 10% 100%, rgba(139,92,246,0.14), transparent 70%)",
          }}
        />
        <div className="relative flex flex-col gap-6 lg:flex-row lg:items-end lg:justify-between">
          <div className="max-w-2xl">
            <Badge tone="cyan">PyTorch MLP · 7 → 128 → 64 → 1</Badge>
            <h2 className="mt-3 font-display text-2xl font-bold tracking-tight text-slate-50 sm:text-[28px]">
              Asteroid relative velocity, learned from approach geometry.
            </h2>
            <p className="mt-2 text-[13px] leading-relaxed text-slate-400">
              A StandardScaler-fed multilayer perceptron trained on {dataset.rows.toLocaleString("en-US")} close
              approaches. All metrics and charts below come from the project&apos;s own artifacts —
              reports CSVs, MLflow tracking and the saved <span className="font-mono text-slate-300">final_model.pth</span>.
              The model has modest predictive power (R² ≈ {fmt(testMetrics.R2, 2)}) and is presented as
              a data-science exercise, not an operational system.
            </p>
            <div className="mt-4 flex flex-wrap gap-3">
              <Link
                href="/prediction"
                className="inline-flex items-center gap-2 rounded-lg border border-blue-500/40 bg-blue-500/15 px-4 py-2 text-[12.5px] font-bold text-cyan-200 transition hover:bg-blue-500/25"
              >
                Open Prediction Lab <ArrowRight className="h-4 w-4" />
              </Link>
              <Link
                href="/evaluation"
                className="inline-flex items-center gap-2 rounded-lg border border-slate-700/60 px-4 py-2 text-[12.5px] font-semibold text-slate-300 transition hover:border-slate-500 hover:text-slate-100"
              >
                Full evaluation <ArrowRight className="h-4 w-4" />
              </Link>
            </div>
          </div>
          <div className="grid shrink-0 grid-cols-2 gap-3 lg:w-96">
            <StatTile label="Best epoch" value={String(model.metadata.best_epoch)} sub={`of ${model.training.epochs} · MLflow ${finalRun.runId}`} tone="cyan" />
            <StatTile label="Parameters" value={model.totalParams.toLocaleString("en-US")} sub="exact count from final_model.pth" tone="blue" />
            <StatTile label="Train / val / test" value={`${model.split.train}/${model.split.val}/${model.split.test}`} sub={model.split.method.split("(")[0]} tone="violet" />
            <StatTile label="Optimizer" value={model.training.optimizer} sub={`lr ${model.training.learningRate} · batch ${model.training.batchSize} · MSE loss`} tone="emerald" />
          </div>
        </div>
      </section>

      {/* KPI row */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-5">
        <KpiCard
          label="Dataset records"
          value={dataset.rows.toLocaleString("en-US")}
          description={`Close approaches ${yearRange.min}–${yearRange.max}, 8 columns, ${dataset.missingTotal} missing values.`}
          icon={Database}
          tone="blue"
        />
        <KpiCard
          label="Input features"
          value={String(model.metadata.input_features.length)}
          description="dist, dist_min, dist_max, h, year, month, day → v_rel."
          icon={Sigma}
          tone="cyan"
        />
        <KpiCard
          label="Model MAE"
          value={fmt(testMetrics.MAE, 4)}
          unit="km/s"
          description="Mean absolute error on the 520-record held-out test set."
          icon={Crosshair}
          tone="violet"
        />
        <KpiCard
          label="Model RMSE"
          value={fmt(testMetrics.RMSE, 4)}
          unit="km/s"
          description="Root-mean-square error — typical size of a prediction miss."
          icon={Gauge}
          tone="amber"
        />
        <KpiCard
          label="R² score"
          value={fmt(testMetrics.R2, 4)}
          description="≈17.5% of velocity variance explained — modest, reported honestly."
          icon={BrainCircuit}
          tone="emerald"
        />
      </div>

      {/* Charts */}
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
        <Panel
          title="Training & validation loss"
          subtitle={`Real per-epoch validation loss logged to MLflow for the final run (${finalRun.runId}); train-loss curve from the project's loss_curves.png report.`}
          icon={LineChartIcon}
        >
          <LineFrame
            data={finalRun.valLoss.map((d) => ({ epoch: d.epoch, validation: d.loss }))}
            xKey="epoch"
            series={[{ key: "validation", label: "Validation loss (MSE)", color: SERIES.cyan }]}
            xLabel="Epoch"
            yLabel="MSE loss"
            reference={{ x: model.metadata.best_epoch, label: `best epoch ${model.metadata.best_epoch}` }}
          />
          <figure className="mt-3">
            <img src="/reports/loss_curves.png" alt="Training and validation loss curves from the project pipeline" className="w-full rounded-lg border border-slate-800/60" loading="lazy" />
            <figcaption className="mt-1.5 text-center text-[11px] text-slate-500">reports/loss_curves.png — original pipeline figure</figcaption>
          </figure>
        </Panel>

        <Panel
          title="Actual vs predicted velocity"
          subtitle={`${predictions.points.length} of ${predictions.nTest} held-out test records — computed by re-running the saved model through the project's own preprocessing (MAE check ${fmt(predictions.maeCheck, 4)} = saved metadata).`}
          icon={ScatterIcon}
        >
          <XYScatter
            data={predictions.points}
            xKey="actual"
            yKey="predicted"
            xLabel="Actual v_rel (km/s)"
            yLabel="Predicted v_rel (km/s)"
            diagonal
            xDomain={[0, 40]}
            yDomain={[0, 40]}
            color={SERIES.blue}
          />
          <p className="mt-2 text-[11.5px] leading-relaxed text-slate-500">
            Predictions compress into a band around 8–13 km/s regardless of the true velocity — the
            network regresses toward the mean and misses fast outliers, which drives most of the error.
          </p>
        </Panel>
      </div>

      <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
        <Panel title="Velocity distribution" subtitle="All 3,461 records — real histogram of the target variable." icon={Gauge}>
          <BarsFrame
            data={dataset.histograms.v_rel.map((h) => ({ bin: h.bin, count: h.count }))}
            xKey="bin"
            bars={[{ key: "count", label: "Records", color: SERIES.violet }]}
            xLabel="v_rel (km/s)"
            height={280}
          />
        </Panel>
        <Panel title="Distance distribution" subtitle="Close-approach distance (AU) across the full dataset." icon={Database}>
          <BarsFrame
            data={dataset.histograms.dist.map((h) => ({ bin: h.bin, count: h.count }))}
            xKey="bin"
            bars={[{ key: "count", label: "Records", color: SERIES.blue }]}
            xLabel="dist (AU)"
            height={280}
          />
        </Panel>
      </div>

      {/* Experiment highlights */}
      <Panel
        title="Experiment highlights"
        subtitle="Every result below is read from the project's real experiment artifacts."
        icon={FlaskConical}
      >
        <div className="grid grid-cols-1 gap-3 md:grid-cols-2 xl:grid-cols-3">
          {highlights.map((h) => (
            <Link key={h.title} href={h.href} className="panel panel-hover group p-4">
              <div className="flex items-center gap-2">
                <h.icon className="h-4 w-4 text-cyan-300" />
                <p className="text-[12.5px] font-bold text-slate-100">{h.title}</p>
                <ArrowRight className="ml-auto h-3.5 w-3.5 text-slate-600 transition group-hover:translate-x-0.5 group-hover:text-cyan-300" />
              </div>
              <p className="mt-2 text-[11.5px] leading-relaxed text-slate-400">{h.body}</p>
            </Link>
          ))}
        </div>
      </Panel>
    </div>
  );
}
