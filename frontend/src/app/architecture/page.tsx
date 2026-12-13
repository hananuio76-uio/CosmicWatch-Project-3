"use client";

import { useState } from "react";
import { Network, Cpu, Scale, Settings2, Info } from "lucide-react";
import { PageHeader, Panel, StatTile, Badge } from "@/components/ui/primitives";
import { model, testMetrics } from "@/lib/data";
import { fmt, FEATURE_META } from "@/lib/utils";

/* ---------------- interactive network diagram (exact architecture) ---------------- */

const NODE_R = 7;
const COL_X = [70, 230, 390, 550];

function sampleNodes(count: number, shown: number, height: number, pad: number): number[] {
  // positions for a visually representative subset of a layer's neurons
  const step = (height - pad * 2) / Math.max(shown - 1, 1);
  return Array.from({ length: shown }, (_, i) => pad + i * step);
}

function NetworkDiagram() {
  const [hoverLayer, setHoverLayer] = useState<number | null>(null);
  const W = 620;
  const H = 380;
  const inputLabels = model.metadata.input_features;

  const inputYs = sampleNodes(7, 7, H, 26);
  const h1Ys = sampleNodes(128, 11, H, 18);
  const h2Ys = sampleNodes(64, 8, H, 26);
  const outYs = [H / 2];

  const layers = [
    { xs: COL_X[0], ys: inputYs, color: "#22d3ee", label: "Input", count: 7, sub: "7 features (scaled)" },
    { xs: COL_X[1], ys: h1Ys, color: "#3b82f6", label: "Hidden 1", count: 128, sub: "Linear(7→128) + ReLU + Dropout(0.1)" },
    { xs: COL_X[2], ys: h2Ys, color: "#8b5cf6", label: "Hidden 2", count: 64, sub: "Linear(128→64) + ReLU + Dropout(0.1)" },
    { xs: COL_X[3], ys: outYs, color: "#f59e0b", label: "Output", count: 1, sub: "Linear(64→1) → v_rel (km/s)" },
  ];

  return (
    <div>
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full" role="img" aria-label="Neural network architecture diagram">
        {/* edges between consecutive displayed nodes */}
        {layers.slice(0, -1).map((L, li) =>
          L.ys.map((y1, i) =>
            layers[li + 1].ys.map((y2, j) => (
              <line
                key={`${li}-${i}-${j}`}
                x1={L.xs + NODE_R}
                y1={y1}
                x2={layers[li + 1].xs - NODE_R}
                y2={y2}
                stroke={hoverLayer === li || hoverLayer === li + 1 ? L.color : "#1c2a44"}
                strokeOpacity={hoverLayer === li || hoverLayer === li + 1 ? 0.5 : 0.28}
                strokeWidth={0.7}
              />
            )),
          ),
        )}
        {/* nodes */}
        {layers.map((L, li) => (
          <g key={li} onMouseEnter={() => setHoverLayer(li)} onMouseLeave={() => setHoverLayer(null)}>
            {L.ys.map((y, i) => (
              <circle key={i} cx={L.xs} cy={y} r={NODE_R} fill="#0d1526" stroke={L.color} strokeWidth={1.6} />
            ))}
          </g>
        ))}
        {/* labels */}
        {inputYs.map((y, i) => (
          <text key={i} x={COL_X[0] - 14} y={y + 3.5} textAnchor="end" fontSize={10} fill="#94a6c4" fontFamily="ui-monospace, monospace">
            {inputLabels[i]}
          </text>
        ))}
        {layers.map((L, li) => (
          <text key={li} x={L.xs} y={16} textAnchor="middle" fontSize={11.5} fontWeight={700}
            fill={hoverLayer === li ? L.color : "#64748b"}>
            {L.label} · {L.count}
          </text>
        ))}
        <text x={COL_X[3]} y={H / 2 - 18} textAnchor="middle" fontSize={10.5} fill="#f59e0b" fontFamily="ui-monospace, monospace">
          v_rel
        </text>
      </svg>
      <div className="mt-2 grid grid-cols-2 gap-2 sm:grid-cols-4">
        {layers.map((L, li) => (
          <div
            key={li}
            onMouseEnter={() => setHoverLayer(li)}
            onMouseLeave={() => setHoverLayer(null)}
            className={`rounded-lg border p-2.5 transition ${hoverLayer === li ? "border-blue-500/40 bg-blue-500/10" : "border-slate-800/60 bg-slate-900/40"}`}
          >
            <p className="text-[11px] font-bold text-slate-200">{L.label}: {L.count} neurons</p>
            <p className="mt-0.5 text-[10px] leading-snug text-slate-500">{L.sub}</p>
          </div>
        ))}
      </div>
      <p className="mt-2 text-[10.5px] text-slate-500">
        Diagram shows a representative subset of neurons — the true layer sizes are 128 and 64 (hidden
        nodes are subsampled for legibility).
      </p>
    </div>
  );
}

/* ---------------- page ---------------- */

export default function ArchitecturePage() {
  const layers = model.layers;
  return (
    <div className="space-y-5">
      <PageHeader
        eyebrow="Model"
        title="Model Architecture"
        description="The final selected network, exactly as saved in models/final_model.pth — a 9,345-parameter MLP that maps seven StandardScaler-normalized features to relative velocity. Layer sizes, activation, dropout and parameter counts are read from the real artifacts, not approximated."
      />

      <div className="grid grid-cols-1 gap-4 xl:grid-cols-3">
        <Panel
          title="Interactive architecture"
          subtitle="Hover a layer to highlight its connections. Column labels show true neuron counts."
          icon={Network}
          className="xl:col-span-2"
        >
          <NetworkDiagram />
        </Panel>

        <div className="space-y-4">
          <Panel title="Training configuration" subtitle="Verified from the final run's logged params (MLflow)." icon={Settings2}>
            <div className="grid grid-cols-2 gap-3">
              <StatTile label="Optimizer" value={model.training.optimizer} sub={`lr ${model.training.learningRate}`} tone="emerald" />
              <StatTile label="Loss function" value={model.training.lossFunction} sub="mean squared error" tone="amber" />
              <StatTile label="Epochs" value={String(model.training.epochs)} sub={`best epoch ${model.metadata.best_epoch}`} tone="blue" />
              <StatTile label="Batch size" value={String(model.training.batchSize)} sub={`random_state ${model.training.randomState}`} tone="cyan" />
              <StatTile label="Dropout" value={String(model.metadata.dropout_rate)} sub="after each hidden ReLU" tone="violet" />
              <StatTile label="Weight decay" value={String(model.metadata.weight_decay)} sub="L2 penalty (Adam)" tone="blue" />
            </div>
          </Panel>

          <Panel title="Model metadata" subtitle="models/final_model_metadata.json" icon={Info}>
            <ul className="space-y-2 text-[12px] text-slate-300">
              <li className="flex justify-between"><span className="text-slate-500">Model</span><span className="font-mono text-[11.5px]">{model.metadata.model_name}</span></li>
              <li className="flex justify-between"><span className="text-slate-500">Target</span><span className="font-mono">{model.metadata.target}</span></li>
              <li className="flex justify-between"><span className="text-slate-500">Units</span><span className="font-mono text-[11.5px]">{model.metadata.prediction_units}</span></li>
              <li className="flex justify-between"><span className="text-slate-500">Total params</span><span className="font-bold text-cyan-200">{model.totalParams.toLocaleString("en-US")}</span></li>
              <li className="flex justify-between"><span className="text-slate-500">Test R²</span><span className="font-bold tabular text-amber-300">{fmt(testMetrics.R2, 4)}</span></li>
            </ul>
          </Panel>
        </div>
      </div>

      <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
        <Panel title="Layer-by-layer breakdown" subtitle="Parameter counts computed from the real state-dict shapes (Linear weight + bias)." icon={Cpu}>
          <table className="w-full text-left text-[12px]">
            <thead>
              <tr className="border-b border-slate-800 text-[10px] uppercase tracking-[0.1em] text-slate-500">
                <th className="py-2 pr-3 font-semibold">Layer</th>
                <th className="py-2 pr-3 font-semibold">Operation</th>
                <th className="py-2 pr-3 font-semibold">Shape</th>
                <th className="py-2 font-semibold">Params</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/50">
              {layers.map((l) => (
                <tr key={l.index}>
                  <td className="py-2.5 pr-3 font-mono text-slate-400">network.{l.index}</td>
                  <td className="py-2.5 pr-3 font-semibold text-slate-200">{l.type}</td>
                  <td className="py-2.5 pr-3 font-mono text-[11.5px] text-slate-400">
                    {l.type === "Linear" ? `${l.in} → ${l.out}` : l.type === "Dropout" ? `p=${l.rate}` : "—"}
                  </td>
                  <td className="py-2.5 tabular text-slate-300">{l.params ? l.params.toLocaleString("en-US") : "—"}</td>
                </tr>
              ))}
              <tr className="border-t border-slate-700/60">
                <td colSpan={3} className="py-2.5 font-bold text-slate-200">Total</td>
                <td className="py-2.5 font-bold tabular text-cyan-200">{model.totalParams.toLocaleString("en-US")}</td>
              </tr>
            </tbody>
          </table>
        </Panel>

        <Panel title="StandardScaler parameters" subtitle="Fitted on the training split only — the same scaler the FastAPI service applies before every prediction." icon={Scale}>
          <div className="overflow-x-auto">
            <table className="w-full min-w-[420px] text-left text-[12px]">
              <thead>
                <tr className="border-b border-slate-800 text-[10px] uppercase tracking-[0.1em] text-slate-500">
                  <th className="py-2 pr-3 font-semibold">Feature</th>
                  <th className="py-2 pr-3 font-semibold">Mean (μ)</th>
                  <th className="py-2 font-semibold">Std (σ)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/50 font-mono tabular text-slate-300">
                {model.scaler.features.map((f, i) => (
                  <tr key={f}>
                    <td className="py-2 pr-3 text-slate-200">{f}</td>
                    <td className="py-2 pr-3">{fmt(model.scaler.mean[i], 5)}</td>
                    <td className="py-2">{fmt(model.scaler.scale[i], 5)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Panel>
      </div>

      <Panel title="How a prediction flows through the network" icon={Network}>
        <div className="grid grid-cols-1 gap-3 md:grid-cols-4">
          {[
            {
              step: "1 · Standardize",
              body: "The seven raw inputs (distances in AU, magnitude, date parts) are transformed with the saved StandardScaler: x' = (x − μ) / σ, using the training-split statistics above.",
            },
            {
              step: "2 · Hidden layer 1",
              body: "A Linear(7→128) layer computes 128 weighted combinations of the scaled features; ReLU keeps positive activations, Dropout(0.1) randomly zeroes 10% during training to fight overfitting (inactive at inference).",
            },
            {
              step: "3 · Hidden layer 2",
              body: "Linear(128→64) + ReLU + Dropout condenses those 128 learned features into 64 higher-order combinations, letting the network model mild non-linearities that linear models cannot.",
            },
            {
              step: "4 · Output head",
              body: "Linear(64→1) produces a single value — the predicted relative velocity v_rel in the dataset's native km/s units. No output activation: the target is unbounded real-valued.",
            },
          ].map((s) => (
            <div key={s.step} className="rounded-xl border border-slate-800/60 bg-slate-900/40 p-4">
              <p className="text-[12px] font-bold text-cyan-300">{s.step}</p>
              <p className="mt-1.5 text-[11.5px] leading-relaxed text-slate-400">{s.body}</p>
            </div>
          ))}
        </div>
        <div className="mt-3 flex flex-wrap gap-2">
          <Badge tone="blue">7 features: {model.metadata.input_features.join(", ")}</Badge>
          <Badge tone="amber">target: v_rel (km/s)</Badge>
          <Badge tone="violet">9,345 parameters</Badge>
        </div>
      </Panel>
    </div>
  );
}
