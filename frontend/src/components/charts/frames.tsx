"use client";

import {
  ResponsiveContainer,
  ScatterChart,
  Scatter,
  LineChart,
  Line,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  ZAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ReferenceLine,
  Cell,
} from "recharts";

export const AXIS = { fill: "#64748b", fontSize: 11 };
export const GRID = <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="rgba(28,42,68,0.8)" />;
export const TOOLTIP_STYLE = {
  backgroundColor: "rgba(10,15,29,0.96)",
  border: "1px solid rgba(59,130,246,0.35)",
  borderRadius: 10,
  fontSize: 12,
  color: "#e6edf7",
} as const;

export const SERIES = {
  blue: "#3b82f6",
  cyan: "#22d3ee",
  violet: "#8b5cf6",
  amber: "#f59e0b",
  emerald: "#10b981",
  rose: "#f43f5e",
} as const;

/* ---------- generic XY scatter ---------- */
export function XYScatter({
  data,
  xKey,
  yKey,
  xLabel,
  yLabel,
  height = 340,
  diagonal,
  color = SERIES.cyan,
  xDomain,
  yDomain,
  format = (v: number) => v.toFixed(2),
}: {
  data: Record<string, number>[];
  xKey: string;
  yKey: string;
  xLabel: string;
  yLabel: string;
  height?: number;
  diagonal?: boolean;
  color?: string;
  xDomain?: [number, number];
  yDomain?: [number, number];
  format?: (v: number) => string;
}) {
  const bothNum = xDomain && yDomain && diagonal;
  const maxEd = Math.max(xDomain?.[1] ?? 0, yDomain?.[1] ?? 0);
  return (
    <div style={{ height }}>
      <ResponsiveContainer width="100%" height="100%">
        <ScatterChart margin={{ top: 12, right: 18, bottom: 24, left: 4 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="rgba(28,42,68,0.8)" />
          <XAxis
            type="number"
            dataKey={xKey}
            name={xLabel}
            tick={AXIS}
            tickLine={false}
            axisLine={{ stroke: "rgba(107,149,203,0.3)" }}
            domain={xDomain ?? ["auto", "auto"]}
            label={{ value: xLabel, fill: "#64748b", fontSize: 11, position: "insideBottom", offset: -12 }}
          />
          <YAxis
            type="number"
            dataKey={yKey}
            name={yLabel}
            tick={AXIS}
            tickLine={false}
            axisLine={false}
            domain={yDomain ?? ["auto", "auto"]}
            width={52}
            label={{ value: yLabel, fill: "#64748b", fontSize: 11, angle: -90, position: "insideLeft", offset: 8 }}
          />
          <ZAxis range={[28, 28]} />
          <Tooltip contentStyle={TOOLTIP_STYLE} formatter={(v: number | string) => format(Number(v))} />
          {bothNum && (
            <ReferenceLine
              segment={[
                { x: xDomain![0], y: yDomain![0] },
                { x: maxEd, y: maxEd },
              ]}
              stroke={SERIES.amber}
              strokeDasharray="6 4"
              label={{ value: "y = x", fill: "#f59e0b", fontSize: 11, position: "insideBottomRight" }}
            />
          )}
          <Scatter data={data} fill={color} fillOpacity={0.55} />
        </ScatterChart>
      </ResponsiveContainer>
    </div>
  );
}

/* ---------- line chart (loss curves etc.) ---------- */
export function LineFrame({
  data,
  series,
  xKey,
  xLabel,
  yLabel,
  height = 300,
  reference,
}: {
  data: Record<string, number>[];
  series: { key: string; label: string; color: string; dashed?: boolean }[];
  xKey: string;
  xLabel?: string;
  yLabel?: string;
  height?: number;
  reference?: { x: number; label: string };
}) {
  return (
    <div style={{ height }}>
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={data} margin={{ top: 12, right: 18, bottom: 24, left: 4 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="rgba(28,42,68,0.8)" />
          <XAxis
            dataKey={xKey}
            tick={AXIS}
            tickLine={false}
            axisLine={{ stroke: "rgba(107,149,203,0.3)" }}
            label={xLabel ? { value: xLabel, fill: "#64748b", fontSize: 11, position: "insideBottom", offset: -12 } : undefined}
          />
          <YAxis
            tick={AXIS}
            tickLine={false}
            axisLine={false}
            width={52}
            label={yLabel ? { value: yLabel, fill: "#64748b", fontSize: 11, angle: -90, position: "insideLeft", offset: 8 } : undefined}
          />
          <Tooltip contentStyle={TOOLTIP_STYLE} />
          {series.length > 1 && <Legend wrapperStyle={{ fontSize: 11 }} />}
          {reference && (
            <ReferenceLine
              x={reference.x}
              stroke={SERIES.amber}
              strokeDasharray="5 4"
              label={{ value: reference.label, fill: "#f59e0b", fontSize: 11, position: "insideTopRight" }}
            />
          )}
          {series.map((s) => (
            <Line
              key={s.key}
              type="monotone"
              dataKey={s.key}
              name={s.label}
              stroke={s.color}
              strokeWidth={1.8}
              strokeDasharray={s.dashed ? "5 3" : undefined}
              dot={false}
              isAnimationActive={false}
            />
          ))}
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}

/* ---------- bar chart ---------- */
export function BarsFrame({
  data,
  xKey,
  bars,
  xLabel,
  height = 300,
  layout = "horizontal",
  yDomain,
}: {
  data: Record<string, number | string>[];
  xKey: string;
  bars: { key: string; label: string; color: string }[];
  xLabel?: string;
  height?: number;
  layout?: "horizontal" | "vertical";
  yDomain?: [number, number];
}) {
  return (
    <div style={{ height }}>
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={data} layout={layout} margin={{ top: 12, right: 18, bottom: 24, left: layout === "vertical" ? 60 : 4 }}>
          <CartesianGrid strokeDasharray="3 3" vertical={layout === "vertical"} horizontal={layout === "horizontal"} stroke="rgba(28,42,68,0.8)" />
          {layout === "horizontal" ? (
            <>
              <XAxis dataKey={xKey} tick={AXIS} tickLine={false} axisLine={{ stroke: "rgba(107,149,203,0.3)" }} interval={0} angle={data.length > 6 ? -18 : 0} textAnchor={data.length > 6 ? "end" : "middle"} height={data.length > 6 ? 46 : 30}
                label={xLabel ? { value: xLabel, fill: "#64748b", fontSize: 11, position: "insideBottom", offset: -10 } : undefined} />
              <YAxis tick={AXIS} tickLine={false} axisLine={false} width={52} domain={yDomain} />
            </>
          ) : (
            <>
              <XAxis type="number" tick={AXIS} tickLine={false} axisLine={{ stroke: "rgba(107,149,203,0.3)" }} />
              <YAxis type="category" dataKey={xKey} tick={AXIS} tickLine={false} axisLine={false} width={110} />
            </>
          )}
          <Tooltip contentStyle={TOOLTIP_STYLE} cursor={{ fill: "rgba(59,130,246,0.06)" }} />
          {bars.length > 1 && <Legend wrapperStyle={{ fontSize: 11 }} />}
          {bars.map((b) => (
            <Bar key={b.key} dataKey={b.key} name={b.label} fill={b.color} fillOpacity={0.85} radius={layout === "horizontal" ? [6, 6, 0, 0] : [0, 6, 6, 0]} maxBarSize={42}>
              {bars.length === 1 && data.length > 3
                ? data.map((_, i) => <Cell key={i} fill={i % 2 === 0 ? b.color : SERIES.violet} fillOpacity={0.85} />)
                : null}
            </Bar>
          ))}
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}

/* ---------- correlation heatmap (CSS grid, real values) ---------- */
export function CorrelationHeatmap({ cells, columns }: { cells: { row: string; col: string; value: number }[]; columns: string[] }) {
  const get = (r: string, c: string) => cells.find((x) => x.row === r && x.col === c)?.value ?? 0;
  const color = (v: number) => {
    const a = Math.min(Math.abs(v), 1);
    return v >= 0
      ? `rgba(59,130,246,${0.08 + a * 0.75})`
      : `rgba(244,63,94,${0.08 + a * 0.75})`;
  };
  return (
    <div className="overflow-x-auto">
      <table className="w-full min-w-[560px] border-separate border-spacing-0.5 text-center text-[10.5px]">
        <thead>
          <tr>
            <th className="w-16" />
            {columns.map((c) => (
              <th key={c} className="px-1 pb-1 font-mono font-medium text-slate-400">{c}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {columns.map((r) => (
            <tr key={r}>
              <th className="pr-2 text-right font-mono font-medium text-slate-400">{r}</th>
              {columns.map((c) => {
                const v = get(r, c);
                return (
                  <td
                    key={c}
                    title={`${r} × ${c}: ${v.toFixed(4)}`}
                    className="rounded-md py-2 tabular font-semibold text-slate-100"
                    style={{ background: color(v) }}
                  >
                    {v.toFixed(2)}
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
