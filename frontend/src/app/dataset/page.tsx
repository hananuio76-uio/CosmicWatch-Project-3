"use client";

import { useMemo, useState } from "react";
import { Database, Search, ChevronLeft, ChevronRight, Copy, AlertTriangle, Boxes } from "lucide-react";
import { PageHeader, Panel, StatTile, Badge } from "@/components/ui/primitives";
import { BarsFrame, XYScatter, CorrelationHeatmap, SERIES } from "@/components/charts/frames";
import { dataset } from "@/lib/data";
import { fmt, monthName, FEATURE_META } from "@/lib/utils";

const COLUMNS = dataset.columns;
const PAGE_SIZES = [10, 25, 50, 100];

export default function DatasetPage() {
  const [query, setQuery] = useState("");
  const [yearFilter, setYearFilter] = useState<"all" | "2024" | "2025">("all");
  const [velMin, setVelMin] = useState("");
  const [velMax, setVelMax] = useState("");
  const [visibleCols, setVisibleCols] = useState<string[]>(COLUMNS);
  const [pageSize, setPageSize] = useState(25);
  const [page, setPage] = useState(1);
  const [copied, setCopied] = useState(false);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return dataset.records.filter((r) => {
      if (yearFilter !== "all" && r.year !== Number(yearFilter)) return false;
      const v = r.v_rel;
      if (velMin && v < Number(velMin)) return false;
      if (velMax && v > Number(velMax)) return false;
      if (q) {
        const hay = `${r.dist} ${r.dist_min} ${r.dist_max} ${r.h} ${r.year} ${r.month} ${r.day} ${r.v_rel} ${monthName(r.month)} ${r.day} ${r.year}`;
        if (!hay.includes(q)) return false;
      }
      return true;
    });
  }, [query, yearFilter, velMin, velMax]);

  const pages = Math.max(1, Math.ceil(filtered.length / pageSize));
  const safePage = Math.min(page, pages);
  const rows = filtered.slice((safePage - 1) * pageSize, safePage * pageSize);

  const stats = dataset.stats;

  function copyPage() {
    const header = visibleCols.join(",");
    const body = rows.map((r) => visibleCols.map((c) => r[c as keyof typeof r]).join(",")).join("\n");
    navigator.clipboard.writeText(`${header}\n${body}`).then(() => {
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    });
  }

  return (
    <div className="space-y-5">
      <PageHeader
        eyebrow="Data"
        title="Dataset Explorer"
        description={`Every one of the ${dataset.rows.toLocaleString("en-US")} records of data/asteroid_ml_dataset.csv — the exact table the PyTorch pipeline consumed. Search, filter, choose columns and inspect distributions, box plots and correlations computed from the real data.`}
      />

      {/* headline stats */}
      <div className="grid grid-cols-2 gap-3 md:grid-cols-3 xl:grid-cols-6">
        <StatTile label="Records" value={dataset.rows.toLocaleString("en-US")} tone="blue" />
        <StatTile label="Columns" value="8" sub="7 features + v_rel target" tone="cyan" />
        <StatTile label="Missing values" value={String(dataset.missingTotal)} sub="none — no imputation needed" tone="emerald" />
        <StatTile label="Exact duplicates" value={String(dataset.exactDuplicates)} sub="all 8 columns identical" tone="emerald" />
        <StatTile label="Near duplicates" value={String(dataset.nearDuplicates)} sub="same geometry (dist/dist_min/dist_max/h)" tone="amber" />
        <StatTile label="v_rel mean" value={fmt(stats.v_rel.mean, 3)} sub={`σ ${fmt(stats.v_rel.std, 3)} km/s · max ${fmt(stats.v_rel.max, 2)}`} tone="violet" />
      </div>

      {/* interactive table */}
      <Panel
        title="Record browser"
        subtitle={`Showing ${rows.length} of ${filtered.length.toLocaleString("en-US")} filtered records.`}
        icon={Search}
        right={
          <button
            onClick={copyPage}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700/60 px-3 py-1.5 text-[11.5px] font-semibold text-slate-300 transition hover:border-slate-500 hover:text-slate-100"
          >
            <Copy className="h-3.5 w-3.5" /> {copied ? "Copied!" : "Copy page"}
          </button>
        }
      >
        {/* controls */}
        <div className="flex flex-wrap items-end gap-3 pb-4">
          <div className="min-w-48 flex-1">
            <label htmlFor="ds-q" className="mb-1 block text-[10px] font-semibold uppercase tracking-[0.12em] text-slate-500">Search (any column)</label>
            <div className="relative">
              <Search className="absolute left-2.5 top-2.5 h-4 w-4 text-slate-500" />
              <input
                id="ds-q"
                value={query}
                onChange={(e) => { setQuery(e.target.value); setPage(1); }}
                placeholder="e.g. 2024, 8.06, 26.64…"
                className="w-full rounded-lg border border-slate-700/50 bg-slate-900/60 py-2 pl-8 pr-3 text-[12.5px] text-slate-100 outline-none transition focus:border-blue-500/50"
              />
            </div>
          </div>
          <div>
            <label htmlFor="ds-y" className="mb-1 block text-[10px] font-semibold uppercase tracking-[0.12em] text-slate-500">Year</label>
            <select id="ds-y" value={yearFilter} onChange={(e) => { setYearFilter(e.target.value as "all" | "2024" | "2025"); setPage(1); }} className="rounded-lg border border-slate-700/50 bg-slate-900/60 px-3 py-2 text-[12.5px] text-slate-100 outline-none">
              <option value="all">All</option>
              <option value="2024">2024</option>
              <option value="2025">2025</option>
            </select>
          </div>
          <div className="w-24">
            <label htmlFor="ds-vmin" className="mb-1 block text-[10px] font-semibold uppercase tracking-[0.12em] text-slate-500">v_rel ≥</label>
            <input id="ds-vmin" value={velMin} onChange={(e) => { setVelMin(e.target.value); setPage(1); }} inputMode="decimal" className="w-full rounded-lg border border-slate-700/50 bg-slate-900/60 px-3 py-2 text-[12.5px] text-slate-100 outline-none" placeholder="km/s" />
          </div>
          <div className="w-24">
            <label htmlFor="ds-vmax" className="mb-1 block text-[10px] font-semibold uppercase tracking-[0.12em] text-slate-500">v_rel ≤</label>
            <input id="ds-vmax" value={velMax} onChange={(e) => { setVelMax(e.target.value); setPage(1); }} inputMode="decimal" className="w-full rounded-lg border border-slate-700/50 bg-slate-900/60 px-3 py-2 text-[12.5px] text-slate-100 outline-none" placeholder="km/s" />
          </div>
          <div>
            <label htmlFor="ds-ps" className="mb-1 block text-[10px] font-semibold uppercase tracking-[0.12em] text-slate-500">Rows</label>
            <select id="ds-ps" value={pageSize} onChange={(e) => { setPageSize(Number(e.target.value)); setPage(1); }} className="rounded-lg border border-slate-700/50 bg-slate-900/60 px-3 py-2 text-[12.5px] text-slate-100 outline-none">
              {PAGE_SIZES.map((s) => <option key={s} value={s}>{s}</option>)}
            </select>
          </div>
        </div>

        {/* column selector */}
        <div className="flex flex-wrap items-center gap-1.5 pb-4">
          <span className="text-[10px] font-semibold uppercase tracking-[0.12em] text-slate-500">Columns:</span>
          {COLUMNS.map((c) => {
            const on = visibleCols.includes(c);
            return (
              <button
                key={c}
                onClick={() => setVisibleCols((cols) => (on ? cols.filter((x) => x !== c) : [...cols, c]))}
                className={`rounded-full border px-2.5 py-1 font-mono text-[10.5px] transition ${on ? "border-cyan-500/40 bg-cyan-500/10 text-cyan-200" : "border-slate-700/50 text-slate-500 hover:text-slate-300"}`}
              >
                {c}
              </button>
            );
          })}
        </div>

        {/* table */}
        <div className="overflow-x-auto rounded-lg border border-slate-800/60">
          <table className="w-full min-w-[640px] text-left text-[12px]">
            <thead>
              <tr className="border-b border-slate-800 bg-slate-900/60 text-[10px] uppercase tracking-[0.1em] text-slate-500">
                <th className="px-3 py-2.5 font-semibold">#</th>
                {visibleCols.map((c) => (
                  <th key={c} className="px-3 py-2.5 font-mono font-semibold" title={FEATURE_META[c]?.hint}>{c}</th>
                ))}
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/50">
              {rows.map((r) => (
                <tr key={r.id} className="transition hover:bg-blue-500/5">
                  <td className="px-3 py-1.5 tabular text-slate-600">{r.id + 1}</td>
                  {visibleCols.map((c) => (
                    <td key={c} className="px-3 py-1.5 font-mono tabular text-slate-300">
                      {c === "month" ? monthName(r.month) : c === "v_rel" ? <span className="font-semibold text-cyan-200">{r.v_rel}</span> : r[c as keyof typeof r]}
                    </td>
                  ))}
                </tr>
              ))}
              {rows.length === 0 && (
                <tr><td colSpan={visibleCols.length + 1} className="px-3 py-8 text-center text-[12px] text-slate-500">No records match the current filters.</td></tr>
              )}
            </tbody>
          </table>
        </div>

        {/* pagination */}
        <div className="flex items-center justify-between pt-4">
          <p className="text-[11.5px] text-slate-500">Page {safePage} of {pages}</p>
          <div className="flex gap-2">
            <button onClick={() => setPage((p) => Math.max(1, p - 1))} disabled={safePage <= 1} className="inline-flex items-center gap-1 rounded-lg border border-slate-700/60 px-3 py-1.5 text-[11.5px] text-slate-300 disabled:opacity-40"><ChevronLeft className="h-3.5 w-3.5" /> Prev</button>
            <button onClick={() => setPage((p) => Math.min(pages, p + 1))} disabled={safePage >= pages} className="inline-flex items-center gap-1 rounded-lg border border-slate-700/60 px-3 py-1.5 text-[11.5px] text-slate-300 disabled:opacity-40">Next <ChevronRight className="h-3.5 w-3.5" /></button>
          </div>
        </div>
      </Panel>

      {/* distributions */}
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
        <Panel title="Feature distributions" subtitle="Real histograms computed from the dataset — pick a feature." icon={Boxes}>
          <DistributionTabs />
        </Panel>
        <Panel title="v_rel by velocity group" subtitle="Box plot of the target, grouped by speed regime (groups defined in the pipeline's velocity-group analysis)." icon={Boxes}>
          <BoxFrame />
        </Panel>
      </div>

      <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
        <Panel title="Correlation heatmap" subtitle="Pearson correlation across all 8 columns (actual values)." icon={Database}>
          <CorrelationHeatmap cells={dataset.corrMatrix} columns={COLUMNS} />
          <p className="mt-3 text-[11.5px] leading-relaxed text-slate-500">
            v_rel correlates only weakly with any feature (strongest |r| &lt; 0.1) — this is exactly why
            the neural network&apos;s R² stays near 0.18. Association, not causation.
          </p>
        </Panel>
        <Panel title="Feature relationship" subtitle="dist_min × v_rel scatter of all 3,461 records (subsampled every 4th for rendering)." icon={Boxes}>
          <XYScatter
            data={dataset.records.filter((_, i) => i % 4 === 0).map((r) => ({ x: r.dist_min, y: r.v_rel }))}
            xKey="x"
            yKey="y"
            xLabel="dist_min (AU)"
            yLabel="v_rel (km/s)"
            height={320}
            color={SERIES.violet}
            format={(v) => v.toPrecision(4)}
          />
        </Panel>
      </div>

      <Panel title="Missing values & duplicates" subtitle="Data-quality facts verified from the dataset file itself." icon={AlertTriangle}>
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
          <div className="rounded-xl border border-emerald-500/25 bg-emerald-500/5 p-4">
            <p className="text-[12px] font-bold text-emerald-300">0 missing values</p>
            <p className="mt-1 text-[11.5px] leading-relaxed text-slate-400">
              All {dataset.rows.toLocaleString("en-US")} records are complete across all 8 columns — the
              pipeline&apos;s preprocessing rejects datasets with nulls, so none were present.
            </p>
          </div>
          <div className="rounded-xl border border-slate-800/60 bg-slate-900/40 p-4">
            <p className="text-[12px] font-bold text-slate-200">{dataset.exactDuplicates} exact duplicates</p>
            <p className="mt-1 text-[11.5px] leading-relaxed text-slate-400">
              No record repeats all 8 columns exactly. Distinct-value counts per column: dist {stats.dist.distinct.toLocaleString("en-US")}, h {stats.h.distinct.toLocaleString("en-US")}, year {stats.year.distinct}, month {stats.month.distinct}, day {stats.day.distinct}.
            </p>
          </div>
          <div className="rounded-xl border border-slate-800/60 bg-slate-900/40 p-4">
            <p className="text-[12px] font-bold text-slate-200">{dataset.nearDuplicates} shared-geometry rows</p>
            <p className="mt-1 text-[11.5px] leading-relaxed text-slate-400">
              {dataset.nearDuplicates} records share the same (dist, dist_min, dist_max, h) but differ in date
              or velocity — genuinely repeated close-approach geometry in the JPL catalogue, kept as
              distinct observations.
            </p>
          </div>
        </div>
        <div className="mt-3 flex flex-wrap gap-2">
          <Badge tone="slate">source: data/asteroid_ml_dataset.csv</Badge>
          <Badge tone="slate">features: {dataset.features.join(", ")}</Badge>
          <Badge tone="amber">target: v_rel (km/s)</Badge>
        </div>
      </Panel>
    </div>
  );
}

/* feature-distribution tabs */
function DistributionTabs() {
  const keys = ["dist", "dist_min", "dist_max", "h", "v_rel", "month"] as const;
  const [k, setK] = useState<(typeof keys)[number]>("dist");
  const data = dataset.histograms[k].map((h) => ({ bin: h.bin, count: h.count }));
  const unit = FEATURE_META[k]?.unit;
  return (
    <div>
      <div className="flex flex-wrap gap-1.5 pb-3">
        {keys.map((key) => (
          <button
            key={key}
            onClick={() => setK(key)}
            className={`rounded-full border px-2.5 py-1 font-mono text-[10.5px] transition ${k === key ? "border-blue-500/40 bg-blue-500/10 text-blue-200" : "border-slate-700/50 text-slate-500 hover:text-slate-300"}`}
          >
            {key}
          </button>
        ))}
      </div>
      <BarsFrame
        data={data}
        xKey="bin"
        bars={[{ key: "count", label: "Records", color: k === "v_rel" ? SERIES.violet : SERIES.cyan }]}
        xLabel={`${k}${unit ? ` (${unit})` : ""}`}
        height={280}
      />
    </div>
  );
}

/* box plot of v_rel groups (real quantiles from dataset) */
function BoxFrame() {
  const groups = dataset.boxVRel;
  const [hover, setHover] = useState<string | null>(null);
  const allVals = groups.flatMap((g) => [g.min, g.max]);
  const min = Math.min(...allVals), max = Math.max(...allVals);
  const scale = (v: number) => ((v - min) / (max - min || 1)) * 100;
  return (
    <div className="space-y-3">
      {groups.map((g) => (
        <div key={g.group} onMouseEnter={() => setHover(g.group)} onMouseLeave={() => setHover(null)}>
          <div className="flex items-baseline justify-between">
            <p className="text-[11.5px] font-semibold text-slate-300">{g.group}</p>
            <p className="text-[10.5px] tabular text-slate-500">
              n={g.count.toLocaleString("en-US")} · median {fmt(g.median, 2)} km/s
            </p>
          </div>
          <div className="relative mt-1 h-6">
            {/* whiskers */}
            <div className="absolute top-1/2 h-px w-full -translate-y-1/2 bg-slate-700/60" />
            <div className="absolute top-1/2 h-2 w-full -translate-y-1/2">
              <div className="absolute h-full border-x border-slate-500/70" style={{ left: `${scale(g.q1)}%`, width: `${scale(g.q3) - scale(g.q1)}%`, background: hover === g.group ? "rgba(59,130,246,0.55)" : "rgba(59,130,246,0.35)" }} />
              <div className="absolute top-0 h-full border-x border-cyan-300/80 bg-cyan-400/20" style={{ left: `${scale(g.min)}%`, width: `${Math.max(scale(g.q1) - scale(g.min), 0.5)}%` }} />
              <div className="absolute top-0 h-full border-x border-cyan-300/80 bg-cyan-400/20" style={{ left: `${scale(g.q3)}%`, width: `${Math.max(scale(g.max) - scale(g.q3), 0.5)}%` }} />
            </div>
          </div>
        </div>
      ))}
      <p className="pt-1 text-[10.5px] text-slate-500">
        Boxes = IQR (Q1–Q3), whiskers = min–max. Low &lt;10 km/s, Medium 10–20, High &gt;20.
      </p>
    </div>
  );
}
