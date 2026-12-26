import type { EvalSummaryRow } from "../api/client";

interface EvalChartsProps {
  rows: EvalSummaryRow[];
}

const STRATEGY_ORDER = ["bm25", "vector", "hybrid_rrf"];

const STRATEGY_META: Record<string, { label: string; color: string }> = {
  bm25: { label: "BM25", color: "#f59e0b" },
  vector: { label: "Vector", color: "#38bdf8" },
  hybrid_rrf: { label: "Hybrid RRF", color: "#10b981" },
};

interface ChartSpec {
  id: string;
  title: string;
  subtitle: string;
  fixedMax?: number;
  getValue: (row: EvalSummaryRow) => number;
  formatValue: (value: number) => string;
}

const CHARTS: ChartSpec[] = [
  {
    id: "recall5",
    title: "Recall@5",
    subtitle: "Higher is better",
    fixedMax: 1,
    getValue: (row) => row.recall_at_5,
    formatValue: (value) => `${(value * 100).toFixed(0)}%`,
  },
  {
    id: "mrr10",
    title: "MRR@10",
    subtitle: "Higher is better",
    fixedMax: 1,
    getValue: (row) => row.mrr_at_10,
    formatValue: (value) => value.toFixed(2),
  },
  {
    id: "latency95",
    title: "p95 Latency (ms)",
    subtitle: "Lower is better",
    getValue: (row) => row.latency_p95_ms,
    formatValue: (value) => (value > 0 && value < 10 ? value.toFixed(1) : value.toFixed(0)),
  },
  {
    id: "hallucination",
    title: "Hallucination Rate",
    subtitle: "Lower is better",
    fixedMax: 1,
    getValue: (row) => row.hallucination_rate,
    formatValue: (value) => `${(value * 100).toFixed(0)}%`,
  },
];

function GroupedBarChart({
  spec,
  chunkSizes,
  strategies,
  lookup,
}: {
  spec: ChartSpec;
  chunkSizes: number[];
  strategies: string[];
  lookup: Map<string, EvalSummaryRow>;
}) {
  const width = 460;
  const height = 210;
  const padLeft = 44;
  const padRight = 16;
  const padTop = 22;
  const padBottom = 34;
  const plotW = width - padLeft - padRight;
  const plotH = height - padTop - padBottom;

  const rawMax = Math.max(
    0,
    ...chunkSizes.flatMap((size) =>
      strategies.map((strategy) => {
        const row = lookup.get(`${size}::${strategy}`);
        return row ? spec.getValue(row) : 0;
      })
    )
  );
  const maxVal = spec.fixedMax ?? (rawMax > 0 ? Math.ceil(rawMax * 1.15) : 10);
  const ticks = [0, 0.25, 0.5, 0.75, 1];
  const groupW = plotW / Math.max(chunkSizes.length, 1);
  const innerGroupW = groupW * 0.72;
  const barGap = 4;
  const barW = Math.max(
    8,
    (innerGroupW - barGap * Math.max(strategies.length - 1, 0)) /
      Math.max(strategies.length, 1)
  );

  return (
    <div className="rounded-xl border border-slate-800 bg-slate-900/80 p-4">
      <div className="mb-2 flex items-baseline justify-between gap-2">
        <h3 className="text-sm font-semibold text-slate-100">{spec.title}</h3>
        <span className="text-[11px] text-slate-500">{spec.subtitle}</span>
      </div>
      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="h-auto w-full overflow-visible"
        role="img"
        aria-label={`${spec.title} comparison chart`}
      >
        {ticks.map((fraction) => {
          const y = padTop + plotH - fraction * plotH;
          const tickVal = maxVal * fraction;
          return (
            <g key={fraction}>
              <line
                x1={padLeft}
                x2={width - padRight}
                y1={y}
                y2={y}
                stroke={fraction === 0 ? "#475569" : "#1e293b"}
                strokeWidth={1}
              />
              <text
                x={padLeft - 8}
                y={y + 3}
                textAnchor="end"
                fill="#64748b"
                fontSize={10}
                fontFamily="monospace"
              >
                {spec.formatValue(tickVal)}
              </text>
            </g>
          );
        })}

        {chunkSizes.map((size, groupIdx) => {
          const groupStart =
            padLeft + groupIdx * groupW + (groupW - innerGroupW) / 2;
          const groupCenter = padLeft + groupIdx * groupW + groupW / 2;

          return (
            <g key={size}>
              {strategies.map((strategy, sIdx) => {
                const row = lookup.get(`${size}::${strategy}`);
                const value = row ? spec.getValue(row) : 0;
                const clamped = Math.max(0, Math.min(value, maxVal));
                const barH = (clamped / maxVal) * plotH;
                const x = groupStart + sIdx * (barW + barGap);
                const y = padTop + plotH - barH;
                const meta = STRATEGY_META[strategy] ?? {
                  label: strategy,
                  color: "#94a3b8",
                };

                return (
                  <g key={strategy}>
                    <rect
                      x={x}
                      y={y}
                      width={barW}
                      height={Math.max(barH, value > 0 ? 2 : 0)}
                      rx={3}
                      fill={meta.color}
                      fillOpacity={0.9}
                    >
                      <title>{`${size} tok · ${meta.label}: ${spec.formatValue(value)}`}</title>
                    </rect>
                    {row && (
                      <text
                        x={x + barW / 2}
                        y={Math.max(12, y - 4)}
                        textAnchor="middle"
                        fill="#cbd5e1"
                        fontSize={9}
                        fontFamily="monospace"
                      >
                        {spec.formatValue(value)}
                      </text>
                    )}
                  </g>
                );
              })}
              <text
                x={groupCenter}
                y={height - 10}
                textAnchor="middle"
                fill="#94a3b8"
                fontSize={11}
                fontFamily="monospace"
              >
                {size} tok
              </text>
            </g>
          );
        })}
      </svg>
    </div>
  );
}

export default function EvalCharts({ rows }: EvalChartsProps) {
  if (rows.length === 0) return null;

  const chunkSizes = Array.from(new Set(rows.map((row) => row.chunk_size))).sort(
    (a, b) => a - b
  );
  const presentStrategies = Array.from(new Set(rows.map((row) => row.strategy)));
  const strategies = [
    ...STRATEGY_ORDER.filter((strategy) => presentStrategies.includes(strategy)),
    ...presentStrategies.filter((strategy) => !STRATEGY_ORDER.includes(strategy)),
  ];

  const lookup = new Map<string, EvalSummaryRow>();
  for (const row of rows) {
    lookup.set(`${row.chunk_size}::${row.strategy}`, row);
  }

  return (
    <section data-testid="eval-charts" className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-300">
          Strategy Comparison Charts
        </h2>
        <div className="flex flex-wrap items-center gap-4 text-xs text-slate-300">
          {strategies.map((strategy) => {
            const meta = STRATEGY_META[strategy] ?? {
              label: strategy,
              color: "#94a3b8",
            };
            return (
              <span key={strategy} className="flex items-center gap-1.5 font-mono text-[11px]">
                <span
                  className="inline-block h-2.5 w-2.5 rounded-sm"
                  style={{ backgroundColor: meta.color }}
                />
                {meta.label}
              </span>
            );
          })}
        </div>
      </div>

      <div className="grid gap-4 md:grid-cols-2">
        {CHARTS.map((spec) => (
          <GroupedBarChart
            key={spec.id}
            spec={spec}
            chunkSizes={chunkSizes}
            strategies={strategies}
            lookup={lookup}
          />
        ))}
      </div>
    </section>
  );
}
