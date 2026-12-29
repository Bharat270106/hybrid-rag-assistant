import { useEffect, useMemo, useState } from "react";
import type { EvalSummaryRow } from "../api/client";

interface EvalChartsProps {
  rows: EvalSummaryRow[];
}

const STRATEGY_ORDER = ["bm25", "vector", "hybrid_rrf"];

const STRATEGY_META: Record<string, { label: string; color: string }> = {
  bm25: { label: "BM25", color: "var(--accent-warm)" },
  vector: { label: "Vector", color: "var(--accent-vector)" },
  hybrid_rrf: { label: "Hybrid RRF", color: "var(--accent-primary)" },
};

type MetricFocus = "all" | "recall5" | "mrr10" | "latency95" | "hallucination";

interface ChartSpec {
  id: Exclude<MetricFocus, "all">;
  tabLabel: string;
  title: string;
  subtitle: string;
  higherIsBetter: boolean;
  fixedMax?: number;
  getValue: (row: EvalSummaryRow) => number;
  formatValue: (value: number) => string;
  formatDetailValue: (value: number) => string;
  formatDelta: (delta: number) => string;
}

const CHARTS: ChartSpec[] = [
  {
    id: "recall5",
    tabLabel: "Recall@5",
    title: "Recall@5",
    subtitle: "Higher is better",
    higherIsBetter: true,
    fixedMax: 1,
    getValue: (row) => row.recall_at_5,
    formatValue: (value) => `${(value * 100).toFixed(0)}%`,
    formatDetailValue: (value) => `${(value * 100).toFixed(1)}%`,
    formatDelta: (delta) => `${delta >= 0 ? "+" : ""}${(delta * 100).toFixed(1)} pp vs BM25`,
  },
  {
    id: "mrr10",
    tabLabel: "MRR@10",
    title: "MRR@10",
    subtitle: "Higher is better",
    higherIsBetter: true,
    fixedMax: 1,
    getValue: (row) => row.mrr_at_10,
    formatValue: (value) => value.toFixed(2),
    formatDetailValue: (value) => value.toFixed(4),
    formatDelta: (delta) => `${delta >= 0 ? "+" : ""}${delta.toFixed(4)} vs BM25`,
  },
  {
    id: "latency95",
    tabLabel: "p95 Latency",
    title: "p95 Latency (ms)",
    subtitle: "Lower is better",
    higherIsBetter: false,
    getValue: (row) => row.latency_p95_ms,
    formatValue: (value) => (value > 0 && value < 10 ? value.toFixed(1) : value.toFixed(0)),
    formatDetailValue: (value) => `${value.toFixed(1)} ms`,
    formatDelta: (delta) => `${delta >= 0 ? "+" : ""}${delta.toFixed(1)} ms vs BM25`,
  },
  {
    id: "hallucination",
    tabLabel: "Hallucination Rate",
    title: "Hallucination Rate",
    subtitle: "Lower is better",
    higherIsBetter: false,
    fixedMax: 1,
    getValue: (row) => row.hallucination_rate,
    formatValue: (value) => `${(value * 100).toFixed(0)}%`,
    formatDetailValue: (value) => `${(value * 100).toFixed(1)}%`,
    formatDelta: (delta) => `${delta >= 0 ? "+" : ""}${(delta * 100).toFixed(1)} pp vs BM25`,
  },
];

const FOCUS_TABS: Array<{ id: MetricFocus; label: string }> = [
  { id: "all", label: "All" },
  ...CHARTS.map((chart) => ({ id: chart.id, label: chart.tabLabel })),
];

interface ActiveBarInfo {
  chunkSize: number;
  strategy: string;
  label: string;
  color: string;
  value: number;
  formattedValue: string;
  deltaText: string | null;
  deltaTone: "better" | "worse" | "neutral";
  xPct: number;
  yPct: number;
}

function GroupedBarChart({
  spec,
  chunkSizes,
  strategies,
  lookup,
  zoomed,
}: {
  spec: ChartSpec;
  chunkSizes: number[];
  strategies: string[];
  lookup: Map<string, EvalSummaryRow>;
  zoomed: boolean;
}) {
  const [activeBar, setActiveBar] = useState<ActiveBarInfo | null>(null);

  useEffect(() => {
    setActiveBar(null);
  }, [lookup, zoomed]);

  const width = zoomed ? 720 : 460;
  const height = zoomed ? 260 : 210;
  const padLeft = 48;
  const padRight = 18;
  const padTop = 24;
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
  const innerGroupW = groupW * (zoomed ? 0.62 : 0.72);
  const barGap = zoomed ? 8 : 4;
  const barW = Math.max(
    8,
    (innerGroupW - barGap * Math.max(strategies.length - 1, 0)) /
      Math.max(strategies.length, 1)
  );

  const buildTooltipInfo = (
    size: number,
    strategy: string,
    value: number,
    x: number,
    y: number
  ): ActiveBarInfo => {
    const meta = STRATEGY_META[strategy] ?? {
      label: strategy,
      color: "var(--text-muted)",
    };
    const bm25Row = lookup.get(`${size}::bm25`);
    let deltaText: string | null = null;
    let deltaTone: ActiveBarInfo["deltaTone"] = "neutral";

    if (strategy === "bm25") {
      deltaText = "Baseline (BM25)";
    } else if (bm25Row) {
      const delta = value - spec.getValue(bm25Row);
      deltaText = spec.formatDelta(delta);
      if (Math.abs(delta) > 1e-9) {
        const improved = spec.higherIsBetter ? delta > 0 : delta < 0;
        deltaTone = improved ? "better" : "worse";
      }
    }

    return {
      chunkSize: size,
      strategy,
      label: meta.label,
      color: meta.color,
      value,
      formattedValue: spec.formatDetailValue(value),
      deltaText,
      deltaTone,
      xPct: ((x + barW / 2) / width) * 100,
      yPct: (y / height) * 100,
    };
  };

  const tooltipLeft = activeBar
    ? `${Math.max(16, Math.min(84, activeBar.xPct))}%`
    : "50%";
  const placeBelow = activeBar ? activeBar.yPct < 34 : false;
  const tooltipTop = activeBar ? `${activeBar.yPct}%` : "0%";

  return (
    <div
      data-testid={`chart-card-${spec.id}`}
      className="relative rounded-2xl border border-subtle bg-elevated p-4 shadow-sm"
    >
      <div className="mb-2 flex items-baseline justify-between gap-2">
        <h3 className="text-sm font-semibold text-ink">{spec.title}</h3>
        <span className="text-[11px] text-ink-muted">{spec.subtitle}</span>
      </div>

      <div className="relative">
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
                  stroke={fraction === 0 ? "var(--border-strong)" : "var(--border-subtle)"}
                  strokeWidth={1}
                />
                <text
                  x={padLeft - 8}
                  y={y + 3}
                  textAnchor="end"
                  fill="var(--text-muted)"
                  fontSize={10}
                  fontFamily='"JetBrains Mono", ui-monospace, monospace'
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
                  const renderedH = Math.max(barH, row && value > 0 ? 3 : 2);
                  const x = groupStart + sIdx * (barW + barGap);
                  const y = padTop + plotH - (row ? Math.max(barH, value > 0 ? 3 : 0) : 0);
                  const meta = STRATEGY_META[strategy] ?? {
                    label: strategy,
                    color: "var(--text-muted)",
                  };
                  const isActive =
                    activeBar?.chunkSize === size && activeBar?.strategy === strategy;
                  const hasAnyActive = activeBar !== null;
                  const info = row ? buildTooltipInfo(size, strategy, value, x, y) : null;

                  return (
                    <g key={strategy}>
                      {row && info && (
                        <rect
                          data-testid={`chart-bar-${spec.id}-${size}-${strategy}`}
                          x={x}
                          y={value > 0 ? y : padTop + plotH - renderedH}
                          width={barW}
                          height={renderedH}
                          rx={4}
                          fill={meta.color}
                          fillOpacity={hasAnyActive ? (isActive ? 1 : 0.42) : 0.92}
                          stroke={isActive ? "var(--text-primary)" : "none"}
                          strokeWidth={isActive ? 1.5 : 0}
                          tabIndex={0}
                          role="button"
                          aria-label={`${spec.title}: ${size} tok, ${meta.label}, ${info.formattedValue}${
                            info.deltaText ? `, ${info.deltaText}` : ""
                          }`}
                          className="cursor-pointer transition-opacity focus:outline-none"
                          onMouseEnter={() => setActiveBar(info)}
                          onMouseLeave={() => setActiveBar(null)}
                          onFocus={() => setActiveBar(info)}
                          onBlur={() => setActiveBar(null)}
                        />
                      )}
                      {row && (
                        <text
                          x={x + barW / 2}
                          y={Math.max(12, y - 5)}
                          textAnchor="middle"
                          fill={isActive ? "var(--text-primary)" : "var(--text-secondary)"}
                          fontSize={zoomed ? 10 : 9}
                          fontWeight={isActive ? 600 : 400}
                          fontFamily='"JetBrains Mono", ui-monospace, monospace'
                          className="pointer-events-none"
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
                  fill="var(--text-secondary)"
                  fontSize={11}
                  fontFamily='"JetBrains Mono", ui-monospace, monospace'
                >
                  {size} tok
                </text>
              </g>
            );
          })}
        </svg>

        {activeBar && (
          <div
            data-testid="chart-tooltip"
            role="tooltip"
            className="pointer-events-none absolute z-20 min-w-[164px] rounded-xl border border-strong bg-elevated px-3 py-2 text-xs shadow-md"
            style={{
              left: tooltipLeft,
              top: tooltipTop,
              transform: placeBelow
                ? "translate(-50%, 10px)"
                : "translate(-50%, calc(-100% - 10px))",
            }}
          >
            <div className="flex items-center gap-1.5 font-mono text-[11px] font-medium text-ink">
              <span
                className="inline-block h-2 w-2 shrink-0 rounded-sm"
                style={{ backgroundColor: activeBar.color }}
                aria-hidden="true"
              />
              <span>
                {activeBar.chunkSize} tok · {activeBar.label}
              </span>
            </div>
            <div className="mt-1 flex items-baseline justify-between gap-3">
              <span className="text-[11px] text-ink-muted">{spec.title}</span>
              <span className="font-mono text-xs font-semibold tabular-nums text-ink">
                {activeBar.formattedValue}
              </span>
            </div>
            {activeBar.deltaText && (
              <div
                className="mt-1 border-t border-subtle pt-1 font-mono text-[10px]"
                style={{
                  color:
                    activeBar.deltaTone === "better"
                      ? "var(--accent-primary)"
                      : activeBar.deltaTone === "worse"
                        ? "var(--accent-terracotta)"
                        : "var(--text-muted)",
                }}
              >
                {activeBar.deltaText}
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
}

export default function EvalCharts({ rows }: EvalChartsProps) {
  const [focusedMetric, setFocusedMetric] = useState<MetricFocus>("all");

  const { chunkSizes, strategies, lookup } = useMemo(() => {
    const sizes = Array.from(new Set(rows.map((row) => row.chunk_size))).sort(
      (a, b) => a - b
    );
    const presentStrategies = Array.from(new Set(rows.map((row) => row.strategy)));
    const orderedStrategies = [
      ...STRATEGY_ORDER.filter((strategy) => presentStrategies.includes(strategy)),
      ...presentStrategies.filter((strategy) => !STRATEGY_ORDER.includes(strategy)),
    ];

    const map = new Map<string, EvalSummaryRow>();
    for (const row of rows) {
      map.set(`${row.chunk_size}::${row.strategy}`, row);
    }

    return { chunkSizes: sizes, strategies: orderedStrategies, lookup: map };
  }, [rows]);

  if (rows.length === 0) return null;

  const visibleCharts =
    focusedMetric === "all"
      ? CHARTS
      : CHARTS.filter((spec) => spec.id === focusedMetric);

  return (
    <section data-testid="eval-charts" className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-3">
          <h2 className="text-xs font-semibold uppercase tracking-wider text-ink">
            Strategy Comparison Charts
          </h2>
          <div
            role="tablist"
            aria-label="Metric focus"
            className="inline-flex flex-wrap items-center gap-1 rounded-xl border border-subtle bg-surface p-1"
          >
            {FOCUS_TABS.map((tab) => {
              const isSelected = focusedMetric === tab.id;
              return (
                <button
                  key={tab.id}
                  type="button"
                  role="tab"
                  aria-selected={isSelected}
                  onClick={() => setFocusedMetric(tab.id)}
                  className={`rounded-lg px-2.5 py-1 text-[11px] font-medium transition ${
                    isSelected
                      ? "border border-strong bg-elevated text-sage shadow-sm"
                      : "border border-transparent text-ink-secondary hover:bg-muted hover:text-ink"
                  }`}
                >
                  {tab.label}
                </button>
              );
            })}
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-4 text-xs text-ink-secondary">
          {strategies.map((strategy) => {
            const meta = STRATEGY_META[strategy] ?? {
              label: strategy,
              color: "var(--text-muted)",
            };
            return (
              <span key={strategy} className="flex items-center gap-1.5 font-mono text-[11px]">
                <span
                  className="inline-block h-2.5 w-2.5 rounded-sm"
                  style={{ backgroundColor: meta.color }}
                  aria-hidden="true"
                />
                {meta.label}
              </span>
            );
          })}
        </div>
      </div>

      <div
        className={
          focusedMetric === "all" ? "grid gap-4 md:grid-cols-2" : "grid grid-cols-1 gap-4"
        }
      >
        {visibleCharts.map((spec) => (
          <GroupedBarChart
            key={spec.id}
            spec={spec}
            chunkSizes={chunkSizes}
            strategies={strategies}
            lookup={lookup}
            zoomed={focusedMetric !== "all"}
          />
        ))}
      </div>
    </section>
  );
}
