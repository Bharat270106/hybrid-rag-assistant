import { useCallback, useEffect, useMemo, useState } from "react";
import {
  AlertCircle,
  BarChart3,
  ChevronDown,
  ChevronRight,
  Loader2,
  Play,
  RefreshCw,
  Search,
  X,
} from "lucide-react";
import {
  extractEvalMetadata,
  extractEvalRows,
  getEvalRun,
  getRepo,
  listEvalRuns,
  triggerEvalRun,
  type EvalRunDetailResponse,
  type EvalRunSummaryResponse,
  type JudgeMode,
  type RepositorySummary,
  type RetrievalStrategy,
} from "../api/client";
import EvalCharts from "../components/EvalCharts";

interface EvalBenchmarksPageProps {
  repos: RepositorySummary[];
  adminRequired?: boolean;
  hasAdminKey?: boolean;
  onRequestAdminUnlock?: () => void;
}

const CHUNK_SIZE_OPTIONS = [256, 512, 1024];
const STRATEGY_OPTIONS: RetrievalStrategy[] = ["bm25", "vector", "hybrid_rrf"];

const STATUS_BADGE: Record<string, string> = {
  completed: "border-sage bg-sage-soft text-sage",
  running: "border-vector bg-vector-soft text-vector",
  pending: "border-warm bg-warm-soft text-warm",
  failed: "border-terracotta bg-terracotta-soft text-terracotta",
};

const STRATEGY_BADGE: Record<string, string> = {
  bm25: "border-warm bg-warm-soft text-warm",
  vector: "border-vector bg-vector-soft text-vector",
  hybrid_rrf: "border-sage bg-sage-soft text-sage",
};

function formatPercent(value: number): string {
  return `${(value * 100).toFixed(1)}%`;
}

export default function EvalBenchmarksPage({
  repos,
  adminRequired = false,
  hasAdminKey = false,
  onRequestAdminUnlock,
}: EvalBenchmarksPageProps) {
  const readyRepos = useMemo(
    () => repos.filter((repo) => repo.status === "ready"),
    [repos]
  );

  const [runs, setRuns] = useState<EvalRunSummaryResponse[]>([]);
  const [selectedRunId, setSelectedRunId] = useState<string | null>(null);
  const [selectedDetail, setSelectedDetail] = useState<EvalRunDetailResponse | null>(null);
  const [loadingRuns, setLoadingRuns] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [showPerQuery, setShowPerQuery] = useState(false);

  const [querySearch, setQuerySearch] = useState("");
  const [categoryFilter, setCategoryFilter] = useState("all");
  const [strategyFilter, setStrategyFilter] = useState("all");

  const [targetRepoId, setTargetRepoId] = useState<string>("");
  const [repoChunkSizes, setRepoChunkSizes] = useState<number[] | null>(null);
  const [loadingRepoSizes, setLoadingRepoSizes] = useState(false);
  const [repoSizesError, setRepoSizesError] = useState<string | null>(null);
  const [chunkSizes, setChunkSizes] = useState<number[]>([256, 512, 1024]);
  const [strategies, setStrategies] = useState<RetrievalStrategy[]>([
    "bm25",
    "vector",
    "hybrid_rrf",
  ]);
  const [judgeMode, setJudgeMode] = useState<JudgeMode>("deterministic");
  const [topK, setTopK] = useState<number>(10);
  const [rrfK, setRrfK] = useState<number>(60);
  const [triggering, setTriggering] = useState(false);

  const refreshRuns = useCallback(async () => {
    try {
      const data = await listEvalRuns();
      setRuns(data);
      setError(null);
      setSelectedRunId((prev) => {
        if (prev && data.some((run) => run.run_id === prev)) return prev;
        return data[0]?.run_id ?? null;
      });
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load evaluation runs");
    } finally {
      setLoadingRuns(false);
    }
  }, []);

  useEffect(() => {
    void refreshRuns();
  }, [refreshRuns]);

  const hasActiveRuns = useMemo(
    () => runs.some((run) => run.status === "pending" || run.status === "running"),
    [runs]
  );

  useEffect(() => {
    if (!hasActiveRuns) return;
    const timer = window.setInterval(() => {
      void refreshRuns();
    }, 2000);
    return () => {
      window.clearInterval(timer);
    };
  }, [hasActiveRuns, refreshRuns]);

  const selectedRun = useMemo(
    () => runs.find((run) => run.run_id === selectedRunId) ?? null,
    [runs, selectedRunId]
  );
  const selectedRunStatus = selectedRun?.status;

  useEffect(() => {
    setQuerySearch("");
    setCategoryFilter("all");
    setStrategyFilter("all");
  }, [selectedRunId]);

  useEffect(() => {
    setSelectedDetail(null);
    if (!selectedRunId || selectedRunStatus !== "completed") {
      return;
    }
    let cancelled = false;
    getEvalRun(selectedRunId)
      .then((detail) => {
        if (!cancelled) setSelectedDetail(detail);
      })
      .catch(() => {
        if (!cancelled) setSelectedDetail(null);
      });
    return () => {
      cancelled = true;
    };
  }, [selectedRunId, selectedRunStatus]);

  useEffect(() => {
    if (!targetRepoId) {
      setRepoChunkSizes(null);
      setLoadingRepoSizes(false);
      setRepoSizesError(null);
      return;
    }
    let cancelled = false;
    setLoadingRepoSizes(true);
    setRepoSizesError(null);
    setRepoChunkSizes(null);
    getRepo(targetRepoId)
      .then((detail) => {
        if (cancelled) return;
        const indexed = Array.from(new Set(detail.chunk_sizes)).sort((a, b) => a - b);
        setRepoChunkSizes(indexed);
        setChunkSizes((prev) => {
          const valid = prev.filter((size) => indexed.includes(size));
          return valid.length > 0 ? valid : indexed;
        });
      })
      .catch((err) => {
        if (cancelled) return;
        setRepoChunkSizes(null);
        setRepoSizesError(
          err instanceof Error ? err.message : "Failed to load repository chunk sizes"
        );
      })
      .finally(() => {
        if (!cancelled) setLoadingRepoSizes(false);
      });
    return () => {
      cancelled = true;
    };
  }, [targetRepoId]);

  const chunkSizeOptions = useMemo(() => {
    if (!repoChunkSizes) return CHUNK_SIZE_OPTIONS;
    return Array.from(new Set([...CHUNK_SIZE_OPTIONS, ...repoChunkSizes])).sort(
      (a, b) => a - b
    );
  }, [repoChunkSizes]);

  const handleTargetRepoChange = (nextRepoId: string) => {
    setTargetRepoId(nextRepoId);
    if (!nextRepoId) {
      setRepoChunkSizes(null);
      setRepoSizesError(null);
      setChunkSizes(CHUNK_SIZE_OPTIONS);
    }
  };

  const toggleChunkSize = (size: number) => {
    if (repoChunkSizes !== null && !repoChunkSizes.includes(size)) return;
    setChunkSizes((prev) => {
      if (prev.includes(size)) {
        return prev.length > 1 ? prev.filter((item) => item !== size) : prev;
      }
      return [...prev, size].sort((a, b) => a - b);
    });
  };

  const toggleStrategy = (strategy: RetrievalStrategy) => {
    setStrategies((prev) => {
      if (prev.includes(strategy)) {
        return prev.length > 1 ? prev.filter((item) => item !== strategy) : prev;
      }
      return STRATEGY_OPTIONS.filter((item) => item === strategy || prev.includes(item));
    });
  };

  const handleTriggerRun = async () => {
    setTriggering(true);
    setError(null);
    try {
      const accepted = await triggerEvalRun({
        chunk_sizes: chunkSizes,
        strategies,
        judge_mode: judgeMode,
        top_k: topK,
        rrf_k: rrfK,
        repo_id: targetRepoId || undefined,
      });
      const pendingEntry: EvalRunSummaryResponse = {
        id: accepted.id,
        run_id: accepted.run_id,
        repo_id: accepted.repo_id,
        dataset_name: accepted.dataset_name,
        judge_mode: accepted.judge_mode,
        status: accepted.status,
        error_message: null,
        config: accepted.config,
        summary: null,
        created_at: new Date().toISOString(),
        completed_at: null,
      };
      setRuns((prev) => [pendingEntry, ...prev.filter((r) => r.run_id !== accepted.run_id)]);
      setSelectedRunId(accepted.run_id);
      setSelectedDetail(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to start benchmark run");
    } finally {
      setTriggering(false);
    }
  };

  const currentDetail =
    selectedDetail?.run_id === selectedRunId ? selectedDetail : null;

  const summaryRows = useMemo(
    () => extractEvalRows(currentDetail?.summary ?? selectedRun?.summary ?? null),
    [currentDetail, selectedRun]
  );
  const metadata = useMemo(
    () => extractEvalMetadata(currentDetail?.summary ?? selectedRun?.summary ?? null),
    [currentDetail, selectedRun]
  );

  const perQueryResults = currentDetail?.per_query_results ?? [];

  const availableCategories = useMemo(() => {
    const categories = new Set<string>();
    for (const item of perQueryResults) {
      if (item.category && item.category.trim()) {
        categories.add(item.category.trim());
      }
    }
    return Array.from(categories).sort((a, b) => a.localeCompare(b));
  }, [perQueryResults]);

  const availableStrategies = useMemo(() => {
    const present = new Set<string>(STRATEGY_OPTIONS);
    for (const item of perQueryResults) {
      if (item.strategy) present.add(item.strategy);
    }
    return [
      ...STRATEGY_OPTIONS.filter((s) => present.has(s)),
      ...Array.from(present)
        .filter((s) => !STRATEGY_OPTIONS.includes(s as RetrievalStrategy))
        .sort((a, b) => a.localeCompare(b)),
    ];
  }, [perQueryResults]);

  const filteredPerQueryResults = useMemo(() => {
    const needle = querySearch.trim().toLowerCase();
    return perQueryResults.filter((item) => {
      if (categoryFilter !== "all" && (item.category ?? "").trim() !== categoryFilter) {
        return false;
      }
      if (strategyFilter !== "all" && item.strategy !== strategyFilter) {
        return false;
      }
      if (!needle) return true;
      return (
        item.question.toLowerCase().includes(needle) ||
        item.query_id.toLowerCase().includes(needle) ||
        (item.category ?? "").toLowerCase().includes(needle)
      );
    });
  }, [perQueryResults, querySearch, categoryFilter, strategyFilter]);

  const hasActivePerQueryFilters =
    querySearch.trim().length > 0 || categoryFilter !== "all" || strategyFilter !== "all";

  const clearPerQueryFilters = () => {
    setQuerySearch("");
    setCategoryFilter("all");
    setStrategyFilter("all");
  };

  return (
    <div className="space-y-6">
      {/* Trigger Benchmark Bar */}
      <section className="rounded-2xl border border-subtle bg-elevated p-5 shadow-sm">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div className="space-y-1">
            <h2 className="flex items-center gap-2 text-sm font-semibold text-ink">
              <BarChart3 className="h-4 w-4 text-sage" />
              Evaluation Benchmark Suite
            </h2>
            <p className="text-xs text-ink-secondary">
              Runs the 3×3 chunk size × retrieval strategy matrix and records Recall@5, Recall@10,
              MRR@10, p50/p95 latency, and hallucination rate.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {adminRequired && !hasAdminKey && onRequestAdminUnlock && (
              <button
                type="button"
                onClick={onRequestAdminUnlock}
                className="rounded-xl border border-warm bg-warm-soft px-3 py-2 text-xs font-medium text-warm transition hover:opacity-90"
              >
                Unlock Admin Key
              </button>
            )}
            <button
              type="button"
              onClick={() => void refreshRuns()}
              className="inline-flex items-center gap-1.5 rounded-xl border border-subtle bg-canvas px-3 py-2 text-xs font-medium text-ink-secondary transition hover:border-strong hover:text-ink"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${loadingRuns ? "animate-spin" : ""}`} />
              Refresh
            </button>
            <button
              type="button"
              disabled={
                triggering ||
                loadingRepoSizes ||
                chunkSizes.length === 0 ||
                (repoChunkSizes !== null &&
                  !chunkSizes.every((size) => repoChunkSizes.includes(size)))
              }
              onClick={() => void handleTriggerRun()}
              className="inline-flex items-center gap-2 rounded-xl border border-sage bg-sage px-4 py-2 text-sm font-semibold text-canvas transition hover:opacity-90 disabled:cursor-not-allowed disabled:opacity-50"
            >
              {triggering ? (
                <Loader2 className="h-4 w-4 animate-spin" />
              ) : (
                <Play className="h-4 w-4 fill-current" />
              )}
              Run Benchmark
            </button>
          </div>
        </div>

        <div className="mt-4 grid gap-4 border-t border-subtle pt-4 md:grid-cols-12">
          <div className="md:col-span-3">
            <label
              htmlFor="eval-repo-select"
              className="mb-1.5 block text-[11px] font-semibold uppercase tracking-wider text-ink-muted"
            >
              Target Corpus
            </label>
            <select
              id="eval-repo-select"
              value={targetRepoId}
              onChange={(event) => handleTargetRepoChange(event.target.value)}
              className="w-full rounded-xl border border-subtle bg-canvas px-3 py-1.5 text-xs text-ink outline-none transition focus:border-sage"
            >
              <option value="">Default eval corpus (40 Q&amp;A)</option>
              {readyRepos.map((repo) => (
                <option key={repo.id} value={repo.id}>
                  {repo.name}
                </option>
              ))}
            </select>
          </div>

          <div className="md:col-span-3">
            <span className="mb-1.5 block text-[11px] font-semibold uppercase tracking-wider text-ink-muted">
              Chunk Sizes
            </span>
            <div className="flex flex-wrap gap-1.5">
              {chunkSizeOptions.map((size) => {
                const isIndexed =
                  repoChunkSizes === null || repoChunkSizes.includes(size);
                const isChecked = isIndexed && chunkSizes.includes(size);
                return (
                  <label
                    key={size}
                    className={`inline-flex items-center gap-1.5 rounded-lg border px-2 py-1 font-mono text-[11px] transition ${
                      !isIndexed
                        ? "cursor-not-allowed border-subtle bg-surface text-ink-muted opacity-55"
                        : isChecked
                          ? "cursor-pointer border-sage bg-sage-soft text-sage"
                          : "cursor-pointer border-subtle bg-canvas text-ink-secondary hover:border-strong"
                    }`}
                    title={
                      !isIndexed
                        ? `Chunk size ${size} is not indexed for this repository`
                        : undefined
                    }
                  >
                    <input
                      type="checkbox"
                      checked={isChecked}
                      disabled={!isIndexed || loadingRepoSizes}
                      onChange={() => toggleChunkSize(size)}
                      style={{ accentColor: "var(--accent-primary)" }}
                    />
                    {size}
                  </label>
                );
              })}
            </div>
            {targetRepoId && (
              <p className="mt-1 font-mono text-[10px] text-ink-muted">
                {loadingRepoSizes
                  ? "Loading indexed sizes…"
                  : repoSizesError
                    ? repoSizesError
                    : repoChunkSizes && repoChunkSizes.length > 0
                      ? `Indexed: ${repoChunkSizes.join(", ")}`
                      : "No indexed chunk sizes"}
              </p>
            )}
          </div>

          <div className="md:col-span-3">
            <span className="mb-1.5 block text-[11px] font-semibold uppercase tracking-wider text-ink-muted">
              Strategies
            </span>
            <div className="flex flex-wrap gap-1.5">
              {STRATEGY_OPTIONS.map((strategy) => (
                <label
                  key={strategy}
                  className={`inline-flex cursor-pointer items-center gap-1.5 rounded-lg border px-2 py-1 font-mono text-[11px] transition ${
                    strategies.includes(strategy)
                      ? "border-sage bg-sage-soft text-sage"
                      : "border-subtle bg-canvas text-ink-secondary hover:border-strong"
                  }`}
                >
                  <input
                    type="checkbox"
                    checked={strategies.includes(strategy)}
                    onChange={() => toggleStrategy(strategy)}
                    style={{ accentColor: "var(--accent-primary)" }}
                  />
                  {strategy}
                </label>
              ))}
            </div>
          </div>

          <div className="grid grid-cols-3 gap-2 md:col-span-3">
            <div>
              <label
                htmlFor="eval-judge-select"
                className="mb-1.5 block text-[11px] font-semibold uppercase tracking-wider text-ink-muted"
              >
                Judge
              </label>
              <select
                id="eval-judge-select"
                value={judgeMode}
                onChange={(event) => setJudgeMode(event.target.value as JudgeMode)}
                className="w-full rounded-lg border border-subtle bg-canvas px-2 py-1.5 font-mono text-[11px] text-ink outline-none transition focus:border-sage"
              >
                <option value="deterministic">determ.</option>
                <option value="llm">llm</option>
              </select>
            </div>
            <div>
              <label
                htmlFor="eval-top-k"
                className="mb-1.5 block text-[11px] font-semibold uppercase tracking-wider text-ink-muted"
              >
                Top-K
              </label>
              <input
                id="eval-top-k"
                type="number"
                min={10}
                max={50}
                value={topK}
                onChange={(event) =>
                  setTopK(Math.max(10, Math.min(50, Number(event.target.value) || 10)))
                }
                className="w-full rounded-lg border border-subtle bg-canvas px-2 py-1.5 font-mono text-[11px] text-ink outline-none transition focus:border-sage"
              />
            </div>
            <div>
              <label
                htmlFor="eval-rrf-k"
                className="mb-1.5 block text-[11px] font-semibold uppercase tracking-wider text-ink-muted"
              >
                RRF k
              </label>
              <input
                id="eval-rrf-k"
                type="number"
                min={0}
                value={rrfK}
                onChange={(event) =>
                  setRrfK(Math.max(0, Number(event.target.value) || 0))
                }
                className="w-full rounded-lg border border-subtle bg-canvas px-2 py-1.5 font-mono text-[11px] text-ink outline-none transition focus:border-sage"
              />
            </div>
          </div>
        </div>

        {error && (
          <div className="mt-4 flex items-center gap-2 rounded-xl border border-terracotta bg-terracotta-soft px-3 py-2 text-xs text-terracotta">
            <AlertCircle className="h-4 w-4 shrink-0" />
            <span>{error}</span>
          </div>
        )}
      </section>

      <div className="grid gap-6 lg:grid-cols-12">
        {/* Run History Sidebar */}
        <aside className="overflow-hidden rounded-2xl border border-subtle bg-elevated shadow-sm lg:col-span-3">
          <header className="flex items-center justify-between border-b border-subtle bg-surface px-4 py-2.5">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-ink">
              Run History
            </h3>
            {hasActiveRuns && (
              <span className="inline-flex items-center gap-1 font-mono text-[10px] text-vector">
                <Loader2 className="h-3 w-3 animate-spin" />
                polling
              </span>
            )}
          </header>

          {runs.length === 0 ? (
            <div className="px-4 py-8 text-center text-xs text-ink-muted">
              {loadingRuns ? "Loading runs…" : "No evaluation runs yet."}
            </div>
          ) : (
            <ul className="divide-y divide-subtle">
              {runs.map((run) => {
                const isSelected = run.run_id === selectedRunId;
                const badgeClass =
                  STATUS_BADGE[run.status] ??
                  "border-subtle bg-surface text-ink-secondary";
                const isActive =
                  run.status === "pending" || run.status === "running";

                return (
                  <li key={run.run_id}>
                    <button
                      type="button"
                      onClick={() => setSelectedRunId(run.run_id)}
                      className={`w-full px-4 py-3 text-left transition ${
                        isSelected
                          ? "bg-sage-soft ring-1 ring-inset ring-sage"
                          : "hover:bg-surface"
                      }`}
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span className="font-mono text-xs font-medium text-ink">
                          {run.run_id.slice(0, 8)}
                        </span>
                        <span
                          className={`inline-flex items-center gap-1 rounded-full border px-2 py-0.5 font-mono text-[10px] ${badgeClass}`}
                        >
                          {isActive && <Loader2 className="h-2.5 w-2.5 animate-spin" />}
                          {run.status}
                        </span>
                      </div>
                      <div className="mt-1 truncate text-[11px] text-ink-secondary">
                        {run.dataset_name} · {run.judge_mode}
                      </div>
                      <div className="mt-0.5 font-mono text-[10px] text-ink-muted">
                        {new Date(run.created_at).toLocaleString()}
                      </div>
                    </button>
                  </li>
                );
              })}
            </ul>
          )}
        </aside>

        {/* Matrix + Charts */}
        <div className="space-y-6 lg:col-span-9">
          {!selectedRun ? (
            <div className="rounded-2xl border border-subtle bg-surface px-6 py-16 text-center text-sm text-ink-muted">
              Trigger a benchmark run to compare retrieval strategies and chunk sizes.
            </div>
          ) : selectedRun.status === "pending" || selectedRun.status === "running" ? (
            <div className="flex flex-col items-center justify-center gap-3 rounded-2xl border border-vector bg-vector-soft px-6 py-16 text-center">
              <Loader2 className="h-6 w-6 animate-spin text-vector" />
              <p className="text-sm font-medium text-ink">
                Benchmark run {selectedRun.run_id.slice(0, 8)} is {selectedRun.status}…
              </p>
              <p className="text-xs text-ink-secondary">
                Automatically polling for completion every 2 seconds.
              </p>
            </div>
          ) : selectedRun.status === "failed" ? (
            <div className="rounded-2xl border border-terracotta bg-terracotta-soft p-5">
              <div className="flex items-center gap-2 text-sm font-semibold text-terracotta">
                <AlertCircle className="h-4 w-4 text-terracotta" />
                Benchmark run failed
              </div>
              <p className="mt-2 font-mono text-xs text-ink-secondary">
                {selectedRun.error_message || "Unknown error"}
              </p>
            </div>
          ) : (
            <>
              {/* Matrix Table */}
              <section className="overflow-hidden rounded-2xl border border-subtle bg-elevated shadow-sm">
                <header className="flex flex-wrap items-center justify-between gap-2 border-b border-subtle bg-surface px-5 py-3">
                  <div>
                    <h3 className="text-sm font-semibold text-ink">
                      Benchmark Matrix —{" "}
                      <span className="font-mono text-sage">
                        {selectedRun.run_id.slice(0, 8)}
                      </span>
                    </h3>
                    <p className="font-mono text-[11px] text-ink-muted">
                      {selectedRun.dataset_name} · judge: {selectedRun.judge_mode}
                      {metadata?.query_count !== undefined &&
                        ` · ${String(metadata.query_count)} queries`}
                      {typeof metadata?.embedding_model === "string" &&
                        ` · ${metadata.embedding_model}`}
                    </p>
                  </div>
                  <span className="rounded-full border border-sage bg-sage-soft px-2.5 py-0.5 font-mono text-[11px] text-sage">
                    {summaryRows.length} rows
                  </span>
                </header>

                <div className="overflow-x-auto">
                  <table
                    data-testid="eval-matrix-table"
                    className="w-full border-collapse text-left text-xs"
                  >
                    <thead>
                      <tr className="border-b border-subtle bg-canvas font-mono text-[11px] uppercase tracking-wider text-ink-muted">
                        <th className="px-4 py-2.5 font-medium">Chunk Size</th>
                        <th className="px-4 py-2.5 font-medium">Strategy</th>
                        <th className="px-4 py-2.5 text-right font-medium">Recall@5</th>
                        <th className="px-4 py-2.5 text-right font-medium">Recall@10</th>
                        <th className="px-4 py-2.5 text-right font-medium">MRR@10</th>
                        <th className="px-4 py-2.5 text-right font-medium">p50 Latency</th>
                        <th className="px-4 py-2.5 text-right font-medium">p95 Latency</th>
                        <th className="px-4 py-2.5 text-right font-medium">Hallucination Rate</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-subtle">
                      {summaryRows.map((row) => {
                        const stratBadge =
                          STRATEGY_BADGE[row.strategy] ??
                          "border-subtle bg-surface text-ink-secondary";
                        return (
                          <tr
                            key={`${row.chunk_size}-${row.strategy}`}
                            data-testid={`eval-row-${row.chunk_size}-${row.strategy}`}
                            className="transition-colors hover:bg-surface"
                          >
                            <td className="px-4 py-2.5 font-mono tabular-nums text-ink">
                              {row.chunk_size}
                            </td>
                            <td className="px-4 py-2.5">
                              <span
                                className={`rounded-md border px-2 py-0.5 font-mono text-[11px] font-medium ${stratBadge}`}
                              >
                                {row.strategy}
                              </span>
                            </td>
                            <td className="px-4 py-2.5 text-right font-mono tabular-nums text-ink">
                              {formatPercent(row.recall_at_5)}
                            </td>
                            <td className="px-4 py-2.5 text-right font-mono tabular-nums text-ink">
                              {formatPercent(row.recall_at_10)}
                            </td>
                            <td className="px-4 py-2.5 text-right font-mono tabular-nums font-medium text-sage">
                              {row.mrr_at_10.toFixed(4)}
                            </td>
                            <td className="px-4 py-2.5 text-right font-mono tabular-nums text-ink-secondary">
                              {row.latency_p50_ms.toFixed(1)} ms
                            </td>
                            <td className="px-4 py-2.5 text-right font-mono tabular-nums text-ink-secondary">
                              {row.latency_p95_ms.toFixed(1)} ms
                            </td>
                            <td className="px-4 py-2.5 text-right font-mono tabular-nums text-warm">
                              {formatPercent(row.hallucination_rate)}
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              </section>

              {/* Charts */}
              <EvalCharts rows={summaryRows} />

              {/* Collapsible Per-Query Inspector */}
              {perQueryResults.length > 0 && (
                <section className="overflow-hidden rounded-2xl border border-subtle bg-elevated shadow-sm">
                  <button
                    type="button"
                    onClick={() => setShowPerQuery((prev) => !prev)}
                    aria-expanded={showPerQuery}
                    className="flex w-full items-center justify-between bg-surface px-5 py-3 text-left text-xs font-semibold uppercase tracking-wider text-ink transition hover:bg-muted"
                  >
                    <span>Per-Query Results ({perQueryResults.length})</span>
                    {showPerQuery ? (
                      <ChevronDown className="h-4 w-4 text-ink-muted" />
                    ) : (
                      <ChevronRight className="h-4 w-4 text-ink-muted" />
                    )}
                  </button>

                  {showPerQuery && (
                    <div className="border-t border-subtle">
                      {/* Filter Toolbar */}
                      <div className="flex flex-wrap items-center gap-2 border-b border-subtle bg-canvas px-4 py-3">
                        <div className="relative min-w-[200px] flex-1">
                          <Search
                            className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-ink-muted"
                            aria-hidden="true"
                          />
                          <input
                            type="search"
                            value={querySearch}
                            onChange={(event) => setQuerySearch(event.target.value)}
                            placeholder="Filter queries"
                            aria-label="Filter queries"
                            className="w-full rounded-lg border border-subtle bg-elevated py-1.5 pl-8 pr-3 text-xs text-ink placeholder:text-ink-muted outline-none transition focus:border-sage"
                          />
                        </div>

                        <select
                          value={categoryFilter}
                          onChange={(event) => setCategoryFilter(event.target.value)}
                          aria-label="Filter by category"
                          className="rounded-lg border border-subtle bg-elevated px-2.5 py-1.5 text-xs text-ink outline-none transition focus:border-sage"
                        >
                          <option value="all">All categories</option>
                          {availableCategories.map((category) => (
                            <option key={category} value={category}>
                              {category}
                            </option>
                          ))}
                        </select>

                        <select
                          value={strategyFilter}
                          onChange={(event) => setStrategyFilter(event.target.value)}
                          aria-label="Filter by strategy"
                          className="rounded-lg border border-subtle bg-elevated px-2.5 py-1.5 font-mono text-xs text-ink outline-none transition focus:border-sage"
                        >
                          <option value="all">All strategies</option>
                          {availableStrategies.map((strategy) => (
                            <option key={strategy} value={strategy}>
                              {strategy}
                            </option>
                          ))}
                        </select>

                        <button
                          type="button"
                          onClick={clearPerQueryFilters}
                          disabled={!hasActivePerQueryFilters}
                          className="inline-flex items-center gap-1 rounded-lg border border-subtle bg-surface px-2.5 py-1.5 text-xs font-medium text-ink-secondary transition hover:border-strong hover:text-ink disabled:cursor-not-allowed disabled:opacity-45"
                        >
                          <X className="h-3 w-3" />
                          Clear filters
                        </button>

                        <span className="ml-auto font-mono text-[11px] tabular-nums text-ink-muted">
                          Showing {filteredPerQueryResults.length} of {perQueryResults.length}
                        </span>
                      </div>

                      {filteredPerQueryResults.length === 0 ? (
                        <div className="bg-elevated px-6 py-10 text-center text-xs text-ink-muted">
                          No queries match the current filters
                        </div>
                      ) : (
                        <div className="max-h-96 overflow-auto">
                          <table className="w-full border-collapse text-left text-xs">
                            <thead>
                              <tr className="sticky top-0 border-b border-subtle bg-surface font-mono text-[10px] uppercase tracking-wider text-ink-muted">
                                <th className="px-4 py-2 font-medium">Query</th>
                                <th className="px-3 py-2 font-medium">Config</th>
                                <th className="px-3 py-2 text-right font-medium">R@5</th>
                                <th className="px-3 py-2 text-right font-medium">MRR@10</th>
                                <th className="px-3 py-2 text-right font-medium">Latency</th>
                                <th className="px-3 py-2 text-right font-medium">Halluc.</th>
                              </tr>
                            </thead>
                            <tbody className="divide-y divide-subtle">
                              {filteredPerQueryResults.map((item, idx) => {
                                const stratBadge =
                                  STRATEGY_BADGE[item.strategy] ??
                                  "border-subtle bg-surface text-ink-secondary";
                                return (
                                  <tr
                                    key={`${item.query_id}-${item.chunk_size}-${item.strategy}-${idx}`}
                                    className="transition-colors hover:bg-surface"
                                  >
                                    <td className="max-w-md px-4 py-2 text-ink">
                                      <div className="truncate" title={item.question}>
                                        {item.question}
                                      </div>
                                      <div className="mt-0.5 flex flex-wrap items-center gap-1.5 font-mono text-[10px] text-ink-muted">
                                        <span>{item.query_id}</span>
                                        {item.category && (
                                          <span className="rounded border border-subtle bg-surface px-1.5 py-0.5 text-[10px] text-ink-secondary">
                                            {item.category}
                                          </span>
                                        )}
                                        <span>
                                          · hits: [{item.hit_ranks.join(", ") || "none"}]
                                        </span>
                                      </div>
                                    </td>
                                    <td className="px-3 py-2">
                                      <div className="flex flex-wrap items-center gap-1.5 font-mono text-[11px] text-ink-secondary">
                                        <span>{item.chunk_size}</span>
                                        <span
                                          className={`rounded border px-1.5 py-0.5 text-[10px] ${stratBadge}`}
                                        >
                                          {item.strategy}
                                        </span>
                                      </div>
                                    </td>
                                    <td className="px-3 py-2 text-right font-mono tabular-nums text-ink">
                                      {formatPercent(item.recall_at_5)}
                                    </td>
                                    <td className="px-3 py-2 text-right font-mono tabular-nums font-medium text-sage">
                                      {item.mrr_at_10.toFixed(3)}
                                    </td>
                                    <td className="px-3 py-2 text-right font-mono tabular-nums text-ink-secondary">
                                      {item.retrieval_ms.toFixed(1)} ms
                                    </td>
                                    <td className="px-3 py-2 text-right font-mono tabular-nums text-warm">
                                      {formatPercent(item.hallucination_rate)}
                                    </td>
                                  </tr>
                                );
                              })}
                            </tbody>
                          </table>
                        </div>
                      )}
                    </div>
                  )}
                </section>
              )}
            </>
          )}
        </div>
      </div>
    </div>
  );
}
