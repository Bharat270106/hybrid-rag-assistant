import { useCallback, useEffect, useMemo, useState } from "react";
import {
  AlertCircle,
  BarChart3,
  ChevronDown,
  ChevronRight,
  Loader2,
  Play,
  RefreshCw,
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
}

const CHUNK_SIZE_OPTIONS = [256, 512, 1024];
const STRATEGY_OPTIONS: RetrievalStrategy[] = ["bm25", "vector", "hybrid_rrf"];

const STATUS_BADGE: Record<string, string> = {
  completed: "border-emerald-500/40 bg-emerald-500/10 text-emerald-300",
  running: "border-sky-500/40 bg-sky-500/10 text-sky-300",
  pending: "border-amber-500/40 bg-amber-500/10 text-amber-300",
  failed: "border-rose-500/40 bg-rose-500/10 text-rose-300",
};

const STRATEGY_BADGE: Record<string, string> = {
  bm25: "border-amber-500/30 bg-amber-500/10 text-amber-300",
  vector: "border-sky-500/30 bg-sky-500/10 text-sky-300",
  hybrid_rrf: "border-emerald-500/30 bg-emerald-500/10 text-emerald-300",
};

function formatPercent(value: number): string {
  return `${(value * 100).toFixed(1)}%`;
}

export default function EvalBenchmarksPage({ repos }: EvalBenchmarksPageProps) {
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

  return (
    <div className="space-y-6">
      {/* Trigger Benchmark Bar */}
      <section className="rounded-xl border border-slate-800 bg-slate-900/80 p-5 shadow-lg shadow-black/20">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div className="space-y-1">
            <h2 className="flex items-center gap-2 text-sm font-semibold text-slate-100">
              <BarChart3 className="h-4 w-4 text-emerald-400" />
              Evaluation Benchmark Suite
            </h2>
            <p className="text-xs text-slate-400">
              Runs the 3×3 chunk size × retrieval strategy matrix and records Recall@5, Recall@10,
              MRR@10, p50/p95 latency, and hallucination rate.
            </p>
          </div>

          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => void refreshRuns()}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-slate-300 transition hover:border-slate-600 hover:text-slate-100"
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
              className="inline-flex items-center gap-2 rounded-lg bg-emerald-500 px-4 py-2 text-sm font-semibold text-slate-950 transition hover:bg-emerald-400 disabled:opacity-50"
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

        <div className="mt-4 grid gap-4 border-t border-slate-800 pt-4 md:grid-cols-12">
          <div className="md:col-span-3">
            <label
              htmlFor="eval-repo-select"
              className="mb-1.5 block text-[11px] font-semibold uppercase tracking-wider text-slate-400"
            >
              Target Corpus
            </label>
            <select
              id="eval-repo-select"
              value={targetRepoId}
              onChange={(event) => handleTargetRepoChange(event.target.value)}
              className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-xs text-slate-100 outline-none focus:border-emerald-500"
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
            <span className="mb-1.5 block text-[11px] font-semibold uppercase tracking-wider text-slate-400">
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
                    className={`inline-flex items-center gap-1.5 rounded border px-2 py-1 font-mono text-[11px] transition ${
                      !isIndexed
                        ? "cursor-not-allowed border-slate-800 bg-slate-950/50 text-slate-600 opacity-60"
                        : isChecked
                          ? "cursor-pointer border-emerald-500/40 bg-emerald-500/10 text-emerald-300"
                          : "cursor-pointer border-slate-700 bg-slate-950 text-slate-400"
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
                      className="accent-emerald-500"
                    />
                    {size}
                  </label>
                );
              })}
            </div>
            {targetRepoId && (
              <p className="mt-1 font-mono text-[10px] text-slate-500">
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
            <span className="mb-1.5 block text-[11px] font-semibold uppercase tracking-wider text-slate-400">
              Strategies
            </span>
            <div className="flex flex-wrap gap-1.5">
              {STRATEGY_OPTIONS.map((strategy) => (
                <label
                  key={strategy}
                  className={`inline-flex cursor-pointer items-center gap-1.5 rounded border px-2 py-1 font-mono text-[11px] transition ${
                    strategies.includes(strategy)
                      ? "border-emerald-500/40 bg-emerald-500/10 text-emerald-300"
                      : "border-slate-700 bg-slate-950 text-slate-400"
                  }`}
                >
                  <input
                    type="checkbox"
                    checked={strategies.includes(strategy)}
                    onChange={() => toggleStrategy(strategy)}
                    className="accent-emerald-500"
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
                className="mb-1.5 block text-[11px] font-semibold uppercase tracking-wider text-slate-400"
              >
                Judge
              </label>
              <select
                id="eval-judge-select"
                value={judgeMode}
                onChange={(event) => setJudgeMode(event.target.value as JudgeMode)}
                className="w-full rounded border border-slate-700 bg-slate-950 px-2 py-1.5 font-mono text-[11px] text-slate-200 outline-none focus:border-emerald-500"
              >
                <option value="deterministic">determ.</option>
                <option value="llm">llm</option>
              </select>
            </div>
            <div>
              <label
                htmlFor="eval-top-k"
                className="mb-1.5 block text-[11px] font-semibold uppercase tracking-wider text-slate-400"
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
                className="w-full rounded border border-slate-700 bg-slate-950 px-2 py-1.5 font-mono text-[11px] text-slate-200 outline-none focus:border-emerald-500"
              />
            </div>
            <div>
              <label
                htmlFor="eval-rrf-k"
                className="mb-1.5 block text-[11px] font-semibold uppercase tracking-wider text-slate-400"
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
                className="w-full rounded border border-slate-700 bg-slate-950 px-2 py-1.5 font-mono text-[11px] text-slate-200 outline-none focus:border-emerald-500"
              />
            </div>
          </div>
        </div>

        {error && (
          <div className="mt-4 flex items-center gap-2 rounded-lg border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs text-rose-300">
            <AlertCircle className="h-4 w-4 shrink-0" />
            <span>{error}</span>
          </div>
        )}
      </section>

      <div className="grid gap-6 lg:grid-cols-12">
        {/* Run History Sidebar */}
        <aside className="overflow-hidden rounded-xl border border-slate-800 bg-slate-900/80 lg:col-span-3">
          <header className="flex items-center justify-between border-b border-slate-800 bg-slate-900 px-4 py-2.5">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-300">
              Run History
            </h3>
            {hasActiveRuns && (
              <span className="inline-flex items-center gap-1 font-mono text-[10px] text-sky-300">
                <Loader2 className="h-3 w-3 animate-spin" />
                polling
              </span>
            )}
          </header>

          {runs.length === 0 ? (
            <div className="px-4 py-8 text-center text-xs text-slate-500">
              {loadingRuns ? "Loading runs…" : "No evaluation runs yet."}
            </div>
          ) : (
            <ul className="divide-y divide-slate-800/80">
              {runs.map((run) => {
                const isSelected = run.run_id === selectedRunId;
                const badgeClass =
                  STATUS_BADGE[run.status] ??
                  "border-slate-700 bg-slate-800 text-slate-300";
                const isActive =
                  run.status === "pending" || run.status === "running";

                return (
                  <li key={run.run_id}>
                    <button
                      type="button"
                      onClick={() => setSelectedRunId(run.run_id)}
                      className={`w-full px-4 py-3 text-left transition ${
                        isSelected
                          ? "bg-emerald-500/10 ring-1 ring-inset ring-emerald-500/30"
                          : "hover:bg-slate-800/50"
                      }`}
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span className="font-mono text-xs font-medium text-slate-100">
                          {run.run_id.slice(0, 8)}
                        </span>
                        <span
                          className={`inline-flex items-center gap-1 rounded-full border px-2 py-0.5 font-mono text-[10px] ${badgeClass}`}
                        >
                          {isActive && <Loader2 className="h-2.5 w-2.5 animate-spin" />}
                          {run.status}
                        </span>
                      </div>
                      <div className="mt-1 truncate text-[11px] text-slate-400">
                        {run.dataset_name} · {run.judge_mode}
                      </div>
                      <div className="mt-0.5 font-mono text-[10px] text-slate-600">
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
            <div className="rounded-xl border border-slate-800 bg-slate-900/60 px-6 py-16 text-center text-sm text-slate-500">
              Trigger a benchmark run to compare retrieval strategies and chunk sizes.
            </div>
          ) : selectedRun.status === "pending" || selectedRun.status === "running" ? (
            <div className="flex flex-col items-center justify-center gap-3 rounded-xl border border-sky-500/30 bg-sky-500/5 px-6 py-16 text-center">
              <Loader2 className="h-6 w-6 animate-spin text-sky-400" />
              <p className="text-sm font-medium text-sky-200">
                Benchmark run {selectedRun.run_id.slice(0, 8)} is {selectedRun.status}…
              </p>
              <p className="text-xs text-slate-400">
                Automatically polling for completion every 2 seconds.
              </p>
            </div>
          ) : selectedRun.status === "failed" ? (
            <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 p-5">
              <div className="flex items-center gap-2 text-sm font-semibold text-rose-200">
                <AlertCircle className="h-4 w-4 text-rose-400" />
                Benchmark run failed
              </div>
              <p className="mt-2 font-mono text-xs text-rose-300">
                {selectedRun.error_message || "Unknown error"}
              </p>
            </div>
          ) : (
            <>
              {/* Matrix Table */}
              <section className="overflow-hidden rounded-xl border border-slate-800 bg-slate-900/80 shadow-lg shadow-black/20">
                <header className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 bg-slate-900 px-5 py-3">
                  <div>
                    <h3 className="text-sm font-semibold text-slate-100">
                      Benchmark Matrix —{" "}
                      <span className="font-mono text-emerald-300">
                        {selectedRun.run_id.slice(0, 8)}
                      </span>
                    </h3>
                    <p className="font-mono text-[11px] text-slate-400">
                      {selectedRun.dataset_name} · judge: {selectedRun.judge_mode}
                      {metadata?.query_count !== undefined &&
                        ` · ${String(metadata.query_count)} queries`}
                      {typeof metadata?.embedding_model === "string" &&
                        ` · ${metadata.embedding_model}`}
                    </p>
                  </div>
                  <span className="rounded-full border border-emerald-500/40 bg-emerald-500/10 px-2.5 py-0.5 font-mono text-[11px] text-emerald-300">
                    {summaryRows.length} rows
                  </span>
                </header>

                <div className="overflow-x-auto">
                  <table
                    data-testid="eval-matrix-table"
                    className="w-full border-collapse text-left text-xs"
                  >
                    <thead>
                      <tr className="border-b border-slate-800 bg-slate-950/60 font-mono text-[11px] uppercase tracking-wider text-slate-400">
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
                    <tbody className="divide-y divide-slate-800/80">
                      {summaryRows.map((row) => {
                        const stratBadge =
                          STRATEGY_BADGE[row.strategy] ??
                          "border-slate-700 bg-slate-800 text-slate-300";
                        return (
                          <tr
                            key={`${row.chunk_size}-${row.strategy}`}
                            data-testid={`eval-row-${row.chunk_size}-${row.strategy}`}
                            className="hover:bg-slate-800/40"
                          >
                            <td className="px-4 py-2.5 font-mono tabular-nums text-slate-200">
                              {row.chunk_size}
                            </td>
                            <td className="px-4 py-2.5">
                              <span
                                className={`rounded border px-2 py-0.5 font-mono text-[11px] font-medium ${stratBadge}`}
                              >
                                {row.strategy}
                              </span>
                            </td>
                            <td className="px-4 py-2.5 text-right font-mono tabular-nums text-slate-100">
                              {formatPercent(row.recall_at_5)}
                            </td>
                            <td className="px-4 py-2.5 text-right font-mono tabular-nums text-slate-100">
                              {formatPercent(row.recall_at_10)}
                            </td>
                            <td className="px-4 py-2.5 text-right font-mono tabular-nums text-emerald-300">
                              {row.mrr_at_10.toFixed(4)}
                            </td>
                            <td className="px-4 py-2.5 text-right font-mono tabular-nums text-slate-300">
                              {row.latency_p50_ms.toFixed(1)} ms
                            </td>
                            <td className="px-4 py-2.5 text-right font-mono tabular-nums text-slate-300">
                              {row.latency_p95_ms.toFixed(1)} ms
                            </td>
                            <td className="px-4 py-2.5 text-right font-mono tabular-nums text-amber-300">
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
                <section className="overflow-hidden rounded-xl border border-slate-800 bg-slate-900/80">
                  <button
                    type="button"
                    onClick={() => setShowPerQuery((prev) => !prev)}
                    className="flex w-full items-center justify-between px-5 py-3 text-left text-xs font-semibold uppercase tracking-wider text-slate-300 transition hover:bg-slate-800/50"
                  >
                    <span>Per-Query Results ({perQueryResults.length})</span>
                    {showPerQuery ? (
                      <ChevronDown className="h-4 w-4 text-slate-400" />
                    ) : (
                      <ChevronRight className="h-4 w-4 text-slate-400" />
                    )}
                  </button>
                  {showPerQuery && (
                    <div className="max-h-96 overflow-auto border-t border-slate-800">
                      <table className="w-full border-collapse text-left text-xs">
                        <thead>
                          <tr className="sticky top-0 border-b border-slate-800 bg-slate-950 font-mono text-[10px] uppercase tracking-wider text-slate-400">
                            <th className="px-4 py-2">Query</th>
                            <th className="px-3 py-2">Config</th>
                            <th className="px-3 py-2 text-right">R@5</th>
                            <th className="px-3 py-2 text-right">MRR@10</th>
                            <th className="px-3 py-2 text-right">Latency</th>
                            <th className="px-3 py-2 text-right">Halluc.</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-slate-800/70">
                          {perQueryResults.map((item, idx) => (
                            <tr
                              key={`${item.query_id}-${item.chunk_size}-${item.strategy}-${idx}`}
                              className="hover:bg-slate-800/30"
                            >
                              <td className="max-w-md px-4 py-2 text-slate-200">
                                <div className="truncate" title={item.question}>
                                  {item.question}
                                </div>
                                <div className="font-mono text-[10px] text-slate-500">
                                  {item.query_id} · hits: [{item.hit_ranks.join(", ") || "none"}]
                                </div>
                              </td>
                              <td className="px-3 py-2 font-mono text-[11px] text-slate-400">
                                {item.chunk_size} / {item.strategy}
                              </td>
                              <td className="px-3 py-2 text-right font-mono tabular-nums">
                                {formatPercent(item.recall_at_5)}
                              </td>
                              <td className="px-3 py-2 text-right font-mono tabular-nums text-emerald-300">
                                {item.mrr_at_10.toFixed(3)}
                              </td>
                              <td className="px-3 py-2 text-right font-mono tabular-nums text-slate-300">
                                {item.retrieval_ms.toFixed(1)} ms
                              </td>
                              <td className="px-3 py-2 text-right font-mono tabular-nums text-amber-300">
                                {formatPercent(item.hallucination_rate)}
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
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
