import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  Clock,
  FileCode2,
  Loader2,
  Send,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
} from "lucide-react";
import {
  fetchRepoFile,
  getRepo,
  runQuery,
  type FileContentResponse,
  type JudgeMode,
  type QueryResponse,
  type RepositoryDetail,
  type RepositorySummary,
  type RetrievalStrategy,
  type RetrievedChunk,
} from "../api/client";
import ScoreBreakdownTable, { chunkCitationKey } from "../components/ScoreBreakdownTable";
import SourceViewer from "../components/SourceViewer";
import type { PendingAskPrompt } from "../App";

interface AskInspectPageProps {
  repos: RepositorySummary[];
  selectedRepoId: string;
  onSelectRepoId: (repoId: string) => void;
  onNavigateToRepos: () => void;
  strategy?: RetrievalStrategy;
  onSelectStrategy?: (strategy: RetrievalStrategy) => void;
  pendingPrompt?: PendingAskPrompt | null;
  onConsumePendingPrompt?: (id: number) => void;
}

interface QueryExecutionContext {
  repoId: string;
  query: string;
  chunkSize: number;
  topK: number;
  rrfK: number;
  judgeMode: JudgeMode;
}

interface DisplayedResult {
  response: QueryResponse;
  strategy: RetrievalStrategy;
  ctx: QueryExecutionContext;
}

interface CachedStrategyResult {
  response: QueryResponse;
  rrfK: number;
}

const DEFAULT_CHUNK_SIZES = [256, 512, 1024];

const STRATEGY_OPTIONS: {
  value: RetrievalStrategy;
  label: string;
  compareLabel: string;
  hint: string;
}[] = [
  {
    value: "hybrid_rrf",
    label: "hybrid_rrf",
    compareLabel: "Hybrid RRF",
    hint: "BM25 + Vector via RRF",
  },
  {
    value: "bm25",
    label: "bm25",
    compareLabel: "BM25",
    hint: "Lexical keyword search",
  },
  {
    value: "vector",
    label: "vector",
    compareLabel: "Vector",
    hint: "Semantic embeddings",
  },
];

const TASKFLOW_STARTER_PROMPTS = [
  "How does token verification and expiry work?",
  "Trace how tasks are created and persisted",
  "Explain the API error handling and status codes",
];

const GENERAL_STARTER_PROMPTS = [
  "Explain the architecture and main entry points",
  "How are configuration and error handling structured?",
  "List the key API endpoints or exported functions",
];

const CITATION_REGEX = /\[([^[\]\n:]+?):L(\d+)(?:-L(\d+))?\]/g;

type AnswerSegment =
  | { kind: "text"; value: string }
  | { kind: "citation"; raw: string; filePath: string; startLine: number; endLine: number };

function parseAnswerWithCitations(answer: string): AnswerSegment[] {
  const segments: AnswerSegment[] = [];
  let lastIndex = 0;
  CITATION_REGEX.lastIndex = 0;

  let match: RegExpExecArray | null;
  while ((match = CITATION_REGEX.exec(answer)) !== null) {
    if (match.index > lastIndex) {
      segments.push({ kind: "text", value: answer.slice(lastIndex, match.index) });
    }
    const raw = match[0];
    const filePath = match[1].trim();
    const firstLine = Number.parseInt(match[2], 10);
    const secondLine = match[3] ? Number.parseInt(match[3], 10) : firstLine;
    segments.push({
      kind: "citation",
      raw,
      filePath,
      startLine: Math.min(firstLine, secondLine),
      endLine: Math.max(firstLine, secondLine),
    });
    lastIndex = match.index + raw.length;
  }

  if (lastIndex < answer.length) {
    segments.push({ kind: "text", value: answer.slice(lastIndex) });
  }
  return segments;
}

function buildStrategyCacheKey(ctx: QueryExecutionContext): string {
  return [
    ctx.repoId,
    ctx.query,
    ctx.chunkSize,
    ctx.topK,
    ctx.rrfK,
    ctx.judgeMode,
  ].join("\0");
}

function normalizePath(path: string): string {
  return path.replace(/^\.\//, "").trim();
}

function findMatchingChunk(
  citations: RetrievedChunk[],
  filePath: string,
  startLine: number,
  endLine: number
): RetrievedChunk | null {
  const target = normalizePath(filePath);
  const exact = citations.find(
    (chunk) =>
      normalizePath(chunk.file_path) === target &&
      chunk.start_line === startLine &&
      chunk.end_line === endLine
  );
  if (exact) return exact;

  return (
    citations.find(
      (chunk) =>
        normalizePath(chunk.file_path) === target &&
        chunk.start_line <= endLine &&
        chunk.end_line >= startLine
    ) ?? null
  );
}

function snippetPreview(content: string): string {
  const trimmed = content.trim();
  if (trimmed.length <= 240) return trimmed;
  return `${trimmed.slice(0, 240)}…`;
}

export default function AskInspectPage({
  repos,
  selectedRepoId,
  onSelectRepoId,
  onNavigateToRepos,
  strategy: controlledStrategy,
  onSelectStrategy,
  pendingPrompt,
  onConsumePendingPrompt,
}: AskInspectPageProps) {
  const readyRepos = useMemo(
    () => repos.filter((repo) => repo.status === "ready"),
    [repos]
  );

  const selectedRepo = useMemo(
    () => readyRepos.find((repo) => repo.id === selectedRepoId) ?? null,
    [readyRepos, selectedRepoId]
  );

  const starterPrompts = useMemo(() => {
    if (selectedRepo && /eval-corpus|taskflow/i.test(selectedRepo.name)) {
      return TASKFLOW_STARTER_PROMPTS;
    }
    return GENERAL_STARTER_PROMPTS;
  }, [selectedRepo]);

  const [repoDetail, setRepoDetail] = useState<RepositoryDetail | null>(null);
  const [localStrategy, setLocalStrategy] = useState<RetrievalStrategy>("hybrid_rrf");
  const strategy = controlledStrategy ?? localStrategy;
  const setStrategy = useCallback(
    (next: RetrievalStrategy) => {
      if (onSelectStrategy) {
        onSelectStrategy(next);
      } else {
        setLocalStrategy(next);
      }
    },
    [onSelectStrategy]
  );
  const [chunkSize, setChunkSize] = useState<number>(512);
  const [topK, setTopK] = useState<number>(5);
  const [rrfK, setRrfK] = useState<number>(60);
  const [judgeMode, setJudgeMode] = useState<JudgeMode>("deterministic");
  const [queryText, setQueryText] = useState("");
  const [queryLoading, setQueryLoading] = useState(false);
  const [loadingStrategy, setLoadingStrategy] = useState<RetrievalStrategy | null>(null);
  const [queryError, setQueryError] = useState<string | null>(null);
  const [displayedResult, setDisplayedResult] = useState<DisplayedResult | null>(null);
  const [cachedStrategies, setCachedStrategies] = useState<RetrievalStrategy[]>([]);

  const result = displayedResult?.response ?? null;
  const resultRrfK = displayedResult?.ctx.rrfK ?? 60;
  const lastSubmittedQuery = displayedResult?.ctx.query ?? "";
  const activeResultStrategy = displayedResult?.strategy ?? strategy;

  const [hoveredCitation, setHoveredCitation] = useState<{
    badgeId: string;
    chunk: RetrievedChunk;
  } | null>(null);

  const [drawerOpen, setDrawerOpen] = useState(false);
  const [viewerFile, setViewerFile] = useState<FileContentResponse | null>(null);
  const [viewerLoading, setViewerLoading] = useState(false);
  const [viewerError, setViewerError] = useState<string | null>(null);
  const [highlightStart, setHighlightStart] = useState<number | null>(null);
  const [highlightEnd, setHighlightEnd] = useState<number | null>(null);
  const [activeCitationKey, setActiveCitationKey] = useState<string | null>(null);

  const fileRequestSeqRef = useRef(0);
  const queryRequestSeqRef = useRef(0);
  const lastConsumedPromptIdRef = useRef<number | null>(null);
  const strategyCacheRef = useRef<Map<RetrievalStrategy, CachedStrategyResult>>(new Map());
  const strategyCacheKeyRef = useRef<string>("");
  const prevRepoIdRef = useRef<string>(selectedRepoId);

  const availableChunkSizes = useMemo(() => {
    if (repoDetail && repoDetail.id === selectedRepoId && repoDetail.chunk_sizes.length > 0) {
      return repoDetail.chunk_sizes;
    }
    return DEFAULT_CHUNK_SIZES;
  }, [repoDetail, selectedRepoId]);

  const closeDrawer = useCallback(() => {
    fileRequestSeqRef.current += 1;
    setDrawerOpen(false);
    setViewerFile(null);
    setViewerLoading(false);
    setViewerError(null);
    setHighlightStart(null);
    setHighlightEnd(null);
    setActiveCitationKey(null);
  }, []);

  const resetRepoSession = useCallback(() => {
    fileRequestSeqRef.current += 1;
    queryRequestSeqRef.current += 1;
    strategyCacheRef.current.clear();
    strategyCacheKeyRef.current = "";
    setCachedStrategies([]);
    setDisplayedResult(null);
    setQueryError(null);
    setQueryLoading(false);
    setLoadingStrategy(null);
    setHoveredCitation(null);
    setDrawerOpen(false);
    setViewerFile(null);
    setViewerError(null);
    setViewerLoading(false);
    setHighlightStart(null);
    setHighlightEnd(null);
    setActiveCitationKey(null);
  }, []);

  useEffect(() => {
    if (prevRepoIdRef.current !== selectedRepoId) {
      prevRepoIdRef.current = selectedRepoId;
      resetRepoSession();
    }
  }, [resetRepoSession, selectedRepoId]);

  useEffect(() => {
    if (!selectedRepoId) {
      setRepoDetail(null);
      return;
    }
    let cancelled = false;
    getRepo(selectedRepoId)
      .then((detail) => {
        if (cancelled) return;
        setRepoDetail(detail);
        if (detail.chunk_sizes.length > 0) {
          setChunkSize((current) =>
            detail.chunk_sizes.includes(current)
              ? current
              : detail.chunk_sizes.includes(512)
                ? 512
                : detail.chunk_sizes[0]
          );
        }
      })
      .catch(() => {
        if (!cancelled) setRepoDetail(null);
      });
    return () => {
      cancelled = true;
    };
  }, [selectedRepoId]);

  const openCitation = useCallback(
    async (filePath: string, startLine: number | null, endLine: number | null) => {
      if (!selectedRepoId) return;
      const reqSeq = ++fileRequestSeqRef.current;
      setHoveredCitation(null);
      setDrawerOpen(true);
      setViewerLoading(true);
      setViewerError(null);
      setHighlightStart(startLine);
      setHighlightEnd(endLine ?? startLine);
      setActiveCitationKey(
        startLine !== null ? `${filePath}:L${startLine}-L${endLine ?? startLine}` : null
      );

      try {
        const content = await fetchRepoFile(selectedRepoId, filePath);
        if (fileRequestSeqRef.current !== reqSeq) return;
        setViewerFile(content);
      } catch (err) {
        if (fileRequestSeqRef.current !== reqSeq) return;
        setViewerFile(null);
        setViewerError(err instanceof Error ? err.message : "Failed to load source file");
      } finally {
        if (fileRequestSeqRef.current === reqSeq) {
          setViewerLoading(false);
        }
      }
    },
    [selectedRepoId]
  );

  const handleSelectChunk = useCallback(
    (chunk: RetrievedChunk) => {
      void openCitation(chunk.file_path, chunk.start_line, chunk.end_line);
    },
    [openCitation]
  );

  const runStrategyQuery = useCallback(
    async (
      ctx: QueryExecutionContext,
      targetStrategy: RetrievalStrategy,
      options?: { useCache?: boolean }
    ) => {
      const nextCacheKey = buildStrategyCacheKey(ctx);
      setHoveredCitation(null);
      setQueryError(null);

      if (options?.useCache && strategyCacheKeyRef.current === nextCacheKey) {
        const cached = strategyCacheRef.current.get(targetStrategy);
        if (cached) {
          queryRequestSeqRef.current += 1;
          setQueryLoading(false);
          setLoadingStrategy(null);
          setActiveCitationKey(null);
          setDisplayedResult({
            response: cached.response,
            strategy: targetStrategy,
            ctx,
          });
          return;
        }
      }

      const reqSeq = ++queryRequestSeqRef.current;
      setQueryLoading(true);
      setLoadingStrategy(targetStrategy);

      try {
        const response = await runQuery({
          repo_id: ctx.repoId,
          query: ctx.query,
          strategy: targetStrategy,
          top_k: ctx.topK,
          chunk_size: ctx.chunkSize,
          rrf_k: ctx.rrfK,
          judge_mode: ctx.judgeMode,
        });
        if (queryRequestSeqRef.current !== reqSeq) return;
        if (strategyCacheKeyRef.current !== nextCacheKey) {
          strategyCacheRef.current.clear();
          strategyCacheKeyRef.current = nextCacheKey;
        }
        strategyCacheRef.current.set(targetStrategy, { response, rrfK: ctx.rrfK });
        setCachedStrategies(Array.from(strategyCacheRef.current.keys()));
        setActiveCitationKey(null);
        setDisplayedResult({
          response,
          strategy: targetStrategy,
          ctx,
        });
      } catch (err) {
        if (queryRequestSeqRef.current !== reqSeq) return;
        setQueryError(err instanceof Error ? err.message : "Query failed");
      } finally {
        if (queryRequestSeqRef.current === reqSeq) {
          setQueryLoading(false);
          setLoadingStrategy(null);
        }
      }
    },
    []
  );

  const executeQuery = useCallback(
    async (
      rawQuery: string,
      options?: { repoId?: string; strategy?: RetrievalStrategy }
    ) => {
      const trimmed = rawQuery.trim();
      const targetRepoId = options?.repoId ?? selectedRepoId;
      const targetStrategy = options?.strategy ?? strategy;
      if (!targetRepoId || !trimmed) return;

      await runStrategyQuery(
        {
          repoId: targetRepoId,
          query: trimmed,
          chunkSize,
          topK,
          rrfK,
          judgeMode,
        },
        targetStrategy,
        { useCache: false }
      );
    },
    [chunkSize, judgeMode, rrfK, runStrategyQuery, selectedRepoId, strategy, topK]
  );

  const handleCompareStrategy = useCallback(
    (targetStrategy: RetrievalStrategy) => {
      const ctx = displayedResult?.ctx;
      if (!ctx || ctx.repoId !== selectedRepoId) return;
      void runStrategyQuery(ctx, targetStrategy, { useCache: true });
    },
    [displayedResult, runStrategyQuery, selectedRepoId]
  );

  useEffect(() => {
    if (!pendingPrompt) return;
    if (lastConsumedPromptIdRef.current === pendingPrompt.id) return;

    const targetRepoId = pendingPrompt.repoId ?? selectedRepoId;
    if (pendingPrompt.repoId && pendingPrompt.repoId !== selectedRepoId) {
      prevRepoIdRef.current = pendingPrompt.repoId;
      resetRepoSession();
      onSelectRepoId(pendingPrompt.repoId);
    }
    if (pendingPrompt.strategy) {
      setStrategy(pendingPrompt.strategy);
    }
    setQueryText(pendingPrompt.query);

    if (pendingPrompt.autoRun && !targetRepoId) {
      if (readyRepos.length === 0) {
        lastConsumedPromptIdRef.current = pendingPrompt.id;
        onConsumePendingPrompt?.(pendingPrompt.id);
      }
      return;
    }

    lastConsumedPromptIdRef.current = pendingPrompt.id;
    onConsumePendingPrompt?.(pendingPrompt.id);

    if (pendingPrompt.autoRun && targetRepoId) {
      void executeQuery(pendingPrompt.query, {
        repoId: targetRepoId,
        strategy: pendingPrompt.strategy ?? strategy,
      });
    }
  }, [
    executeQuery,
    onConsumePendingPrompt,
    onSelectRepoId,
    pendingPrompt,
    readyRepos.length,
    resetRepoSession,
    selectedRepoId,
    setStrategy,
    strategy,
  ]);

  const handleSubmit = async (event?: React.FormEvent) => {
    event?.preventDefault();
    if (!selectedRepoId || !queryText.trim() || queryLoading) return;
    await executeQuery(queryText);
  };

  const handleStarterPromptClick = (prompt: string) => {
    if (!selectedRepoId || queryLoading) return;
    setQueryText(prompt);
    void executeQuery(prompt);
  };

  const answerSegments = useMemo(
    () => (result ? parseAnswerWithCitations(result.answer) : []),
    [result]
  );

  const hallucination = result?.hallucination_check;
  const isCleanGrounding =
    hallucination !== undefined &&
    hallucination.hallucination_rate === 0 &&
    hallucination.fabricated_citations.length === 0;

  return (
    <div className="space-y-5">
      {/* Page Header */}
      <div className="flex flex-wrap items-end justify-between gap-2">
        <div>
          <h2 className="text-lg font-semibold tracking-tight text-ink">Ask &amp; Inspect</h2>
          <p className="text-xs text-ink-muted">
            Compose grounded questions, hover inline citations to peek, or compare retrieval
            strategies instantly.
          </p>
        </div>
        {selectedRepo && (
          <span className="inline-flex items-center gap-1.5 rounded-full border border-subtle bg-surface px-2.5 py-1 font-mono text-[11px] text-ink-secondary">
            <FileCode2 className="h-3.5 w-3.5 text-sage" />
            {selectedRepo.name} · {selectedRepo.file_count} files
          </span>
        )}
      </div>

      {/* Query Composer Card */}
      <form
        onSubmit={handleSubmit}
        className="space-y-4 rounded-2xl border border-subtle bg-elevated p-4 shadow-sm sm:p-5"
      >
        <div className="grid gap-4 lg:grid-cols-12">
          <div className="lg:col-span-3">
            <label
              htmlFor="ask-repo-select"
              className="mb-1.5 block text-[11px] font-semibold uppercase tracking-wider text-ink-muted"
            >
              Repository
            </label>
            <select
              id="ask-repo-select"
              value={selectedRepoId}
              onChange={(event) => {
                prevRepoIdRef.current = event.target.value;
                resetRepoSession();
                onSelectRepoId(event.target.value);
              }}
              disabled={readyRepos.length === 0}
              className="w-full rounded-xl border border-strong bg-canvas px-3 py-2 text-sm text-ink outline-none transition focus:border-sage disabled:opacity-50"
            >
              {readyRepos.length === 0 ? (
                <option value="">No ready repositories</option>
              ) : (
                readyRepos.map((repo) => (
                  <option key={repo.id} value={repo.id}>
                    {repo.name} ({repo.file_count} files)
                  </option>
                ))
              )}
            </select>
            {readyRepos.length === 0 && (
              <button
                type="button"
                onClick={onNavigateToRepos}
                className="mt-1.5 text-xs font-medium text-sage hover:underline"
              >
                Ingest a repository first →
              </button>
            )}
          </div>

          <div className="lg:col-span-4">
            <span className="mb-1.5 block text-[11px] font-semibold uppercase tracking-wider text-ink-muted">
              Retrieval Strategy
            </span>
            <div className="grid grid-cols-3 gap-1 rounded-xl border border-subtle bg-surface p-1">
              {STRATEGY_OPTIONS.map((option) => (
                <button
                  key={option.value}
                  type="button"
                  title={option.hint}
                  onClick={() => setStrategy(option.value)}
                  className={`rounded-lg px-2 py-1.5 font-mono text-[11px] font-medium transition ${
                    strategy === option.value
                      ? "border border-sage bg-sage-soft text-sage shadow-sm"
                      : "border border-transparent text-ink-secondary hover:bg-muted hover:text-ink"
                  }`}
                >
                  {option.label}
                </button>
              ))}
            </div>
          </div>

          <div className="lg:col-span-2">
            <label
              htmlFor="ask-chunk-size"
              className="mb-1.5 block text-[11px] font-semibold uppercase tracking-wider text-ink-muted"
            >
              Chunk Size
            </label>
            <select
              id="ask-chunk-size"
              value={chunkSize}
              onChange={(event) => setChunkSize(Number(event.target.value))}
              className="w-full rounded-xl border border-strong bg-canvas px-3 py-2 font-mono text-sm text-ink outline-none transition focus:border-sage"
            >
              {availableChunkSizes.map((size) => (
                <option key={size} value={size}>
                  {size} tokens
                </option>
              ))}
            </select>
          </div>

          <div className="lg:col-span-3">
            <div className="mb-1.5 flex items-center justify-between">
              <label
                htmlFor="ask-top-k"
                className="text-[11px] font-semibold uppercase tracking-wider text-ink-muted"
              >
                Top-K
              </label>
              <span className="font-mono text-xs font-semibold tabular-nums text-sage">
                {topK}
              </span>
            </div>
            <input
              id="ask-top-k"
              type="range"
              min={1}
              max={20}
              value={topK}
              onChange={(event) => setTopK(Number(event.target.value))}
              className="mt-1.5 w-full"
              style={{ accentColor: "var(--accent-primary)" }}
            />
            <div className="mt-0.5 flex justify-between font-mono text-[10px] text-ink-muted">
              <span>1</span>
              <span>10</span>
              <span>20</span>
            </div>
          </div>
        </div>

        <div className="flex flex-col gap-3 sm:flex-row sm:items-end">
          <div className="flex-1">
            <label htmlFor="ask-query-input" className="sr-only">
              Question
            </label>
            <textarea
              id="ask-query-input"
              rows={2}
              value={queryText}
              onChange={(event) => setQueryText(event.target.value)}
              onKeyDown={(event) => {
                if ((event.metaKey || event.ctrlKey) && event.key === "Enter") {
                  void handleSubmit();
                }
              }}
              placeholder="Ask a question about the indexed codebase or docs…"
              className="w-full resize-none rounded-xl border border-strong bg-canvas px-3.5 py-2.5 text-sm text-ink placeholder-ink-muted outline-none transition focus:border-sage"
            />
          </div>

          <div className="flex shrink-0 items-center gap-2">
            <select
              aria-label="Judge mode"
              value={judgeMode}
              onChange={(event) => setJudgeMode(event.target.value as JudgeMode)}
              className="rounded-xl border border-strong bg-canvas px-2.5 py-2.5 font-mono text-xs text-ink-secondary outline-none focus:border-sage"
              title="Hallucination judge mode"
            >
              <option value="deterministic">judge: deterministic</option>
              <option value="llm">judge: llm</option>
            </select>
            <input
              type="number"
              aria-label="RRF k"
              min={0}
              value={rrfK}
              onChange={(event) => {
                const raw = event.target.value;
                if (raw === "") {
                  setRrfK(0);
                  return;
                }
                const parsed = Number.parseInt(raw, 10);
                setRrfK(Number.isFinite(parsed) ? Math.max(0, parsed) : 60);
              }}
              title="RRF smoothing constant k"
              className="w-16 rounded-xl border border-strong bg-canvas px-2 py-2.5 text-center font-mono text-xs text-ink-secondary outline-none focus:border-sage"
            />
            <button
              type="submit"
              disabled={!selectedRepoId || !queryText.trim() || queryLoading}
              className="inline-flex items-center gap-2 rounded-xl bg-sage px-5 py-2.5 text-sm font-semibold text-elevated shadow-sm transition hover:opacity-90 disabled:cursor-not-allowed disabled:opacity-40"
            >
              {queryLoading ? (
                <Loader2 className="h-4 w-4 animate-spin" />
              ) : (
                <Send className="h-4 w-4" />
              )}
              Ask
            </button>
          </div>
        </div>

        {/* Adaptive Starter Prompt Chips */}
        {readyRepos.length > 0 && (
          <div
            data-testid="starter-prompts"
            className="flex flex-wrap items-center gap-1.5 border-t border-subtle pt-3"
          >
            <span className="mr-1 text-[10px] font-semibold uppercase tracking-wider text-ink-muted">
              Try asking
            </span>
            {starterPrompts.map((prompt) => (
              <button
                key={prompt}
                type="button"
                disabled={!selectedRepoId || queryLoading}
                onClick={() => handleStarterPromptClick(prompt)}
                className="rounded-full border border-subtle bg-surface px-3 py-1 text-xs text-ink-secondary transition hover:border-sage hover:bg-sage-soft hover:text-sage disabled:cursor-not-allowed disabled:opacity-50"
              >
                {prompt}
              </button>
            ))}
          </div>
        )}

        {queryError && (
          <div className="flex items-center gap-2 rounded-xl border border-terracotta bg-terracotta-soft px-3 py-2 text-xs text-terracotta">
            <AlertTriangle className="h-4 w-4 shrink-0" />
            <span>{queryError}</span>
          </div>
        )}
      </form>

      {/* Answer Workbench + Collapsible Source Drawer */}
      <div className={drawerOpen ? "grid gap-5 lg:grid-cols-12" : "mx-auto w-full max-w-5xl"}>
        <div className={drawerOpen ? "flex min-w-0 flex-col gap-4 lg:col-span-6" : "flex flex-col gap-4"}>
          <section className="flex min-h-[420px] flex-col rounded-2xl border border-subtle bg-elevated shadow-sm">
            <header className="space-y-2 rounded-t-2xl border-b border-subtle bg-surface px-4 py-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <Sparkles className="h-4 w-4 text-sage" />
                  <h2 className="text-xs font-semibold uppercase tracking-wider text-ink">
                    Grounded Answer
                  </h2>
                </div>

                {result && (
                  <div className="flex flex-wrap items-center gap-1.5 font-mono text-[11px] text-ink-muted">
                    <span className="inline-flex items-center gap-1 rounded-md border border-subtle bg-elevated px-2 py-0.5">
                      <Clock className="h-3 w-3 text-vector" />
                      ret {result.retrieval_ms.toFixed(1)}ms
                    </span>
                    <span className="rounded-md border border-subtle bg-elevated px-2 py-0.5">
                      gen {result.generation_ms.toFixed(1)}ms
                    </span>
                    <span className="rounded-md border border-strong bg-elevated px-2 py-0.5 font-medium text-ink">
                      total {result.total_ms.toFixed(1)}ms
                    </span>
                  </div>
                )}
              </div>

              {result && lastSubmittedQuery && (
                <div className="flex flex-wrap items-center justify-between gap-2 pt-0.5">
                  <div
                    data-testid="strategy-compare-bar"
                    role="group"
                    aria-label="Compare retrieval strategy"
                    className="flex flex-wrap items-center gap-1.5"
                  >
                    <span className="mr-0.5 text-[10px] font-semibold uppercase tracking-wider text-ink-muted">
                      Compare
                    </span>
                    {STRATEGY_OPTIONS.map((option) => {
                      const isActive = activeResultStrategy === option.value;
                      const isLoadingThis = queryLoading && loadingStrategy === option.value;
                      const isCached = cachedStrategies.includes(option.value);
                      return (
                        <button
                          key={option.value}
                          type="button"
                          aria-pressed={isActive}
                          title={
                            isCached && !isActive
                              ? `Switch instantly to cached ${option.compareLabel} answer`
                              : `Re-run last query with ${option.compareLabel}`
                          }
                          onClick={() => handleCompareStrategy(option.value)}
                          className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-[11px] font-medium transition ${
                            isActive
                              ? "border-sage bg-sage-soft text-sage"
                              : "border-subtle bg-elevated text-ink-secondary hover:border-strong hover:text-ink"
                          }`}
                        >
                          {isLoadingThis ? (
                            <Loader2 className="h-3 w-3 animate-spin" aria-hidden="true" />
                          ) : isCached && !isActive ? (
                            <span
                              className="h-1.5 w-1.5 rounded-full bg-sage"
                              aria-hidden="true"
                            />
                          ) : null}
                          {option.compareLabel}
                        </button>
                      );
                    })}
                  </div>
                  <p
                    className="max-w-full truncate text-[11px] text-ink-muted"
                    title={lastSubmittedQuery}
                  >
                    Comparing: <span className="text-ink-secondary">{lastSubmittedQuery}</span>
                  </p>
                </div>
              )}
            </header>

            <div className="flex-1 p-5 sm:p-6">
              {queryLoading ? (
                <div className="flex min-h-[280px] items-center justify-center gap-2 text-sm text-ink-secondary">
                  <Loader2 className="h-4 w-4 animate-spin text-sage" />
                  <span>Retrieving chunks and synthesizing grounded answer…</span>
                </div>
              ) : !result ? (
                <div className="flex min-h-[280px] flex-col items-center justify-center gap-3 text-center text-ink-muted">
                  <Sparkles className="h-8 w-8 stroke-[1.5] text-ink-muted" />
                  <p className="text-sm font-medium text-ink-secondary">
                    Ask a question to compare strategies and inspect citations
                  </p>
                  <p className="max-w-md text-xs text-ink-muted">
                    Answers embed exact{" "}
                    <span className="font-mono text-sage">&#91;file_path:Lstart-Lend&#93;</span>{" "}
                    references. Hover any badge to peek, or click to open the collapsible source
                    drawer.
                  </p>
                  {repoDetail && repoDetail.files.length > 0 && (
                    <div className="mt-2 flex flex-wrap justify-center gap-1.5">
                      {repoDetail.files.slice(0, 6).map((file) => (
                        <button
                          key={file.file_path}
                          type="button"
                          onClick={() => void openCitation(file.file_path, null, null)}
                          className="inline-flex items-center gap-1 rounded-lg border border-subtle bg-surface px-2.5 py-1 font-mono text-[11px] text-ink-secondary transition hover:border-strong hover:text-ink"
                        >
                          <FileCode2 className="h-3 w-3 text-ink-muted" />
                          {file.file_path}
                        </button>
                      ))}
                    </div>
                  )}
                </div>
              ) : (
                <div className="space-y-5">
                  <div className="whitespace-pre-wrap text-[15px] leading-7 text-ink">
                    {answerSegments.map((segment, index) => {
                      if (segment.kind === "text") {
                        return <span key={index}>{segment.value}</span>;
                      }
                      const key = `${segment.filePath}:L${segment.startLine}-L${segment.endLine}`;
                      const badgeId = `${key}-${index}`;
                      const isActive = activeCitationKey === key;
                      const matchedChunk = findMatchingChunk(
                        result.citations,
                        segment.filePath,
                        segment.startLine,
                        segment.endLine
                      );
                      const showPeek =
                        matchedChunk !== null && hoveredCitation?.badgeId === badgeId;

                      return (
                        <span
                          key={badgeId}
                          className="relative mx-0.5 inline-block align-baseline"
                        >
                          <button
                            type="button"
                            onMouseEnter={() => {
                              if (matchedChunk) {
                                setHoveredCitation({ badgeId, chunk: matchedChunk });
                              }
                            }}
                            onMouseLeave={() => {
                              setHoveredCitation((prev) =>
                                prev?.badgeId === badgeId ? null : prev
                              );
                            }}
                            onFocus={() => {
                              if (matchedChunk) {
                                setHoveredCitation({ badgeId, chunk: matchedChunk });
                              }
                            }}
                            onBlur={() => {
                              setHoveredCitation((prev) =>
                                prev?.badgeId === badgeId ? null : prev
                              );
                            }}
                            onClick={() =>
                              void openCitation(
                                segment.filePath,
                                segment.startLine,
                                segment.endLine
                              )
                            }
                            className={`inline-flex items-center rounded-md border px-1.5 py-0.5 font-mono text-[11px] font-medium transition ${
                              isActive
                                ? "border-warm bg-warm-soft text-warm"
                                : "border-sage bg-sage-soft text-sage hover:opacity-85"
                            }`}
                          >
                            {segment.raw}
                          </button>

                          {showPeek && matchedChunk && (
                            <span
                              role="tooltip"
                              data-testid="citation-peek"
                              className="pointer-events-none absolute bottom-full left-0 z-30 mb-2 block w-80 max-w-[calc(100vw-3rem)] rounded-xl border border-strong bg-elevated p-3 text-left shadow-xl"
                            >
                              <span className="flex items-center justify-between gap-2 border-b border-subtle pb-1.5">
                                <span className="truncate font-mono text-[11px] font-semibold text-ink">
                                  {matchedChunk.symbol_name ?? matchedChunk.file_path}
                                </span>
                                <span className="shrink-0 rounded border border-sage bg-sage-soft px-1.5 py-0.5 font-mono text-[10px] font-semibold tabular-nums text-sage">
                                  RRF {matchedChunk.rrf_score.toFixed(5)}
                                </span>
                              </span>
                              <span className="mt-1.5 flex flex-wrap items-center gap-2 font-mono text-[10px] text-ink-muted">
                                <span>
                                  {matchedChunk.file_path}:L{matchedChunk.start_line}-L
                                  {matchedChunk.end_line}
                                </span>
                                <span className="text-warm">
                                  BM25{" "}
                                  {matchedChunk.bm25_rank !== null
                                    ? `#${matchedChunk.bm25_rank}`
                                    : "—"}
                                </span>
                                <span className="text-vector">
                                  Vec{" "}
                                  {matchedChunk.vector_rank !== null
                                    ? `#${matchedChunk.vector_rank}`
                                    : "—"}
                                </span>
                              </span>
                              <span className="mt-2 block max-h-28 overflow-hidden rounded-lg border border-subtle bg-canvas p-2 font-mono text-[11px] leading-4 text-ink-secondary whitespace-pre-wrap">
                                {snippetPreview(matchedChunk.content)}
                              </span>
                            </span>
                          )}
                        </span>
                      );
                    })}
                  </div>

                  {hallucination && (
                    <div
                      className={`rounded-xl border p-3.5 text-xs ${
                        isCleanGrounding
                          ? "border-sage bg-sage-soft text-ink"
                          : "border-warm bg-warm-soft text-ink"
                      }`}
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <div className="flex items-center gap-2 font-semibold">
                          {isCleanGrounding ? (
                            <ShieldCheck className="h-4 w-4 text-sage" />
                          ) : (
                            <ShieldAlert className="h-4 w-4 text-warm" />
                          )}
                          <span>Hallucination Check ({hallucination.judge_mode})</span>
                        </div>
                        <span
                          className={`font-mono text-xs font-semibold tabular-nums ${
                            isCleanGrounding ? "text-sage" : "text-warm"
                          }`}
                        >
                          {(hallucination.hallucination_rate * 100).toFixed(1)}% rate
                        </span>
                      </div>
                      <div className="mt-2 flex flex-wrap gap-4 font-mono text-[11px] text-ink-secondary">
                        <span>claims: {hallucination.total_claims}</span>
                        <span>unsupported: {hallucination.unsupported_claims}</span>
                        <span>
                          fabricated citations: {hallucination.fabricated_citations.length}
                        </span>
                      </div>
                      {hallucination.fabricated_citations.length > 0 && (
                        <div className="mt-2 flex flex-wrap gap-1.5">
                          {hallucination.fabricated_citations.map((cit) => (
                            <span
                              key={cit}
                              className="rounded-md border border-terracotta bg-terracotta-soft px-1.5 py-0.5 font-mono text-[10px] text-terracotta"
                            >
                              {cit}
                            </span>
                          ))}
                        </div>
                      )}
                      {isCleanGrounding && (
                        <p className="mt-2 flex items-center gap-1.5 text-[11px] text-sage">
                          <CheckCircle2 className="h-3.5 w-3.5" />
                          All claims and citations verified against retrieved chunks.
                        </p>
                      )}
                    </div>
                  )}

                  {result.citations.length > 0 && (
                    <div className="space-y-2 border-t border-subtle pt-4">
                      <h3 className="text-[11px] font-semibold uppercase tracking-wider text-ink-muted">
                        Quick Citation Jump
                      </h3>
                      <div className="flex flex-wrap gap-1.5">
                        {result.citations.map((chunk) => {
                          const key = chunkCitationKey(chunk);
                          const isActive = activeCitationKey === key;
                          return (
                            <button
                              key={chunk.chunk_id}
                              type="button"
                              onClick={() => handleSelectChunk(chunk)}
                              className={`rounded-lg border px-2.5 py-1 font-mono text-[11px] transition ${
                                isActive
                                  ? "border-warm bg-warm-soft text-warm"
                                  : "border-subtle bg-surface text-ink-secondary hover:border-sage hover:text-sage"
                              }`}
                            >
                              {key}
                            </button>
                          );
                        })}
                      </div>
                    </div>
                  )}
                </div>
              )}
            </div>
          </section>
        </div>

        <SourceViewer
          open={drawerOpen}
          file={viewerFile}
          loading={viewerLoading}
          error={viewerError}
          highlightStart={highlightStart}
          highlightEnd={highlightEnd}
          onClose={closeDrawer}
        />
      </div>

      {/* Full-width score breakdown */}
      <ScoreBreakdownTable
        citations={result?.citations ?? []}
        activeCitationKey={activeCitationKey}
        rrfK={resultRrfK}
        onSelectChunk={handleSelectChunk}
      />
    </div>
  );
}
