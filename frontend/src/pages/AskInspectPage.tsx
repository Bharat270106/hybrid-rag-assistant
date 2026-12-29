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

const DEFAULT_CHUNK_SIZES = [256, 512, 1024];

const STRATEGY_OPTIONS: { value: RetrievalStrategy; label: string; hint: string }[] = [
  { value: "hybrid_rrf", label: "hybrid_rrf", hint: "BM25 + Vector via RRF" },
  { value: "bm25", label: "bm25", hint: "Lexical keyword search" },
  { value: "vector", label: "vector", hint: "Semantic embeddings" },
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
  const [queryError, setQueryError] = useState<string | null>(null);
  const [result, setResult] = useState<QueryResponse | null>(null);

  const [viewerFile, setViewerFile] = useState<FileContentResponse | null>(null);
  const [viewerLoading, setViewerLoading] = useState(false);
  const [viewerError, setViewerError] = useState<string | null>(null);
  const [highlightStart, setHighlightStart] = useState<number | null>(null);
  const [highlightEnd, setHighlightEnd] = useState<number | null>(null);
  const [activeCitationKey, setActiveCitationKey] = useState<string | null>(null);

  const fileRequestSeqRef = useRef(0);
  const queryRequestSeqRef = useRef(0);
  const lastConsumedPromptIdRef = useRef<number | null>(null);

  const availableChunkSizes = useMemo(() => {
    if (repoDetail && repoDetail.id === selectedRepoId && repoDetail.chunk_sizes.length > 0) {
      return repoDetail.chunk_sizes;
    }
    return DEFAULT_CHUNK_SIZES;
  }, [repoDetail, selectedRepoId]);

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

  const executeQuery = useCallback(
    async (
      rawQuery: string,
      options?: { repoId?: string; strategy?: RetrievalStrategy }
    ) => {
      const trimmed = rawQuery.trim();
      const targetRepoId = options?.repoId ?? selectedRepoId;
      const targetStrategy = options?.strategy ?? strategy;
      if (!targetRepoId || !trimmed) return;

      const reqSeq = ++queryRequestSeqRef.current;
      setQueryLoading(true);
      setQueryError(null);
      setActiveCitationKey(null);
      try {
        const response = await runQuery({
          repo_id: targetRepoId,
          query: trimmed,
          strategy: targetStrategy,
          top_k: topK,
          chunk_size: chunkSize,
          rrf_k: rrfK,
          judge_mode: judgeMode,
        });
        if (queryRequestSeqRef.current !== reqSeq) return;
        setResult(response);
      } catch (err) {
        if (queryRequestSeqRef.current !== reqSeq) return;
        setQueryError(err instanceof Error ? err.message : "Query failed");
      } finally {
        if (queryRequestSeqRef.current === reqSeq) {
          setQueryLoading(false);
        }
      }
    },
    [chunkSize, judgeMode, rrfK, selectedRepoId, strategy, topK]
  );

  useEffect(() => {
    if (!pendingPrompt) return;
    if (lastConsumedPromptIdRef.current === pendingPrompt.id) return;

    const targetRepoId = pendingPrompt.repoId ?? selectedRepoId;
    if (pendingPrompt.repoId && pendingPrompt.repoId !== selectedRepoId) {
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
    selectedRepoId,
    setStrategy,
    strategy,
  ]);

  const handleSubmit = async (event?: React.FormEvent) => {
    event?.preventDefault();
    if (!selectedRepoId || !queryText.trim() || queryLoading) return;
    await executeQuery(queryText);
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
      {/* Query Controls Card */}
      <form
        onSubmit={handleSubmit}
        className="space-y-4 rounded-xl border border-slate-800 bg-slate-900/80 p-4 shadow-lg shadow-black/20"
      >
        <div className="grid gap-4 lg:grid-cols-12">
          <div className="lg:col-span-3">
            <label
              htmlFor="ask-repo-select"
              className="mb-1.5 block text-[11px] font-semibold uppercase tracking-wider text-slate-400"
            >
              Repository
            </label>
            <select
              id="ask-repo-select"
              value={selectedRepoId}
              onChange={(event) => {
                fileRequestSeqRef.current += 1;
                queryRequestSeqRef.current += 1;
                onSelectRepoId(event.target.value);
                setResult(null);
                setQueryError(null);
                setQueryLoading(false);
                setViewerFile(null);
                setViewerError(null);
                setViewerLoading(false);
                setHighlightStart(null);
                setHighlightEnd(null);
                setActiveCitationKey(null);
              }}
              disabled={readyRepos.length === 0}
              className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100 outline-none transition focus:border-emerald-500 disabled:opacity-50"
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
                className="mt-1.5 text-xs text-emerald-400 hover:underline"
              >
                Ingest a repository first →
              </button>
            )}
          </div>

          <div className="lg:col-span-4">
            <span className="mb-1.5 block text-[11px] font-semibold uppercase tracking-wider text-slate-400">
              Retrieval Strategy
            </span>
            <div className="grid grid-cols-3 gap-1 rounded-lg border border-slate-800 bg-slate-950 p-1">
              {STRATEGY_OPTIONS.map((option) => (
                <button
                  key={option.value}
                  type="button"
                  title={option.hint}
                  onClick={() => setStrategy(option.value)}
                  className={`rounded-md px-2 py-1.5 font-mono text-[11px] font-medium transition ${
                    strategy === option.value
                      ? "bg-emerald-500/20 text-emerald-300 ring-1 ring-emerald-500/40"
                      : "text-slate-400 hover:bg-slate-900 hover:text-slate-200"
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
              className="mb-1.5 block text-[11px] font-semibold uppercase tracking-wider text-slate-400"
            >
              Chunk Size
            </label>
            <select
              id="ask-chunk-size"
              value={chunkSize}
              onChange={(event) => setChunkSize(Number(event.target.value))}
              className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 font-mono text-sm text-slate-100 outline-none transition focus:border-emerald-500"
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
                className="text-[11px] font-semibold uppercase tracking-wider text-slate-400"
              >
                Top-K
              </label>
              <span className="font-mono text-xs font-semibold text-emerald-300">{topK}</span>
            </div>
            <input
              id="ask-top-k"
              type="range"
              min={1}
              max={20}
              value={topK}
              onChange={(event) => setTopK(Number(event.target.value))}
              className="mt-1.5 w-full accent-emerald-500"
            />
            <div className="mt-0.5 flex justify-between font-mono text-[10px] text-slate-500">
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
              className="w-full resize-none rounded-lg border border-slate-700 bg-slate-950 px-3.5 py-2.5 text-sm text-slate-100 placeholder-slate-500 outline-none transition focus:border-emerald-500"
            />
          </div>

          <div className="flex shrink-0 items-center gap-2">
            <select
              aria-label="Judge mode"
              value={judgeMode}
              onChange={(event) => setJudgeMode(event.target.value as JudgeMode)}
              className="rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-2.5 font-mono text-xs text-slate-300 outline-none focus:border-emerald-500"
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
              className="w-16 rounded-lg border border-slate-700 bg-slate-950 px-2 py-2.5 text-center font-mono text-xs text-slate-300 outline-none focus:border-emerald-500"
            />
            <button
              type="submit"
              disabled={!selectedRepoId || !queryText.trim() || queryLoading}
              className="inline-flex items-center gap-2 rounded-lg bg-emerald-500 px-5 py-2.5 text-sm font-semibold text-slate-950 transition hover:bg-emerald-400 disabled:cursor-not-allowed disabled:opacity-40"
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

        {queryError && (
          <div className="flex items-center gap-2 rounded-lg border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs text-rose-300">
            <AlertTriangle className="h-4 w-4 shrink-0" />
            <span>{queryError}</span>
          </div>
        )}
      </form>

      {/* Split Answer & Source Viewer */}
      <div className="grid gap-5 lg:grid-cols-12">
        <div className="flex flex-col gap-4 lg:col-span-6">
          <section className="flex min-h-[540px] flex-col overflow-hidden rounded-xl border border-slate-800 bg-slate-900/80 shadow-lg shadow-black/20">
            <header className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 bg-slate-900 px-4 py-2.5">
              <div className="flex items-center gap-2">
                <Sparkles className="h-4 w-4 text-emerald-400" />
                <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-200">
                  Grounded Answer
                </h2>
              </div>

              {result && (
                <div className="flex flex-wrap items-center gap-2 font-mono text-[11px] text-slate-400">
                  <span className="inline-flex items-center gap-1 rounded border border-slate-800 bg-slate-950 px-2 py-0.5">
                    <Clock className="h-3 w-3 text-sky-400" />
                    ret {result.retrieval_ms.toFixed(1)}ms
                  </span>
                  <span className="rounded border border-slate-800 bg-slate-950 px-2 py-0.5">
                    gen {result.generation_ms.toFixed(1)}ms
                  </span>
                  <span className="rounded border border-slate-800 bg-slate-950 px-2 py-0.5 text-slate-200">
                    total {result.total_ms.toFixed(1)}ms
                  </span>
                </div>
              )}
            </header>

            <div className="flex-1 overflow-auto p-5">
              {queryLoading ? (
                <div className="flex h-full items-center justify-center gap-2 text-sm text-slate-400">
                  <Loader2 className="h-4 w-4 animate-spin text-emerald-400" />
                  <span>Retrieving chunks and synthesizing grounded answer…</span>
                </div>
              ) : !result ? (
                <div className="flex h-full flex-col items-center justify-center gap-3 text-center text-slate-500">
                  <Sparkles className="h-8 w-8 stroke-[1.5] text-slate-700" />
                  <p className="text-sm text-slate-400">
                    Ask a question to compare strategies and inspect citations
                  </p>
                  <p className="max-w-sm text-xs text-slate-500">
                    Answers embed exact{" "}
                    <span className="font-mono text-emerald-400">&#91;file_path:Lstart-Lend&#93;</span>{" "}
                    references and verify claims against retrieved chunks.
                  </p>
                  {repoDetail && repoDetail.files.length > 0 && (
                    <div className="mt-2 flex flex-wrap justify-center gap-1.5">
                      {repoDetail.files.slice(0, 6).map((file) => (
                        <button
                          key={file.file_path}
                          type="button"
                          onClick={() => void openCitation(file.file_path, null, null)}
                          className="inline-flex items-center gap-1 rounded border border-slate-800 bg-slate-950 px-2 py-1 font-mono text-[11px] text-slate-400 transition hover:border-slate-700 hover:text-slate-200"
                        >
                          <FileCode2 className="h-3 w-3 text-slate-500" />
                          {file.file_path}
                        </button>
                      ))}
                    </div>
                  )}
                </div>
              ) : (
                <div className="space-y-5">
                  <div className="whitespace-pre-wrap text-sm leading-7 text-slate-100">
                    {answerSegments.map((segment, index) => {
                      if (segment.kind === "text") {
                        return <span key={index}>{segment.value}</span>;
                      }
                      const key = `${segment.filePath}:L${segment.startLine}-L${segment.endLine}`;
                      const isActive = activeCitationKey === key;
                      return (
                        <button
                          key={`${key}-${index}`}
                          type="button"
                          onClick={() =>
                            void openCitation(
                              segment.filePath,
                              segment.startLine,
                              segment.endLine
                            )
                          }
                          className={`mx-0.5 inline-flex items-center rounded border px-1.5 py-0.5 align-baseline font-mono text-[11px] font-medium transition ${
                            isActive
                              ? "border-amber-400 bg-amber-500/20 text-amber-200"
                              : "border-emerald-500/40 bg-emerald-500/10 text-emerald-300 hover:border-emerald-400 hover:bg-emerald-500/20"
                          }`}
                        >
                          {segment.raw}
                        </button>
                      );
                    })}
                  </div>

                  {hallucination && (
                    <div
                      className={`rounded-lg border p-3.5 text-xs ${
                        isCleanGrounding
                          ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-200"
                          : "border-amber-500/40 bg-amber-500/10 text-amber-200"
                      }`}
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <div className="flex items-center gap-2 font-semibold">
                          {isCleanGrounding ? (
                            <ShieldCheck className="h-4 w-4 text-emerald-400" />
                          ) : (
                            <ShieldAlert className="h-4 w-4 text-amber-400" />
                          )}
                          <span>
                            Hallucination Check ({hallucination.judge_mode})
                          </span>
                        </div>
                        <span className="font-mono text-xs font-semibold tabular-nums">
                          {(hallucination.hallucination_rate * 100).toFixed(1)}% rate
                        </span>
                      </div>
                      <div className="mt-2 flex flex-wrap gap-4 font-mono text-[11px] opacity-90">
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
                              className="rounded border border-rose-500/40 bg-rose-500/15 px-1.5 py-0.5 font-mono text-[10px] text-rose-200"
                            >
                              {cit}
                            </span>
                          ))}
                        </div>
                      )}
                      {isCleanGrounding && (
                        <p className="mt-2 flex items-center gap-1.5 text-[11px] text-emerald-300/90">
                          <CheckCircle2 className="h-3.5 w-3.5" />
                          All claims and citations verified against retrieved chunks.
                        </p>
                      )}
                    </div>
                  )}

                  {result.citations.length > 0 && (
                    <div className="space-y-2 border-t border-slate-800 pt-4">
                      <h3 className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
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
                              className={`rounded-md border px-2 py-1 font-mono text-[11px] transition ${
                                isActive
                                  ? "border-amber-400 bg-amber-500/20 text-amber-200"
                                  : "border-slate-700 bg-slate-950 text-slate-300 hover:border-emerald-500/50 hover:text-emerald-300"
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

        <div className="lg:col-span-6">
          <SourceViewer
            file={viewerFile}
            loading={viewerLoading}
            error={viewerError}
            highlightStart={highlightStart}
            highlightEnd={highlightEnd}
            onClose={() => {
              fileRequestSeqRef.current += 1;
              setViewerFile(null);
              setViewerLoading(false);
              setViewerError(null);
              setHighlightStart(null);
              setHighlightEnd(null);
              setActiveCitationKey(null);
            }}
          />
        </div>
      </div>

      {/* Full-width score breakdown */}
      <ScoreBreakdownTable
        citations={result?.citations ?? []}
        activeCitationKey={activeCitationKey}
        onSelectChunk={handleSelectChunk}
      />
    </div>
  );
}
