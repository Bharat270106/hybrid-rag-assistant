import { Layers3 } from "lucide-react";
import type { RetrievedChunk } from "../api/client";

interface ScoreBreakdownTableProps {
  citations: RetrievedChunk[];
  activeCitationKey?: string | null;
  rrfK?: number;
  onSelectChunk: (chunk: RetrievedChunk) => void;
}

export function chunkCitationKey(
  chunk: Pick<RetrievedChunk, "file_path" | "start_line" | "end_line">
): string {
  return `${chunk.file_path}:L${chunk.start_line}-L${chunk.end_line}`;
}

export function computeFusionShares(
  bm25Rank: number | null,
  vectorRank: number | null,
  rrfK = 60
): { bm25Share: number; vectorShare: number } {
  const safeK = Number.isFinite(rrfK) && rrfK >= 0 ? rrfK : 60;
  const bm25Contrib =
    bm25Rank !== null && safeK + bm25Rank > 0 ? 1 / (safeK + bm25Rank) : 0;
  const vectorContrib =
    vectorRank !== null && safeK + vectorRank > 0 ? 1 / (safeK + vectorRank) : 0;
  const total = bm25Contrib + vectorContrib;

  if (total <= 0) {
    return { bm25Share: 0, vectorShare: 0 };
  }

  return {
    bm25Share: (bm25Contrib / total) * 100,
    vectorShare: (vectorContrib / total) * 100,
  };
}

export default function ScoreBreakdownTable({
  citations,
  activeCitationKey,
  rrfK = 60,
  onSelectChunk,
}: ScoreBreakdownTableProps) {
  return (
    <section className="overflow-hidden rounded-2xl border border-subtle bg-elevated shadow-sm">
      <header className="flex flex-wrap items-center justify-between gap-2 border-b border-subtle bg-surface px-4 py-2.5">
        <div className="flex items-center gap-2">
          <Layers3 className="h-4 w-4 text-vector" />
          <h2 className="text-xs font-semibold uppercase tracking-wider text-ink">
            Retrieval Score Breakdown
          </h2>
        </div>
        <div className="flex items-center gap-3">
          {citations.length > 0 && (
            <div className="hidden items-center gap-2.5 font-mono text-[10px] text-ink-muted sm:flex">
              <span className="inline-flex items-center gap-1">
                <span className="h-2 w-2 rounded-full bg-warm" aria-hidden="true" />
                BM25
              </span>
              <span className="inline-flex items-center gap-1">
                <span className="h-2 w-2 rounded-full bg-vector" aria-hidden="true" />
                Vector
              </span>
            </div>
          )}
          <span className="font-mono text-[11px] text-ink-muted">
            {citations.length} {citations.length === 1 ? "chunk" : "chunks"}
          </span>
        </div>
      </header>

      {citations.length === 0 ? (
        <div className="px-4 py-8 text-center text-xs text-ink-muted">
          Run a query to inspect BM25, vector similarity, RRF fusion rankings, and contribution mix.
        </div>
      ) : (
        <div className="overflow-x-auto">
          <table className="w-full border-collapse text-left text-xs">
            <thead>
              <tr className="border-b border-subtle bg-canvas font-mono text-[11px] uppercase tracking-wider text-ink-muted">
                <th className="px-4 py-2.5 font-medium">#</th>
                <th className="px-4 py-2.5 font-medium">Citation</th>
                <th className="px-4 py-2.5 text-right font-medium">BM25 Rank</th>
                <th className="px-4 py-2.5 text-right font-medium">BM25 Score</th>
                <th className="px-4 py-2.5 text-right font-medium">Vector Rank</th>
                <th className="px-4 py-2.5 text-right font-medium">Vector Score</th>
                <th className="px-4 py-2.5 text-right font-medium">RRF Score</th>
                <th className="px-4 py-2.5 font-medium">Fusion Mix</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-subtle">
              {citations.map((chunk, index) => {
                const key = chunkCitationKey(chunk);
                const isActive = activeCitationKey === key;
                const { bm25Share, vectorShare } = computeFusionShares(
                  chunk.bm25_rank,
                  chunk.vector_rank,
                  rrfK
                );
                const bm25Label = bm25Share.toFixed(1);
                const vectorLabel = vectorShare.toFixed(1);
                const hasContribution = bm25Share > 0 || vectorShare > 0;

                return (
                  <tr
                    key={chunk.chunk_id}
                    onClick={() => onSelectChunk(chunk)}
                    className={`cursor-pointer transition-colors ${
                      isActive ? "bg-sage-soft" : "hover:bg-surface"
                    }`}
                  >
                    <td className="px-4 py-2.5 font-mono tabular-nums text-ink-muted">
                      {index + 1}
                    </td>
                    <td className="px-4 py-2.5">
                      <div className="flex flex-wrap items-center gap-2">
                        <button
                          type="button"
                          onClick={(event) => {
                            event.stopPropagation();
                            onSelectChunk(chunk);
                          }}
                          className="rounded-md border border-sage bg-sage-soft px-2 py-0.5 font-mono text-[11px] font-medium text-sage transition hover:opacity-85"
                        >
                          {key}
                        </button>
                        {chunk.symbol_name && (
                          <span className="rounded-md border border-subtle bg-surface px-1.5 py-0.5 font-mono text-[10px] text-ink-secondary">
                            {chunk.symbol_name}
                          </span>
                        )}
                      </div>
                    </td>
                    <td className="px-4 py-2.5 text-right font-mono tabular-nums text-warm">
                      {chunk.bm25_rank !== null ? `#${chunk.bm25_rank}` : "—"}
                    </td>
                    <td className="px-4 py-2.5 text-right font-mono tabular-nums text-ink-secondary">
                      {chunk.bm25_score.toFixed(4)}
                    </td>
                    <td className="px-4 py-2.5 text-right font-mono tabular-nums text-vector">
                      {chunk.vector_rank !== null ? `#${chunk.vector_rank}` : "—"}
                    </td>
                    <td className="px-4 py-2.5 text-right font-mono tabular-nums text-ink-secondary">
                      {chunk.vector_score.toFixed(4)}
                    </td>
                    <td className="px-4 py-2.5 text-right font-mono font-semibold tabular-nums text-sage">
                      {chunk.rrf_score.toFixed(5)}
                    </td>
                    <td className="min-w-[140px] px-4 py-2.5">
                      <div
                        data-testid={`fusion-mix-${chunk.chunk_id}`}
                        data-bm25-share={bm25Label}
                        data-vector-share={vectorLabel}
                        title={
                          hasContribution
                            ? `BM25 ${bm25Label}% · Vector ${vectorLabel}% (k=${rrfK})`
                            : "No BM25 or vector rank contribution"
                        }
                        className="flex flex-col gap-1"
                      >
                        <div className="flex h-2 w-full overflow-hidden rounded-full bg-muted">
                          {bm25Share > 0 && (
                            <div
                              className="h-full bg-warm transition-all duration-300"
                              style={{ width: `${bm25Share}%` }}
                            />
                          )}
                          {vectorShare > 0 && (
                            <div
                              className="h-full bg-vector transition-all duration-300"
                              style={{ width: `${vectorShare}%` }}
                            />
                          )}
                        </div>
                        <div className="flex justify-between font-mono text-[10px] tabular-nums text-ink-muted">
                          <span>{hasContribution ? `${Math.round(bm25Share)}% B` : "—"}</span>
                          <span>{hasContribution ? `${Math.round(vectorShare)}% V` : "—"}</span>
                        </div>
                      </div>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}
