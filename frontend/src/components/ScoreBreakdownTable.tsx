import { Layers3 } from "lucide-react";
import type { RetrievedChunk } from "../api/client";

interface ScoreBreakdownTableProps {
  citations: RetrievedChunk[];
  activeCitationKey?: string | null;
  onSelectChunk: (chunk: RetrievedChunk) => void;
}

export function chunkCitationKey(chunk: Pick<RetrievedChunk, "file_path" | "start_line" | "end_line">): string {
  return `${chunk.file_path}:L${chunk.start_line}-L${chunk.end_line}`;
}

export default function ScoreBreakdownTable({
  citations,
  activeCitationKey,
  onSelectChunk,
}: ScoreBreakdownTableProps) {
  return (
    <section className="overflow-hidden rounded-xl border border-slate-800 bg-slate-900/80 shadow-lg shadow-black/20">
      <header className="flex items-center justify-between border-b border-slate-800 bg-slate-900 px-4 py-2.5">
        <div className="flex items-center gap-2">
          <Layers3 className="h-4 w-4 text-sky-400" />
          <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-200">
            Retrieval Score Breakdown
          </h2>
        </div>
        <span className="font-mono text-[11px] text-slate-400">
          {citations.length} {citations.length === 1 ? "chunk" : "chunks"}
        </span>
      </header>

      {citations.length === 0 ? (
        <div className="px-4 py-8 text-center text-xs text-slate-500">
          Run a query to inspect BM25, vector similarity, and RRF fusion rankings.
        </div>
      ) : (
        <div className="overflow-x-auto">
          <table className="w-full border-collapse text-left text-xs">
            <thead>
              <tr className="border-b border-slate-800 bg-slate-950/60 font-mono text-[11px] uppercase tracking-wider text-slate-400">
                <th className="px-4 py-2.5 font-medium">#</th>
                <th className="px-4 py-2.5 font-medium">Citation</th>
                <th className="px-4 py-2.5 text-right font-medium">BM25 Rank</th>
                <th className="px-4 py-2.5 text-right font-medium">BM25 Score</th>
                <th className="px-4 py-2.5 text-right font-medium">Vector Rank</th>
                <th className="px-4 py-2.5 text-right font-medium">Vector Score</th>
                <th className="px-4 py-2.5 text-right font-medium">RRF Score</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/80">
              {citations.map((chunk, index) => {
                const key = chunkCitationKey(chunk);
                const isActive = activeCitationKey === key;

                return (
                  <tr
                    key={chunk.chunk_id}
                    onClick={() => onSelectChunk(chunk)}
                    className={`cursor-pointer transition-colors ${
                      isActive
                        ? "bg-emerald-500/10"
                        : "hover:bg-slate-800/50"
                    }`}
                  >
                    <td className="px-4 py-2.5 font-mono tabular-nums text-slate-400">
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
                          className="rounded border border-emerald-500/30 bg-emerald-500/10 px-2 py-0.5 font-mono text-[11px] text-emerald-300 transition hover:border-emerald-400/60 hover:bg-emerald-500/20"
                        >
                          {key}
                        </button>
                        {chunk.symbol_name && (
                          <span className="rounded border border-slate-700 bg-slate-800/90 px-1.5 py-0.5 font-mono text-[10px] text-slate-300">
                            {chunk.symbol_name}
                          </span>
                        )}
                      </div>
                    </td>
                    <td className="px-4 py-2.5 text-right font-mono tabular-nums text-amber-300">
                      {chunk.bm25_rank !== null ? `#${chunk.bm25_rank}` : "—"}
                    </td>
                    <td className="px-4 py-2.5 text-right font-mono tabular-nums text-slate-300">
                      {chunk.bm25_score.toFixed(4)}
                    </td>
                    <td className="px-4 py-2.5 text-right font-mono tabular-nums text-sky-300">
                      {chunk.vector_rank !== null ? `#${chunk.vector_rank}` : "—"}
                    </td>
                    <td className="px-4 py-2.5 text-right font-mono tabular-nums text-slate-300">
                      {chunk.vector_score.toFixed(4)}
                    </td>
                    <td className="px-4 py-2.5 text-right font-mono font-semibold tabular-nums text-emerald-300">
                      {chunk.rrf_score.toFixed(5)}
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
