import { useEffect, useMemo, useRef } from "react";
import { AlertCircle, FileCode2, Loader2, X } from "lucide-react";
import type { FileContentResponse } from "../api/client";

interface SourceViewerProps {
  file: FileContentResponse | null;
  loading: boolean;
  error: string | null;
  highlightStart: number | null;
  highlightEnd: number | null;
  onClose?: () => void;
}

export default function SourceViewer({
  file,
  loading,
  error,
  highlightStart,
  highlightEnd,
  onClose,
}: SourceViewerProps) {
  const firstHighlightedRef = useRef<HTMLDivElement | null>(null);

  const lines = useMemo(() => {
    if (!file) return [];
    return file.raw_content.replace(/\r\n/g, "\n").split("\n");
  }, [file]);

  const normalizedRange = useMemo(() => {
    if (highlightStart === null) return null;
    const end = highlightEnd ?? highlightStart;
    return {
      start: Math.min(highlightStart, end),
      end: Math.max(highlightStart, end),
    };
  }, [highlightStart, highlightEnd]);

  useEffect(() => {
    if (!file || !normalizedRange) return;
    firstHighlightedRef.current?.scrollIntoView?.({
      block: "center",
      behavior: "smooth",
    });
  }, [file, normalizedRange]);

  const rangeLabel = normalizedRange
    ? normalizedRange.start === normalizedRange.end
      ? `L${normalizedRange.start}`
      : `L${normalizedRange.start}–L${normalizedRange.end}`
    : null;

  return (
    <section
      data-testid="source-viewer"
      className="flex h-[540px] flex-col overflow-hidden rounded-xl border border-slate-800 bg-slate-900/90 shadow-lg shadow-black/20"
    >
      <header className="flex items-center justify-between gap-3 border-b border-slate-800 bg-slate-900 px-4 py-2.5">
        <div className="flex min-w-0 items-center gap-2.5">
          <FileCode2 className="h-4 w-4 shrink-0 text-emerald-400" />
          {file ? (
            <>
              <span
                className="truncate font-mono text-xs font-medium text-slate-100"
                title={file.file_path}
              >
                {file.file_path}
              </span>
              <span className="shrink-0 rounded border border-slate-700 bg-slate-800 px-1.5 py-0.5 font-mono text-[10px] uppercase tracking-wider text-slate-300">
                {file.language}
              </span>
              <span className="hidden shrink-0 font-mono text-[11px] text-slate-500 sm:inline">
                {file.line_count} lines
              </span>
            </>
          ) : (
            <span className="font-mono text-xs text-slate-400">Source Viewer</span>
          )}
        </div>
        <div className="flex shrink-0 items-center gap-2">
          {rangeLabel && file && (
            <span className="rounded-md border border-amber-500/40 bg-amber-500/15 px-2 py-0.5 font-mono text-[11px] font-medium text-amber-300">
              {rangeLabel}
            </span>
          )}
          {onClose && (file || loading || error) && (
            <button
              type="button"
              onClick={onClose}
              aria-label="Close source viewer"
              className="rounded p-1 text-slate-400 transition hover:bg-slate-800 hover:text-slate-100"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          )}
        </div>
      </header>

      <div className="flex-1 overflow-auto bg-slate-950/70">
        {loading ? (
          <div className="flex h-full items-center justify-center gap-2 text-sm text-slate-400">
            <Loader2 className="h-4 w-4 animate-spin text-emerald-400" />
            <span>Loading source file…</span>
          </div>
        ) : error ? (
          <div className="flex h-full flex-col items-center justify-center gap-2 px-6 text-center">
            <AlertCircle className="h-5 w-5 text-rose-400" />
            <p className="text-sm font-medium text-rose-300">Could not load file</p>
            <p className="max-w-sm text-xs text-slate-400">{error}</p>
          </div>
        ) : !file ? (
          <div className="flex h-full flex-col items-center justify-center gap-2 px-6 text-center text-slate-500">
            <FileCode2 className="h-8 w-8 stroke-[1.5] text-slate-700" />
            <p className="text-sm text-slate-400">Select a citation badge to inspect source</p>
            <p className="max-w-xs text-xs text-slate-500">
              Click any inline <span className="font-mono text-emerald-400">&#91;file:Lstart-Lend&#93;</span>{" "}
              badge or a row in the score breakdown table.
            </p>
          </div>
        ) : (
          <div className="min-w-max py-2 font-mono text-xs leading-5">
            {lines.map((lineText, idx) => {
              const lineNo = idx + 1;
              const isHighlighted =
                normalizedRange !== null &&
                lineNo >= normalizedRange.start &&
                lineNo <= normalizedRange.end;
              const isFirstHighlighted =
                normalizedRange !== null && lineNo === normalizedRange.start;

              return (
                <div
                  key={lineNo}
                  ref={isFirstHighlighted ? firstHighlightedRef : null}
                  data-testid={`source-line-${lineNo}`}
                  data-line={lineNo}
                  data-highlighted={isHighlighted ? "true" : "false"}
                  className={`flex border-l-2 px-3 transition-colors ${
                    isHighlighted
                      ? "border-amber-400 bg-amber-500/15 text-slate-50"
                      : "border-transparent text-slate-300 hover:bg-slate-900/70"
                  }`}
                >
                  <span
                    className={`w-12 shrink-0 select-none pr-4 text-right tabular-nums ${
                      isHighlighted ? "font-semibold text-amber-300" : "text-slate-600"
                    }`}
                  >
                    {lineNo}
                  </span>
                  <span className="whitespace-pre">{lineText.length > 0 ? lineText : " "}</span>
                </div>
              );
            })}
          </div>
        )}
      </div>
    </section>
  );
}
