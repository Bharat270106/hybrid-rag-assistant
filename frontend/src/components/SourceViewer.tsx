import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { AlertCircle, Check, Copy, FileCode2, Loader2, X } from "lucide-react";
import type { FileContentResponse } from "../api/client";

interface SourceViewerProps {
  open?: boolean;
  file: FileContentResponse | null;
  loading: boolean;
  error: string | null;
  highlightStart: number | null;
  highlightEnd: number | null;
  onClose?: () => void;
}

export default function SourceViewer({
  open = true,
  file,
  loading,
  error,
  highlightStart,
  highlightEnd,
  onClose,
}: SourceViewerProps) {
  const firstHighlightedRef = useRef<HTMLDivElement | null>(null);
  const copyTimerRef = useRef<number | null>(null);
  const [copied, setCopied] = useState(false);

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

  const citationText = useMemo(() => {
    if (!file) return "";
    if (!normalizedRange) return file.file_path;
    return normalizedRange.start === normalizedRange.end
      ? `[${file.file_path}:L${normalizedRange.start}]`
      : `[${file.file_path}:L${normalizedRange.start}-L${normalizedRange.end}]`;
  }, [file, normalizedRange]);

  useEffect(() => {
    setCopied(false);
    if (copyTimerRef.current !== null) {
      window.clearTimeout(copyTimerRef.current);
      copyTimerRef.current = null;
    }
  }, [citationText, open]);

  useEffect(() => {
    return () => {
      if (copyTimerRef.current !== null) {
        window.clearTimeout(copyTimerRef.current);
      }
    };
  }, []);

  useEffect(() => {
    if (!open || !file || !normalizedRange) return;
    firstHighlightedRef.current?.scrollIntoView?.({
      block: "center",
      behavior: "smooth",
    });
  }, [open, file, normalizedRange]);

  useEffect(() => {
    if (!open || !onClose) return;
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key !== "Escape") return;
      if (document.querySelector('[data-testid="command-palette"]')) return;
      event.preventDefault();
      onClose();
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [open, onClose]);

  const handleCopyCitation = useCallback(async () => {
    if (!citationText) return;
    try {
      if (!navigator.clipboard?.writeText) return;
      await navigator.clipboard.writeText(citationText);
      setCopied(true);
      if (copyTimerRef.current !== null) {
        window.clearTimeout(copyTimerRef.current);
      }
      copyTimerRef.current = window.setTimeout(() => {
        setCopied(false);
        copyTimerRef.current = null;
      }, 1800);
    } catch {
      // Clipboard access can fail in restricted contexts; ignore silently.
    }
  }, [citationText]);

  if (!open) return null;

  const rangeLabel = normalizedRange
    ? normalizedRange.start === normalizedRange.end
      ? `L${normalizedRange.start}`
      : `L${normalizedRange.start}–L${normalizedRange.end}`
    : null;

  return (
    <>
      <div
        aria-hidden="true"
        onClick={onClose}
        className="palette-backdrop fixed inset-0 z-30 lg:hidden"
      />
      <aside className="fixed inset-y-0 right-0 z-40 flex w-[min(94vw,600px)] flex-col p-3 lg:static lg:inset-auto lg:z-auto lg:col-span-6 lg:block lg:w-auto lg:p-0">
        <section
          data-testid="source-viewer"
          aria-label="Source code drawer"
          className="flex h-full flex-col overflow-hidden rounded-2xl border border-strong bg-elevated shadow-xl lg:sticky lg:top-6 lg:h-[600px] lg:shadow-sm"
        >
          <header className="flex flex-wrap items-center justify-between gap-2 border-b border-subtle bg-surface px-4 py-2.5">
            <div className="flex min-w-0 items-center gap-2">
              <FileCode2 className="h-4 w-4 shrink-0 text-sage" />
              {file ? (
                <>
                  <span
                    className="truncate font-mono text-xs font-medium text-ink"
                    title={file.file_path}
                  >
                    {file.file_path}
                  </span>
                  <span className="shrink-0 rounded-md border border-subtle bg-elevated px-1.5 py-0.5 font-mono text-[10px] uppercase tracking-wider text-ink-secondary">
                    {file.language}
                  </span>
                  <span className="hidden shrink-0 font-mono text-[11px] text-ink-muted sm:inline">
                    {file.line_count} lines
                  </span>
                </>
              ) : (
                <span className="font-mono text-xs text-ink-secondary">Source Drawer</span>
              )}
            </div>
            <div className="flex shrink-0 items-center gap-1.5">
              {rangeLabel && file && (
                <span className="rounded-md border border-warm bg-warm-soft px-2 py-0.5 font-mono text-[11px] font-medium text-warm">
                  {rangeLabel}
                </span>
              )}
              {file && (
                <button
                  type="button"
                  onClick={() => void handleCopyCitation()}
                  aria-label={copied ? "Copied" : "Copy Citation"}
                  title={`Copy ${citationText}`}
                  className={`inline-flex items-center gap-1 rounded-lg border px-2 py-1 text-[11px] font-medium transition ${
                    copied
                      ? "border-sage bg-sage-soft text-sage"
                      : "border-subtle bg-elevated text-ink-secondary hover:border-strong hover:text-ink"
                  }`}
                >
                  {copied ? (
                    <>
                      <Check className="h-3 w-3 shrink-0" />
                      <span>Copied</span>
                    </>
                  ) : (
                    <>
                      <Copy className="h-3 w-3 shrink-0" />
                      <span className="hidden sm:inline">Copy Citation</span>
                    </>
                  )}
                </button>
              )}
              {onClose && (
                <button
                  type="button"
                  onClick={onClose}
                  aria-label="Close source viewer"
                  title="Close drawer (Esc)"
                  className="rounded-lg p-1 text-ink-muted transition hover:bg-muted hover:text-ink"
                >
                  <X className="h-4 w-4" />
                </button>
              )}
            </div>
          </header>

          <div className="flex-1 overflow-auto bg-canvas">
            {loading ? (
              <div className="flex h-full items-center justify-center gap-2 text-sm text-ink-secondary">
                <Loader2 className="h-4 w-4 animate-spin text-sage" />
                <span>Loading source file…</span>
              </div>
            ) : error ? (
              <div className="flex h-full flex-col items-center justify-center gap-2 px-6 text-center">
                <AlertCircle className="h-5 w-5 text-terracotta" />
                <p className="text-sm font-medium text-terracotta">Could not load file</p>
                <p className="max-w-sm text-xs text-ink-muted">{error}</p>
              </div>
            ) : !file ? (
              <div className="flex h-full flex-col items-center justify-center gap-2 px-6 text-center text-ink-muted">
                <FileCode2 className="h-8 w-8 stroke-[1.5] text-ink-muted" />
                <p className="text-sm text-ink-secondary">Select a citation badge to inspect source</p>
                <p className="max-w-xs text-xs text-ink-muted">
                  Click any inline{" "}
                  <span className="font-mono text-sage">&#91;file:Lstart-Lend&#93;</span> badge or a
                  row in the score breakdown table.
                </p>
              </div>
            ) : (
              <div className="min-w-max py-2.5 font-mono text-xs leading-5">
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
                          ? "border-highlight-border bg-highlight-bg text-ink"
                          : "border-transparent text-ink-secondary hover:bg-surface"
                      }`}
                    >
                      <span
                        className={`w-12 shrink-0 select-none pr-4 text-right tabular-nums ${
                          isHighlighted ? "font-semibold text-warm" : "text-ink-muted"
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
      </aside>
    </>
  );
}
