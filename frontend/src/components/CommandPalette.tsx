import { useEffect, useMemo, useRef, useState } from "react";
import {
  BarChart3,
  CornerDownLeft,
  Database,
  Moon,
  Search,
  SearchCode,
  Sparkles,
  Sun,
  Zap,
} from "lucide-react";
import type { RepositorySummary, RetrievalStrategy } from "../api/client";
import type { TabId, ThemeMode } from "../App";

export interface CommandPaletteProps {
  open: boolean;
  onClose: () => void;
  activeTab: TabId;
  onNavigate: (tab: TabId) => void;
  theme: ThemeMode;
  onToggleTheme: () => void;
  repos: RepositorySummary[];
  selectedRepoId: string;
  onSelectRepo: (repoId: string) => void;
  strategy: RetrievalStrategy;
  onSelectStrategy: (strategy: RetrievalStrategy) => void;
  onRunSamplePrompt: (query: string) => void;
}

interface PaletteCommand {
  id: string;
  group: "Navigation" | "Appearance" | "Retrieval Strategy" | "Repositories" | "Sample Prompts";
  label: string;
  hint: string;
  keywords: string;
  icon: typeof SearchCode;
  badge?: string;
  onSelect: () => void;
}

const TASKFLOW_PROMPTS = [
  "How does token verification and expiry work?",
  "Trace how tasks are created and persisted",
  "Explain the API error handling and status codes",
];

const GENERAL_PROMPTS = [
  "Explain the architecture and main entry points",
  "How are errors and configuration handled?",
  "Summarize the core modules and their interactions",
];

const GROUP_ORDER: PaletteCommand["group"][] = [
  "Navigation",
  "Retrieval Strategy",
  "Sample Prompts",
  "Repositories",
  "Appearance",
];

export default function CommandPalette({
  open,
  onClose,
  activeTab,
  onNavigate,
  theme,
  onToggleTheme,
  repos,
  selectedRepoId,
  onSelectRepo,
  strategy,
  onSelectStrategy,
  onRunSamplePrompt,
}: CommandPaletteProps) {
  const [filterText, setFilterText] = useState("");
  const [activeIndex, setActiveIndex] = useState(0);
  const inputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    if (!open) return;
    setFilterText("");
    setActiveIndex(0);
    const frame = window.requestAnimationFrame(() => {
      inputRef.current?.focus();
    });
    return () => window.cancelAnimationFrame(frame);
  }, [open]);

  const commands = useMemo<PaletteCommand[]>(() => {
    const readyRepos = repos.filter((repo) => repo.status === "ready");
    const selectedRepo = repos.find((repo) => repo.id === selectedRepoId);
    const isTaskFlowRepo = Boolean(
      selectedRepo && /eval-corpus|taskflow/i.test(selectedRepo.name)
    );
    const samplePrompts = isTaskFlowRepo ? TASKFLOW_PROMPTS : GENERAL_PROMPTS;

    const list: PaletteCommand[] = [
      {
        id: "nav-ask",
        group: "Navigation",
        label: "Ask & Inspect",
        hint: "Query indexed repos and inspect inline citations",
        keywords: "ask query inspect home search citations",
        icon: SearchCode,
        badge: activeTab === "ask" ? "Current" : undefined,
        onSelect: () => onNavigate("ask"),
      },
      {
        id: "nav-repos",
        group: "Navigation",
        label: "Repositories",
        hint: "Ingest GitHub URLs, local paths, or .zip archives",
        keywords: "repositories repos ingest upload github zip folder",
        icon: Database,
        badge: activeTab === "repos" ? "Current" : undefined,
        onSelect: () => onNavigate("repos"),
      },
      {
        id: "nav-eval",
        group: "Navigation",
        label: "Eval Benchmarks",
        hint: "Compare Recall@5, MRR@10, latency, and hallucinations",
        keywords: "eval benchmark charts recall mrr latency matrix",
        icon: BarChart3,
        badge: activeTab === "eval" ? "Current" : undefined,
        onSelect: () => onNavigate("eval"),
      },
      {
        id: "strategy-hybrid",
        group: "Retrieval Strategy",
        label: "Hybrid RRF",
        hint: "Reciprocal Rank Fusion across sparse and dense",
        keywords: "strategy hybrid_rrf rrf fusion both",
        icon: Zap,
        badge: strategy === "hybrid_rrf" ? "Active" : undefined,
        onSelect: () => onSelectStrategy("hybrid_rrf"),
      },
      {
        id: "strategy-bm25",
        group: "Retrieval Strategy",
        label: "BM25 Lexical",
        hint: "Exact keyword and symbol matching",
        keywords: "strategy bm25 lexical keyword sparse",
        icon: Zap,
        badge: strategy === "bm25" ? "Active" : undefined,
        onSelect: () => onSelectStrategy("bm25"),
      },
      {
        id: "strategy-vector",
        group: "Retrieval Strategy",
        label: "Vector Semantic",
        hint: "Dense embedding cosine similarity search",
        keywords: "strategy vector semantic dense pgvector embeddings",
        icon: Zap,
        badge: strategy === "vector" ? "Active" : undefined,
        onSelect: () => onSelectStrategy("vector"),
      },
      {
        id: "theme-toggle",
        group: "Appearance",
        label: theme === "paper" ? "Switch to Warm Dusk" : "Switch to Warm Paper",
        hint:
          theme === "paper"
            ? "Low-glare moss-charcoal evening palette"
            : "Unbleached parchment editorial palette",
        keywords: "theme appearance color mode dark light paper dusk",
        icon: theme === "paper" ? Moon : Sun,
        badge: theme === "paper" ? "Paper" : "Dusk",
        onSelect: onToggleTheme,
      },
    ];

    for (const prompt of samplePrompts) {
      list.push({
        id: `prompt-${prompt.toLowerCase().replace(/[^a-z0-9]+/g, "-")}`,
        group: "Sample Prompts",
        label: prompt,
        hint: "Run on Ask & Inspect",
        keywords: `sample prompt starter question ${prompt.toLowerCase()}`,
        icon: Sparkles,
        onSelect: () => onRunSamplePrompt(prompt),
      });
    }

    for (const repo of readyRepos) {
      list.push({
        id: `repo-${repo.id}`,
        group: "Repositories",
        label: repo.name,
        hint: `${repo.file_count} files · ${repo.source_type}`,
        keywords: `repo repository switch ${repo.name} ${repo.source_type}`,
        icon: Database,
        badge: repo.id === selectedRepoId ? "Active" : undefined,
        onSelect: () => onSelectRepo(repo.id),
      });
    }

    return list;
  }, [
    activeTab,
    onNavigate,
    onRunSamplePrompt,
    onSelectRepo,
    onSelectStrategy,
    onToggleTheme,
    repos,
    selectedRepoId,
    strategy,
    theme,
  ]);

  const filteredCommands = useMemo(() => {
    const query = filterText.trim().toLowerCase();
    const matches = query
      ? commands.filter(
          (cmd) =>
            cmd.label.toLowerCase().includes(query) ||
            cmd.hint.toLowerCase().includes(query) ||
            cmd.group.toLowerCase().includes(query) ||
            cmd.keywords.toLowerCase().includes(query)
        )
      : commands;

    return [...matches].sort(
      (a, b) => GROUP_ORDER.indexOf(a.group) - GROUP_ORDER.indexOf(b.group)
    );
  }, [commands, filterText]);

  useEffect(() => {
    setActiveIndex(0);
  }, [filterText]);

  if (!open) return null;

  const clampedIndex =
    filteredCommands.length === 0
      ? -1
      : Math.min(Math.max(activeIndex, 0), filteredCommands.length - 1);
  const activeCommand = clampedIndex >= 0 ? filteredCommands[clampedIndex] : null;

  const executeCommand = (command: PaletteCommand) => {
    command.onSelect();
    onClose();
  };

  const handleKeyDown = (event: React.KeyboardEvent<HTMLInputElement>) => {
    if (event.key === "Escape") {
      event.preventDefault();
      event.stopPropagation();
      onClose();
      return;
    }
    if (event.key === "ArrowDown") {
      event.preventDefault();
      if (filteredCommands.length === 0) return;
      setActiveIndex((prev) => (prev + 1) % filteredCommands.length);
      return;
    }
    if (event.key === "ArrowUp") {
      event.preventDefault();
      if (filteredCommands.length === 0) return;
      setActiveIndex((prev) => (prev - 1 + filteredCommands.length) % filteredCommands.length);
      return;
    }
    if (event.key === "Enter") {
      event.preventDefault();
      event.stopPropagation();
      if (activeCommand) {
        executeCommand(activeCommand);
      }
    }
  };

  const grouped: { group: PaletteCommand["group"]; items: { cmd: PaletteCommand; index: number }[] }[] = [];
  filteredCommands.forEach((cmd, index) => {
    const existing = grouped.find((entry) => entry.group === cmd.group);
    if (existing) {
      existing.items.push({ cmd, index });
    } else {
      grouped.push({ group: cmd.group, items: [{ cmd, index }] });
    }
  });

  return (
    <div
      className="palette-backdrop fixed inset-0 z-50 flex items-start justify-center px-4 pt-[12vh]"
      onClick={onClose}
    >
      <div
        role="dialog"
        aria-modal="true"
        aria-label="Command palette"
        data-testid="command-palette"
        className="w-full max-w-xl overflow-hidden rounded-2xl border border-strong bg-elevated text-ink shadow-2xl"
        onClick={(event) => event.stopPropagation()}
      >
        <div className="flex items-center gap-3 border-b border-subtle bg-surface px-4 py-3">
          <Search className="h-4 w-4 shrink-0 text-ink-muted" />
          <input
            ref={inputRef}
            type="text"
            role="combobox"
            aria-expanded="true"
            aria-controls="command-palette-listbox"
            aria-activedescendant={activeCommand ? `cmd-opt-${activeCommand.id}` : undefined}
            aria-label="Search commands"
            value={filterText}
            onChange={(event) => setFilterText(event.target.value)}
            onKeyDown={handleKeyDown}
            placeholder="Jump to a view, repository, strategy, or prompt…"
            className="w-full bg-transparent text-sm text-ink placeholder-ink-muted outline-none"
          />
          <kbd className="shrink-0 rounded-md border border-subtle bg-elevated px-1.5 py-0.5 font-mono text-[10px] text-ink-muted">
            ESC
          </kbd>
        </div>

        <div
          id="command-palette-listbox"
          role="listbox"
          aria-label="Commands"
          className="max-h-[380px] overflow-y-auto p-2"
        >
          {grouped.length === 0 ? (
            <div className="px-4 py-10 text-center text-sm text-ink-muted">
              No matching commands for “{filterText}”
            </div>
          ) : (
            grouped.map(({ group, items }) => (
              <div key={group} className="mb-2 last:mb-0">
                <div className="px-3 py-1.5 text-[10px] font-semibold uppercase tracking-wider text-ink-muted">
                  {group}
                </div>
                <div className="space-y-0.5">
                  {items.map(({ cmd, index }) => {
                    const Icon = cmd.icon;
                    const isActive = index === clampedIndex;
                    return (
                      <button
                        key={cmd.id}
                        id={`cmd-opt-${cmd.id}`}
                        type="button"
                        role="option"
                        aria-selected={isActive}
                        onMouseEnter={() => setActiveIndex(index)}
                        onClick={() => executeCommand(cmd)}
                        className={`flex w-full items-center justify-between gap-3 rounded-xl px-3 py-2 text-left transition ${
                          isActive
                            ? "bg-sage-soft text-ink"
                            : "text-ink-secondary hover:bg-muted"
                        }`}
                      >
                        <div className="flex min-w-0 items-center gap-3">
                          <Icon
                            className={`h-4 w-4 shrink-0 ${
                              isActive ? "text-sage" : "text-ink-muted"
                            }`}
                          />
                          <div className="min-w-0">
                            <div className="truncate text-sm font-medium text-ink">
                              {cmd.label}
                            </div>
                            <div className="truncate text-xs text-ink-muted">
                              {cmd.hint}
                            </div>
                          </div>
                        </div>

                        <div className="flex shrink-0 items-center gap-2">
                          {cmd.badge && (
                            <span className="rounded-full border border-subtle bg-elevated px-2 py-0.5 font-mono text-[10px] font-medium text-sage">
                              {cmd.badge}
                            </span>
                          )}
                          {isActive && (
                            <CornerDownLeft className="h-3.5 w-3.5 text-sage" aria-hidden="true" />
                          )}
                        </div>
                      </button>
                    );
                  })}
                </div>
              </div>
            ))
          )}
        </div>

        <div className="flex items-center justify-between border-t border-subtle bg-surface px-4 py-2 text-[11px] text-ink-muted">
          <div className="flex items-center gap-3 font-mono">
            <span>↑↓ navigate</span>
            <span>↵ select</span>
            <span>esc close</span>
          </div>
          <span className="hidden sm:inline">⌘K / Ctrl+K anywhere</span>
        </div>
      </div>
    </div>
  );
}
