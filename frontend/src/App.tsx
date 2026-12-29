import { useCallback, useEffect, useRef, useState } from "react";
import {
  Activity,
  BarChart3,
  Database,
  Moon,
  Search,
  SearchCode,
  Sun,
} from "lucide-react";
import {
  fetchHealth,
  listRepos,
  type HealthResponse,
  type RepositorySummary,
  type RetrievalStrategy,
} from "./api/client";
import CommandPalette from "./components/CommandPalette";
import AskInspectPage from "./pages/AskInspectPage";
import EvalBenchmarksPage from "./pages/EvalBenchmarksPage";
import RepositoriesPage from "./pages/RepositoriesPage";

export type TabId = "ask" | "repos" | "eval";
export type ThemeMode = "paper" | "dusk";

export interface PendingAskPrompt {
  id: number;
  repoId?: string;
  strategy?: RetrievalStrategy;
  query: string;
  autoRun: boolean;
}

const THEME_STORAGE_KEY = "hybridrag-theme";

const TABS: { id: TabId; shortLabel: string; label: string; icon: typeof SearchCode }[] = [
  { id: "ask", shortLabel: "Ask", label: "Ask & Inspect", icon: SearchCode },
  { id: "repos", shortLabel: "Repos", label: "Repositories", icon: Database },
  { id: "eval", shortLabel: "Eval", label: "Eval Benchmarks", icon: BarChart3 },
];

function getInitialTheme(): ThemeMode {
  if (typeof window === "undefined") return "paper";
  try {
    return window.localStorage.getItem(THEME_STORAGE_KEY) === "dusk" ? "dusk" : "paper";
  } catch {
    return "paper";
  }
}

export default function App() {
  const [activeTab, setActiveTab] = useState<TabId>("ask");
  const [theme, setTheme] = useState<ThemeMode>(getInitialTheme);
  const [paletteOpen, setPaletteOpen] = useState(false);

  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);
  const [repos, setRepos] = useState<RepositorySummary[]>([]);
  const [reposLoading, setReposLoading] = useState(true);
  const [reposError, setReposError] = useState<string | null>(null);
  const [selectedRepoId, setSelectedRepoId] = useState<string>("");
  const [strategy, setStrategy] = useState<RetrievalStrategy>("hybrid_rrf");
  const [pendingPrompt, setPendingPrompt] = useState<PendingAskPrompt | null>(null);

  const promptSeqRef = useRef(0);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    try {
      window.localStorage.setItem(THEME_STORAGE_KEY, theme);
    } catch {
      // Ignore storage write errors in restricted browser contexts.
    }
  }, [theme]);

  useEffect(() => {
    const handleKeyDown = (event: KeyboardEvent) => {
      const isPaletteShortcut =
        event.metaKey !== event.ctrlKey &&
        !event.altKey &&
        !event.shiftKey &&
        event.key.toLowerCase() === "k";

      if (isPaletteShortcut) {
        event.preventDefault();
        event.stopPropagation();
        setPaletteOpen((prev) => !prev);
        return;
      }

      if (event.key === "Escape" && paletteOpen) {
        event.preventDefault();
        event.stopPropagation();
        setPaletteOpen(false);
      }
    };

    window.addEventListener("keydown", handleKeyDown, { capture: true });
    return () => window.removeEventListener("keydown", handleKeyDown, { capture: true });
  }, [paletteOpen]);

  const loadHealth = useCallback(async () => {
    try {
      const data = await fetchHealth();
      setHealth(data);
      setHealthError(null);
    } catch (err) {
      setHealth(null);
      setHealthError(err instanceof Error ? err.message : "offline");
    }
  }, []);

  const refreshRepos = useCallback(async () => {
    try {
      const data = await listRepos();
      setRepos(data);
      setReposError(null);
      setSelectedRepoId((prev) => {
        const stillReady = data.some(
          (repo) => repo.id === prev && repo.status === "ready"
        );
        if (stillReady) return prev;
        return data.find((repo) => repo.status === "ready")?.id ?? "";
      });
    } catch (err) {
      setReposError(err instanceof Error ? err.message : "Failed to load repositories");
    } finally {
      setReposLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadHealth();
    void refreshRepos();
  }, [loadHealth, refreshRepos]);

  const handleToggleTheme = useCallback(() => {
    setTheme((prev) => (prev === "paper" ? "dusk" : "paper"));
  }, []);

  const handleSelectForAsk = useCallback((repoId: string) => {
    setSelectedRepoId(repoId);
    setActiveTab("ask");
  }, []);

  const handleRunSamplePrompt = useCallback((query: string) => {
    promptSeqRef.current += 1;
    setPendingPrompt({
      id: promptSeqRef.current,
      query,
      autoRun: true,
    });
    setActiveTab("ask");
  }, []);

  const handleConsumePendingPrompt = useCallback((id: number) => {
    setPendingPrompt((prev) => (prev && prev.id === id ? null : prev));
  }, []);

  const healthOk = health?.status === "ok";
  const healthDegraded = Boolean(health && health.status !== "ok");
  const healthStatus = healthOk
    ? "ok"
    : healthDegraded
      ? "degraded"
      : healthError
        ? "offline"
        : "checking";

  const healthFullText = health
    ? `${health.status} · pgvector ${health.pgvector ?? "missing"} · ${health.llm_provider}`
    : healthError
      ? "backend offline"
      : "checking…";

  const healthBadgeClass = healthOk
    ? "border-sage bg-sage-soft text-sage"
    : healthDegraded
      ? "border-warm bg-warm-soft text-warm"
      : healthError
        ? "border-terracotta bg-terracotta-soft text-terracotta"
        : "border-subtle bg-elevated text-ink-muted";

  const healthDotClass = healthOk
    ? "bg-sage"
    : healthDegraded
      ? "bg-warm"
      : healthError
        ? "bg-terracotta"
        : "bg-ink-muted";

  return (
    <div className="flex min-h-screen flex-col bg-canvas text-ink transition-colors duration-200 md:flex-row">
      <aside className="sticky top-0 z-20 flex shrink-0 items-center justify-between gap-2 border-b border-subtle bg-surface px-3 py-2.5 md:h-screen md:w-[88px] md:flex-col md:border-b-0 md:border-r md:px-2 md:py-4">
        <div className="flex items-center gap-3 md:w-full md:flex-col md:gap-4">
          <div className="flex flex-col items-center gap-1" title="HybridRAG Inspector — BM25 + pgvector RRF">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl border border-sage bg-sage-soft font-mono text-xs font-bold tracking-tight text-sage shadow-sm">
              HR
            </div>
            <h1 className="sr-only">HybridRAG Inspector</h1>
          </div>

          <nav
            aria-label="Primary navigation"
            className="flex items-center gap-1 md:w-full md:flex-col md:gap-1.5"
          >
            {TABS.map(({ id, shortLabel, label, icon: Icon }) => {
              const isActive = activeTab === id;
              return (
                <button
                  key={id}
                  type="button"
                  aria-label={label}
                  aria-current={isActive ? "page" : undefined}
                  title={label}
                  onClick={() => setActiveTab(id)}
                  className={`relative flex items-center gap-1.5 rounded-xl px-2.5 py-2 text-xs font-medium transition md:w-full md:flex-col md:justify-center md:gap-1 md:px-1 md:py-2.5 ${
                    isActive
                      ? "border border-strong bg-elevated text-sage shadow-sm"
                      : "border border-transparent text-ink-secondary hover:bg-muted hover:text-ink"
                  }`}
                >
                  {isActive && (
                    <span
                      aria-hidden="true"
                      className="hidden h-5 w-0.5 rounded-full bg-sage md:absolute md:left-0 md:block"
                    />
                  )}
                  <Icon className="h-4 w-4 shrink-0" />
                  <span className="text-[11px] leading-none">{shortLabel}</span>
                </button>
              );
            })}
          </nav>
        </div>

        <div className="flex items-center gap-1.5 md:mt-auto md:w-full md:flex-col md:gap-2">
          <button
            type="button"
            onClick={() => setPaletteOpen(true)}
            aria-label="Open command palette"
            title="Command palette (⌘K / Ctrl+K)"
            className="flex items-center justify-center gap-1 rounded-xl border border-subtle bg-elevated px-2 py-2 text-[11px] font-medium text-ink-secondary transition hover:border-strong hover:text-ink md:w-full md:flex-col md:gap-1"
          >
            <Search className="h-3.5 w-3.5 shrink-0" />
            <span className="hidden font-mono text-[10px] leading-none text-ink-muted sm:inline">
              ⌘K
            </span>
          </button>

          <button
            type="button"
            data-testid="theme-toggle"
            onClick={handleToggleTheme}
            aria-label={
              theme === "paper"
                ? "Switch to Warm Dusk theme"
                : "Switch to Warm Paper theme"
            }
            title={
              theme === "paper"
                ? "Warm Paper active — click for Warm Dusk"
                : "Warm Dusk active — click for Warm Paper"
            }
            className="flex items-center justify-center gap-1 rounded-xl border border-subtle bg-elevated px-2 py-2 text-[11px] font-medium text-ink-secondary transition hover:border-strong hover:text-ink md:w-full md:flex-col md:gap-1"
          >
            {theme === "paper" ? (
              <Sun className="h-3.5 w-3.5 shrink-0 text-warm" />
            ) : (
              <Moon className="h-3.5 w-3.5 shrink-0 text-vector" />
            )}
            <span className="hidden text-[10px] leading-none sm:inline">
              {theme === "paper" ? "Paper" : "Dusk"}
            </span>
          </button>

          <button
            type="button"
            onClick={() => void loadHealth()}
            data-status={healthStatus}
            title={`${healthFullText} — click to re-check`}
            className={`flex items-center justify-center gap-1 rounded-xl border px-2 py-2 font-mono text-[10px] font-medium transition hover:opacity-90 md:w-full md:flex-col md:gap-1 ${healthBadgeClass}`}
          >
            <span className="inline-flex items-center gap-1" aria-hidden="true">
              <Activity className="h-3 w-3 shrink-0" />
              <span className={`h-1.5 w-1.5 rounded-full ${healthDotClass}`} />
            </span>
            <span className="hidden leading-none sm:inline" aria-hidden="true">
              {healthStatus}
            </span>
            <span className="sr-only">{healthFullText}</span>
          </button>
        </div>
      </aside>

      <main className="min-w-0 flex-1">
        <div className="mx-auto max-w-[1440px] px-4 py-5 sm:px-6 md:py-6">
          {activeTab === "ask" && (
            <AskInspectPage
              repos={repos}
              selectedRepoId={selectedRepoId}
              onSelectRepoId={setSelectedRepoId}
              onNavigateToRepos={() => setActiveTab("repos")}
              strategy={strategy}
              onSelectStrategy={setStrategy}
              pendingPrompt={pendingPrompt}
              onConsumePendingPrompt={handleConsumePendingPrompt}
            />
          )}
          {activeTab === "repos" && (
            <RepositoriesPage
              repos={repos}
              loading={reposLoading}
              error={reposError}
              onRefresh={refreshRepos}
              onSelectForAsk={handleSelectForAsk}
            />
          )}
          {activeTab === "eval" && <EvalBenchmarksPage repos={repos} />}
        </div>
      </main>

      <CommandPalette
        open={paletteOpen}
        onClose={() => setPaletteOpen(false)}
        activeTab={activeTab}
        onNavigate={setActiveTab}
        theme={theme}
        onToggleTheme={handleToggleTheme}
        repos={repos}
        selectedRepoId={selectedRepoId}
        onSelectRepo={handleSelectForAsk}
        strategy={strategy}
        onSelectStrategy={setStrategy}
        onRunSamplePrompt={handleRunSamplePrompt}
      />
    </div>
  );
}
