import { useCallback, useEffect, useState } from "react";
import { Activity, BarChart3, Database, SearchCode } from "lucide-react";
import {
  fetchHealth,
  listRepos,
  type HealthResponse,
  type RepositorySummary,
} from "./api/client";
import AskInspectPage from "./pages/AskInspectPage";
import EvalBenchmarksPage from "./pages/EvalBenchmarksPage";
import RepositoriesPage from "./pages/RepositoriesPage";

type TabId = "ask" | "repos" | "eval";

const TABS: { id: TabId; label: string; icon: typeof SearchCode }[] = [
  { id: "ask", label: "Ask & Inspect", icon: SearchCode },
  { id: "repos", label: "Repositories", icon: Database },
  { id: "eval", label: "Eval Benchmarks", icon: BarChart3 },
];

export default function App() {
  const [activeTab, setActiveTab] = useState<TabId>("ask");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);
  const [repos, setRepos] = useState<RepositorySummary[]>([]);
  const [reposLoading, setReposLoading] = useState(true);
  const [reposError, setReposError] = useState<string | null>(null);
  const [selectedRepoId, setSelectedRepoId] = useState<string>("");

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

  const handleSelectForAsk = useCallback((repoId: string) => {
    setSelectedRepoId(repoId);
    setActiveTab("ask");
  }, []);

  const healthOk = health?.status === "ok";
  const healthDegraded = health && health.status !== "ok";

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100">
      <header className="sticky top-0 z-20 border-b border-slate-800/90 bg-slate-950/90 backdrop-blur">
        <div className="mx-auto flex max-w-[1440px] flex-wrap items-center justify-between gap-3 px-4 py-3 sm:px-6">
          <div className="flex items-center gap-6">
            <div className="flex items-center gap-2.5">
              <div className="flex h-8 w-8 items-center justify-center rounded-lg border border-emerald-500/40 bg-emerald-500/15 font-mono text-xs font-bold text-emerald-300">
                HR
              </div>
              <div>
                <h1 className="text-sm font-semibold tracking-tight text-slate-100">
                  HybridRAG Inspector
                </h1>
                <p className="text-[11px] text-slate-500">
                  BM25 + pgvector RRF · Grounded Code &amp; Docs Q&amp;A
                </p>
              </div>
            </div>

            <nav className="flex items-center gap-1 rounded-lg border border-slate-800 bg-slate-900/90 p-1">
              {TABS.map(({ id, label, icon: Icon }) => {
                const isActive = activeTab === id;
                return (
                  <button
                    key={id}
                    type="button"
                    onClick={() => setActiveTab(id)}
                    className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium transition ${
                      isActive
                        ? "bg-emerald-500/20 text-emerald-300 ring-1 ring-emerald-500/40"
                        : "text-slate-400 hover:bg-slate-800/70 hover:text-slate-100"
                    }`}
                  >
                    <Icon className="h-3.5 w-3.5" />
                    {label}
                  </button>
                );
              })}
            </nav>
          </div>

          <button
            type="button"
            onClick={() => void loadHealth()}
            title="Click to re-check backend health"
            className={`inline-flex items-center gap-2 rounded-full border px-3 py-1 font-mono text-[11px] transition ${
              healthOk
                ? "border-emerald-500/40 bg-emerald-500/10 text-emerald-300 hover:bg-emerald-500/15"
                : healthDegraded
                  ? "border-amber-500/40 bg-amber-500/10 text-amber-300"
                  : healthError
                    ? "border-rose-500/40 bg-rose-500/10 text-rose-300"
                    : "border-slate-700 bg-slate-900 text-slate-400"
            }`}
          >
            <Activity className="h-3 w-3" />
            {health ? (
              <span>
                {health.status} · pgvector {health.pgvector ?? "missing"} ·{" "}
                {health.llm_provider}
              </span>
            ) : healthError ? (
              <span>backend offline</span>
            ) : (
              <span>checking…</span>
            )}
          </button>
        </div>
      </header>

      <main className="mx-auto max-w-[1440px] px-4 py-6 sm:px-6">
        {activeTab === "ask" && (
          <AskInspectPage
            repos={repos}
            selectedRepoId={selectedRepoId}
            onSelectRepoId={setSelectedRepoId}
            onNavigateToRepos={() => setActiveTab("repos")}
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
      </main>
    </div>
  );
}
