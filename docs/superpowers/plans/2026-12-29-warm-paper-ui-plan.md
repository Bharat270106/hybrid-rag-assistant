# Warm Paper Editorial Frontend Redesign Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Redesign the React + TypeScript frontend into an eye-comforting **Warm Paper Editorial** workbench (`#FAF8F5`, optional **Warm Dusk** toggle `#171C1B`) with a slim left rail, `⌘K` command palette, hover citation peeks, collapsible source drawer, strategy comparison cache pills, drag-and-drop uploads, and interactive eval charts/filters.

**Architecture:** Semantic CSS custom properties on `[data-theme="paper"]` / `[data-theme="dusk"]` mapped into Tailwind color tokens (`tailwind.config.js`), self-hosted `@fontsource/plus-jakarta-sans` + `@fontsource/jetbrains-mono`, lifted shared navigation/query/theme state in `App.tsx`, and modular components (`CommandPalette.tsx`, `SourceViewer.tsx`, `ScoreBreakdownTable.tsx`, `EvalCharts.tsx`) preserving all existing FastAPI `/api/*` and `/health` contracts.

**Tech Stack:** React 18, TypeScript 5, Vite 5, Tailwind CSS 3, Lucide React, `@fontsource/plus-jakarta-sans`, `@fontsource/jetbrains-mono`, Vitest + React Testing Library.

**Spec:** [2026-12-29-warm-paper-ui-design.md](file:///home/bharat/MyOwn/Project/RAG%20Based%20Project/docs/superpowers/specs/2026-12-29-warm-paper-ui-design.md)

## Global Constraints

- Zero backend changes: all FastAPI endpoints and response shapes (`/health`, `/api/repos*`, `/api/query`, `/api/eval/*`) remain unchanged.
- Offline-ready typography: bundle `@fontsource/plus-jakarta-sans` and `@fontsource/jetbrains-mono` inside `frontend/package.json` (no external CDN font links).
- Theme persistence: default `data-theme="paper"` (`#FAF8F5`), toggleable to `data-theme="dusk"` (`#171C1B`), persisted in `localStorage` under `hybridrag-theme`.
- Preserve behavioral coverage of all 9 existing tests in `frontend/src/__tests__/App.test.tsx`, plus add coverage for every new interactive feature.
- `cd frontend && npm test -- --run && npx tsc --noEmit && npm run build` must exit `0` with `0` warnings/errors, and `docker compose up -d --build frontend` must serve the updated UI on `http://localhost:5173`.

## Review Focus

- **Citation hover peek & drawer focus/Escape races:** Hovering a citation badge then rapidly clicking/closing or switching repositories must not leave orphaned popovers or stale `SourceViewer` state — pinned by tests in Task 2.
- **Strategy comparison cache across query edits or repo switches:** Editing `queryText` or changing `selectedRepoId` must invalidate cached strategy responses from the previous query/repo so clicking `BM25`/`Vector` never mixes answers across queries — pinned by tests in Task 2.
- **`⌘K` Command Palette keyboard conflicts:** Pressing `⌘K`/`Ctrl+K` or `Escape` inside inputs or when modals/drawers are open must toggle predictably without submitting underlying forms — pinned by tests in Task 1.
- **Drag-and-drop mixed/invalid files & directory entries:** Dropping unsupported non-`.zip` single files alongside folders or dropping when `webkitGetAsEntry` is absent (e.g., jsdom/older browsers) must fall back cleanly to `dataTransfer.files` without crashing — pinned by tests in Task 3.
- **Filterable per-query inspector empty/reset states in Eval Benchmarks:** Switching eval runs must reset/reapply search, category, and strategy filters cleanly without showing empty-state errors on valid runs — pinned by tests in Task 4.

---

### Task 1: Semantic Theme Tokens, Offline Fonts, Left Navigation Rail & `⌘K` Command Palette

**Files:**
- Modify: `frontend/package.json`, `frontend/index.html`, `frontend/src/index.css`, `frontend/tailwind.config.js`, `frontend/src/main.tsx`, `frontend/src/App.tsx`
- Create: `frontend/src/components/CommandPalette.tsx`
- Modify: `frontend/src/__tests__/App.test.tsx` (update theme/health/rail assertions + add theme toggle & `⌘K` palette tests)

**Interfaces:**
- Produces:
  - CSS variables (`--bg-canvas`, `--bg-surface`, `--bg-elevated`, `--bg-muted`, `--border-subtle`, `--border-strong`, `--text-primary`, `--text-secondary`, `--text-muted`, `--accent-primary`, `--accent-primary-soft`, `--accent-warm`, `--accent-warm-soft`, `--accent-vector`, `--accent-vector-soft`, `--highlight-line-bg`, `--highlight-line-border`) on `:root` / `[data-theme="paper"]` and `[data-theme="dusk"]`.
  - `PendingAskPrompt` interface exported from `App.tsx` (`{ id: number; repoId?: string; strategy?: RetrievalStrategy; query: string; autoRun: boolean }`).
  - `CommandPalette` (`frontend/src/components/CommandPalette.tsx`): props `{ open, onClose, activeTab, onNavigate, theme, onToggleTheme, repos, selectedRepoId, onSelectRepo, strategy, onSelectStrategy, onRunSamplePrompt }`.

- [ ] **Step 1: Install `@fontsource/plus-jakarta-sans` and `@fontsource/jetbrains-mono` in `frontend/`**
  - Run `cd frontend && npm install @fontsource/plus-jakarta-sans @fontsource/jetbrains-mono`.

- [ ] **Step 2: Write failing tests for Warm Paper default theme, Dusk toggle persistence, `data-status="degraded"` badge, and `⌘K` Command Palette**
  - Add tests in `frontend/src/__tests__/App.test.tsx` asserting:
    1. Initial `document.documentElement.dataset.theme === "paper"`, clicking theme toggle switches to `"dusk"` and persists `localStorage.getItem("hybridrag-theme") === "dusk"`.
    2. Pressing `Ctrl+K` / `Meta+K` opens `[data-testid="command-palette"]`, filtering and selecting `"Eval Benchmarks"` switches view and closes palette, and pressing `Escape` closes it cleanly without side effects.
    3. HTTP 503 degraded `/health` sets `data-status="degraded"` on the health button instead of `"backend offline"`.

- [ ] **Step 3: Run test to verify RED**
  - Run: `cd frontend && npm test -- --run` -> FAIL.

- [ ] **Step 4: Implement theme tokens, fonts, rail layout in `App.tsx`, and `CommandPalette.tsx`**
  - Import `@fontsource/plus-jakarta-sans/400.css`, `500.css`, `600.css`, `700.css` and `@fontsource/jetbrains-mono/400.css`, `500.css`, `600.css` in `main.tsx`.
  - Define `[data-theme="paper"]` and `[data-theme="dusk"]` CSS custom properties in `index.css` and map semantic Tailwind tokens (`paper`, `sand`, `elevated`, `ink`, `sage`, `terracotta`, `vector`) in `tailwind.config.js`.
  - Redesign `App.tsx` with a slim left vertical rail on `md+` (compact top bar on mobile), full accessible `aria-label`s (`"Ask & Inspect"`, `"Repositories"`, `"Eval Benchmarks"`), theme toggle button, `/health` pill with `data-status` attribute, lifted `strategy` + `pendingPrompt` state, and `CommandPalette`.

- [ ] **Step 5: Run Vitest + TypeScript check and commit**
  - Run: `cd frontend && npm test -- --run && npx tsc --noEmit` -> PASS.
  - Commit: `git add frontend && git commit -m "feat(ui): add warm paper/dusk theme system, navigation rail, and command palette"`

---

### Task 2: Interactive Ask & Inspect Workbench, Citation Hover Peeks, Collapsible Source Drawer & Strategy Compare Pills

**Files:**
- Modify: `frontend/src/components/SourceViewer.tsx`, `frontend/src/components/ScoreBreakdownTable.tsx`, `frontend/src/pages/AskInspectPage.tsx`
- Modify: `frontend/src/__tests__/App.test.tsx`

**Interfaces:**
- Consumes: `selectedRepoId`, `strategy`, `onSelectStrategy`, `pendingPrompt`, `onConsumePendingPrompt` from `App.tsx` (`Task 1`).
- Produces:
  - Collapsible `SourceViewer` drawer (`open` when file/loading/error is active, closed via `×` or `Escape` key), with **Copy Citation** button (`[file_path:Lstart-Lend]`).
  - `ScoreBreakdownTable` with visual **Fusion Mix** BM25 vs Vector contribution bar per chunk row.
  - `AskInspectPage` with adaptive Starter Prompt Chips, inline `[file:Lstart-Lend]` **Hover/Focus Citation Peek** popover, and **Compare Strategy** re-run pill bar with per-query strategy response caching (`Map<RetrievalStrategy, QueryResponse>`).

- [ ] **Step 1: Write failing tests for collapsible drawer (`×` & `Escape`), hover citation peek + copy citation, starter prompt chips, and strategy comparison cache**
  - Update existing `SourceViewer` close assertion in `App.test.tsx` (closed drawer collapses cleanly; reopening on citation click loads and highlights lines).
  - Add tests verifying:
    1. Hovering/focusing an inline citation badge displays `[data-testid="citation-peek"]` with chunk snippet & scores, and clicking **Copy Citation** writes `[src/auth.py:L10-L20]` to clipboard.
    2. Clicking a starter prompt chip submits `/api/query`, then clicking `bm25` on `[data-testid="strategy-compare-bar"]` re-runs with `"bm25"` and clicking back to `hybrid_rrf` restores cached response without duplicate network call; switching repos invalidates the cache.

- [ ] **Step 2: Run test to verify RED**
  - Run: `cd frontend && npm test -- --run` -> FAIL.

- [ ] **Step 3: Implement `SourceViewer.tsx`, `ScoreBreakdownTable.tsx`, and `AskInspectPage.tsx`**
  - Keep `fileRequestSeqRef` and `queryRequestSeqRef` race guards intact, plus `Escape` key listener on open `SourceViewer` drawer and cleanup when switching repos.

- [ ] **Step 4: Run Vitest + TypeScript check and commit**
  - Run: `cd frontend && npm test -- --run && npx tsc --noEmit` -> PASS.
  - Commit: `git add frontend && git commit -m "feat(ui): build warm paper Ask & Inspect workbench with citation peeks and strategy comparison"`

---

### Task 3: Warm Paper Repositories Manager & Interactive Drag-and-Drop Dropzone

**Files:**
- Modify: `frontend/src/pages/RepositoriesPage.tsx`
- Modify: `frontend/src/__tests__/App.test.tsx`

**Interfaces:**
- Consumes: `RepositoriesPageProps` (`repos`, `loading`, `error`, `onRefresh`, `onSelectForAsk`) and semantic theme tokens (`Task 1`).
- Produces: Unified drag-and-drop upload zone (`[data-testid="upload-dropzone"]`) supporting `.zip` auto-detection, multi-file drops, and `DataTransferItem.webkitGetAsEntry()` folder traversal with fallback to `dataTransfer.files`.

- [ ] **Step 1: Write failing tests for drag-and-drop `.zip` and multi-file/folder drop handling**
  - Add Vitest coverage simulating `fireEvent.drop` with a `.zip` file (auto-selects archive & populates filename) and multiple source files without `webkitGetAsEntry` (auto-selects folder/files mode and uploads via `POST /api/repos/upload`).

- [ ] **Step 2: Run test to verify RED**
  - Run: `cd frontend && npm test -- --run` -> FAIL.

- [ ] **Step 3: Restyle `RepositoriesPage.tsx` and implement recursive/fallback drag-and-drop helper**

- [ ] **Step 4: Run Vitest + TypeScript check and commit**
  - Run: `cd frontend && npm test -- --run && npx tsc --noEmit` -> PASS.
  - Commit: `git add frontend && git commit -m "feat(ui): redesign Repositories page with warm paper theme and drag-and-drop uploads"`

---

### Task 4: Interactive Eval Benchmarks Lab, Hoverable Charts, Per-Query Filters & Live Compose Verification

**Files:**
- Modify: `frontend/src/components/EvalCharts.tsx`, `frontend/src/pages/EvalBenchmarksPage.tsx`
- Modify: `frontend/src/__tests__/App.test.tsx`

**Interfaces:**
- Consumes: `EvalBenchmarksPageProps` (`repos`), `EvalChartsProps` (`rows`), and semantic theme tokens (`Task 1`).
- Produces:
  - `EvalCharts`: metric focus tabs (`All`, `Recall@5`, `MRR@10`, `p95 Latency`, `Hallucination Rate`) + interactive hover/focus bar tooltip (`[data-testid="chart-tooltip"]`) + warm palette bar colors (`bm25`: `#D97706`, `vector`: `#2B6CB0`, `hybrid_rrf`: `#1B7F6E`).
  - `EvalBenchmarksPage`: searchable/filterable Per-Query Inspector (`search`, `category`, `strategy` filters, resetting cleanly on run change).

- [ ] **Step 1: Write failing tests for metric focus tabs, chart bar hover tooltip, and per-query search/category/strategy filters**

- [ ] **Step 2: Run test to verify RED**
  - Run: `cd frontend && npm test -- --run` -> FAIL.

- [ ] **Step 3: Implement interactive `EvalCharts.tsx` and `EvalBenchmarksPage.tsx`**

- [ ] **Step 4: Run full frontend & backend verification + rebuild Compose `frontend` container**
  - Run: `cd frontend && npm test -- --run && npm run build` -> PASS (0 warnings/errors).
  - Run: `TEST_DATABASE_URL=postgresql://rag:rag@localhost:5432/rag .venv/bin/pytest backend/tests -v -W error` -> PASS.
  - Run: `docker compose up -d --build frontend && curl --retry 10 --retry-delay 1 --retry-all-errors -fsS http://localhost:5173/health` -> HTTP 200 OK.
  - Commit: `git add frontend && git commit -m "feat(ui): add interactive eval chart tooltips, metric focus tabs, and per-query filters"`
