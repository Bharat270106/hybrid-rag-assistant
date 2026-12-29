# Warm Paper Editorial Frontend Redesign — Design Specification

**Date:** 2026-12-29  
**Status:** Approved  
**Selected Direction:** Approach 1 — Warm Paper Editorial (`#FAF8F5`) + Optional Warm Dusk Toggle (`#171C1B`)

---

## 1. Intent & Why

The initial frontend uses a dark `slate-950` top-bar layout with monospace diagnostic cards that reads like a generic developer/attention inspector template. The user wants an **eye-comforting, unique, and deeply interactive** interface while preserving 100% compatibility with the existing FastAPI + PostgreSQL/pgvector backend.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
1. **Eye-Comforting Dual-Palette System:** Default **Warm Paper Editorial** theme (`#FAF8F5` unbleached parchment canvas, `#F2EFE9` soft sand rail/surfaces, `#FFFFFF` reading cards, `#1F2421` deep charcoal ink, `#1B7F6E` sage-teal primary, `#C25E3E` terracotta & `#B45309` warm amber accents) paired with a one-click **Warm Dusk** low-glare evening mode (`#171C1B` warm moss-charcoal, `#7EC8A7` eucalyptus, `#E7E2D8` warm sand ink) persisted in `localStorage`.
2. **Distinctive Workbench Layout:** Replace the boxy top header bar with a **slim left vertical navigation rail** (`Ask`, `Repos`, `Eval`, theme toggle, live `/health` status) on desktop (collapsing cleanly to a compact top bar on small screens) and a global **`⌘K` / `Ctrl+K` Command Palette**.
3. **High-Interactivity Q&A & Evidence Inspection:**
   - **Starter Prompt Chips** in Ask & Inspect to let new users run curated questions in one click.
   - **Hover-to-Peek Citation Popovers** on inline `[file_path:Lstart-Lend]` badges using already-retrieved `RetrievedChunk` snippets, plus click-to-lock **Source Code Drawer** (`SourceViewer`) with smooth line centering, warm-amber highlighting, and **Copy Citation** button.
   - **Visual BM25 vs Vector vs RRF Contribution Bars** in `ScoreBreakdownTable` and **one-click Strategy Re-run Pills** (`Hybrid RRF`, `BM25`, `Vector`) when viewing an answer.
4. **Interactive Ingestion & Evaluation:**
   - True **drag-and-drop `.zip` / file dropzone** in `RepositoriesPage` alongside click-to-browse and folder upload.
   - **Interactive SVG Eval Charts** with hover tooltips + metric focus filter, and a **searchable/filterable Per-Query Inspector** (by category, chunk size, strategy) in `EvalBenchmarksPage`.

### Non-Goals
- Any backend Python/FastAPI/SQL schema or API endpoint changes (`/api/*` and `/health` stay unchanged).
- Adding heavy external UI frameworks (Monaco, Recharts, MUI, Chakra).

### Anti-Goals
- Pure `#FFFFFF` on `#000000` or harsh neon-on-pitch-black contrast.
- Removing behavioral test coverage or breaking Nginx proxy routes. (**[Our Call]:** Keep all 9 existing behavioral test scenarios passing; update brittle class/string assertions like hardcoded `amber` Tailwind class checks to semantic `data-status="degraded"` / theme assertions, and keep full accessible names like `"Ask & Inspect"`, `"Repositories"`, `"Eval Benchmarks"` on the rail buttons via `aria-label` + visible labels/tooltips.)

---

## 3. Architecture & Component Changes

### 3.1 Semantic Theme Tokens (`frontend/index.html`, `frontend/src/index.css`, `frontend/tailwind.config.js`)
- Define CSS custom properties on `:root` (`[data-theme="paper"]`, default) and `[data-theme="dusk"]` for `--bg-canvas`, `--bg-surface`, `--bg-elevated`, `--bg-muted`, `--border-subtle`, `--border-strong`, `--text-primary`, `--text-secondary`, `--text-muted`, `--accent-primary`, `--accent-primary-soft`, `--accent-warm`, `--accent-warm-soft`, `--accent-vector`, `--accent-vector-soft`, `--highlight-line-bg`, `--highlight-line-border`.
- Extend `tailwind.config.js` with semantic color tokens referencing those CSS variables (so Tailwind classes adapt automatically when toggling `paper` ↔ `dusk`) and warm editorial typography (`Plus Jakarta Sans` + `JetBrains Mono`). (**[Our Call]:** Self-host `@fontsource/plus-jakarta-sans` and `@fontsource/jetbrains-mono` in `frontend/package.json` so typography renders consistently inside offline Docker/Nginx deployments with zero external Google Fonts CDN dependency.)
- Update `App.tsx` to apply `data-theme` on `document.documentElement`, persist choice in `localStorage` (`hybridrag-theme`), and expose a toggle button in the navigation rail.

### 3.2 Navigation Rail & Command Palette (`frontend/src/App.tsx`, `frontend/src/components/CommandPalette.tsx`)
- **Left Navigation Rail:**
  - Brand monogram (`HR`), vertical icon+label nav buttons (`Ask` with `aria-label="Ask & Inspect"`, `Repos` with `aria-label="Repositories"`, `Eval` with `aria-label="Eval Benchmarks"`), `⌘K` search button, theme toggle (`Paper` / `Dusk`), and `/health` status indicator (preserving `ok`, `degraded` with `data-status="degraded"`, and `backend offline` states, including HTTP `503` degraded payloads).
- **Command Palette (`CommandPalette.tsx`):**
  - Opens on `Cmd+K` / `Ctrl+K` (or clicking the `⌘K` button in the rail) and closes on `Escape` or backdrop click.
  - **[Our Call]:** Lift `selectedRepoId`, `strategy`, and a `pendingPrompt` handoff (`{ repoId?, strategy?, query, autoRun: true }`) into `App.tsx` so `CommandPalette` works globally from any tab—switching repository/strategy or launching a sample question switches to `Ask & Inspect` and executes cleanly.

### 3.3 Ask & Inspect Workbench (`frontend/src/pages/AskInspectPage.tsx`, `SourceViewer.tsx`, `ScoreBreakdownTable.tsx`)
- **Starter Prompt Chips:** Row of clickable curated prompts. (**[Our Call]:** Show TaskFlow-specific chips when the selected repository name matches `eval-corpus` / `taskflow`, and general codebase prompts such as `"Explain the architecture and main entry points"` / `"How are errors and configuration handled?"` for custom repositories; clicking any chip fills the input and submits immediately.)
- **One-Click Strategy Re-run Pills:** **[Our Call]:** Keep the query form's Strategy selector for composing new queries, and render a separate **Compare Strategy (`Hybrid RRF` | `BM25` | `Vector`)** pill strip on the Answer card header. Clicking a pill re-runs `lastSubmittedQuery` with that strategy and caches responses per strategy for the active query in a local `Map` so switching back and forth is instant without overwriting the user's draft input.
- **Hover-to-Peek Inline Citations + Collapsible Source Drawer:**
  - Inline `[file_path:Lstart-Lend]` badges match against `result.citations` (by file path and overlapping line span). Hovering/focusing a matched badge displays a lightweight floating **Citation Peek** card showing `symbol_name`, chunk rank/RRF score, and snippet preview (`chunk.content`).
  - **[Our Call]:** `SourceViewer` acts as a **collapsible right-hand Source Drawer** (centered single-column reading workbench when closed; expands smoothly into a side-by-side layout on `lg+` or slide-over drawer on mobile when a citation or quick-file is clicked, with `×` and `Escape` to collapse back and unmount/hide cleanly). Clicking any inline badge or `ScoreBreakdownTable` row loads `/api/repos/{id}/file`, opens `SourceViewer`, highlights `start..end` (`data-highlighted="true"`), and provides a **Copy Citation** button (`navigator.clipboard?.writeText(...)` with `"Copied"` feedback).
- **ScoreBreakdownTable Enhancement:**
  - Keep all existing columns (`#`, `Citation`, `BM25 Rank`, `BM25 Score`, `Vector Rank`, `Vector Score`, `RRF Score`) and add a compact inline visual **Fusion Mix** bar per row comparing normalized BM25 vs Vector rank contributions (`1/(60+rank)`).

### 3.4 Repositories Manager (`frontend/src/pages/RepositoriesPage.tsx`)
- Apply Warm Paper / Warm Dusk semantic tokens across cards, tabs, status pills, and forms.
- Add interactive **Drag-and-Drop Upload Zone** (`onDragOver`, `onDragLeave`, `onDrop`) in the `Upload (.zip / folder)` mode. (**[Our Call]:** Dropping a single `.zip` auto-selects `.zip Archive` mode; dropping multiple files or a folder via `DataTransferItem.webkitGetAsEntry()` recursive traversal auto-selects `Folder / Files` mode and preserves relative paths, falling back cleanly to `dataTransfer.files` when `webkitGetAsEntry` is unavailable.)

### 3.5 Eval Benchmarks Lab (`frontend/src/pages/EvalBenchmarksPage.tsx`, `frontend/src/components/EvalCharts.tsx`)
- **Interactive EvalCharts:**
  - Add metric focus tabs (`All`, `Recall@5`, `MRR@10`, `p95 Latency`, `Hallucination Rate`) above the grid so users can view all 4 charts or zoom into one metric full-width.
  - Add interactive React hover/focus tooltips showing exact metric values, `chunk_size`, and `strategy` when hovering bars.
- **Filterable Per-Query Inspector:**
  - Inside the `Per-Query Results` collapsible drawer, add search input + `category` and `strategy` filter dropdowns so users can interactively filter the 360 per-query results.

---

## 4. Left to the Builder

- Exact Tailwind utility classes, spacing, shadows, and transition timings for the warm paper / warm dusk polish.
- Vitest + React Testing Library test updates/additions covering theme toggling, `⌘K` command palette, collapsible source drawer + citation hover peek + copy, strategy cache re-run pills, drag-and-drop zip/file selection, and interactive eval filters/charts (preserving behavioral coverage of all 9 existing tests).
