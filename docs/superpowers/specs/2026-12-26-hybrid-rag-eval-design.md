# Hybrid RAG Codebase & Docs Assistant with Evaluation Harness — Design Specification

**Date:** 2026-12-26  
**Status:** Approved

---

## 1. Intent & Why

Most RAG demos stop at "upload a PDF and call an LLM." This project treats retrieval as a backend systems and algorithms engineering problem:

- **Retrieval engineering:** True hybrid search combining PostgreSQL lexical BM25 scoring (`tsvector` + `GIN` index) and dense semantic search (`pgvector` `HNSW` index) fused inside a single SQL Reciprocal Rank Fusion (RRF) query.
- **Line-accurate code & docs grounding:** Language-aware chunking (`Python AST`, `Markdown` headings/fences, and line-preserving sliding windows) tracks exact `file_path`, `start_line`, and `end_line` spans so every answer cites verifiable source locations.
- **Quantitative ML evaluation:** A reproducible `/eval` harness benchmarks 40 ground-truth Q&A pairs across multiple chunk sizes (`256`, `512`, `1024`) and retrieval strategies (`bm25`, `vector`, `hybrid_rrf`), reporting `Recall@5`, `Recall@10`, `MRR@10`, latency (`p50`/`p95` ms), and hallucination rate—and publishes the measured benchmark table directly in `README.md`.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
1. **Repository & Docs Ingestion:** Ingest public GitHub repository URLs (via `git clone --depth 1`) and local directories, tracking asynchronous job progress in PostgreSQL.
2. **Line-Exact Chunking:** Chunk source code and technical documentation across configurable chunk sizes (`256`, `512`, `1024` tokens) while preserving exact 1-based `start_line`, `end_line`, and `symbol_name`.
3. **Postgres-First Hybrid Retrieval:** Execute lexical BM25 + dense vector similarity + RRF fusion in PostgreSQL SQL, returning per-chunk score breakdowns (`bm25_score`, `bm25_rank`, `vector_score`, `vector_rank`, `rrf_score`).
4. **Pluggable Local-First Providers:**
   - Default embeddings run locally via `fastembed` ONNX (`BAAI/bge-small-en-v1.5`, 384 dims) with zero external API keys required.
   - Swappable embedding and LLM providers (`OpenAI-compatible` for OpenAI/Ollama/vLLM/OpenRouter, `Gemini`, and an offline `ExtractiveGroundedLLMProvider` fallback).
5. **Evaluation Harness (`/eval`):** Run a deterministic 9-configuration benchmark sweep (`3 chunk sizes × 3 retrieval strategies`) over 40 ground-truth Q&A pairs against a bundled multi-module codebase + docs corpus, and auto-update the benchmark table in `README.md`.
6. **Inspector UI (React + TypeScript):** Provide a clean developer UI to query repos, inspect inline line-cited code snippets alongside BM25/Vector/RRF rank diagnostics, manage ingested repos, and view benchmark tables/charts.

### Non-Goals
- Multi-tenant authentication, RBAC, or user accounts.
- Continuous GitHub webhook sync on every push (manual re-ingest/reindex is sufficient).
- Custom model training or fine-tuning.
- Arbitrary binary/PDF OCR ingestion (focus is source code + Markdown/text technical docs).

### Anti-Goals
- **No fabricated citations:** The system must never emit file paths or line numbers that do not correspond to retrieved chunks; any citation mismatch is flagged as a hallucination.
- **No paywalled evaluation:** Running retrieval benchmarks (`Recall@K`, `MRR`, latency) and baseline grounding checks must work out of the box without paid API keys.
- **No in-memory Python BM25 silo:** Lexical indexing and scoring must live in PostgreSQL alongside `pgvector` rather than a separate in-memory `rank_bm25` process cache.

---

## 3. Constraints & Environment

- **Stack:** Python (3.12+ in container; compatible with Python 3.14 local dev), FastAPI, PostgreSQL 16 (`pgvector/pgvector:pg16`), Docker & Docker Compose, React + TypeScript (Vite).
- **Container Compatibility:** Compose configuration must use standard `pgvector/pgvector:pg16` and rootless-friendly volume/port settings so it runs identically on Docker Engine and Podman (`podman-compose` / `docker compose v2`).
- **Offline Reproducibility:** The 40-pair evaluation corpus (`eval/corpus/`) is bundled directly in the repository so `eval` runs deterministically without external GitHub rate limits or network flakiness.

---

## 4. Architectural Approaches Considered

1. **Approach 1: Postgres-First SQL Hybrid Search (Selected)**
   - Uses `pgvector/pgvector:pg16` with `HNSW` (`vector_cosine_ops`) + `GIN (tsv)` + SQL Okapi BM25 scoring + single-query SQL RRF CTE.
   - *Why chosen:* Showcases real SQL/index engineering, portable to any standard Postgres/Docker/Podman setup, and keeps lexical + dense state consistent under ACID transactions.
2. **Approach 2: ParadeDB (`pg_search` + `pgvector`)**
   - Uses Tantivy-backed `pg_search` inside a custom ParadeDB Postgres image.
   - *Rejected:* Heavy non-standard container image with rootless Podman risks and poor portability to managed Postgres.
3. **Approach 3: `pgvector` + In-Memory Python `rank_bm25`**
   - *Rejected:* Breaks SQL-first architecture, adds startup memory/index-rebuild overhead, and weakens the database engineering story.

---

## 5. System Architecture & Decided Design

### 5.1 Repository Layout

```text
.
├── backend/
│   ├── app/
│   │   ├── api/            # FastAPI routers: health, repos, query, eval
│   │   ├── core/           # Config (pydantic-settings), DB pool/engine
│   │   ├── db/             # SQL schema / migrations, repositories
│   │   ├── ingestion/      # GitHub/local loader, AST/Markdown/line chunkers
│   │   ├── providers/      # EmbeddingProvider & LLMProvider abstractions
│   │   ├── retrieval/      # SQL BM25, Vector, and Hybrid RRF query builders
│   │   └── eval/           # CLI & API evaluation runner, metrics, README updater
│   ├── tests/              # Unit & integration tests
│   ├── Dockerfile
│   └── pyproject.toml
├── frontend/
│   ├── src/
│   │   ├── api/            # Typed API client
│   │   ├── components/     # Query inspector, citation viewer, score breakdown, charts
│   │   └── pages/          # Ask & Inspect, Repositories, Eval Benchmarks
│   ├── Dockerfile
│   └── package.json
├── eval/
│   ├── corpus/             # Bundled multi-module Python + FastAPI + Markdown reference repo
│   ├── dataset.jsonl       # 40 ground-truth Q&A pairs with exact line-span citations
│   └── results/            # Generated benchmark JSON & Markdown reports
├── docker-compose.yml
├── Makefile
└── README.md
```

### 5.2 PostgreSQL Schema & Indexing

All tables live in PostgreSQL 16 with `CREATE EXTENSION IF NOT EXISTS vector;`:

1. **`repositories`**
   - `id UUID PRIMARY KEY`
   - `name TEXT NOT NULL`
   - `source_type TEXT NOT NULL CHECK (source_type IN ('github', 'local', 'upload'))`
   - `source_uri TEXT NOT NULL`
   - `branch TEXT`
   - `commit_sha TEXT`
   - `embedding_model TEXT NOT NULL`
   - `embedding_dim INT NOT NULL`
   - `status TEXT NOT NULL CHECK (status IN ('pending', 'indexing', 'ready', 'failed'))`
   - `error_message TEXT`
   - `file_count INT NOT NULL DEFAULT 0`
   - `chunk_count INT NOT NULL DEFAULT 0`
   - `created_at TIMESTAMPTZ NOT NULL DEFAULT now()`
   - `updated_at TIMESTAMPTZ NOT NULL DEFAULT now()`

2. **`documents`**
   - `id UUID PRIMARY KEY`
   - `repo_id UUID NOT NULL REFERENCES repositories(id) ON DELETE CASCADE`
   - `file_path TEXT NOT NULL`
   - `language TEXT NOT NULL`
   - `content_hash TEXT NOT NULL`
   - `line_count INT NOT NULL`
   - `raw_content TEXT NOT NULL`
   - `created_at TIMESTAMPTZ NOT NULL DEFAULT now()`
   - `UNIQUE (repo_id, file_path)`

3. **`chunks`**
   - `id UUID PRIMARY KEY`
   - `repo_id UUID NOT NULL REFERENCES repositories(id) ON DELETE CASCADE`
   - `document_id UUID NOT NULL REFERENCES documents(id) ON DELETE CASCADE`
   - `chunk_size_config INT NOT NULL` (e.g., `256`, `512`, `1024`)
   - `chunk_index INT NOT NULL`
   - `symbol_name TEXT` (nullable; e.g., `HybridRetriever.search` or Markdown heading)
   - `start_line INT NOT NULL`
   - `end_line INT NOT NULL`
   - `content TEXT NOT NULL`
   - `token_count INT NOT NULL` (chunk length `dl` used for BM25 length normalization)
   - `tsv TSVECTOR GENERATED ALWAYS AS (to_tsvector('english', coalesce(symbol_name, '') || ' ' || file_path || ' ' || content)) STORED`
   - `embedding vector(384) NOT NULL` (dimension templated at schema init from `EMBEDDING_DIM`, default `384`; **Design Call:** `EMBEDDING_DIM` is fixed per database initialization—startup validates `EmbeddingProvider.dimension == EMBEDDING_DIM` and errors clearly if mismatched, requiring DB reset/re-ingest to switch dimensions)
   - `created_at TIMESTAMPTZ NOT NULL DEFAULT now()`
   - Indexes:
     - `CREATE INDEX idx_chunks_repo_size ON chunks (repo_id, chunk_size_config);`
     - `CREATE INDEX idx_chunks_tsv_gin ON chunks USING GIN (tsv);`
     - `CREATE INDEX idx_chunks_embedding_hnsw ON chunks USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64);`

4. **`corpus_stats`**
   - `repo_id UUID NOT NULL REFERENCES repositories(id) ON DELETE CASCADE`
   - `chunk_size_config INT NOT NULL`
   - `total_chunks INT NOT NULL`
   - `avg_token_count DOUBLE PRECISION NOT NULL`
   - `PRIMARY KEY (repo_id, chunk_size_config)`
   - Updated transactionally at the end of ingestion for each `(repo_id, chunk_size_config)`.

5. **`eval_runs`**
   - `id UUID PRIMARY KEY`
   - `repo_id UUID REFERENCES repositories(id) ON DELETE SET NULL`
   - `dataset_name TEXT NOT NULL`
   - `judge_mode TEXT NOT NULL` (`deterministic` or `llm`)
   - `status TEXT NOT NULL CHECK (status IN ('pending', 'running', 'completed', 'failed'))`
   - `error_message TEXT`
   - `config JSONB NOT NULL`
   - `summary JSONB` (nullable until `completed`; rows for each `(chunk_size, strategy)` with `recall_at_5`, `recall_at_10`, `mrr_at_10`, `latency_p50_ms`, `latency_p95_ms`, `hallucination_rate`)
   - `per_query_results JSONB` (nullable until `completed`)
   - `created_at TIMESTAMPTZ NOT NULL DEFAULT now()`
   - `completed_at TIMESTAMPTZ`

### 5.3 SQL BM25 + Vector + Reciprocal Rank Fusion (RRF)

Retrieval supports three modes via a unified query interface: `bm25`, `vector`, and `hybrid_rrf`.

- **Lexical BM25 (`bm25_candidates` CTE):**
  1. Parse the user query into Postgres `tsquery` (`websearch_to_tsquery('english', :query)` with OR fallback on sanitized query tokens so multi-term natural-language questions match relevant files even if one word is absent).
  2. Filter candidates via `tsv @@ tsquery` using the `GIN` index (`WHERE repo_id = :repo_id AND chunk_size_config = :chunk_size`), limiting candidate pool to `candidate_limit` (default `50`) ordered by initial `ts_rank` / match count.
  3. Compute **Okapi BM25** (`k1 = 1.5`, `b = 0.75`) in SQL over the query lexemes present in each candidate's `tsv`:
     - Extract per-lexeme term frequency `tf` from `tsvector` positions (`array_length(positions, 1)` via `unnest(c.tsv)`).
     - Compute per-lexeme `df` across `(repo_id, chunk_size_config)` chunks (`tsv @@ to_tsquery('english', lexeme)` or pre-indexed/CTE count over candidate lexemes) and `idf = ln((N - df + 0.5) / (df + 0.5) + 1.0)` using `corpus_stats.total_chunks` (`N`) and `corpus_stats.avg_token_count` (`avgdl`).
     - Sum `idf * ((tf * (k1 + 1)) / (tf + k1 * (1 - b + b * (token_count / avgdl))))` per chunk and assign `bm25_rank = ROW_NUMBER() OVER (ORDER BY bm25_score DESC)`.
- **Dense Vector (`vector_candidates` CTE):**
  - Query `chunks` with `ORDER BY embedding <=> :query_embedding ASC LIMIT :candidate_limit` using the `HNSW` index (with `WHERE repo_id = :repo_id AND chunk_size_config = :chunk_size`).
  - Compute `vector_score = 1.0 - (embedding <=> :query_embedding)` and `vector_rank = ROW_NUMBER() OVER (ORDER BY embedding <=> :query_embedding ASC)`.
- **Reciprocal Rank Fusion (`rrf_fused` CTE):**
  - `FULL OUTER JOIN` `bm25_candidates` and `vector_candidates` on `chunk_id`.
  - Compute `rrf_score = COALESCE(1.0 / (:rrf_k + bm25_rank), 0.0) + COALESCE(1.0 / (:rrf_k + vector_rank), 0.0)` with default `rrf_k = 60`.
  - Order by `rrf_score DESC` and return `top_k` with `file_path`, `start_line`, `end_line`, `symbol_name`, `content`, and all individual scores/ranks.

### 5.4 Language-Aware Chunking & Line Tracking

Ingestion filters out binary files and standard noise directories (`.git`, `node_modules`, `.venv`, `venv`, `dist`, `build`, `__pycache__`, lockfiles). Every chunk stores exact 1-based `start_line` and `end_line` matching `documents.raw_content`:

- **Python (`.py`):** Parsed via stdlib `ast.parse`. Top-level functions, async functions, classes, and class methods are extracted with exact `lineno` and `end_lineno` (including leading decorators). Module-level header/imports/constants form a module chunk. If any AST block exceeds `chunk_size`, it is split along line boundaries with configurable line overlap (`~15%`), updating `start_line`/`end_line` accurately.
- **Markdown / MDX (`.md`, `.mdx`):** Split at heading boundaries (`#`, `##`, `###`) while keeping fenced code blocks intact when possible, setting `symbol_name` to the heading breadcrumb (e.g. `Retrieval > RRF Scoring`). Oversized sections split cleanly on line boundaries with exact line tracking.
- **Other Code / Text (`.ts`, `.tsx`, `.js`, `.sql`, `.yaml`, `.toml`, `.txt`, etc.):** Line-preserving sliding window targeting `chunk_size` tokens (`len(text.split())` or regex token count) with line overlap.

Default ingestion indexes `chunk_size_config = 512` (or a requested list such as `[256, 512, 1024]` for benchmark comparison).

### 5.5 Pluggable Providers & Grounded Generation

Defined under `backend/app/providers/`:

- **`EmbeddingProvider` interface:** `embed_documents(texts) -> list[list[float]]`, `embed_query(text) -> list[float]`, `dimension -> int`.
  - `fastembed` (default): `BAAI/bge-small-en-v1.5` (384 dimensions), runs locally in CPU ONNX runtime.
  - `openai_compatible`: HTTP client for OpenAI / Ollama / vLLM `/embeddings` endpoint (`EMBEDDING_BASE_URL`, `EMBEDDING_API_KEY`, `EMBEDDING_MODEL`).
- **`LLMProvider` interface:** `generate(system_prompt, user_prompt) -> AnswerResult`.
  - `openai_compatible`: Supports OpenAI, Ollama, Groq, OpenRouter via `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL`.
  - `gemini`: Supports Google Gemini API via `GEMINI_API_KEY` and `LLM_MODEL`.
  - `extractive` (default when no API key is set): Constructs a concise, structured technical answer by selecting the most relevant sentences/symbols from the retrieved chunks and attaching exact `[file_path:Lstart-Lend]` citations—guaranteeing deterministic, offline operation.

### 5.6 Citation Verification & Hallucination Detection

Every generated response undergoes post-generation grounding verification (`hallucination_check`):
1. **Citation Integrity:** Parse all `[path:Lstart-Lend]` citations from the answer and verify that each `(path, start..end)` maps to one of the retrieved chunks returned for that query. Unmatched citations count as citation hallucinations.
2. **Claim Grounding:**
   - *Deterministic mode (default/offline):* Split the answer into non-trivial factual sentences/clauses and verify each clause either contains a valid retrieved citation with lexical/identifier overlap against that chunk's `content` + `symbol_name`, or shares sufficient verified code/doc identifiers with retrieved context.
   - *LLM-as-Judge mode (`--judge llm`, optional when external LLM configured):* Prompts the configured LLM judge to classify each atomic claim in the answer as `SUPPORTED` or `UNSUPPORTED` strictly against the retrieved chunks.
3. `hallucination_rate` = `unsupported_claims / total_claims` (or `1.0` if fabricated citations exist without valid support).

### 5.7 FastAPI Endpoints

- `GET /health` — PostgreSQL + pgvector extension check, active embedding/LLM provider names.
- `POST /api/repos/ingest` — Body: `{ source_type: "github"|"local", source_uri, branch?, name?, chunk_sizes?: [512] }`. Returns `202` with `repo_id` and `status`. Runs async background task (`local` reads container-accessible paths, with `./local_repos:/repos:ro` mounted in Compose).
- `POST /api/repos/upload` — **Design Call:** Multipart upload endpoint accepting a `.zip` archive or multi-file folder upload (`name`, `chunk_sizes`, `files`/`archive`), safely extracted into temp storage (zip-slip protection, size/file-count caps) and indexed asynchronously (`202` with `repo_id`, `source_type: "upload"`).
- `GET /api/repos` — List repositories with `status`, `file_count`, `chunk_count`.
- `GET /api/repos/{repo_id}` — Repository details + indexed file tree.
- `DELETE /api/repos/{repo_id}` — Cascade delete repository, documents, and chunks.
- `GET /api/repos/{repo_id}/file?path=...` — Returns `raw_content` and `line_count` for line-highlighted UI preview.
- `POST /api/query` — Body: `{ repo_id, query, strategy: "hybrid_rrf"|"bm25"|"vector", top_k: 5, chunk_size: 512, rrf_k: 60 }`. Returns `{ answer, citations, retrieval_ms, generation_ms, total_ms, hallucination_check }`.
- `POST /api/eval/run` — **Design Call:** Asynchronous (`202` returning `run_id` and `status`). Evaluates the bundled `eval/corpus/` + `eval/dataset.jsonl` (auto-ingesting `eval/corpus/` across requested chunk sizes if missing, or reusing an existing `eval/corpus/` `repo_id`; optional custom `dataset_jsonl` override for evaluating other repos).
- `GET /api/eval/runs` & `GET /api/eval/runs/{run_id}` — List and poll/inspect evaluation runs.

### 5.8 Evaluation Harness (`/eval`) & Benchmark Publishing

- **Bundled Evaluation Corpus (`eval/corpus/`):** A self-contained, realistic ~18-file codebase + documentation project (e.g., an example distributed task & API service in Python/FastAPI with auth middleware, rate limiter, cache layer, worker queue, SQL migrations, and architecture/runbook Markdown docs) so queries test both code identifiers and prose documentation.
- **Ground-Truth Dataset (`eval/dataset.jsonl`):** **40 curated Q&A pairs** spanning 5 categories (`exact_symbol`, `config_param`, `error_handling`, `cross_file_flow`, `conceptual_docs`), each specifying:
  - `id`, `question`, `category`
  - `expected_spans`: `[{"file_path": "...", "start_line": int, "end_line": int}]`
  - `reference_answer`: concise ground-truth answer
  - `required_keywords`: key symbols/values expected in a grounded answer
- **Benchmark Sweep:**
  - Chunk sizes: `256`, `512`, `1024`
  - Strategies: `bm25`, `vector`, `hybrid_rrf`
  - Total: **9 configurations × 40 queries = 360 evaluations**.
- **Metrics Measured:**
  - `Recall@5` and `Recall@10` (a retrieved chunk matches an expected span if `file_path` matches and line ranges overlap: `chunk.start_line <= expected.end_line and chunk.end_line >= expected.start_line`).
  - `MRR@10` (Mean Reciprocal Rank of the first matching chunk in top 10).
  - `Latency (ms)`: Retrieval `p50` and `p95` query latency in milliseconds (measured over warm PostgreSQL connection pool).
  - `Hallucination Rate (%)`: Mean hallucination rate across the 40 generated answers per configuration.
- **CLI & README Publishing:**
  - Running `python -m app.eval --update-readme` (or `make eval`) ingests `eval/corpus/` across `[256, 512, 1024]`, executes all 9 configurations, writes `eval/results/latest.json` and `eval/results/benchmark.md`, and replaces the block between `<!-- BENCHMARK_START -->` and `<!-- BENCHMARK_END -->` in `README.md` with the live Markdown benchmark table + run metadata (provider, judge mode, timestamp).

### 5.9 Frontend (React + TypeScript + Vite)

Three-tab developer console communicating with FastAPI via `/api/*` (proxied in Vite dev and Nginx/compose):

1. **Ask & Inspect**
   - Controls: Repository selector, Retrieval strategy (`Hybrid RRF`, `BM25`, `Vector`), Chunk size (`256`, `512`, `1024`), Top-K slider.
   - Answer panel: Rendered answer with clickable `[file_path:Lstart-Lend]` citation pills, latency breakdown (`retrieval_ms`, `generation_ms`), and grounding badge (`hallucination_rate`).
   - Retrieval Inspector: Ranked chunk cards showing `RRF Score`, `BM25 Rank & Score`, `Vector Rank & Score`, and a **Source Code Viewer** pane that fetches `/api/repos/{id}/file` and scrolls/highlights `start_line..end_line`.
2. **Repositories**
   - Multi-source ingestion form: GitHub URL (with optional branch), browser `.zip` / folder upload (`webkitdirectory` + drag-and-drop), or container-local path, plus chunk-size selection.
   - Live polling list of repositories (`pending` / `indexing` / `ready` / `failed`), file & chunk counts, and delete action.
3. **Eval Benchmarks**
   - Button to trigger an async evaluation run (with live `pending` / `running` / `completed` polling) or select past runs from `eval_runs`.
   - Comparison matrix table (`Chunk Size`, `Strategy`, `Recall@5`, `Recall@10`, `MRR@10`, `p50 Latency`, `p95 Latency`, `Hallucination Rate`) + visual SVG/Recharts comparison charts across strategies and chunk sizes.

---

## 6. Left to the Builder

- Exact Tailwind/CSS styling, color palette, typography, and SVG/chart component choice in the React frontend.
- Internal Python module decomposition, SQL migration runner (plain SQL bootstrap vs. Alembic), and async driver details (`psycopg` v3 async pool or `asyncpg`).
- Exact authoring of the 15–20 files in `eval/corpus/` and the 40 ground-truth Q&A rows in `eval/dataset.jsonl` (provided every expected span is programmatically verified to exist in `eval/corpus/` and covers all 5 question categories).
- Unit and integration test implementation details (`pytest` for chunking line accuracy, RRF math, SQL retrieval, API endpoints, and eval metrics).
