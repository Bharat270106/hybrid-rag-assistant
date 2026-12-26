# Hybrid RAG Codebase & Docs Assistant

A full-stack retrieval-augmented generation (RAG) engine and evaluation workbench for codebases and technical documentation. Built on **PostgreSQL 16 + `pgvector`**, it combines exact-token **Okapi BM25** scoring, **HNSW cosine vector search**, and **Reciprocal Rank Fusion (RRF)** in a single SQL query—returning line-cited answers with automated grounding verification and a reproducible 9-configuration benchmark suite.

## Highlights

- **Single-query hybrid retrieval:** PostgreSQL CTEs execute Okapi BM25 (`k1=1.5`, `b=0.75`), `pgvector` HNSW cosine similarity (`m=16`, `ef_construction=64`), and `FULL OUTER JOIN` RRF (`k=60`) inside the database without an external search cluster.
- **Structure-aware chunking with exact line citations:** Python files are parsed with `ast` (preserving class/function boundaries, decorators, and qualified `symbol_name`), Markdown files split on headings (`h1–h3`) while respecting fenced code blocks, and every chunk stores exact 1-based `start_line`–`end_line` coordinates.
- **Citation & hallucination verification:** Checks every `[file_path:Lstart-Lend]` citation against retrieved chunks, verifies backticked identifiers exist in the cited text, and supports both deterministic offline verification and optional LLM-as-judge verdicts.
- **Pluggable providers (zero API keys required):** Defaults to local CPU ONNX embeddings via `fastembed` (`BAAI/bge-small-en-v1.5`, 384 dims) and a deterministic extractive grounded generator. Switch to OpenAI-compatible or Gemini endpoints via environment variables.
- **Built-in `/eval` harness:** Benchmarks a `chunk_size` × `strategy` sweep (`[256, 512, 1024]` × `[bm25, vector, hybrid_rrf]`) across a 40-query golden dataset (`eval/dataset.jsonl`) against the bundled TaskFlow corpus (`eval/corpus/`), persists runs in `eval_runs`, emits JSON/Markdown artifacts, and updates this README in place.
- **Interactive React/TypeScript inspector:** Browse answers with click-to-open line-highlighted source previews, inspect per-chunk BM25/vector/RRF rank breakdowns, ingest GitHub/local/uploaded repositories, and trigger or compare evaluation runs.

## Architecture

```mermaid
flowchart LR
    subgraph Client["React + Vite + Nginx (:5173)"]
        UI["Ask & Inspect | Repositories | Eval Benchmarks"]
    end

    subgraph API["FastAPI Backend (:8000)"]
        Ingest["Ingestion Pipeline\n(GitHub / Local / Upload)"]
        Chunker["AST + Heading Chunker\n(1-based line ranges)"]
        Retriever["HybridRetriever\n(BM25 | Vector | RRF)"]
        Gen["LLMProvider\n(Extractive / OpenAI / Gemini)"]
        Ground["Grounding Verifier\n(Deterministic / LLM Judge)"]
        Eval["EvalRunner\n(9-config sweep)"]
    end

    subgraph DB["PostgreSQL 16 + pgvector (:5432)"]
        Docs["repositories & documents"]
        Chunks["chunks (GIN tsv + HNSW vector)"]
        Stats["corpus_stats (N, avgdl)"]
        Runs["eval_runs"]
    end

    UI -- "/api/* & /health" --> API
    Ingest --> Chunker --> Docs
    Chunker --> Chunks
    Chunker --> Stats
    Retriever --> Chunks
    Retriever --> Stats
    Retriever --> Gen --> Ground
    Eval --> Ingest
    Eval --> Retriever
    Eval --> Gen
    Eval --> Ground
    Eval --> Runs
```

## Retrieval Pipeline: SQL Okapi BM25 + pgvector HNSW + RRF

All three retrieval strategies live in [`backend/app/retrieval/sql_queries.py`](backend/app/retrieval/sql_queries.py) and share the `chunks` and `corpus_stats` tables defined in [`backend/app/db/schema.sql`](backend/app/db/schema.sql):

1. **Lexical signal (`bm25`):**
   - `chunks.tsv` is a stored generated `TSVECTOR` over `coalesce(symbol_name, '') || ' ' || file_path || ' ' || content` indexed with `GIN`.
   - `corpus_stats` tracks `(total_chunks, avg_token_count)` per `(repo_id, chunk_size_config)` so document-length normalization runs in O(1).
   - The `bm25_candidates` CTE extracts query lexemes via `to_tsvector('english', ...)`, computes per-term document frequency (`df`), unnests lexeme positions from `tsv` to derive term frequency (`array_length(t.positions, 1)`), and computes Okapi BM25 with `k1 = 1.5` and `b = 0.75`:
     $$\text{BM25}(d, q) = \sum_{t \in q \cap d} \ln\!\left(1 + \max\!\left(\frac{N - \text{df}_t + 0.5}{\text{df}_t + 0.5},\, 0\right)\right) \cdot \frac{\text{tf}_{t,d}\,(k_1 + 1)}{\text{tf}_{t,d} + k_1\left(1 - b + b \cdot \frac{|d|}{\text{avgdl}}\right)}$$
2. **Semantic signal (`vector`):**
   - `chunks.embedding` is indexed with `pgvector` HNSW (`vector_cosine_ops`, `m = 16`, `ef_construction = 64`).
   - `vector_candidates` ranks the top candidate chunks by cosine distance (`embedding <=> query_vec`) and exposes cosine similarity (`1 - distance`).
3. **Fusion (`hybrid_rrf`):**
   - Joins `bm25_candidates` and `vector_candidates` via `FULL OUTER JOIN` on chunk `id` and scores every candidate with Reciprocal Rank Fusion (`rrf_k = 60` by default):
     $$\text{RRF}(d) = \frac{1}{k + \text{rank}_{\text{BM25}}(d)} + \frac{1}{k + \text{rank}_{\text{vec}}(d)}$$
   - Missing rank terms contribute `0.0`. Ties break deterministically by `bm25_score DESC, vector_score DESC, id ASC`. If a query yields no English lexical tokens, `HYBRID_RRF_NO_LEXICAL_QUERY` gracefully falls back to vector candidates while preserving the RRF score formula.

## Chunking & Grounding Verification

- **Python (`ast`):** Top-level and class-nested `def`, `async def`, and `class` definitions stay intact when they fit within `chunk_size` tokens (~4 chars/token heuristic), including decorator lines. Oversized classes recurse into child definitions; oversized functions or module gaps fall back to overlapping line windows (`overlap_ratio = 0.15`).
- **Markdown:** Splits along `#`, `##`, and `###` headings while ignoring heading-like lines inside backtick/tilde code fences, recording hierarchical `symbol_name` paths (e.g., `Architecture > Lease Fencing`).
- **Other text/code files:** Overlapping line windows preserving exact 1-based line numbers across supported extensions (`.py`, `.ts`, `.tsx`, `.js`, `.sql`, `.md`, `.yaml`, `.toml`, `.json`, `.go`, `.rs`, `.java`, etc.) while skipping build/VCS directories and lockfiles.
- **Grounding check (`backend/app/retrieval/grounding.py`):**
  - Parses `[file_path:Lstart-Lend]` tags and flags any citation whose file path and line range do not overlap a retrieved chunk as a fabricated citation.
  - Verifies backticked symbol identifiers exist inside the cited chunk (or any retrieved chunk when uncited) and enforces token overlap thresholds (`0.35` cited, `0.50` uncited) in `deterministic` mode.
  - In `llm` mode (when a non-extractive LLM is configured), asks the model for structured `SUPPORTED` / `UNSUPPORTED` JSON verdicts per claim while still failing any claim with fabricated citations; falls back to `deterministic` mode if the provider is unavailable or returns unparseable output.

## Quickstart

### Docker / Podman Compose

1. Copy `.env.example` if you want to customize provider settings (optional—defaults work completely offline):
   ```bash
   cp .env.example .env
   ```
2. Build and start PostgreSQL (`pgvector/pgvector:pg16`), FastAPI backend, and Nginx frontend:
   ```bash
   docker compose up -d --build
   ```
3. Open the web UI at `http://localhost:5173` (Nginx proxies `/api/*` and `/health` to the backend at `http://localhost:8000`).
4. Verify backend health and `pgvector` status:
   ```bash
   curl http://localhost:8000/health
   ```
5. Run the 9-configuration benchmark sweep (auto-ingests `eval/corpus/` on first run) and update this README:
   ```bash
   docker compose exec backend python -m app.eval --update-readme
   ```
   Or use the `Makefile` shortcuts: `make up`, `make eval`, `make logs`, `make test`, `make down`.

## Configuration

All environment variables are read in [`backend/app/core/config.py`](backend/app/core/config.py) and documented in [`.env.example`](.env.example).

| Variable | Default | Description |
| --- | --- | --- |
| `POSTGRES_USER` / `POSTGRES_PASSWORD` / `POSTGRES_DB` | `rag` / `rag` / `rag` | PostgreSQL credentials used by `docker-compose.yml`. |
| `DATABASE_URL` | `postgresql://rag:rag@localhost:5432/rag` | Async connection string for the backend (overridden to `@postgres:5432` inside Compose). |
| `EMBEDDING_PROVIDER` | `fastembed` | `fastembed`, `openai_compatible`, or `openai`. |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Local `fastembed` ONNX model or remote embedding model ID. |
| `EMBEDDING_DIM` | `384` | Must match the `chunks.embedding` `vector(N)` column dimension (validated at startup). |
| `EMBEDDING_BASE_URL` / `EMBEDDING_API_KEY` | empty | Base URL and optional bearer token for OpenAI-compatible `/embeddings` endpoints. |
| `LLM_PROVIDER` | `auto` | `auto` (picks OpenAI-compatible if `LLM_BASE_URL`/`LLM_API_KEY` set, else Gemini if `GEMINI_API_KEY` set, else `extractive`), `extractive`, `openai_compatible`, `openai`, or `gemini`. |
| `LLM_MODEL` | provider default | `gpt-4o-mini` (OpenAI-compatible) or `gemini-2.5-flash` (Gemini). |
| `LLM_BASE_URL` / `LLM_API_KEY` | empty | Endpoint and API key for OpenAI-compatible `/chat/completions` providers (e.g., OpenAI, Ollama, vLLM, OpenRouter). |
| `GEMINI_API_KEY` | empty | API key for Google Gemini `generateContent`. |
| `LOCAL_REPOS_ROOT` | `/repos` | Root directory mounted read-only from `./local_repos` for container-local ingestion. |
| `MAX_UPLOAD_BYTES` / `MAX_UPLOAD_FILES` | `52428800` / `2000` | Safety limits for `.zip` and multi-file uploads (50 MB / 2,000 files). |

> **Note:** Changing `EMBEDDING_DIM` requires resetting the Postgres volume (or using a fresh database) and re-ingesting because `pgvector` indexes bind to a fixed column dimension.

## API Endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Returns DB connectivity, installed `pgvector` version, and active embedding/LLM configuration. |
| `POST` | `/api/repos/ingest` | Queues (`202`) ingestion of a public `github` URL or `local` directory under `LOCAL_REPOS_ROOT`. |
| `POST` | `/api/repos/upload` | Queues (`202`) ingestion of a `.zip` archive or multi-file upload with path-traversal and size guards. |
| `GET` | `/api/repos` | Lists all ingested repositories and their status/counts. |
| `GET` | `/api/repos/{repo_id}` | Returns repository metadata, indexed `chunk_sizes`, and file tree. |
| `GET` | `/api/repos/{repo_id}/file?path=...` | Returns full raw content of an indexed file for line-highlighted inspection. |
| `DELETE` | `/api/repos/{repo_id}` | Cascade-deletes a repository along with its documents, chunks, and stats. |
| `POST` | `/api/query` | Runs `bm25`, `vector`, or `hybrid_rrf` retrieval, generates a cited answer, and returns timings + `hallucination_check`. |
| `POST` | `/api/eval/run` | Queues (`202`) an async `chunk_sizes × strategies` evaluation sweep (supports custom JSONL datasets and `update_readme`). |
| `GET` | `/api/eval/runs` | Lists persisted evaluation runs with summary tables. |
| `GET` | `/api/eval/runs/{run_id}` | Returns full run metadata, summary rows, and per-query retrieval/grounding results. |

## Benchmarks

The bundled evaluation dataset ([`eval/dataset.jsonl`](eval/dataset.jsonl)) contains **40 queries** evenly split across 5 categories (**8 each**): `exact_symbol`, `config_param`, `error_handling`, `cross_file_flow`, and `conceptual_docs`, scored by line-range overlap against the 18-file TaskFlow Python/SQL/Markdown corpus ([`eval/corpus/`](eval/corpus/)).

The table below is auto-updated by `python -m app.eval --update-readme`. Raw JSON and Markdown outputs are written to [`eval/results/latest.json`](eval/results/latest.json) and [`eval/results/benchmark.md`](eval/results/benchmark.md).

<!-- BENCHMARK_START -->
Dataset: `dataset.jsonl` (40 queries) | Embeddings: `BAAI/bge-small-en-v1.5` (`dim=384`) | LLM: `extractive` | Judge: `deterministic` | RRF k: `60` | Updated: `2026-12-26T20:25:36.889026+00:00`

| Chunk Size | Strategy | Recall@5 | Recall@10 | MRR@10 | Latency p50 (ms) | Latency p95 (ms) | Hallucination Rate |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 256 | `bm25` | 0.925 | 1.000 | 0.640 | 2.9 | 4.6 | 0.0% |
| 256 | `vector` | 0.825 | 0.950 | 0.673 | 1.6 | 2.0 | 0.0% |
| 256 | `hybrid_rrf` | 0.925 | 1.000 | 0.710 | 5.1 | 7.0 | 0.0% |
| 512 | `bm25` | 0.975 | 1.000 | 0.650 | 3.2 | 4.4 | 0.0% |
| 512 | `vector` | 0.850 | 0.950 | 0.664 | 1.4 | 1.6 | 0.0% |
| 512 | `hybrid_rrf` | 0.900 | 1.000 | 0.684 | 5.2 | 8.0 | 0.0% |
| 1024 | `bm25` | 1.000 | 1.000 | 0.672 | 3.0 | 4.4 | 0.0% |
| 1024 | `vector` | 0.825 | 0.925 | 0.699 | 1.4 | 1.7 | 0.0% |
| 1024 | `hybrid_rrf` | 0.950 | 1.000 | 0.748 | 5.1 | 7.1 | 0.0% |
<!-- BENCHMARK_END -->

### Key Engineering Takeaways

- **Hybrid RRF wins ranking quality (MRR@10) at every chunk size:** Across the 383 indexed chunks (`256`: 153, `512`: 124, `1024`: 106), `hybrid_rrf` outperforms both standalone strategies on MRR@10—by **+5.3% to +11.3%** over `bm25` and **+3.1% to +7.1%** over `vector`—peaking at **`0.748`** (`1024` tokens).
- **RRF lifts 4 of 5 query categories at `chunk_size=1024`:** Fusing lexical and semantic ranks raises `error_handling` (`0.906` vs `0.771` BM25 / `0.750` vector), `conceptual_docs` (`0.938` vs `0.875` / `0.917`), `config_param` (`0.692` vs `0.604` / `0.620`), and `exact_symbol` (`0.737` vs `0.698` / `0.708`). Only `cross_file_flow` slightly favors pure `vector` (`0.498` vs `0.470` RRF / `0.415` BM25).
- **BM25 anchors top-5/top-10 recall; vector adds rank precision:** Both `bm25` and `hybrid_rrf` hit **1.000 Recall@10** at all three chunk sizes, whereas `vector`-only drops to `0.925–0.950`. `bm25` posts the highest Recall@5 (`0.925–1.000`, reaching `1.000` at `1024`), while `hybrid_rrf` concentrates more hits at rank 1–2 (higher MRR@10).
- **Larger AST/heading-aligned chunks reduce fragmentation:** Moving from `256` to `1024` tokens cuts total chunks from 153 to 106 (avg `127.8` → `176.1` tokens) and raises `hybrid_rrf` MRR@10 from `0.710` to `0.748` while keeping exact line ranges on whole Python functions/classes and Markdown sections.
- **Single-digit millisecond SQL fusion (after `ANALYZE`):** Steady-state retrieval latency is `1.4–1.6 ms` p50 (`vector`), `2.9–3.2 ms` p50 (`bm25`), and `5.1–5.2 ms` p50 (`7.0–8.0 ms` p95) for `hybrid_rrf`—roughly ~2 ms overhead over BM25 alone. *Operational note:* on the very first sweep immediately after ingesting `eval-corpus`, before PostgreSQL's `autovacuum` ran `ANALYZE` on `chunks`, `256`-chunk `bm25`/`hybrid_rrf` queries spiked to `77–158 ms` before dropping to `~4–6 ms` mid-sweep as soon as table statistics refreshed.
- **Interpreting `0.0%` hallucination rate:** With the default offline `extractive` generator, answers copy verbatim lines and exact `[file_path:Lstart-Lend]` tags from retrieved chunks, yielding `0.0%` hallucination rate across all 9 configs. Switching to `openai_compatible` or `gemini` activates generative synthesis where the same grounding check measures unsupported claims and fabricated citations.

## Development & Testing

```bash
# Backend unit + live Postgres/pgvector integration tests
TEST_DATABASE_URL=postgresql://rag:rag@localhost:5432/rag .venv/bin/pytest backend/tests -v -W error

# Backend lint
.venv/bin/ruff check backend

# Frontend tests & production typecheck/build
cd frontend && npm test -- --run && npm run build
```

You can also invoke the evaluation CLI directly with custom options:

```bash
docker compose exec backend python -m app.eval \
  --chunk-sizes 256,512,1024 \
  --strategies bm25,vector,hybrid_rrf \
  --judge deterministic \
  --rrf-k 60 \
  --top-k 10 \
  --update-readme
```
