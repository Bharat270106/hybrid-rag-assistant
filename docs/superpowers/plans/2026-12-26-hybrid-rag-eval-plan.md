# Hybrid RAG Codebase & Docs Assistant with Evaluation Harness Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a full-stack Hybrid RAG Codebase & Docs Assistant (FastAPI, PostgreSQL + pgvector, Docker/Podman, React/TypeScript) with SQL BM25 + dense vector Reciprocal Rank Fusion, exact line-number citations, pluggable local-first providers, and an evaluation harness publishing a 9-configuration benchmark table in `README.md`.

**Architecture:** PostgreSQL 16 (`pgvector/pgvector:pg16`) stores documents, line-tracked chunks, `GIN (tsv)` full-text indexes, `HNSW` cosine vector indexes, and `corpus_stats` for single-query SQL Okapi BM25 + RRF fusion. A FastAPI backend handles async GitHub/local/zip ingestion, pluggable embedding (`fastembed` default) and LLM (`extractive` offline fallback + OpenAI-compatible/Gemini) providers, citation grounding checks, and async `/eval` benchmark sweeps over 40 curated Q&A pairs. A React + TypeScript frontend provides Ask & Inspect (with line-highlighted source viewer and score diagnostics), Repositories management, and Eval Benchmarks views.

**Tech Stack:** Python 3.12+ (Docker) / 3.14 (host), FastAPI, Pydantic v2, `psycopg[binary,pool]`, `fastembed`, PostgreSQL 16 + `pgvector`, React 18, TypeScript, Vite, Tailwind CSS, Docker / Podman Compose, `pytest`, `vitest`.

**Spec:** [2026-12-26-hybrid-rag-eval-design.md](file:///home/bharat/MyOwn/Project/RAG%20Based%20Project/docs/superpowers/specs/2026-12-26-hybrid-rag-eval-design.md)

## Global Constraints

- Standard `pgvector/pgvector:pg16` image only; Compose config must work on both Docker Engine and Podman 5.7 (`docker-compose` v2) without root-only socket tricks.
- `EMBEDDING_DIM` (default `384` for `BAAI/bge-small-en-v1.5`) is fixed per database initialization; startup validates `EmbeddingProvider.dimension == EMBEDDING_DIM`.
- Lexical BM25 (`k1 = 1.5`, `b = 0.75`), dense vector search (`HNSW`), and RRF (`rrf_k = 60`) must execute in PostgreSQL SQL—no in-memory Python `rank_bm25` index.
- Every chunk must preserve exact 1-based `start_line` and `end_line` matching `documents.raw_content`.
- Retrieval benchmarks (`Recall@5`, `Recall@10`, `MRR@10`, `p50`/`p95` latency) and baseline deterministic grounding checks must run completely offline with zero external API keys.
- `eval/dataset.jsonl` must contain 40 ground-truth Q&A pairs over `eval/corpus/` spanning all 5 categories (`exact_symbol`, `config_param`, `error_handling`, `cross_file_flow`, `conceptual_docs`).

## Review Focus

- **Zip-slip & oversized archive uploads (`POST /api/repos/upload`):** Archive entries escaping temp dir (`../` or symlinks) or exceeding size/file caps must be rejected with HTTP `400`/`413` cleanly — pinned by tests in Task 4.
- **Python syntax errors & non-UTF-8 files during AST chunking:** `.py` files with invalid syntax must fall back to the line-preserving sliding window instead of aborting repo ingestion — pinned by tests in Task 3.
- **Punctuation-only / stopword-only / zero-match queries & empty corpus stats:** Queries producing an empty `tsquery` or corpora with zero rows must not raise SQL syntax or divide-by-zero errors; `hybrid_rrf` still returns dense matches — pinned by tests in Task 5.
- **Embedding dimension mismatch on startup:** Changing `EMBEDDING_DIM` or switching to a model with a different dimension against an existing schema must fail loudly at startup with a clear error — pinned by tests in Task 1.
- **Re-ingesting or replacing an existing repository:** Re-ingesting must cleanly replace/update documents, chunks, and `corpus_stats` atomically without orphaned rows or duplicate-key errors — pinned by tests in Task 4.

---

### Task 1: Project Scaffolding, Config, Postgres Schema & Compose Stack

**Files:**
- Create: `.gitignore`, `.env.example`, `docker-compose.yml`, `Makefile`
- Create: `backend/pyproject.toml`, `backend/Dockerfile`
- Create: `backend/app/__init__.py`, `backend/app/core/config.py`
- Create: `backend/app/db/schema.sql`, `backend/app/db/pool.py`
- Create: `backend/app/main.py`
- Test: `backend/tests/test_config_and_schema.py`

**Interfaces:**
- Produces:
  - `Settings` (`backend/app/core/config.py`): `database_url`, `embedding_provider`, `embedding_model`, `embedding_dim`, `embedding_base_url`, `embedding_api_key`, `llm_provider`, `llm_model`, `llm_base_url`, `llm_api_key`, `gemini_api_key`, `local_repos_root`, `max_upload_bytes`, `max_upload_files`
  - `Database` (`backend/app/db/pool.py`): `open()`, `close()`, `pool`, `init_schema(embedding_dim: int)`, `verify_embedding_dimension(expected_dim: int)`
  - `create_app() -> FastAPI` (`backend/app/main.py`) with `GET /health`

- [ ] **Step 1: Initialize git repo and write base config/compose scaffolding**
  - Run `git init` and create `.gitignore`, `.env.example`, `Makefile` (`up`, `down`, `test`, `eval`), `docker-compose.yml` (`postgres` using `pgvector/pgvector:pg16` with healthcheck, `backend` mounting `./local_repos:/repos:ro` and `./eval:/app/eval` and `./README.md:/app/README.md`, `frontend`), `backend/pyproject.toml`, and `backend/Dockerfile` (Python 3.12-slim + `git` for GitHub cloning).

- [ ] **Step 2: Write the failing unit tests for Settings and schema dimension validation**

```python
def test_settings_defaults():
    s = Settings(_env_file=None)
    assert s.embedding_provider == "fastembed"
    assert s.embedding_dim == 384
    assert s.llm_provider == "auto"

def test_schema_templates_embedding_dim():
    sql = render_schema_sql(embedding_dim=768)
    assert "vector(768)" in sql
    assert "CREATE EXTENSION IF NOT EXISTS vector" in sql
    assert "idx_chunks_tsv_gin" in sql
    assert "idx_chunks_embedding_hnsw" in sql

def test_dimension_mismatch_raises_clear_error():
    with pytest.raises(RuntimeError, match="EMBEDDING_DIM"):
        assert_schema_dimension_matches(db_dim=384, active_dim=1536)
```

- [ ] **Step 3: Run test to verify it fails**
  - Run: `pytest backend/tests/test_config_and_schema.py -v` -> FAIL (`ModuleNotFoundError`).

- [ ] **Step 4: Implement `config.py`, `schema.sql`, `pool.py`, and `main.py`**
  - `backend/app/core/config.py`: `pydantic_settings.BaseSettings` with `get_settings()`.
  - `backend/app/db/schema.sql`: Exact DDL from Spec §5.2 (`repositories`, `documents`, `chunks` with `__EMBEDDING_DIM__` placeholder, `corpus_stats`, `eval_runs`).
  - `backend/app/db/pool.py`: `AsyncConnectionPool` wrapper, `render_schema_sql(embedding_dim)`, `init_schema()`, and `assert_schema_dimension_matches(db_dim, active_dim)` inspecting `pg_attribute`/`format_type` for `chunks.embedding` on startup.
  - `backend/app/main.py`: Lifespan opens DB pool, runs `init_schema()`, validates `EmbeddingProvider.dimension`, and exposes `GET /health`.

- [ ] **Step 5: Run tests and commit**
  - Run: `pytest backend/tests/test_config_and_schema.py -v` -> PASS.
  - Commit: `git add ... && git commit -m "chore: scaffold backend, compose stack, config, and pgvector schema"`

---

### Task 2: Pluggable Embedding & LLM Providers

**Files:**
- Create: `backend/app/providers/__init__.py`
- Create: `backend/app/providers/base.py`
- Create: `backend/app/providers/embeddings.py`
- Create: `backend/app/providers/llm.py`
- Test: `backend/tests/test_providers.py`

**Interfaces:**
- Consumes: `Settings` (`Task 1`)
- Produces:
  - `RetrievedChunk` (dataclass/Pydantic): `chunk_id`, `repo_id`, `file_path`, `start_line`, `end_line`, `symbol_name`, `content`, `bm25_score`, `bm25_rank`, `vector_score`, `vector_rank`, `rrf_score`
  - `EmbeddingProvider` (ABC): `dimension: int`, `embed_documents(texts: list[str]) -> list[list[float]]`, `embed_query(text: str) -> list[float]`
  - `LLMProvider` (ABC): `name: str`, `generate(query: str, chunks: list[RetrievedChunk]) -> str`
  - `create_embedding_provider(settings: Settings) -> EmbeddingProvider`
  - `create_llm_provider(settings: Settings) -> LLMProvider`

- [ ] **Step 1: Write failing tests for provider factories and `ExtractiveGroundedLLMProvider`**

```python
def test_extractive_llm_includes_exact_citations():
    chunks = [RetrievedChunk(
        chunk_id="c1", repo_id="r1", file_path="app/auth.py",
        start_line=10, end_line=22, symbol_name="verify_token",
        content="def verify_token(token: str):\n    # Validates JWT signature and expiry.\n    return decode(token)",
        bm25_score=2.1, bm25_rank=1, vector_score=0.88, vector_rank=1, rrf_score=0.032,
    )]
    llm = ExtractiveGroundedLLMProvider()
    answer = llm.generate("How is the token verified?", chunks)
    assert "[app/auth.py:L10-L22]" in answer
    assert "verify_token" in answer

def test_auto_llm_selects_extractive_without_keys():
    s = Settings(_env_file=None, llm_provider="auto", llm_api_key=None, gemini_api_key=None)
    assert isinstance(create_llm_provider(s), ExtractiveGroundedLLMProvider)
```
  - Also test `OpenAICompatibleEmbeddingProvider` & `OpenAICompatibleLLMProvider` & `GeminiLLMProvider` via `httpx.MockTransport`.

- [ ] **Step 2: Run test to verify it fails**
  - Run: `pytest backend/tests/test_providers.py -v` -> FAIL.

- [ ] **Step 3: Implement `base.py`, `embeddings.py`, and `llm.py`**
  - `FastEmbedProvider` wraps `fastembed.TextEmbedding(model_name=...)` lazily and exposes `dimension`.
  - `OpenAICompatibleEmbeddingProvider` posts to `{base_url}/embeddings` via `httpx`.
  - `ExtractiveGroundedLLMProvider` scores sentences/lines from top chunks against query terms and formats concise bulleted grounded statements each ending with `[file_path:Lstart-Lend]`.
  - `OpenAICompatibleLLMProvider` and `GeminiLLMProvider` instruct strict `[file_path:Lstart-Lend]` citation formatting from context only.

- [ ] **Step 4: Run tests and commit**
  - Run: `pytest backend/tests/test_providers.py -v` -> PASS.
  - Commit: `git add backend/app/providers backend/tests/test_providers.py && git commit -m "feat: add pluggable embedding and grounded LLM providers"`

---

### Task 3: Language-Aware Code & Markdown Chunkers with Exact Line Tracking

**Files:**
- Create: `backend/app/ingestion/__init__.py`
- Create: `backend/app/ingestion/chunker.py`
- Test: `backend/tests/test_chunker.py`

**Interfaces:**
- Produces:
  - `ChunkRecord` (dataclass): `chunk_index: int`, `symbol_name: str | None`, `start_line: int`, `end_line: int`, `content: str`, `token_count: int`
  - `estimate_tokens(text: str) -> int`
  - `chunk_file(file_path: str, content: str, chunk_size: int, overlap_ratio: float = 0.15) -> list[ChunkRecord]`

- [ ] **Step 1: Write failing tests for Python AST, Markdown headings, sliding window, and syntax-error fallback**

```python
def test_python_ast_chunker_preserves_decorators_and_exact_lines():
    src = "# header\nimport os\n\n@decorator\ndef foo(x: int) -> int:\n    return x + 1\n"
    chunks = chunk_file("pkg/mod.py", src, chunk_size=512)
    foo_chunk = next(c for c in chunks if c.symbol_name == "foo")
    assert foo_chunk.start_line == 4
    assert foo_chunk.end_line == 6
    assert src.splitlines()[foo_chunk.start_line - 1 : foo_chunk.end_line] == foo_chunk.content.splitlines()

def test_python_syntax_error_falls_back_to_line_window():
    bad_src = "def broken(:\n    pass\n" * 20
    chunks = chunk_file("pkg/broken.py", bad_src, chunk_size=64)
    assert len(chunks) >= 1
    assert chunks[0].start_line == 1

def test_markdown_chunker_keeps_heading_breadcrumb_and_code_fence():
    md = "# Guide\nIntro\n\n## Retrieval\n```python\n# not a heading\nx = 1\n```\n"
    chunks = chunk_file("docs/guide.md", md, chunk_size=512)
    ret = next(c for c in chunks if c.symbol_name == "Guide > Retrieval")
    assert "# not a heading" in ret.content
    assert ret.start_line == 4
    assert ret.end_line == 8
```

- [ ] **Step 2: Run test to verify it fails**
  - Run: `pytest backend/tests/test_chunker.py -v` -> FAIL.

- [ ] **Step 3: Implement `chunker.py`**
  - Helper `_split_lines_window(lines, base_line, symbol_name, chunk_size, overlap_ratio)` guarantees every returned `ChunkRecord` maps 1-to-1 to exact `1`-based line slices of `content`.
  - `_chunk_python` walks `ast.parse` top-level `ClassDef`, `FunctionDef`, `AsyncFunctionDef` (and class methods when a class exceeds `chunk_size`), including `decorator_list` minimum `lineno`, and groups module header lines cleanly; catches `SyntaxError` and delegates to `_split_lines_window`.
  - `_chunk_markdown` tracks `#`..`###` heading stack while ignoring `#` inside triple-backtick code fences.

- [ ] **Step 4: Run tests and commit**
  - Run: `pytest backend/tests/test_chunker.py -v` -> PASS.
  - Commit: `git add backend/app/ingestion backend/tests/test_chunker.py && git commit -m "feat: implement AST, Markdown, and line-window chunkers"`

---

### Task 4: Repository Loaders, Async Ingestion Pipeline & Repo API

**Files:**
- Create: `backend/app/ingestion/loader.py`
- Create: `backend/app/ingestion/service.py`
- Create: `backend/app/api/__init__.py`
- Create: `backend/app/api/repos.py`
- Modify: `backend/app/main.py` (mount `repos` router)
- Test: `backend/tests/test_ingestion.py`

**Interfaces:**
- Consumes: `Settings`, `Database` (`Task 1`), `EmbeddingProvider` (`Task 2`), `chunk_file` (`Task 3`)
- Produces:
  - `LoadedFile` (dataclass): `file_path: str`, `language: str`, `content_hash: str`, `line_count: int`, `raw_content: str`
  - `load_local_directory(root: Path) -> list[LoadedFile]`
  - `extract_zip_safely(zip_bytes: bytes, dest: Path, max_bytes: int, max_files: int) -> Path`
  - `IngestionService.ingest_directory(repo_id: UUID, directory: Path, chunk_sizes: list[int]) -> None`

- [ ] **Step 1: Write failing tests for zip-slip rejection, noise filtering, re-ingest atomicity, and `/api/repos` routes**

```python
def test_extract_zip_rejects_path_traversal(tmp_path: Path):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("../../evil.py", "print('pwn')")
    with pytest.raises(ValueError, match="Unsafe path"):
        extract_zip_safely(buf.getvalue(), tmp_path, max_bytes=10_000, max_files=10)

def test_load_local_directory_skips_ignored_and_binary(tmp_path: Path):
    (tmp_path / "node_modules" / "a.js").parent.mkdir(parents=True)
    (tmp_path / "node_modules" / "a.js").write_text("x")
    (tmp_path / "logo.png").write_bytes(b"\x89PNG\r\n\x1a\n\x00")
    (tmp_path / "src" / "app.py").parent.mkdir()
    (tmp_path / "src" / "app.py").write_text("def ok():\n    return 1\n")
    files = load_local_directory(tmp_path)
    assert [f.file_path for f in files] == ["src/app.py"]
```
  - Also test `POST /api/repos/upload` (valid `.zip` and invalid traversal `.zip` -> `400`), `POST /api/repos/ingest`, `GET /api/repos/{id}/file`, and atomic document/chunk replacement on re-ingest (mocking `Database` or running against Postgres).

- [ ] **Step 2: Run test to verify it fails**
  - Run: `pytest backend/tests/test_ingestion.py -v` -> FAIL.

- [ ] **Step 3: Implement `loader.py`, `service.py`, and `api/repos.py`**
  - `loader.py`: `IGNORED_DIRS`, `ALLOWED_EXTENSIONS`, `load_local_directory`, `clone_github_repo(url, branch, dest)` (shallow clone + return `commit_sha`), `extract_zip_safely`, `save_uploaded_files_safely`.
  - `service.py`: Ingests inside a single DB transaction for `documents`, `chunks` (batched embeddings via `EmbeddingProvider.embed_documents`), and `corpus_stats` (`ON CONFLICT (repo_id, chunk_size_config) DO UPDATE`), replacing prior documents if re-ingesting `repo_id`, and updating `repositories.status` (`ready` or `failed` with `error_message`).
  - `api/repos.py`: Implements `POST /api/repos/ingest`, `POST /api/repos/upload`, `GET /api/repos`, `GET /api/repos/{repo_id}`, `DELETE /api/repos/{repo_id}`, `GET /api/repos/{repo_id}/file`.

- [ ] **Step 4: Run tests and commit**
  - Run: `pytest backend/tests/test_ingestion.py -v` -> PASS.
  - Commit: `git add backend/app/ingestion backend/app/api backend/app/main.py backend/tests/test_ingestion.py && git commit -m "feat: add repo loaders, safe upload extraction, and async ingestion API"`

---

### Task 5: SQL Okapi BM25, pgvector HNSW & Reciprocal Rank Fusion Retriever

**Files:**
- Create: `backend/app/retrieval/__init__.py`
- Create: `backend/app/retrieval/sql_queries.py`
- Create: `backend/app/retrieval/retriever.py`
- Test: `backend/tests/test_retrieval.py`

**Interfaces:**
- Consumes: `Database` (`Task 1`), `EmbeddingProvider`, `RetrievedChunk` (`Task 2`)
- Produces:
  - `build_or_tsquery_text(query: str) -> str`
  - `HybridRetriever.search(repo_id: UUID, query: str, strategy: Literal["hybrid_rrf", "bm25", "vector"], top_k: int = 5, chunk_size: int = 512, rrf_k: int = 60, candidate_limit: int = 50) -> tuple[list[RetrievedChunk], float]` (returns chunks + `retrieval_ms`)

- [ ] **Step 1: Write failing tests for tsquery sanitization, RRF math, and edge cases**

```python
def test_build_or_tsquery_text_handles_punctuation_and_empty():
    assert build_or_tsquery_text("How does `verify_token()` work?") == "How | does | verify_token | work"
    assert build_or_tsquery_text("??? !!! ---") == ""

def test_rrf_score_formula():
    # Rank 1 in both with k=60 => 2 / 61
    assert math.isclose(compute_rrf(bm25_rank=1, vector_rank=1, rrf_k=60), 2.0 / 61.0)
    assert math.isclose(compute_rrf(bm25_rank=None, vector_rank=2, rrf_k=60), 1.0 / 62.0)
```
  - Add Postgres-backed integration tests (skipped automatically if `TEST_DATABASE_URL` / live Postgres unavailable, and run inside our Postgres verification step) verifying:
    - `bm25` ranks exact symbol matches first
    - `vector` ranks semantic matches first
    - `hybrid_rrf` combines both and returns `bm25_rank`, `vector_rank`, `rrf_score`
    - Punctuation-only query (`"???"`) with `hybrid_rrf` returns `vector` results without SQL errors
    - Empty repo (`corpus_stats` missing or `0`) returns `[]` cleanly without divide-by-zero

- [ ] **Step 2: Run test to verify it fails**
  - Run: `pytest backend/tests/test_retrieval.py -v` -> FAIL.

- [ ] **Step 3: Implement `sql_queries.py` and `retriever.py`**
  - `sql_queries.py`:
    - `bm25_candidates` CTE: Uses `to_tsquery('english', %(tsquery_text)s)` against `GIN (tsv)` when `tsquery_text` is non-empty (skipping lexical matches cleanly when empty), computes `tf` via `unnest(c.tsv)` joined to `unnest(tsvector_to_array(strip(to_tsvector('english', %(raw_terms)s))))` (or `ts_stat`/subquery `df` over `(repo_id, chunk_size_config)`), computes Okapi BM25 (`k1=1.5, b=0.75`) using `NULLIF(cs.avg_token_count, 0)`.
    - `vector_candidates` CTE: `ORDER BY embedding <=> %(query_vec)s::vector ASC LIMIT %(candidate_limit)s`.
    - `rrf_fused` CTE: `FULL OUTER JOIN` computing `rrf_score = COALESCE(1.0 / (%(rrf_k)s + bm25_rank), 0.0) + COALESCE(1.0 / (%(rrf_k)s + vector_rank), 0.0)`.
    - Dedicated mode branches (`bm25`, `vector`, `hybrid_rrf`) using the same CTE building blocks so scores/ranks are always consistent.
  - `retriever.py`: Measures `time.perf_counter()` around DB execution for accurate `retrieval_ms`.

- [ ] **Step 4: Run tests and commit**
  - Run: `pytest backend/tests/test_retrieval.py -v` -> PASS.
  - Commit: `git add backend/app/retrieval backend/tests/test_retrieval.py && git commit -m "feat: implement SQL Okapi BM25, pgvector HNSW, and RRF hybrid retriever"`

---

### Task 6: Citation Grounding Verifier & `/api/query` Endpoint

**Files:**
- Create: `backend/app/retrieval/grounding.py`
- Create: `backend/app/api/query.py`
- Modify: `backend/app/main.py` (mount `query` router)
- Test: `backend/tests/test_grounding_and_query.py`

**Interfaces:**
- Consumes: `HybridRetriever` (`Task 5`), `EmbeddingProvider`, `LLMProvider`, `RetrievedChunk` (`Task 2`)
- Produces:
  - `HallucinationCheck` (Pydantic): `judge_mode: Literal["deterministic", "llm"]`, `total_claims: int`, `unsupported_claims: int`, `fabricated_citations: list[str]`, `hallucination_rate: float`
  - `verify_grounding(answer: str, chunks: list[RetrievedChunk], judge_mode: str = "deterministic", llm_provider: LLMProvider | None = None) -> HallucinationCheck`
  - `POST /api/query` endpoint

- [ ] **Step 1: Write failing tests for citation parsing, fabricated citation detection, claim grounding, and `/api/query`**

```python
def test_verify_grounding_flags_fabricated_citation():
    chunks = [RetrievedChunk(
        chunk_id="c1", repo_id="r1", file_path="app/auth.py",
        start_line=10, end_line=20, symbol_name="verify",
        content="def verify(token): return True",
        bm25_score=1.0, bm25_rank=1, vector_score=0.9, vector_rank=1, rrf_score=0.03,
    )]
    res = verify_grounding("Token checks run in `verify` [app/missing.py:L1-L5].", chunks)
    assert res.fabricated_citations == ["app/missing.py:L1-L5"]
    assert res.hallucination_rate > 0.0

def test_verify_grounding_passes_supported_answer():
    chunks = [RetrievedChunk(
        chunk_id="c1", repo_id="r1", file_path="app/auth.py",
        start_line=10, end_line=20, symbol_name="verify",
        content="def verify(token): return True",
        bm25_score=1.0, bm25_rank=1, vector_score=0.9, vector_rank=1, rrf_score=0.03,
    )]
    res = verify_grounding("The `verify` function validates `token` [app/auth.py:L10-L20].", chunks)
    assert res.fabricated_citations == []
    assert res.hallucination_rate == 0.0
```

- [ ] **Step 2: Run test to verify it fails**
  - Run: `pytest backend/tests/test_grounding_and_query.py -v` -> FAIL.

- [ ] **Step 3: Implement `grounding.py` and `api/query.py`**
  - `grounding.py`: Regex parses `[path:Lstart-Lend]` (and single-line `[path:Lline]`), verifies each citation overlaps a retrieved chunk's `(file_path, start_line..end_line)`, splits answer sentences/bullets into factual claims, checks deterministic overlap/symbol grounding (or delegates to LLM judge when `judge_mode == "llm"` and external LLM configured).
  - `api/query.py`: Validates `repo_id` exists and is `ready`, calls `HybridRetriever.search`, generates answer with `LLMProvider`, runs `verify_grounding`, and returns `{ answer, citations, retrieval_ms, generation_ms, total_ms, hallucination_check }`.

- [ ] **Step 4: Run tests and commit**
  - Run: `pytest backend/tests/test_grounding_and_query.py -v` -> PASS.
  - Commit: `git add backend/app/retrieval/grounding.py backend/app/api/query.py backend/app/main.py backend/tests/test_grounding_and_query.py && git commit -m "feat: add citation grounding verifier and /api/query endpoint"`

---

### Task 7: Bundled Reference Corpus (18 Files) & 40 Ground-Truth Q&A Pairs

**Files:**
- Create: `eval/corpus/...` (18 realistic Python + FastAPI + SQL + Markdown files representing a cohesive "TaskFlow" distributed job & webhook service: `src/taskflow/config.py`, `auth.py`, `rate_limiter.py`, `cache.py`, `queue.py`, `worker.py`, `webhooks.py`, `retry.py`, `db/schema.sql`, `db/queries.py`, `api/jobs.py`, `api/health.py`, `docs/architecture.md`, `docs/retrieval_and_caching.md`, `docs/security.md`, `docs/runbook.md`, `docs/configuration.md`, `README.md`)
- Create: `eval/dataset.jsonl` (40 Q&A pairs across all 5 categories)
- Test: `backend/tests/test_eval_dataset.py`

**Interfaces:**
- Produces:
  - `eval/corpus/` directory
  - `eval/dataset.jsonl`: Each line JSON `{ "id": str, "question": str, "category": str, "expected_spans": [{"file_path": str, "start_line": int, "end_line": int}], "reference_answer": str, "required_keywords": list[str] }`

- [ ] **Step 1: Author the 18-file `eval/corpus/` and 40-pair `eval/dataset.jsonl`**
  - Ensure all 5 categories (`exact_symbol`, `config_param`, `error_handling`, `cross_file_flow`, `conceptual_docs`) have 8 questions each (= 40 total), with exact line numbers matching the corpus files.

- [ ] **Step 2: Write dataset integrity test in `backend/tests/test_eval_dataset.py`**

```python
def test_eval_dataset_has_40_valid_ground_truth_pairs():
    rows = load_eval_dataset(Path("eval/dataset.jsonl"))
    assert len(rows) == 40
    categories = {r["category"] for r in rows}
    assert categories == {"exact_symbol", "config_param", "error_handling", "cross_file_flow", "conceptual_docs"}
    for row in rows:
        assert row["expected_spans"]
        assert row["required_keywords"]
        for span in row["expected_spans"]:
            target = Path("eval/corpus") / span["file_path"]
            assert target.is_file(), f"Missing {target}"
            line_count = len(target.read_text().splitlines())
            assert 1 <= span["start_line"] <= span["end_line"] <= line_count
```

- [ ] **Step 3: Run test to verify all 40 Q&A spans are exact and valid**
  - Run: `pytest backend/tests/test_eval_dataset.py -v` -> PASS.

- [ ] **Step 4: Commit**
  - Commit: `git add eval/corpus eval/dataset.jsonl backend/tests/test_eval_dataset.py && git commit -m "feat: add 18-file TaskFlow reference corpus and 40 ground-truth Q&A pairs"`

---

### Task 8: Evaluation Harness (`/eval` CLI, Async `/api/eval`, README Updater)

**Files:**
- Create: `backend/app/eval/__init__.py`
- Create: `backend/app/eval/metrics.py`
- Create: `backend/app/eval/runner.py`
- Create: `backend/app/eval/__main__.py`
- Create: `backend/app/api/eval.py`
- Modify: `backend/app/main.py` (mount `eval` router)
- Test: `backend/tests/test_eval_metrics.py`

**Interfaces:**
- Consumes: `IngestionService` (`Task 4`), `HybridRetriever` (`Task 5`), `LLMProvider`, `verify_grounding` (`Task 6`)
- Produces:
  - `spans_overlap(chunk_file: str, chunk_start: int, chunk_end: int, expected: list[dict]) -> bool`
  - `compute_recall_at_k(hits: list[bool], k: int) -> float`
  - `compute_mrr_at_k(hits: list[bool], k: int) -> float`
  - `percentile_ms(values: list[float], pct: float) -> float`
  - `render_benchmark_markdown(summary_rows: list[dict], metadata: dict) -> str`
  - `update_readme_benchmarks(readme_path: Path, markdown_block: str) -> None`
  - `EvalRunner.run_sweep(...) -> dict`

- [ ] **Step 1: Write failing tests for Recall@K, MRR@10, percentiles, and README table replacement**

```python
def test_recall_and_mrr_calculations():
    assert compute_recall_at_k([False, True, False, False, False], k=5) == 1.0
    assert compute_recall_at_k([False, False, False, False, False, True], k=5) == 0.0
    assert math.isclose(compute_mrr_at_k([False, False, True, False], k=10), 1.0 / 3.0)
    assert compute_mrr_at_k([False, False], k=10) == 0.0

def test_update_readme_benchmarks_replaces_markers_only(tmp_path: Path):
    readme = tmp_path / "README.md"
    readme.write_text("# Title\n<!-- BENCHMARK_START -->\nold\n<!-- BENCHMARK_END -->\nFooter\n")
    update_readme_benchmarks(readme, "| 512 | hybrid_rrf | 0.95 |")
    content = readme.read_text()
    assert "| 512 | hybrid_rrf | 0.95 |" in content
    assert "old" not in content
    assert "# Title" in content and "Footer" in content
```

- [ ] **Step 2: Run test to verify it fails**
  - Run: `pytest backend/tests/test_eval_metrics.py -v` -> FAIL.

- [ ] **Step 3: Implement `metrics.py`, `runner.py`, `__main__.py`, and `api/eval.py`**
  - `runner.py`: Auto-ingests `eval/corpus/` if not yet indexed for all requested `chunk_sizes` (`[256, 512, 1024]`), warms connection pool, sweeps `chunk_sizes × strategies`, computes `Recall@5`, `Recall@10`, `MRR@10`, `latency_p50_ms`, `latency_p95_ms`, `hallucination_rate`, saves `eval/results/latest.json` and `eval/results/benchmark.md`, and optionally updates `README.md`.
  - `__main__.py`: CLI flags `--chunk-sizes 256,512,1024`, `--strategies bm25,vector,hybrid_rrf`, `--judge deterministic|llm`, `--update-readme`.
  - `api/eval.py`: `POST /api/eval/run` creates `eval_runs` row (`status='pending'`), launches background task, returns `202` with `run_id`; `GET /api/eval/runs` and `GET /api/eval/runs/{run_id}` return full run state.

- [ ] **Step 4: Run tests and commit**
  - Run: `pytest backend/tests/test_eval_metrics.py -v` -> PASS.
  - Commit: `git add backend/app/eval backend/app/api/eval.py backend/app/main.py backend/tests/test_eval_metrics.py && git commit -m "feat: add /eval benchmark runner, metrics, async API, and README updater"`

---

### Task 9: React + TypeScript Frontend (Ask & Inspect, Repositories, Eval Benchmarks)

**Files:**
- Create: `frontend/package.json`, `frontend/tsconfig.json`, `frontend/vite.config.ts`, `frontend/index.html`, `frontend/Dockerfile`, `frontend/nginx.conf`, `frontend/tailwind.config.js`, `frontend/postcss.config.js`
- Create: `frontend/src/index.css`, `frontend/src/main.tsx`, `frontend/src/App.tsx`
- Create: `frontend/src/api/client.ts`
- Create: `frontend/src/components/SourceViewer.tsx`, `frontend/src/components/ScoreBreakdownTable.tsx`, `frontend/src/components/EvalCharts.tsx`
- Create: `frontend/src/pages/AskInspectPage.tsx`, `frontend/src/pages/RepositoriesPage.tsx`, `frontend/src/pages/EvalBenchmarksPage.tsx`
- Test: `frontend/src/__tests__/App.test.tsx`

**Interfaces:**
- Consumes: FastAPI `/api/repos*`, `/api/query`, `/api/eval/*`, `/health`

- [ ] **Step 1: Scaffold Vite + React + TypeScript + Tailwind + Vitest project**
  - Configure `/api` proxy in `vite.config.ts` and `nginx.conf` so both `npm run dev` and Docker Compose work seamlessly.

- [ ] **Step 2: Write failing component tests (`frontend/src/__tests__/App.test.tsx`)**
  - Mock `fetch` to verify:
    1. Clicking a `[file_path:L10-L20]` citation badge calls `/api/repos/{id}/file` and highlights lines 10–20 in `SourceViewer`.
    2. `ScoreBreakdownTable` renders `BM25 Rank`, `Vector Rank`, and `RRF Score` columns.
    3. `RepositoriesPage` submits GitHub URL / `.zip` upload and polls status.
    4. `EvalBenchmarksPage` displays the 9-row benchmark matrix and triggers `POST /api/eval/run`.

- [ ] **Step 3: Run test to verify it fails**
  - Run: `cd frontend && npm test -- --run` -> FAIL.

- [ ] **Step 4: Implement API client, components, and 3 pages**
  - Clean, crisp developer-tool UI (slate/zinc dark-mode or crisp technical light/dark toggle) with:
    - **Ask & Inspect:** Strategy (`hybrid_rrf`, `bm25`, `vector`), chunk size (`256`, `512`, `1024`), Top-K slider, clickable citation badges, side-by-side line-highlighted `SourceViewer`, and `ScoreBreakdownTable`.
    - **Repositories:** Tabbed form (GitHub URL / `.zip` or folder upload / container local path), live polling status badges, delete button.
    - **Eval Benchmarks:** Run Benchmark button with async status polling, comparison table (`Recall@5`, `Recall@10`, `MRR@10`, `p50/p95 ms`, `Hallucination %`), and clean SVG bar charts (`EvalCharts.tsx`).

- [ ] **Step 5: Run Vitest + TypeScript build and commit**
  - Run: `cd frontend && npm test -- --run && npm run build` -> PASS.
  - Commit: `git add frontend && git commit -m "feat: add React/TypeScript inspector, repository manager, and eval dashboard"`

---

### Task 10: README Documentation, Live Docker/Podman Verification & Benchmark Publishing

**Files:**
- Create: `README.md` (with `<!-- BENCHMARK_START -->` and `<!-- BENCHMARK_END -->` markers, architecture diagram, SQL RRF explanation, provider config docs, API endpoints, quickstart)
- Modify: `eval/results/latest.json`, `eval/results/benchmark.md`, `README.md` (populated with real measured numbers)

- [ ] **Step 1: Write `README.md` with benchmark markers and full engineering documentation**

- [ ] **Step 2: Boot full stack via `docker compose up -d --build` (Podman-compatible)**
  - Verify `curl http://localhost:8000/health` returns `status: ok` and `pgvector` connected.

- [ ] **Step 3: Run full backend test suite (including Postgres/pgvector integration tests) and frontend tests**
  - Run: `docker compose exec backend pytest -v` -> all PASS.
  - Run: `cd frontend && npm test -- --run && npm run build` -> all PASS.

- [ ] **Step 4: Run the `/eval` harness to compute real benchmarks and publish to `README.md`**
  - Run: `docker compose exec backend python -m app.eval --update-readme`
  - Verify `eval/results/latest.json`, `eval/results/benchmark.md`, and `README.md` contain real measured `Recall@5`, `Recall@10`, `MRR@10`, `p50`/`p95` latency, and `Hallucination Rate` across all 9 configurations (`[256, 512, 1024]` × `["bm25", "vector", "hybrid_rrf"]`).

- [ ] **Step 5: Verify end-to-end UI flow & commit final results**
  - Verify `GET http://localhost:3000` serves the React app and `/api/eval/runs` returns the persisted run.
  - Commit: `git add README.md eval/results && git commit -m "docs: publish measured 9-config hybrid RAG evaluation benchmarks"`
