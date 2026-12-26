CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS repositories (
    id UUID PRIMARY KEY,
    name TEXT NOT NULL,
    source_type TEXT NOT NULL CHECK (source_type IN ('github', 'local', 'upload')),
    source_uri TEXT NOT NULL,
    branch TEXT,
    commit_sha TEXT,
    embedding_model TEXT NOT NULL,
    embedding_dim INT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('pending', 'indexing', 'ready', 'failed')),
    error_message TEXT,
    file_count INT NOT NULL DEFAULT 0,
    chunk_count INT NOT NULL DEFAULT 0,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS documents (
    id UUID PRIMARY KEY,
    repo_id UUID NOT NULL REFERENCES repositories(id) ON DELETE CASCADE,
    file_path TEXT NOT NULL,
    language TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    line_count INT NOT NULL,
    raw_content TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (repo_id, file_path)
);

CREATE TABLE IF NOT EXISTS chunks (
    id UUID PRIMARY KEY,
    repo_id UUID NOT NULL REFERENCES repositories(id) ON DELETE CASCADE,
    document_id UUID NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    file_path TEXT NOT NULL,
    chunk_size_config INT NOT NULL,
    chunk_index INT NOT NULL,
    symbol_name TEXT,
    start_line INT NOT NULL,
    end_line INT NOT NULL,
    content TEXT NOT NULL,
    token_count INT NOT NULL,
    tsv TSVECTOR GENERATED ALWAYS AS (
        to_tsvector('english', coalesce(symbol_name, '') || ' ' || file_path || ' ' || content)
    ) STORED,
    embedding vector(__EMBEDDING_DIM__) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_chunks_repo_size
    ON chunks (repo_id, chunk_size_config);

CREATE INDEX IF NOT EXISTS idx_chunks_tsv_gin
    ON chunks USING GIN (tsv);

CREATE INDEX IF NOT EXISTS idx_chunks_embedding_hnsw
    ON chunks USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

CREATE TABLE IF NOT EXISTS corpus_stats (
    repo_id UUID NOT NULL REFERENCES repositories(id) ON DELETE CASCADE,
    chunk_size_config INT NOT NULL,
    total_chunks INT NOT NULL,
    avg_token_count DOUBLE PRECISION NOT NULL,
    PRIMARY KEY (repo_id, chunk_size_config)
);

CREATE TABLE IF NOT EXISTS eval_runs (
    id UUID PRIMARY KEY,
    repo_id UUID REFERENCES repositories(id) ON DELETE SET NULL,
    dataset_name TEXT NOT NULL,
    judge_mode TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('pending', 'running', 'completed', 'failed')),
    error_message TEXT,
    config JSONB NOT NULL,
    summary JSONB,
    per_query_results JSONB,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    completed_at TIMESTAMPTZ
);
