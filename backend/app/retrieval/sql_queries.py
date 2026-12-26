"""Reusable PostgreSQL CTEs and queries for Okapi BM25, pgvector HNSW, and RRF retrieval."""

BM25_K1 = 1.5
BM25_B = 0.75

BM25_CANDIDATES_CTES = """
corpus AS (
    SELECT
        GREATEST(COALESCE(MAX(cs.total_chunks), 0), 1)::double precision AS n_docs,
        COALESCE(NULLIF(MAX(cs.avg_token_count), 0.0), 1.0)::double precision AS avgdl
    FROM corpus_stats cs
    WHERE cs.repo_id = %(repo_id)s
      AND cs.chunk_size_config = %(chunk_size)s
),
query_terms AS (
    SELECT DISTINCT lexeme
    FROM unnest(
        tsvector_to_array(strip(to_tsvector('english', %(query_terms_text)s)))
    ) AS lexeme
),
term_df AS (
    SELECT
        qt.lexeme,
        COUNT(c.id)::double precision AS df
    FROM query_terms qt
    LEFT JOIN chunks c
        ON c.repo_id = %(repo_id)s
       AND c.chunk_size_config = %(chunk_size)s
       AND c.tsv @@ to_tsquery('simple', quote_literal(qt.lexeme))
    GROUP BY qt.lexeme
),
matched_chunks AS (
    SELECT
        c.id,
        c.repo_id,
        c.file_path,
        c.start_line,
        c.end_line,
        c.symbol_name,
        c.content,
        c.token_count,
        c.tsv
    FROM chunks c
    WHERE c.repo_id = %(repo_id)s
      AND c.chunk_size_config = %(chunk_size)s
      AND c.tsv @@ to_tsquery('english', %(tsquery_text)s)
    ORDER BY ts_rank_cd(c.tsv, to_tsquery('english', %(tsquery_text)s)) DESC
    LIMIT %(bm25_shortlist_limit)s
),
bm25_scored AS (
    SELECT
        m.id,
        m.repo_id,
        m.file_path,
        m.start_line,
        m.end_line,
        m.symbol_name,
        m.content,
        SUM(
            LN(1.0 + GREATEST((corpus.n_docs - td.df + 0.5) / (td.df + 0.5), 0.0))
            * (
                (
                    COALESCE(array_length(t.positions, 1), 0)::double precision
                    * (%(bm25_k1)s::double precision + 1.0)
                )
                / (
                    COALESCE(array_length(t.positions, 1), 0)::double precision
                    + %(bm25_k1)s::double precision * (
                        1.0 - %(bm25_b)s::double precision
                        + %(bm25_b)s::double precision * (
                            GREATEST(m.token_count, 0)::double precision / corpus.avgdl
                        )
                    )
                )
            )
        )::double precision AS bm25_score
    FROM matched_chunks m
    CROSS JOIN corpus
    CROSS JOIN LATERAL unnest(m.tsv) AS t(lexeme, positions, weights)
    JOIN term_df td ON td.lexeme = t.lexeme
    GROUP BY
        m.id,
        m.repo_id,
        m.file_path,
        m.start_line,
        m.end_line,
        m.symbol_name,
        m.content
),
bm25_candidates AS (
    SELECT
        id,
        repo_id,
        file_path,
        start_line,
        end_line,
        symbol_name,
        content,
        bm25_score,
        ROW_NUMBER() OVER (ORDER BY bm25_score DESC, id ASC)::int AS bm25_rank
    FROM bm25_scored
    ORDER BY bm25_score DESC, id ASC
    LIMIT %(candidate_limit)s
)
""".strip()

EMPTY_BM25_CANDIDATES_CTE = """
bm25_candidates AS (
    SELECT
        NULL::uuid AS id,
        NULL::uuid AS repo_id,
        NULL::text AS file_path,
        NULL::int AS start_line,
        NULL::int AS end_line,
        NULL::text AS symbol_name,
        NULL::text AS content,
        0.0::double precision AS bm25_score,
        NULL::int AS bm25_rank
    WHERE FALSE
)
""".strip()

VECTOR_CANDIDATES_CTE = """
vector_candidates AS (
    SELECT
        c.id,
        c.repo_id,
        c.file_path,
        c.start_line,
        c.end_line,
        c.symbol_name,
        c.content,
        (1.0 - (c.embedding <=> %(query_vec)s::vector))::double precision AS vector_score,
        ROW_NUMBER() OVER (
            ORDER BY c.embedding <=> %(query_vec)s::vector ASC, c.id ASC
        )::int AS vector_rank
    FROM (
        SELECT
            id,
            repo_id,
            file_path,
            start_line,
            end_line,
            symbol_name,
            content,
            embedding
        FROM chunks
        WHERE repo_id = %(repo_id)s
          AND chunk_size_config = %(chunk_size)s
        ORDER BY embedding <=> %(query_vec)s::vector ASC
        LIMIT %(candidate_limit)s
    ) c
)
""".strip()

RRF_FUSED_CTE = """
rrf_fused AS (
    SELECT
        COALESCE(b.id, v.id) AS id,
        COALESCE(b.repo_id, v.repo_id) AS repo_id,
        COALESCE(b.file_path, v.file_path) AS file_path,
        COALESCE(b.start_line, v.start_line) AS start_line,
        COALESCE(b.end_line, v.end_line) AS end_line,
        COALESCE(b.symbol_name, v.symbol_name) AS symbol_name,
        COALESCE(b.content, v.content) AS content,
        COALESCE(b.bm25_score, 0.0)::double precision AS bm25_score,
        b.bm25_rank,
        COALESCE(v.vector_score, 0.0)::double precision AS vector_score,
        v.vector_rank,
        (
            COALESCE(1.0 / (%(rrf_k)s::double precision + b.bm25_rank), 0.0)
            + COALESCE(1.0 / (%(rrf_k)s::double precision + v.vector_rank), 0.0)
        )::double precision AS rrf_score
    FROM bm25_candidates b
    FULL OUTER JOIN vector_candidates v ON b.id = v.id
)
""".strip()

BM25_QUERY = f"""
WITH
{BM25_CANDIDATES_CTES}
SELECT
    id,
    repo_id,
    file_path,
    start_line,
    end_line,
    symbol_name,
    content,
    bm25_score,
    bm25_rank,
    0.0::double precision AS vector_score,
    NULL::int AS vector_rank,
    0.0::double precision AS rrf_score
FROM bm25_candidates
ORDER BY bm25_score DESC, id ASC
LIMIT %(top_k)s
""".strip()

VECTOR_QUERY = f"""
WITH
{VECTOR_CANDIDATES_CTE}
SELECT
    id,
    repo_id,
    file_path,
    start_line,
    end_line,
    symbol_name,
    content,
    0.0::double precision AS bm25_score,
    NULL::int AS bm25_rank,
    vector_score,
    vector_rank,
    0.0::double precision AS rrf_score
FROM vector_candidates
ORDER BY vector_rank ASC
LIMIT %(top_k)s
""".strip()

HYBRID_RRF_QUERY = f"""
WITH
{BM25_CANDIDATES_CTES},
{VECTOR_CANDIDATES_CTE},
{RRF_FUSED_CTE}
SELECT
    id,
    repo_id,
    file_path,
    start_line,
    end_line,
    symbol_name,
    content,
    bm25_score,
    bm25_rank,
    vector_score,
    vector_rank,
    rrf_score
FROM rrf_fused
ORDER BY rrf_score DESC, bm25_score DESC, vector_score DESC, id ASC
LIMIT %(top_k)s
""".strip()

HYBRID_RRF_NO_LEXICAL_QUERY = f"""
WITH
{EMPTY_BM25_CANDIDATES_CTE},
{VECTOR_CANDIDATES_CTE},
{RRF_FUSED_CTE}
SELECT
    id,
    repo_id,
    file_path,
    start_line,
    end_line,
    symbol_name,
    content,
    bm25_score,
    bm25_rank,
    vector_score,
    vector_rank,
    rrf_score
FROM rrf_fused
ORDER BY rrf_score DESC, bm25_score DESC, vector_score DESC, id ASC
LIMIT %(top_k)s
""".strip()
