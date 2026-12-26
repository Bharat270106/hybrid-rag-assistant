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
