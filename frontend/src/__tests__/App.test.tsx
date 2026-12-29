import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import App from "../App";
import ScoreBreakdownTable from "../components/ScoreBreakdownTable";
import type { EvalSummaryRow, RepositorySummary, RetrievedChunk } from "../api/client";

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

const sampleHealth = {
  status: "ok",
  database: "ok",
  pgvector: "0.7.4",
  embedding_provider: "fastembed",
  embedding_model: "BAAI/bge-small-en-v1.5",
  embedding_dim: 384,
  llm_provider: "extractive",
};

const sampleRepo: RepositorySummary = {
  id: "repo-1111",
  name: "taskflow",
  source_type: "local",
  source_uri: "/app/eval/corpus",
  branch: "main",
  commit_sha: "abc123def456",
  embedding_model: "BAAI/bge-small-en-v1.5",
  embedding_dim: 384,
  status: "ready",
  error_message: null,
  file_count: 18,
  chunk_count: 120,
  created_at: "2026-12-26T10:00:00Z",
  updated_at: "2026-12-26T10:01:00Z",
};

const sampleChunks: RetrievedChunk[] = [
  {
    chunk_id: "chunk-1",
    repo_id: "repo-1111",
    file_path: "src/auth.py",
    start_line: 10,
    end_line: 20,
    symbol_name: "verify_token",
    content: "def verify_token(token: str) -> bool:\n    return True",
    bm25_score: 4.1234,
    bm25_rank: 2,
    vector_score: 0.8921,
    vector_rank: 1,
    rrf_score: 0.03252,
  },
  {
    chunk_id: "chunk-2",
    repo_id: "repo-1111",
    file_path: "docs/auth.md",
    start_line: 1,
    end_line: 8,
    symbol_name: null,
    content: "# Auth Guide\nTokens expire after 1 hour.",
    bm25_score: 3.55,
    bm25_rank: 1,
    vector_score: 0.72,
    vector_rank: 4,
    rrf_score: 0.03101,
  },
];

const sampleFileLines = Array.from({ length: 25 }, (_, i) => `line ${i + 1} code content`).join(
  "\n"
);

const nineRowSummary: EvalSummaryRow[] = [256, 512, 1024].flatMap((chunkSize, cIdx) =>
  (["bm25", "vector", "hybrid_rrf"] as const).map((strategy, sIdx) => ({
    chunk_size: chunkSize,
    strategy,
    recall_at_5: Number((0.62 + cIdx * 0.05 + sIdx * 0.08).toFixed(4)),
    recall_at_10: Number((0.72 + cIdx * 0.04 + sIdx * 0.07).toFixed(4)),
    mrr_at_10: Number((0.55 + cIdx * 0.04 + sIdx * 0.09).toFixed(4)),
    latency_p50_ms: Number((18 + cIdx * 3 + sIdx * 5).toFixed(2)),
    latency_p95_ms: Number((35 + cIdx * 5 + sIdx * 9).toFixed(2)),
    hallucination_rate: Number((0.08 - sIdx * 0.02).toFixed(4)),
    query_count: 40,
  }))
);

function mockUrl(input: RequestInfo | URL): string {
  if (typeof input === "string") return input;
  if (input instanceof URL) return input.toString();
  return input.url;
}

describe("HybridRAG Frontend", () => {
  afterEach(() => {
    vi.useRealTimers();
    localStorage.clear();
    delete document.documentElement.dataset.theme;
  });

  it("clicks a [file_path:L10-L20] citation badge to fetch the file and highlight lines 10-20 in SourceViewer", async () => {
    const user = userEvent.setup();
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = mockUrl(input);
      const method = init?.method ?? "GET";

      if (url === "/health") return jsonResponse(sampleHealth);
      if (url === "/api/repos" && method === "GET") return jsonResponse([sampleRepo]);
      if (url === "/api/repos/repo-1111" && method === "GET") {
        return jsonResponse({
          ...sampleRepo,
          chunk_sizes: [256, 512, 1024],
          files: [
            {
              file_path: "src/auth.py",
              language: "python",
              line_count: 25,
              content_hash: "hash-1",
            },
          ],
        });
      }
      if (url === "/api/query" && method === "POST") {
        return jsonResponse({
          answer:
            "Token verification runs in verify_token [src/auth.py:L10-L20] and follows the expiry policy [docs/auth.md:L1-L8].",
          citations: sampleChunks,
          retrieval_ms: 14.2,
          generation_ms: 120.5,
          total_ms: 134.7,
          hallucination_check: {
            judge_mode: "deterministic",
            total_claims: 2,
            unsupported_claims: 0,
            fabricated_citations: [],
            hallucination_rate: 0.0,
          },
        });
      }
      if (url.startsWith("/api/repos/repo-1111/file?path=")) {
        return jsonResponse({
          repo_id: "repo-1111",
          file_path: "src/auth.py",
          language: "python",
          line_count: 25,
          content_hash: "hash-1",
          raw_content: sampleFileLines,
        });
      }
      throw new Error(`Unhandled fetch: ${method} ${url}`);
    });
    vi.stubGlobal("fetch", fetchMock);

    render(<App />);

    await waitFor(() => {
      expect(screen.getByText(/pgvector 0\.7\.4/i)).toBeInTheDocument();
    });

    const queryBox = await screen.findByPlaceholderText(/ask a question/i);
    await user.type(queryBox, "How does token verification work?");
    await user.click(screen.getByRole("button", { name: /^ask$/i }));

    const citationBadge = await screen.findByRole("button", {
      name: "[src/auth.py:L10-L20]",
    });
    await user.click(citationBadge);

    await waitFor(() => {
      expect(fetchMock).toHaveBeenCalledWith(
        "/api/repos/repo-1111/file?path=src%2Fauth.py",
        expect.anything()
      );
    });

    const viewer = await screen.findByTestId("source-viewer");
    expect(within(viewer).getByText("src/auth.py")).toBeInTheDocument();

    for (let line = 10; line <= 20; line++) {
      const lineEl = within(viewer).getByTestId(`source-line-${line}`);
      expect(lineEl).toHaveAttribute("data-highlighted", "true");
    }
    expect(within(viewer).getByTestId("source-line-9")).toHaveAttribute(
      "data-highlighted",
      "false"
    );
    expect(within(viewer).getByTestId("source-line-21")).toHaveAttribute(
      "data-highlighted",
      "false"
    );
  });

  it("ScoreBreakdownTable renders BM25 Rank, Vector Rank, and RRF Score columns", async () => {
    const user = userEvent.setup();
    const onSelectChunk = vi.fn();

    render(
      <ScoreBreakdownTable
        citations={sampleChunks}
        activeCitationKey={null}
        onSelectChunk={onSelectChunk}
      />
    );

    expect(screen.getByRole("columnheader", { name: /bm25 rank/i })).toBeInTheDocument();
    expect(screen.getByRole("columnheader", { name: /vector rank/i })).toBeInTheDocument();
    expect(screen.getByRole("columnheader", { name: /rrf score/i })).toBeInTheDocument();
    expect(screen.getByRole("columnheader", { name: /fusion mix/i })).toBeInTheDocument();

    expect(screen.getByText("0.03252")).toBeInTheDocument();
    expect(screen.getByText("verify_token")).toBeInTheDocument();

    const fusionBar = screen.getByTestId("fusion-mix-chunk-1");
    expect(fusionBar).toHaveAttribute("data-bm25-share", "49.6");
    expect(fusionBar).toHaveAttribute("data-vector-share", "50.4");

    await user.click(screen.getByRole("button", { name: /src\/auth\.py:L10-L20/i }));
    expect(onSelectChunk).toHaveBeenCalledWith(sampleChunks[0]);
  });

  it("ScoreBreakdownTable Fusion Mix handles null BM25/vector ranks without NaN", () => {
    const nullRankChunks: RetrievedChunk[] = [
      {
        ...sampleChunks[0],
        chunk_id: "chunk-vec-only",
        bm25_rank: null,
        bm25_score: 0,
        vector_rank: 1,
        vector_score: 0.91,
      },
      {
        ...sampleChunks[1],
        chunk_id: "chunk-none",
        bm25_rank: null,
        bm25_score: 0,
        vector_rank: null,
        vector_score: 0,
      },
    ];

    render(
      <ScoreBreakdownTable
        citations={nullRankChunks}
        activeCitationKey={null}
        onSelectChunk={vi.fn()}
      />
    );

    const vecOnlyBar = screen.getByTestId("fusion-mix-chunk-vec-only");
    expect(vecOnlyBar).toHaveAttribute("data-bm25-share", "0.0");
    expect(vecOnlyBar).toHaveAttribute("data-vector-share", "100.0");

    const noneBar = screen.getByTestId("fusion-mix-chunk-none");
    expect(noneBar).toHaveAttribute("data-bm25-share", "0.0");
    expect(noneBar).toHaveAttribute("data-vector-share", "0.0");
  });

  it("RepositoriesPage submits GitHub URL and .zip upload and polls status until ready", async () => {
    vi.useFakeTimers();

    let repoListCalls = 0;
    const ghRepoId = "repo-gh-2222";
    const zipRepoId = "repo-zip-3333";
    let uploadedFormData: FormData | null = null;
    let ingestedPayload: Record<string, unknown> | null = null;

    const currentRepos: RepositorySummary[] = [sampleRepo];

    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = mockUrl(input);
      const method = init?.method ?? "GET";

      if (url === "/health") return jsonResponse(sampleHealth);
      if (url === "/api/repos/repo-1111") {
        return jsonResponse({ ...sampleRepo, chunk_sizes: [512], files: [] });
      }
      if (url === "/api/repos" && method === "GET") {
        repoListCalls += 1;
        if (repoListCalls >= 3) {
          return jsonResponse(
            currentRepos.map((repo) =>
              repo.id === ghRepoId ? { ...repo, status: "ready", file_count: 12, chunk_count: 84 } : repo
            )
          );
        }
        return jsonResponse([...currentRepos]);
      }
      if (url === "/api/repos/ingest" && method === "POST") {
        ingestedPayload = JSON.parse(String(init?.body));
        const newRepo: RepositorySummary = {
          ...sampleRepo,
          id: ghRepoId,
          name: String(ingestedPayload?.name || "demo-repo"),
          source_type: "github",
          source_uri: String(ingestedPayload?.source_uri),
          branch: (ingestedPayload?.branch as string | null) ?? null,
          status: "indexing",
          file_count: 0,
          chunk_count: 0,
        };
        currentRepos.unshift(newRepo);
        return jsonResponse(
          {
            repo_id: ghRepoId,
            name: newRepo.name,
            source_type: "github",
            source_uri: newRepo.source_uri,
            status: "pending",
            chunk_sizes: ingestedPayload?.chunk_sizes ?? [512],
          },
          202
        );
      }
      if (url === "/api/repos/upload" && method === "POST") {
        uploadedFormData = init?.body as FormData;
        const zipRepo: RepositorySummary = {
          ...sampleRepo,
          id: zipRepoId,
          name: "bundle",
          source_type: "upload",
          source_uri: "upload://bundle.zip",
          status: "pending",
          file_count: 0,
          chunk_count: 0,
        };
        currentRepos.unshift(zipRepo);
        return jsonResponse(
          {
            repo_id: zipRepoId,
            name: "bundle",
            source_type: "upload",
            source_uri: "upload://bundle.zip",
            status: "pending",
            chunk_sizes: [512],
          },
          202
        );
      }
      throw new Error(`Unhandled fetch: ${method} ${url}`);
    });
    vi.stubGlobal("fetch", fetchMock);

    render(<App />);

    await act(async () => {
      await Promise.resolve();
    });

    fireEvent.click(screen.getByRole("button", { name: /^repositories$/i }));

    const urlInput = screen.getByLabelText(/github repository url/i);
    fireEvent.change(urlInput, { target: { value: "https://github.com/acme/demo-repo" } });
    fireEvent.change(screen.getByLabelText(/branch/i), { target: { value: "main" } });
    fireEvent.click(screen.getByRole("button", { name: /ingest repository/i }));

    await act(async () => {
      await Promise.resolve();
      await Promise.resolve();
    });

    expect(ingestedPayload).toMatchObject({
      source_type: "github",
      source_uri: "https://github.com/acme/demo-repo",
      branch: "main",
      chunk_sizes: [512],
    });

    expect(screen.getByText("demo-repo")).toBeInTheDocument();
    expect(screen.getByText("indexing")).toBeInTheDocument();

    await act(async () => {
      await vi.advanceTimersByTimeAsync(2100);
    });

    expect(repoListCalls).toBeGreaterThanOrEqual(3);
    const demoRow = screen.getByTestId(`repo-row-${ghRepoId}`);
    expect(within(demoRow).getByText("ready")).toBeInTheDocument();

    // Switch to Upload tab and submit a .zip archive
    fireEvent.click(screen.getByRole("button", { name: /upload \.zip \/ folder/i }));
    const fileInput = screen.getByLabelText(/\.zip archive/i);
    const zipFile = new File(["PK\x03\x04dummy"], "bundle.zip", { type: "application/zip" });
    fireEvent.change(fileInput, { target: { files: [zipFile] } });
    fireEvent.click(screen.getByRole("button", { name: /upload & index/i }));

    await act(async () => {
      await Promise.resolve();
      await Promise.resolve();
    });

    expect(uploadedFormData).not.toBeNull();
    expect((uploadedFormData!.get("archive") as File)?.name).toBe("bundle.zip");
    expect(uploadedFormData!.get("chunk_sizes")).toBe("[512]");
    expect(screen.getByTestId(`repo-row-${zipRepoId}`)).toBeInTheDocument();
  });

  it("EvalBenchmarksPage displays the 9-row benchmark matrix, renders SVG charts, and triggers POST /api/eval/run", async () => {
    const user = userEvent.setup();
    const initialRun = {
      id: "run-1001",
      run_id: "run-1001",
      repo_id: "repo-1111",
      dataset_name: "questions.jsonl",
      judge_mode: "deterministic",
      status: "completed",
      error_message: null,
      config: {
        chunk_sizes: [256, 512, 1024],
        strategies: ["bm25", "vector", "hybrid_rrf"],
        rrf_k: 60,
        top_k: 10,
      },
      summary: {
        rows: nineRowSummary,
        metadata: {
          query_count: 40,
          embedding_model: "BAAI/bge-small-en-v1.5",
        },
      },
      created_at: "2026-12-26T09:50:00Z",
      completed_at: "2026-12-26T09:51:30Z",
    };

    const runPayloadCaptured: { body: Record<string, unknown> | null } = { body: null };

    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = mockUrl(input);
      const method = init?.method ?? "GET";

      if (url === "/health") return jsonResponse(sampleHealth);
      if (url === "/api/repos") return jsonResponse([sampleRepo]);
      if (url === "/api/repos/repo-1111") {
        return jsonResponse({ ...sampleRepo, chunk_sizes: [512], files: [] });
      }
      if (url === "/api/eval/runs" && method === "GET") {
        return jsonResponse([initialRun]);
      }
      if (url === "/api/eval/runs/run-1001" && method === "GET") {
        return jsonResponse({ ...initialRun, per_query_results: [] });
      }
      if (url === "/api/eval/run" && method === "POST") {
        runPayloadCaptured.body = JSON.parse(String(init?.body));
        return jsonResponse(
          {
            run_id: "run-2002",
            id: "run-2002",
            status: "pending",
            repo_id: null,
            dataset_name: "questions.jsonl",
            judge_mode: "deterministic",
            config: runPayloadCaptured.body,
          },
          202
        );
      }
      throw new Error(`Unhandled fetch: ${method} ${url}`);
    });
    vi.stubGlobal("fetch", fetchMock);

    render(<App />);

    await user.click(screen.getByRole("button", { name: /^eval benchmarks$/i }));

    const matrixTable = await screen.findByTestId("eval-matrix-table");
    const rows = within(matrixTable).getAllByTestId(/^eval-row-/);
    expect(rows).toHaveLength(9);

    expect(within(matrixTable).getByText("62.0%")).toBeInTheDocument();
    expect(screen.getByTestId("eval-charts")).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: /run benchmark/i }));

    await waitFor(() => {
      expect(runPayloadCaptured.body).not.toBeNull();
    });

    expect(runPayloadCaptured.body).toMatchObject({
      chunk_sizes: [256, 512, 1024],
      strategies: ["bm25", "vector", "hybrid_rrf"],
      judge_mode: "deterministic",
      top_k: 10,
      rrf_k: 60,
    });
  });

  it("supports single-line citations, local path ingest, inline delete, and plain-array eval summaries", async () => {
    const user = userEvent.setup();
    let localIngested: Record<string, unknown> | null = null;
    let deletedRepoId: string | null = null;
    const reposState: RepositorySummary[] = [sampleRepo];

    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = mockUrl(input);
      const method = init?.method ?? "GET";

      if (url === "/health") return jsonResponse(sampleHealth);
      if (url === "/api/repos" && method === "GET") return jsonResponse([...reposState]);
      if (url === "/api/repos/repo-1111" && method === "GET") {
        return jsonResponse({ ...sampleRepo, chunk_sizes: [512], files: [] });
      }
      if (url === "/api/query" && method === "POST") {
        return jsonResponse({
          answer: "Single line ref [docs/auth.md:L5].",
          citations: sampleChunks,
          retrieval_ms: 4.5,
          generation_ms: 12.0,
          total_ms: 16.5,
          hallucination_check: {
            judge_mode: "deterministic",
            total_claims: 1,
            unsupported_claims: 0,
            fabricated_citations: [],
            hallucination_rate: 0,
          },
        });
      }
      if (url.startsWith("/api/repos/repo-1111/file?path=")) {
        return jsonResponse({
          repo_id: "repo-1111",
          file_path: "docs/auth.md",
          language: "markdown",
          line_count: 10,
          content_hash: "hash-doc",
          raw_content: Array.from({ length: 10 }, (_, i) => `doc line ${i + 1}`).join("\n"),
        });
      }
      if (url === "/api/repos/ingest" && method === "POST") {
        localIngested = JSON.parse(String(init?.body));
        return jsonResponse(
          {
            repo_id: "repo-local-4444",
            name: "local-proj",
            source_type: "local",
            source_uri: "/repos/local-proj",
            status: "pending",
            chunk_sizes: [512],
          },
          202
        );
      }
      if (url === "/api/repos/repo-1111" && method === "DELETE") {
        deletedRepoId = "repo-1111";
        reposState.splice(0, reposState.length);
        return jsonResponse({ deleted: true, repo_id: "repo-1111" });
      }
      if (url === "/api/eval/runs" && method === "GET") {
        return jsonResponse([
          {
            id: "run-arr-1",
            run_id: "run-arr-1",
            repo_id: "repo-1111",
            dataset_name: "questions.jsonl",
            judge_mode: "deterministic",
            status: "completed",
            error_message: null,
            config: {},
            summary: nineRowSummary,
            created_at: "2026-12-26T10:00:00Z",
            completed_at: "2026-12-26T10:01:00Z",
          },
        ]);
      }
      if (url === "/api/eval/runs/run-arr-1" && method === "GET") {
        return jsonResponse({
          id: "run-arr-1",
          run_id: "run-arr-1",
          repo_id: "repo-1111",
          dataset_name: "questions.jsonl",
          judge_mode: "deterministic",
          status: "completed",
          error_message: null,
          config: {},
          summary: nineRowSummary,
          per_query_results: [],
          created_at: "2026-12-26T10:00:00Z",
          completed_at: "2026-12-26T10:01:00Z",
        });
      }
      throw new Error(`Unhandled fetch: ${method} ${url}`);
    });
    vi.stubGlobal("fetch", fetchMock);

    render(<App />);

    const queryBox = await screen.findByPlaceholderText(/ask a question/i);
    await user.type(queryBox, "Show line 5");
    await user.click(screen.getByRole("button", { name: /^ask$/i }));

    await user.click(await screen.findByRole("button", { name: "[docs/auth.md:L5]" }));
    const viewer = await screen.findByTestId("source-viewer");
    expect(within(viewer).getByTestId("source-line-5")).toHaveAttribute(
      "data-highlighted",
      "true"
    );
    expect(within(viewer).getByTestId("source-line-4")).toHaveAttribute(
      "data-highlighted",
      "false"
    );

    await user.click(screen.getByRole("button", { name: /^repositories$/i }));
    await user.click(screen.getByRole("button", { name: /local path/i }));
    await user.type(screen.getByLabelText(/container-mounted local path/i), "/repos/local-proj");
    await user.click(screen.getByRole("button", { name: /ingest repository/i }));

    await waitFor(() => {
      expect(localIngested).toMatchObject({
        source_type: "local",
        source_uri: "/repos/local-proj",
        chunk_sizes: [512],
      });
    });

    await user.click(screen.getByRole("button", { name: /delete taskflow/i }));
    await user.click(screen.getByRole("button", { name: /^confirm$/i }));
    await waitFor(() => {
      expect(deletedRepoId).toBe("repo-1111");
    });

    await user.click(screen.getByRole("button", { name: /^eval benchmarks$/i }));
    const table = await screen.findByTestId("eval-matrix-table");
    expect(within(table).getAllByTestId(/^eval-row-/)).toHaveLength(9);
  });

  it("clears stale eval details immediately when switching runs before new detail resolves", async () => {
    const user = userEvent.setup();
    let resolveSecondDetail: ((value: Response) => void) | null = null;

    const runOld = {
      id: "run-old-1111",
      run_id: "run-old-1111",
      repo_id: "repo-1111",
      dataset_name: "questions.jsonl",
      judge_mode: "deterministic",
      status: "completed",
      error_message: null,
      config: {},
      summary: null,
      created_at: "2026-12-26T10:00:00Z",
      completed_at: "2026-12-26T10:01:00Z",
    };
    const runNew = {
      id: "run-new-2222",
      run_id: "run-new-2222",
      repo_id: "repo-1111",
      dataset_name: "questions-v2.jsonl",
      judge_mode: "llm",
      status: "completed",
      error_message: null,
      config: {},
      summary: null,
      created_at: "2026-12-26T10:05:00Z",
      completed_at: "2026-12-26T10:06:00Z",
    };

    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = mockUrl(input);
      const method = init?.method ?? "GET";

      if (url === "/health") return jsonResponse(sampleHealth);
      if (url === "/api/repos" && method === "GET") return jsonResponse([sampleRepo]);
      if (url === "/api/repos/repo-1111" && method === "GET") {
        return jsonResponse({ ...sampleRepo, chunk_sizes: [512], files: [] });
      }
      if (url === "/api/eval/runs" && method === "GET") {
        return jsonResponse([runOld, runNew]);
      }
      if (url === "/api/eval/runs/run-old-1111" && method === "GET") {
        return jsonResponse({
          ...runOld,
          summary: { rows: nineRowSummary, metadata: { query_count: 40 } },
          per_query_results: [],
        });
      }
      if (url === "/api/eval/runs/run-new-2222" && method === "GET") {
        return await new Promise<Response>((resolve) => {
          resolveSecondDetail = resolve;
        });
      }
      throw new Error(`Unhandled fetch: ${method} ${url}`);
    });
    vi.stubGlobal("fetch", fetchMock);

    render(<App />);

    await user.click(screen.getByRole("button", { name: /^eval benchmarks$/i }));
    const oldTable = await screen.findByTestId("eval-matrix-table");
    await waitFor(() => {
      expect(within(oldTable).getAllByTestId(/^eval-row-/)).toHaveLength(9);
    });
    expect(within(oldTable).getByText("62.0%")).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: /run-new-/i }));

    const pendingTable = screen.getByTestId("eval-matrix-table");
    expect(within(pendingTable).queryAllByTestId(/^eval-row-/)).toHaveLength(0);
    expect(within(pendingTable).queryByText("62.0%")).not.toBeInTheDocument();

    await act(async () => {
      resolveSecondDetail?.(
        jsonResponse({
          ...runNew,
          summary: {
            rows: [
              {
                chunk_size: 512,
                strategy: "hybrid_rrf",
                recall_at_5: 0.91,
                recall_at_10: 0.97,
                mrr_at_10: 0.88,
                latency_p50_ms: 11.2,
                latency_p95_ms: 21.5,
                hallucination_rate: 0.01,
                query_count: 10,
              },
            ],
            metadata: { query_count: 10 },
          },
          per_query_results: [],
        })
      );
      await Promise.resolve();
    });

    await waitFor(() => {
      expect(within(screen.getByTestId("eval-matrix-table")).getAllByTestId(/^eval-row-/)).toHaveLength(1);
    });
    expect(within(screen.getByTestId("eval-matrix-table")).getByText("91.0%")).toBeInTheDocument();
  });

  it("ignores in-flight file fetch after closing SourceViewer and guards invalid RRF k input", async () => {
    const user = userEvent.setup();
    let resolveFileFetch: ((value: Response) => void) | null = null;
    const queryBody: { value: Record<string, unknown> | null } = { value: null };

    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = mockUrl(input);
      const method = init?.method ?? "GET";

      if (url === "/health") return jsonResponse(sampleHealth);
      if (url === "/api/repos" && method === "GET") return jsonResponse([sampleRepo]);
      if (url === "/api/repos/repo-1111" && method === "GET") {
        return jsonResponse({ ...sampleRepo, chunk_sizes: [512], files: [] });
      }
      if (url === "/api/query" && method === "POST") {
        queryBody.value = JSON.parse(String(init?.body));
        return jsonResponse({
          answer: "Check [src/auth.py:L10-L20].",
          citations: sampleChunks,
          retrieval_ms: 5.0,
          generation_ms: 10.0,
          total_ms: 15.0,
          hallucination_check: {
            judge_mode: "deterministic",
            total_claims: 1,
            unsupported_claims: 0,
            fabricated_citations: [],
            hallucination_rate: 0,
          },
        });
      }
      if (url.startsWith("/api/repos/repo-1111/file?path=")) {
        return await new Promise<Response>((resolve) => {
          resolveFileFetch = resolve;
        });
      }
      throw new Error(`Unhandled fetch: ${method} ${url}`);
    });
    vi.stubGlobal("fetch", fetchMock);

    render(<App />);

    const rrfInput = await screen.findByLabelText(/rrf k/i);
    fireEvent.change(rrfInput, { target: { value: "-" } });
    expect(rrfInput).toHaveValue(0);

    fireEvent.change(rrfInput, { target: { value: "-5" } });
    expect(rrfInput).toHaveValue(0);

    const queryBox = screen.getByPlaceholderText(/ask a question/i);
    expect(screen.queryByTestId("source-viewer")).not.toBeInTheDocument();
    await user.type(queryBox, "Verify token");
    await user.click(screen.getByRole("button", { name: /^ask$/i }));

    await waitFor(() => {
      expect(queryBody.value).not.toBeNull();
    });
    expect(queryBody.value?.rrf_k).toBe(0);

    await user.click(await screen.findByRole("button", { name: "[src/auth.py:L10-L20]" }));

    const viewer = screen.getByTestId("source-viewer");
    expect(within(viewer).getByText(/loading source file/i)).toBeInTheDocument();

    await user.click(within(viewer).getByRole("button", { name: /close source viewer/i }));
    expect(screen.queryByTestId("source-viewer")).not.toBeInTheDocument();

    await act(async () => {
      resolveFileFetch?.(
        jsonResponse({
          repo_id: "repo-1111",
          file_path: "src/auth.py",
          language: "python",
          line_count: 25,
          content_hash: "hash-1",
          raw_content: sampleFileLines,
        })
      );
      await Promise.resolve();
    });

    expect(screen.queryByTestId("source-viewer")).not.toBeInTheDocument();
  });

  it("renders amber degraded health badge on HTTP 503 instead of backend offline", async () => {
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = mockUrl(input);
      const method = init?.method ?? "GET";
      if (url === "/health") {
        return jsonResponse(
          {
            status: "degraded",
            database: "ok",
            pgvector: null,
            embedding_provider: "fastembed",
            embedding_model: "BAAI/bge-small-en-v1.5",
            embedding_dim: 384,
            llm_provider: "extractive",
            detail: "pgvector extension is not installed",
          },
          503
        );
      }
      if (url === "/api/repos" && method === "GET") return jsonResponse([sampleRepo]);
      if (url === "/api/repos/repo-1111" && method === "GET") {
        return jsonResponse({ ...sampleRepo, chunk_sizes: [512], files: [] });
      }
      throw new Error(`Unhandled fetch: ${method} ${url}`);
    });
    vi.stubGlobal("fetch", fetchMock);

    render(<App />);

    const healthBadge = await screen.findByRole("button", {
      name: /degraded · pgvector missing · extractive/i,
    });
    expect(healthBadge).toBeInTheDocument();
    expect(healthBadge).toHaveAttribute("data-status", "degraded");
    expect(healthBadge.className).toContain("warm");
    expect(screen.queryByText(/backend offline/i)).not.toBeInTheDocument();
  });

  it("EvalBenchmarksPage constrains chunk size checkboxes to indexed sizes for custom target repos", async () => {
    const user = userEvent.setup();
    const runPayloadCaptured: { body: Record<string, unknown> | null } = { body: null };

    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = mockUrl(input);
      const method = init?.method ?? "GET";
      if (url === "/health") return jsonResponse(sampleHealth);
      if (url === "/api/repos" && method === "GET") return jsonResponse([sampleRepo]);
      if (url === "/api/repos/repo-1111" && method === "GET") {
        return jsonResponse({ ...sampleRepo, chunk_sizes: [512], files: [] });
      }
      if (url === "/api/eval/runs" && method === "GET") return jsonResponse([]);
      if (url === "/api/eval/run" && method === "POST") {
        runPayloadCaptured.body = JSON.parse(String(init?.body));
        return jsonResponse(
          {
            run_id: "run-custom-1",
            id: "run-custom-1",
            status: "pending",
            repo_id: "repo-1111",
            dataset_name: "dataset.jsonl",
            judge_mode: "deterministic",
            config: runPayloadCaptured.body,
          },
          202
        );
      }
      throw new Error(`Unhandled fetch: ${method} ${url}`);
    });
    vi.stubGlobal("fetch", fetchMock);

    render(<App />);

    await user.click(screen.getByRole("button", { name: /^eval benchmarks$/i }));
    const repoSelect = await screen.findByLabelText(/target corpus/i);
    await user.selectOptions(repoSelect, "repo-1111");

    await waitFor(() => {
      expect(screen.getByText(/indexed: 512/i)).toBeInTheDocument();
    });

    const box256 = screen.getByRole("checkbox", { name: "256" });
    const box512 = screen.getByRole("checkbox", { name: "512" });
    const box1024 = screen.getByRole("checkbox", { name: "1024" });
    expect(box256).toBeDisabled();
    expect(box256).not.toBeChecked();
    expect(box512).toBeEnabled();
    expect(box512).toBeChecked();
    expect(box1024).toBeDisabled();
    expect(box1024).not.toBeChecked();

    await user.click(screen.getByRole("button", { name: /run benchmark/i }));
    await waitFor(() => {
      expect(runPayloadCaptured.body).not.toBeNull();
    });
    expect(runPayloadCaptured.body).toMatchObject({
      repo_id: "repo-1111",
      chunk_sizes: [512],
    });
  });

  it("defaults to warm paper theme, toggles to warm dusk, and persists choice in localStorage", async () => {
    const user = userEvent.setup();
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = mockUrl(input);
      const method = init?.method ?? "GET";
      if (url === "/health") return jsonResponse(sampleHealth);
      if (url === "/api/repos" && method === "GET") return jsonResponse([sampleRepo]);
      if (url === "/api/repos/repo-1111" && method === "GET") {
        return jsonResponse({ ...sampleRepo, chunk_sizes: [512], files: [] });
      }
      throw new Error(`Unhandled fetch: ${method} ${url}`);
    });
    vi.stubGlobal("fetch", fetchMock);

    const { unmount } = render(<App />);

    await waitFor(() => {
      expect(document.documentElement.dataset.theme).toBe("paper");
    });

    await user.click(screen.getByRole("button", { name: /switch to warm dusk/i }));
    expect(document.documentElement.dataset.theme).toBe("dusk");
    expect(localStorage.getItem("hybridrag-theme")).toBe("dusk");

    unmount();

    render(<App />);
    await waitFor(() => {
      expect(document.documentElement.dataset.theme).toBe("dusk");
    });

    await user.click(screen.getByRole("button", { name: /switch to warm paper/i }));
    expect(document.documentElement.dataset.theme).toBe("paper");
    expect(localStorage.getItem("hybridrag-theme")).toBe("paper");
  });

  it("opens Command Palette with Ctrl+K/Meta+K, filters to Eval Benchmarks, and closes on Escape without submitting forms", async () => {
    const user = userEvent.setup();
    let queryCalls = 0;

    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = mockUrl(input);
      const method = init?.method ?? "GET";
      if (url === "/health") return jsonResponse(sampleHealth);
      if (url === "/api/repos" && method === "GET") return jsonResponse([sampleRepo]);
      if (url === "/api/repos/repo-1111" && method === "GET") {
        return jsonResponse({ ...sampleRepo, chunk_sizes: [512], files: [] });
      }
      if (url === "/api/eval/runs" && method === "GET") return jsonResponse([]);
      if (url === "/api/query" && method === "POST") {
        queryCalls += 1;
        return jsonResponse({
          answer: "Should not run.",
          citations: [],
          retrieval_ms: 1,
          generation_ms: 1,
          total_ms: 2,
          hallucination_check: {
            judge_mode: "deterministic",
            total_claims: 0,
            unsupported_claims: 0,
            fabricated_citations: [],
            hallucination_rate: 0,
          },
        });
      }
      throw new Error(`Unhandled fetch: ${method} ${url}`);
    });
    vi.stubGlobal("fetch", fetchMock);

    render(<App />);

    const queryBox = await screen.findByPlaceholderText(/ask a question/i);
    await user.type(queryBox, "Keep my draft");

    // Ctrl+Shift+K should be ignored
    fireEvent.keyDown(queryBox, { key: "k", ctrlKey: true, shiftKey: true });
    expect(screen.queryByTestId("command-palette")).not.toBeInTheDocument();

    // Ctrl+K opens palette without submitting form
    fireEvent.keyDown(queryBox, { key: "k", ctrlKey: true });
    const palette = await screen.findByTestId("command-palette");
    expect(palette).toBeInTheDocument();
    expect(queryCalls).toBe(0);

    // Escape closes palette cleanly and preserves draft input
    fireEvent.keyDown(within(palette).getByRole("combobox"), { key: "Escape" });
    expect(screen.queryByTestId("command-palette")).not.toBeInTheDocument();
    expect(queryBox).toHaveValue("Keep my draft");

    // Meta+K opens palette, filter and navigate to Eval Benchmarks
    fireEvent.keyDown(window, { key: "k", metaKey: true });
    const reopened = await screen.findByTestId("command-palette");
    const searchInput = within(reopened).getByRole("combobox");
    await user.type(searchInput, "Eval");
    await user.click(within(reopened).getByRole("option", { name: /eval benchmarks/i }));

    expect(screen.queryByTestId("command-palette")).not.toBeInTheDocument();
    expect(await screen.findByLabelText(/target corpus/i)).toBeInTheDocument();
    expect(queryCalls).toBe(0);
  });

  it("launches a strategy change and sample prompt from Command Palette on another tab", async () => {
    const user = userEvent.setup();
    const capturedQueries: Record<string, unknown>[] = [];

    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = mockUrl(input);
      const method = init?.method ?? "GET";
      if (url === "/health") return jsonResponse(sampleHealth);
      if (url === "/api/repos" && method === "GET") return jsonResponse([sampleRepo]);
      if (url === "/api/repos/repo-1111" && method === "GET") {
        return jsonResponse({ ...sampleRepo, chunk_sizes: [512], files: [] });
      }
      if (url === "/api/eval/runs" && method === "GET") return jsonResponse([]);
      if (url === "/api/query" && method === "POST") {
        capturedQueries.push(JSON.parse(String(init?.body)));
        return jsonResponse({
          answer: "Verified [src/auth.py:L10-L20].",
          citations: sampleChunks,
          retrieval_ms: 5,
          generation_ms: 10,
          total_ms: 15,
          hallucination_check: {
            judge_mode: "deterministic",
            total_claims: 1,
            unsupported_claims: 0,
            fabricated_citations: [],
            hallucination_rate: 0,
          },
        });
      }
      throw new Error(`Unhandled fetch: ${method} ${url}`);
    });
    vi.stubGlobal("fetch", fetchMock);

    render(<App />);
    await user.click(await screen.findByRole("button", { name: /^eval benchmarks$/i }));
    await screen.findByLabelText(/target corpus/i);

    fireEvent.keyDown(window, { key: "k", ctrlKey: true });
    const palette1 = await screen.findByTestId("command-palette");
    await user.click(within(palette1).getByRole("option", { name: /^bm25 lexical/i }));

    fireEvent.keyDown(window, { key: "k", ctrlKey: true });
    const palette2 = await screen.findByTestId("command-palette");
    await user.click(
      within(palette2).getByRole("option", { name: /how does token verification and expiry work/i })
    );

    await waitFor(() => {
      expect(capturedQueries).toHaveLength(1);
    });
    expect(capturedQueries[0]).toMatchObject({
      repo_id: "repo-1111",
      strategy: "bm25",
      query: "How does token verification and expiry work?",
    });
  });

  it("shows citation peek on hover/focus, copies citation in SourceViewer, and closes drawer on Escape without fighting Command Palette", async () => {
    const user = userEvent.setup();
    const writeText = vi.fn().mockResolvedValue(undefined);
    Object.defineProperty(navigator, "clipboard", {
      value: { writeText },
      configurable: true,
    });

    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = mockUrl(input);
      const method = init?.method ?? "GET";
      if (url === "/health") return jsonResponse(sampleHealth);
      if (url === "/api/repos" && method === "GET") return jsonResponse([sampleRepo]);
      if (url === "/api/repos/repo-1111" && method === "GET") {
        return jsonResponse({ ...sampleRepo, chunk_sizes: [512], files: [] });
      }
      if (url === "/api/query" && method === "POST") {
        return jsonResponse({
          answer: "Token checks live in [src/auth.py:L10-L20].",
          citations: sampleChunks,
          retrieval_ms: 4.0,
          generation_ms: 9.0,
          total_ms: 13.0,
          hallucination_check: {
            judge_mode: "deterministic",
            total_claims: 1,
            unsupported_claims: 0,
            fabricated_citations: [],
            hallucination_rate: 0,
          },
        });
      }
      if (url.startsWith("/api/repos/repo-1111/file?path=")) {
        return jsonResponse({
          repo_id: "repo-1111",
          file_path: "src/auth.py",
          language: "python",
          line_count: 25,
          content_hash: "hash-1",
          raw_content: sampleFileLines,
        });
      }
      throw new Error(`Unhandled fetch: ${method} ${url}`);
    });
    vi.stubGlobal("fetch", fetchMock);

    render(<App />);

    expect(screen.queryByTestId("source-viewer")).not.toBeInTheDocument();

    const queryBox = await screen.findByPlaceholderText(/ask a question/i);
    await user.type(queryBox, "Where is verify_token?");
    await user.click(screen.getByRole("button", { name: /^ask$/i }));

    const badge = await screen.findByRole("button", { name: "[src/auth.py:L10-L20]" });
    await user.hover(badge);

    const peek = await screen.findByTestId("citation-peek");
    expect(within(peek).getByText("verify_token")).toBeInTheDocument();
    expect(within(peek).getByText(/def verify_token/)).toBeInTheDocument();
    expect(within(peek).getByText(/0\.03252/)).toBeInTheDocument();

    await user.unhover(badge);
    expect(screen.queryByTestId("citation-peek")).not.toBeInTheDocument();

    fireEvent.focus(badge);
    expect(await screen.findByTestId("citation-peek")).toBeInTheDocument();
    fireEvent.blur(badge);
    expect(screen.queryByTestId("citation-peek")).not.toBeInTheDocument();

    await user.click(badge);
    expect(screen.queryByTestId("citation-peek")).not.toBeInTheDocument();

    const viewer = await screen.findByTestId("source-viewer");
    expect(within(viewer).getByText("src/auth.py")).toBeInTheDocument();

    const copyButton = within(viewer).getByRole("button", { name: /copy citation/i });
    await user.click(copyButton);
    expect(writeText).toHaveBeenCalledWith("[src/auth.py:L10-L20]");
    expect(within(viewer).getByRole("button", { name: /copied/i })).toBeInTheDocument();

    // Command Palette Escape should close palette without closing SourceViewer
    fireEvent.keyDown(window, { key: "k", ctrlKey: true });
    const palette = await screen.findByTestId("command-palette");
    fireEvent.keyDown(within(palette).getByRole("combobox"), { key: "Escape" });
    expect(screen.queryByTestId("command-palette")).not.toBeInTheDocument();
    expect(screen.getByTestId("source-viewer")).toBeInTheDocument();

    // Escape with no modal open collapses the SourceViewer drawer
    fireEvent.keyDown(window, { key: "Escape" });
    expect(screen.queryByTestId("source-viewer")).not.toBeInTheDocument();
  });

  it("uses adaptive starter chips, caches strategy compare pills, and invalidates cache on new query or repo switch", async () => {
    const user = userEvent.setup();
    const customRepo: RepositorySummary = {
      ...sampleRepo,
      id: "repo-custom-9999",
      name: "billing-service",
    };
    const capturedQueries: Array<{ repo_id: string; strategy: string; query: string }> = [];

    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = mockUrl(input);
      const method = init?.method ?? "GET";
      if (url === "/health") return jsonResponse(sampleHealth);
      if (url === "/api/repos" && method === "GET") {
        return jsonResponse([sampleRepo, customRepo]);
      }
      if (url === "/api/repos/repo-1111" && method === "GET") {
        return jsonResponse({ ...sampleRepo, chunk_sizes: [512], files: [] });
      }
      if (url === "/api/repos/repo-custom-9999" && method === "GET") {
        return jsonResponse({ ...customRepo, chunk_sizes: [512], files: [] });
      }
      if (url === "/api/query" && method === "POST") {
        const body = JSON.parse(String(init?.body)) as {
          repo_id: string;
          strategy: string;
          query: string;
        };
        capturedQueries.push(body);
        return jsonResponse({
          answer: `[${body.strategy}] Answer for "${body.query}" [src/auth.py:L10-L20].`,
          citations: sampleChunks,
          retrieval_ms: 4.0,
          generation_ms: 8.0,
          total_ms: 12.0,
          hallucination_check: {
            judge_mode: "deterministic",
            total_claims: 1,
            unsupported_claims: 0,
            fabricated_citations: [],
            hallucination_rate: 0,
          },
        });
      }
      throw new Error(`Unhandled fetch: ${method} ${url}`);
    });
    vi.stubGlobal("fetch", fetchMock);

    render(<App />);

    // TaskFlow repo shows TaskFlow-specific starter prompt chips
    const starterChips = await screen.findByTestId("starter-prompts");
    const taskflowChip = within(starterChips).getByRole("button", {
      name: /how does token verification and expiry work/i,
    });
    await user.click(taskflowChip);

    await waitFor(() => {
      expect(capturedQueries).toHaveLength(1);
    });
    expect(capturedQueries[0]).toMatchObject({
      repo_id: "repo-1111",
      strategy: "hybrid_rrf",
      query: "How does token verification and expiry work?",
    });
    expect(await screen.findByText(/\[hybrid_rrf\] Answer for/i)).toBeInTheDocument();

    // Strategy compare bar re-runs BM25 and caches Hybrid RRF
    const compareBar = screen.getByTestId("strategy-compare-bar");
    await user.click(within(compareBar).getByRole("button", { name: /^bm25$/i }));

    await waitFor(() => {
      expect(capturedQueries).toHaveLength(2);
    });
    expect(capturedQueries[1]).toMatchObject({
      repo_id: "repo-1111",
      strategy: "bm25",
      query: "How does token verification and expiry work?",
    });
    expect(await screen.findByText(/\[bm25\] Answer for/i)).toBeInTheDocument();

    // Clicking Hybrid RRF uses cached result with zero extra network call
    await user.click(within(compareBar).getByRole("button", { name: /hybrid rrf/i }));
    expect(await screen.findByText(/\[hybrid_rrf\] Answer for/i)).toBeInTheDocument();
    expect(capturedQueries).toHaveLength(2);

    // Editing draft query without submitting does not mix with lastSubmittedQuery on compare click
    const queryBox = screen.getByPlaceholderText(/ask a question/i);
    await user.clear(queryBox);
    await user.type(queryBox, "How are errors handled?");
    await user.click(within(compareBar).getByRole("button", { name: /^vector$/i }));
    await waitFor(() => {
      expect(capturedQueries).toHaveLength(3);
    });
    expect(capturedQueries[2]).toMatchObject({
      repo_id: "repo-1111",
      strategy: "vector",
      query: "How does token verification and expiry work?",
    });

    // Submitting a new query invalidates the previous strategy cache
    await user.click(screen.getByRole("button", { name: /^ask$/i }));
    await waitFor(() => {
      expect(capturedQueries).toHaveLength(4);
    });
    expect(capturedQueries[3]).toMatchObject({
      repo_id: "repo-1111",
      strategy: "hybrid_rrf",
      query: "How are errors handled?",
    });

    await user.click(within(compareBar).getByRole("button", { name: /^bm25$/i }));
    await waitFor(() => {
      expect(capturedQueries).toHaveLength(5);
    });
    expect(capturedQueries[4]).toMatchObject({
      repo_id: "repo-1111",
      strategy: "bm25",
      query: "How are errors handled?",
    });

    // Switching repo invalidates answer, compare bar, and adapts starter chips
    const repoSelect = screen.getByLabelText(/repository/i);
    await user.selectOptions(repoSelect, "repo-custom-9999");

    expect(screen.queryByTestId("strategy-compare-bar")).not.toBeInTheDocument();
    const customChips = await screen.findByTestId("starter-prompts");
    expect(
      within(customChips).getByRole("button", {
        name: /explain the architecture and main entry points/i,
      })
    ).toBeInTheDocument();
    expect(
      within(customChips).queryByRole("button", {
        name: /trace how tasks are created and persisted/i,
      })
    ).not.toBeInTheDocument();
  });

  it("keeps displayed answer labeled with previous successful strategy and query when compare re-run or new query fails", async () => {
    const user = userEvent.setup();
    let failNextQuery = false;

    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = mockUrl(input);
      const method = init?.method ?? "GET";
      if (url === "/health") return jsonResponse(sampleHealth);
      if (url === "/api/repos" && method === "GET") return jsonResponse([sampleRepo]);
      if (url === "/api/repos/repo-1111" && method === "GET") {
        return jsonResponse({ ...sampleRepo, chunk_sizes: [512], files: [] });
      }
      if (url === "/api/query" && method === "POST") {
        if (failNextQuery) {
          return jsonResponse({ detail: "Vector backend timeout" }, 500);
        }
        const body = JSON.parse(String(init?.body)) as { strategy: string; query: string };
        return jsonResponse({
          answer: `[${body.strategy}] Stable answer for "${body.query}".`,
          citations: sampleChunks,
          retrieval_ms: 4.0,
          generation_ms: 8.0,
          total_ms: 12.0,
          hallucination_check: {
            judge_mode: "deterministic",
            total_claims: 1,
            unsupported_claims: 0,
            fabricated_citations: [],
            hallucination_rate: 0,
          },
        });
      }
      throw new Error(`Unhandled fetch: ${method} ${url}`);
    });
    vi.stubGlobal("fetch", fetchMock);

    render(<App />);

    const queryBox = await screen.findByPlaceholderText(/ask a question/i);
    await user.type(queryBox, "Initial query");
    await user.click(screen.getByRole("button", { name: /^ask$/i }));

    expect(
      await screen.findByText(/\[hybrid_rrf\] Stable answer for "Initial query"/i)
    ).toBeInTheDocument();

    const compareBar = screen.getByTestId("strategy-compare-bar");
    const hybridBtn = within(compareBar).getByRole("button", { name: /hybrid rrf/i });
    const bm25Btn = within(compareBar).getByRole("button", { name: /^bm25$/i });
    expect(hybridBtn).toHaveAttribute("aria-pressed", "true");
    expect(bm25Btn).toHaveAttribute("aria-pressed", "false");
    expect(screen.getByText(/comparing:/i)).toHaveTextContent("Comparing: Initial query");

    // Fail BM25 compare re-run: displayed answer and active label must remain Hybrid RRF
    failNextQuery = true;
    await user.click(bm25Btn);
    expect(await screen.findByText(/vector backend timeout/i)).toBeInTheDocument();
    expect(hybridBtn).toHaveAttribute("aria-pressed", "true");
    expect(bm25Btn).toHaveAttribute("aria-pressed", "false");
    expect(
      screen.getByText(/\[hybrid_rrf\] Stable answer for "Initial query"/i)
    ).toBeInTheDocument();
    expect(screen.getByText(/comparing:/i)).toHaveTextContent("Comparing: Initial query");

    // Fail a brand new query: Comparing: caption must still reflect the displayed answer
    await user.clear(queryBox);
    await user.type(queryBox, "Failing second query");
    await user.click(screen.getByRole("button", { name: /^ask$/i }));
    expect(await screen.findByText(/vector backend timeout/i)).toBeInTheDocument();
    expect(hybridBtn).toHaveAttribute("aria-pressed", "true");
    expect(screen.getByText(/comparing:/i)).toHaveTextContent("Comparing: Initial query");
  });

  it("closes SourceViewer drawer and ignores in-flight file fetch when switching repos via Command Palette before any query", async () => {
    const user = userEvent.setup();
    const otherRepo: RepositorySummary = {
      ...sampleRepo,
      id: "repo-other-2222",
      name: "payments-api",
    };
    let resolveFileFetch: ((value: Response) => void) | null = null;

    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = mockUrl(input);
      const method = init?.method ?? "GET";
      if (url === "/health") return jsonResponse(sampleHealth);
      if (url === "/api/repos" && method === "GET") {
        return jsonResponse([sampleRepo, otherRepo]);
      }
      if (url === "/api/repos/repo-1111" && method === "GET") {
        return jsonResponse({
          ...sampleRepo,
          chunk_sizes: [512],
          files: [
            {
              file_path: "src/auth.py",
              language: "python",
              line_count: 25,
              content_hash: "hash-a",
            },
          ],
        });
      }
      if (url === "/api/repos/repo-other-2222" && method === "GET") {
        return jsonResponse({ ...otherRepo, chunk_sizes: [512], files: [] });
      }
      if (url.startsWith("/api/repos/repo-1111/file?path=")) {
        return await new Promise<Response>((resolve) => {
          resolveFileFetch = resolve;
        });
      }
      throw new Error(`Unhandled fetch: ${method} ${url}`);
    });
    vi.stubGlobal("fetch", fetchMock);

    render(<App />);

    // Open a quick file chip BEFORE running any query
    const quickFileChip = await screen.findByRole("button", { name: "src/auth.py" });
    await user.click(quickFileChip);

    const viewer = await screen.findByTestId("source-viewer");
    expect(within(viewer).getByText(/loading source file/i)).toBeInTheDocument();

    // Switch repositories externally via Command Palette
    fireEvent.keyDown(window, { key: "k", ctrlKey: true });
    const palette = await screen.findByTestId("command-palette");
    await user.click(within(palette).getByRole("option", { name: /payments-api/i }));

    expect(screen.queryByTestId("source-viewer")).not.toBeInTheDocument();

    // In-flight file response from previous repo must not reopen the drawer
    await act(async () => {
      resolveFileFetch?.(
        jsonResponse({
          repo_id: "repo-1111",
          file_path: "src/auth.py",
          language: "python",
          line_count: 25,
          content_hash: "hash-a",
          raw_content: sampleFileLines,
        })
      );
      await Promise.resolve();
    });

    expect(screen.queryByTestId("source-viewer")).not.toBeInTheDocument();
  });

  it("RepositoriesPage drag-and-drop auto-detects .zip archive, multi-file fallback, and mixed-file validation error", async () => {
    const user = userEvent.setup();
    const uploadedForms: FormData[] = [];

    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = mockUrl(input);
      const method = init?.method ?? "GET";
      if (url === "/health") return jsonResponse(sampleHealth);
      if (url === "/api/repos" && method === "GET") return jsonResponse([sampleRepo]);
      if (url === "/api/repos/repo-1111" && method === "GET") {
        return jsonResponse({ ...sampleRepo, chunk_sizes: [512], files: [] });
      }
      if (url === "/api/repos/upload" && method === "POST") {
        uploadedForms.push(init?.body as FormData);
        return jsonResponse(
          {
            repo_id: `repo-drop-${uploadedForms.length}`,
            name: "dropped-repo",
            source_type: "upload",
            source_uri: "upload://dropped",
            status: "pending",
            chunk_sizes: [512],
          },
          202
        );
      }
      throw new Error(`Unhandled fetch: ${method} ${url}`);
    });
    vi.stubGlobal("fetch", fetchMock);

    render(<App />);
    await user.click(await screen.findByRole("button", { name: /^repositories$/i }));
    await user.click(screen.getByRole("button", { name: /upload \.zip \/ folder/i }));

    const dropzone = screen.getByTestId("upload-dropzone");
    expect(dropzone).toHaveAttribute("data-drag-over", "false");

    fireEvent.dragOver(dropzone);
    expect(dropzone).toHaveAttribute("data-drag-over", "true");
    fireEvent.dragLeave(dropzone, { relatedTarget: document.body });
    expect(dropzone).toHaveAttribute("data-drag-over", "false");

    // 1. Drop mixed .zip + source file -> shows validation error
    const mixedZip = new File(["PK\x03\x04zip"], "archive.zip", { type: "application/zip" });
    const extraFile = new File(["# readme"], "README.md", { type: "text/markdown" });
    fireEvent.drop(dropzone, {
      dataTransfer: {
        files: [mixedZip, extraFile],
      },
    });
    expect(
      await screen.findByText(/not mixed or multiple \.zip files/i)
    ).toBeInTheDocument();

    // 2. Switch to Folder Picker, then drop single .zip -> auto-selects .zip Archive and uploads
    await user.click(screen.getByRole("button", { name: /folder picker/i }));
    const dropZip = new File(["PK\x03\x04bundle"], "dropped-project.zip", {
      type: "application/zip",
    });
    fireEvent.drop(dropzone, {
      dataTransfer: {
        files: [dropZip],
      },
    });

    await waitFor(() => {
      expect(screen.getByText(/dropped-project\.zip/i)).toBeInTheDocument();
    });
    expect(screen.getByLabelText(/\.zip archive/i)).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: /upload & index/i }));
    await waitFor(() => {
      expect(uploadedForms).toHaveLength(1);
    });
    expect((uploadedForms[0].get("archive") as File)?.name).toBe("dropped-project.zip");

    // 3. Drop multiple source files without webkitGetAsEntry -> auto-selects Folder Picker and uploads
    const fileA = new File(["print('a')"], "main.py", { type: "text/x-python" });
    const fileB = new File(["print('b')"], "utils.py", { type: "text/x-python" });
    fireEvent.drop(dropzone, {
      dataTransfer: {
        files: [fileA, fileB],
      },
    });

    await waitFor(() => {
      expect(screen.getByText(/2 files selected/i)).toBeInTheDocument();
    });
    expect(screen.getByLabelText(/project folder/i)).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: /upload & index/i }));
    await waitFor(() => {
      expect(uploadedForms).toHaveLength(2);
    });
    const uploadedFiles = uploadedForms[1].getAll("files") as File[];
    expect(uploadedFiles.map((file) => file.name)).toEqual(["main.py", "utils.py"]);
  });

  it("RepositoriesPage drag-and-drop traverses webkitGetAsEntry directories recursively and preserves relative paths", async () => {
    const user = userEvent.setup();
    const uploadedForms: FormData[] = [];

    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = mockUrl(input);
      const method = init?.method ?? "GET";
      if (url === "/health") return jsonResponse(sampleHealth);
      if (url === "/api/repos" && method === "GET") return jsonResponse([sampleRepo]);
      if (url === "/api/repos/repo-1111" && method === "GET") {
        return jsonResponse({ ...sampleRepo, chunk_sizes: [512], files: [] });
      }
      if (url === "/api/repos/upload" && method === "POST") {
        uploadedForms.push(init?.body as FormData);
        return jsonResponse(
          {
            repo_id: "repo-folder-drop",
            name: "my-folder",
            source_type: "upload",
            source_uri: "upload://my-folder",
            status: "pending",
            chunk_sizes: [512],
          },
          202
        );
      }
      throw new Error(`Unhandled fetch: ${method} ${url}`);
    });
    vi.stubGlobal("fetch", fetchMock);

    render(<App />);
    await user.click(await screen.findByRole("button", { name: /^repositories$/i }));
    await user.click(screen.getByRole("button", { name: /upload \.zip \/ folder/i }));

    const dropzone = screen.getByTestId("upload-dropzone");

    const nestedFileEntry = {
      isFile: true,
      isDirectory: false,
      name: "app.py",
      fullPath: "/my-folder/src/app.py",
      file: (cb: (file: File) => void) => {
        cb(new File(["print('app')"], "app.py", { type: "text/x-python" }));
      },
    };
    const rootReadmeEntry = {
      isFile: true,
      isDirectory: false,
      name: "README.md",
      fullPath: "/my-folder/README.md",
      file: (cb: (file: File) => void) => {
        cb(new File(["# My Folder"], "README.md", { type: "text/markdown" }));
      },
    };
    let srcReadCount = 0;
    const srcDirEntry = {
      isFile: false,
      isDirectory: true,
      name: "src",
      fullPath: "/my-folder/src",
      createReader: () => ({
        readEntries: (cb: (entries: unknown[]) => void) => {
          srcReadCount += 1;
          cb(srcReadCount === 1 ? [nestedFileEntry] : []);
        },
      }),
    };
    let rootReadCount = 0;
    const rootDirEntry = {
      isFile: false,
      isDirectory: true,
      name: "my-folder",
      fullPath: "/my-folder",
      createReader: () => ({
        readEntries: (cb: (entries: unknown[]) => void) => {
          rootReadCount += 1;
          if (rootReadCount === 1) {
            cb([srcDirEntry]);
          } else if (rootReadCount === 2) {
            cb([rootReadmeEntry]);
          } else {
            cb([]);
          }
        },
      }),
    };

    fireEvent.drop(dropzone, {
      dataTransfer: {
        files: [],
        items: [
          {
            kind: "file",
            webkitGetAsEntry: () => rootDirEntry,
          },
        ],
      },
    });

    await waitFor(() => {
      expect(screen.getByText(/2 files selected/i)).toBeInTheDocument();
    });

    await user.click(screen.getByRole("button", { name: /upload & index/i }));
    await waitFor(() => {
      expect(uploadedForms).toHaveLength(1);
    });

    const uploadedFiles = uploadedForms[0].getAll("files") as File[];
    expect(uploadedFiles).toHaveLength(2);
    const relativePaths = uploadedFiles.map((file) => file.name).sort();
    expect(relativePaths).toEqual(["my-folder/README.md", "my-folder/src/app.py"]);
  });

  it("EvalCharts switches between All (4 charts) and single-metric zoomed view and shows hover/focus bar tooltip", async () => {
    const user = userEvent.setup();
    const initialRun = {
      id: "run-chart-1",
      run_id: "run-chart-1",
      repo_id: "repo-1111",
      dataset_name: "questions.jsonl",
      judge_mode: "deterministic",
      status: "completed",
      error_message: null,
      config: {
        chunk_sizes: [256, 512, 1024],
        strategies: ["bm25", "vector", "hybrid_rrf"],
      },
      summary: {
        rows: nineRowSummary,
        metadata: { query_count: 40 },
      },
      created_at: "2026-12-26T09:50:00Z",
      completed_at: "2026-12-26T09:51:30Z",
    };

    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = mockUrl(input);
      const method = init?.method ?? "GET";
      if (url === "/health") return jsonResponse(sampleHealth);
      if (url === "/api/repos") return jsonResponse([sampleRepo]);
      if (url === "/api/repos/repo-1111") {
        return jsonResponse({ ...sampleRepo, chunk_sizes: [512], files: [] });
      }
      if (url === "/api/eval/runs" && method === "GET") return jsonResponse([initialRun]);
      if (url === "/api/eval/runs/run-chart-1" && method === "GET") {
        return jsonResponse({ ...initialRun, per_query_results: [] });
      }
      throw new Error(`Unhandled fetch: ${method} ${url}`);
    });
    vi.stubGlobal("fetch", fetchMock);

    render(<App />);
    await user.click(screen.getByRole("button", { name: /^eval benchmarks$/i }));

    const charts = await screen.findByTestId("eval-charts");
    expect(within(charts).getAllByRole("img", { name: /comparison chart/i })).toHaveLength(4);

    // Zoom into Recall@5
    await user.click(within(charts).getByRole("tab", { name: /^recall@5$/i }));
    expect(within(charts).getAllByRole("img", { name: /comparison chart/i })).toHaveLength(1);
    expect(
      within(charts).getByRole("img", { name: /recall@5 comparison chart/i })
    ).toBeInTheDocument();

    // Hovering a bar displays tooltip with exact chunk size, strategy, value, and BM25 delta
    const hybridBar = within(charts).getByTestId("chart-bar-recall5-256-hybrid_rrf");
    fireEvent.mouseEnter(hybridBar);
    const tooltip = await within(charts).findByTestId("chart-tooltip");
    expect(tooltip).toHaveTextContent(/256 tok/i);
    expect(tooltip).toHaveTextContent(/hybrid rrf/i);
    expect(tooltip).toHaveTextContent(/78\.0%/);
    expect(tooltip).toHaveTextContent(/\+16\.0 pp vs BM25/i);

    fireEvent.mouseLeave(hybridBar);
    expect(within(charts).queryByTestId("chart-tooltip")).not.toBeInTheDocument();

    // Focus/blur keyboard interaction works identically
    fireEvent.focus(hybridBar);
    expect(await within(charts).findByTestId("chart-tooltip")).toBeInTheDocument();
    fireEvent.blur(hybridBar);
    expect(within(charts).queryByTestId("chart-tooltip")).not.toBeInTheDocument();

    // Switch to another single metric tab and verify only 1 chart renders
    await user.click(within(charts).getByRole("tab", { name: /^p95 latency$/i }));
    expect(within(charts).getAllByRole("img", { name: /comparison chart/i })).toHaveLength(1);
    expect(
      within(charts).getByRole("img", { name: /p95 latency \(ms\) comparison chart/i })
    ).toBeInTheDocument();

    // Switch back to All
    await user.click(within(charts).getByRole("tab", { name: /^all$/i }));
    expect(within(charts).getAllByRole("img", { name: /comparison chart/i })).toHaveLength(4);
  });

  it("EvalBenchmarksPage filters Per-Query Results by search, category, and strategy, clears filters, and resets on run change", async () => {
    const user = userEvent.setup();

    const perQueryRun1 = [
      {
        query_id: "q-01",
        category: "auth",
        chunk_size: 512,
        strategy: "hybrid_rrf",
        question: "How does token verification work?",
        recall_at_5: 1,
        recall_at_10: 1,
        mrr_at_10: 1,
        retrieval_ms: 12.4,
        hallucination_rate: 0,
        judge_mode: "deterministic",
        total_claims: 2,
        unsupported_claims: 0,
        fabricated_citations: [],
        hit_ranks: [1],
        top_citations: ["src/auth.py:L10-L20"],
        answer: "Token verification uses verify_token.",
      },
      {
        query_id: "q-02",
        category: "auth",
        chunk_size: 512,
        strategy: "bm25",
        question: "How does token verification work?",
        recall_at_5: 0.5,
        recall_at_10: 1,
        mrr_at_10: 0.5,
        retrieval_ms: 5.1,
        hallucination_rate: 0,
        judge_mode: "deterministic",
        total_claims: 1,
        unsupported_claims: 0,
        fabricated_citations: [],
        hit_ranks: [2],
        top_citations: ["src/auth.py:L10-L20"],
        answer: "Uses verify_token.",
      },
      {
        query_id: "q-03",
        category: "billing",
        chunk_size: 512,
        strategy: "vector",
        question: "Where are invoice totals calculated?",
        recall_at_5: 1,
        recall_at_10: 1,
        mrr_at_10: 0.5,
        retrieval_ms: 15.2,
        hallucination_rate: 0.1,
        judge_mode: "deterministic",
        total_claims: 2,
        unsupported_claims: 0,
        fabricated_citations: [],
        hit_ranks: [2],
        top_citations: ["src/billing.py:L4-L18"],
        answer: "Calculated in compute_total.",
      },
    ];

    const perQueryRun2 = [
      {
        query_id: "q-99",
        category: "routing",
        chunk_size: 256,
        strategy: "bm25",
        question: "How are HTTP routes registered?",
        recall_at_5: 1,
        recall_at_10: 1,
        mrr_at_10: 1,
        retrieval_ms: 3.8,
        hallucination_rate: 0,
        judge_mode: "deterministic",
        total_claims: 1,
        unsupported_claims: 0,
        fabricated_citations: [],
        hit_ranks: [1],
        top_citations: ["src/routes.py:L1-L12"],
        answer: "Registered via router.add.",
      },
    ];

    const run1 = {
      id: "run-filter-1",
      run_id: "run-filter-1",
      repo_id: "repo-1111",
      dataset_name: "questions.jsonl",
      judge_mode: "deterministic",
      status: "completed",
      error_message: null,
      config: {},
      summary: { rows: nineRowSummary.slice(0, 3), metadata: { query_count: 3 } },
      created_at: "2026-12-26T10:00:00Z",
      completed_at: "2026-12-26T10:01:00Z",
    };
    const run2 = {
      id: "run-filter-2",
      run_id: "run-filter-2",
      repo_id: "repo-1111",
      dataset_name: "questions-v2.jsonl",
      judge_mode: "deterministic",
      status: "completed",
      error_message: null,
      config: {},
      summary: { rows: nineRowSummary.slice(3, 4), metadata: { query_count: 1 } },
      created_at: "2026-12-26T10:05:00Z",
      completed_at: "2026-12-26T10:06:00Z",
    };

    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = mockUrl(input);
      const method = init?.method ?? "GET";
      if (url === "/health") return jsonResponse(sampleHealth);
      if (url === "/api/repos") return jsonResponse([sampleRepo]);
      if (url === "/api/repos/repo-1111") {
        return jsonResponse({ ...sampleRepo, chunk_sizes: [512], files: [] });
      }
      if (url === "/api/eval/runs" && method === "GET") return jsonResponse([run1, run2]);
      if (url === "/api/eval/runs/run-filter-1" && method === "GET") {
        return jsonResponse({ ...run1, per_query_results: perQueryRun1 });
      }
      if (url === "/api/eval/runs/run-filter-2" && method === "GET") {
        return jsonResponse({ ...run2, per_query_results: perQueryRun2 });
      }
      throw new Error(`Unhandled fetch: ${method} ${url}`);
    });
    vi.stubGlobal("fetch", fetchMock);

    render(<App />);
    await user.click(screen.getByRole("button", { name: /^eval benchmarks$/i }));

    const drawerToggle = await screen.findByRole("button", { name: /per-query results \(3\)/i });
    await user.click(drawerToggle);

    const searchInput = await screen.findByLabelText(/filter queries/i);
    const categorySelect = screen.getByLabelText(/filter by category/i);
    const strategySelect = screen.getByLabelText(/filter by strategy/i);

    expect(screen.getByText(/q-01/)).toBeInTheDocument();
    expect(screen.getByText(/q-02/)).toBeInTheDocument();
    expect(screen.getByText(/q-03/)).toBeInTheDocument();

    // Filter by category = auth
    await user.selectOptions(categorySelect, "auth");
    expect(screen.getByText(/q-01/)).toBeInTheDocument();
    expect(screen.getByText(/q-02/)).toBeInTheDocument();
    expect(screen.queryByText(/q-03/)).not.toBeInTheDocument();

    // Narrow further by strategy = hybrid_rrf
    await user.selectOptions(strategySelect, "hybrid_rrf");
    expect(screen.getByText(/q-01/)).toBeInTheDocument();
    expect(screen.queryByText(/q-02/)).not.toBeInTheDocument();

    // Search that matches nothing -> empty message
    await user.type(searchInput, "nonexistent");
    expect(screen.getByText(/no queries match the current filters/i)).toBeInTheDocument();

    // Clear filters restores all 3
    await user.click(screen.getByRole("button", { name: /clear filters/i }));
    expect(searchInput).toHaveValue("");
    expect(categorySelect).toHaveValue("all");
    expect(strategySelect).toHaveValue("all");
    expect(screen.getByText(/q-01/)).toBeInTheDocument();
    expect(screen.getByText(/q-02/)).toBeInTheDocument();
    expect(screen.getByText(/q-03/)).toBeInTheDocument();

    // Apply filters again, then switch runs -> filters reset cleanly so run2 result is visible
    await user.type(searchInput, "token");
    await user.selectOptions(categorySelect, "auth");
    await user.selectOptions(strategySelect, "hybrid_rrf");
    expect(screen.getByText(/q-01/)).toBeInTheDocument();
    expect(screen.queryByText(/q-03/)).not.toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: /questions-v2\.jsonl/i }));
    await waitFor(() => {
      expect(screen.getByText(/q-99/)).toBeInTheDocument();
    });
    expect(screen.getByLabelText(/filter queries/i)).toHaveValue("");
    expect(screen.getByLabelText(/filter by category/i)).toHaveValue("all");
    expect(screen.getByLabelText(/filter by strategy/i)).toHaveValue("all");
  });

  it("EvalCharts keeps active chart tooltip visible while typing in the Per-Query filter input", async () => {
    const user = userEvent.setup();
    const run = {
      id: "run-tooltip-persist",
      run_id: "run-tooltip-persist",
      repo_id: "repo-1111",
      dataset_name: "questions.jsonl",
      judge_mode: "deterministic",
      status: "completed",
      error_message: null,
      config: {
        chunk_sizes: [256, 512, 1024],
        strategies: ["bm25", "vector", "hybrid_rrf"],
      },
      summary: {
        rows: nineRowSummary,
        metadata: { query_count: 2 },
      },
      created_at: "2026-12-26T10:00:00Z",
      completed_at: "2026-12-26T10:01:00Z",
    };

    const perQuery = [
      {
        query_id: "q-keep-1",
        category: "auth",
        chunk_size: 512,
        strategy: "hybrid_rrf",
        question: "How does token verification work?",
        recall_at_5: 1,
        recall_at_10: 1,
        mrr_at_10: 1,
        retrieval_ms: 10.2,
        hallucination_rate: 0,
        judge_mode: "deterministic",
        total_claims: 1,
        unsupported_claims: 0,
        fabricated_citations: [],
        hit_ranks: [1],
        top_citations: ["src/auth.py:L10-L20"],
        answer: "Uses verify_token.",
      },
      {
        query_id: "q-hide-2",
        category: "billing",
        chunk_size: 512,
        strategy: "bm25",
        question: "Where are invoice totals calculated?",
        recall_at_5: 0.5,
        recall_at_10: 1,
        mrr_at_10: 0.5,
        retrieval_ms: 4.1,
        hallucination_rate: 0,
        judge_mode: "deterministic",
        total_claims: 1,
        unsupported_claims: 0,
        fabricated_citations: [],
        hit_ranks: [2],
        top_citations: ["src/billing.py:L4-L18"],
        answer: "Uses compute_total.",
      },
    ];

    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = mockUrl(input);
      const method = init?.method ?? "GET";
      if (url === "/health") return jsonResponse(sampleHealth);
      if (url === "/api/repos") return jsonResponse([sampleRepo]);
      if (url === "/api/repos/repo-1111") {
        return jsonResponse({ ...sampleRepo, chunk_sizes: [512], files: [] });
      }
      if (url === "/api/eval/runs" && method === "GET") return jsonResponse([run]);
      if (url === "/api/eval/runs/run-tooltip-persist" && method === "GET") {
        return jsonResponse({ ...run, per_query_results: perQuery });
      }
      throw new Error(`Unhandled fetch: ${method} ${url}`);
    });
    vi.stubGlobal("fetch", fetchMock);

    render(<App />);
    await user.click(screen.getByRole("button", { name: /^eval benchmarks$/i }));

    const charts = await screen.findByTestId("eval-charts");
    const drawerToggle = await screen.findByRole("button", { name: /per-query results \(2\)/i });
    await user.click(drawerToggle);
    const searchInput = await screen.findByLabelText(/filter queries/i);

    const hybridBar = within(charts).getByTestId("chart-bar-recall5-256-hybrid_rrf");
    fireEvent.mouseEnter(hybridBar);
    expect(await within(charts).findByTestId("chart-tooltip")).toHaveTextContent(/78\.0%/);

    await user.type(searchInput, "token");
    expect(screen.getByText(/q-keep-1/)).toBeInTheDocument();
    expect(screen.queryByText(/q-hide-2/)).not.toBeInTheDocument();

    const tooltipAfterTyping = within(charts).getByTestId("chart-tooltip");
    expect(tooltipAfterTyping).toHaveTextContent(/256 tok/i);
    expect(tooltipAfterTyping).toHaveTextContent(/78\.0%/);
  });

  it("RepositoriesPage drag-and-drop shows error and stages no files when directory readEntries fails", async () => {
    const user = userEvent.setup();
    let uploadCalled = false;

    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = mockUrl(input);
      const method = init?.method ?? "GET";
      if (url === "/health") return jsonResponse(sampleHealth);
      if (url === "/api/repos" && method === "GET") return jsonResponse([sampleRepo]);
      if (url === "/api/repos/repo-1111" && method === "GET") {
        return jsonResponse({ ...sampleRepo, chunk_sizes: [512], files: [] });
      }
      if (url === "/api/repos/upload" && method === "POST") {
        uploadCalled = true;
        throw new Error("Should not upload when directory read fails");
      }
      throw new Error(`Unhandled fetch: ${method} ${url}`);
    });
    vi.stubGlobal("fetch", fetchMock);

    render(<App />);
    await user.click(await screen.findByRole("button", { name: /^repositories$/i }));
    await user.click(screen.getByRole("button", { name: /upload \.zip \/ folder/i }));

    const dropzone = screen.getByTestId("upload-dropzone");

    // Pre-stage a valid archive so we verify failed directory drop clears prior selection.
    const priorZip = new File(["PK\x03\x04old"], "prior.zip", { type: "application/zip" });
    fireEvent.drop(dropzone, {
      dataTransfer: {
        files: [priorZip],
      },
    });
    expect(await screen.findByText(/prior\.zip/i)).toBeInTheDocument();

    const brokenDirEntry = {
      isFile: false,
      isDirectory: true,
      name: "broken-folder",
      createReader: () => ({
        readEntries: (
          _success: (entries: unknown[]) => void,
          errorCallback?: (error: DOMException) => void
        ) => {
          errorCallback?.(new DOMException("Permission denied", "NotReadableError"));
        },
      }),
    };

    const placeholderDirFile = new File([], "broken-folder", { type: "" });
    fireEvent.drop(dropzone, {
      dataTransfer: {
        files: [placeholderDirFile],
        items: [
          {
            kind: "file",
            webkitGetAsEntry: () => brokenDirEntry,
          },
        ],
      },
    });

    expect(
      await screen.findByText(
        /could not read the dropped folder\. please try the folder picker instead\./i
      )
    ).toBeInTheDocument();
    expect(screen.queryByText(/prior\.zip/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/broken-folder/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/files selected/i)).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /clear selected/i })).not.toBeInTheDocument();
    expect(uploadCalled).toBe(false);
  });

  it("hides local ingestion, shows lock notice when admin_required, and attaches X-API-Key after unlock", async () => {
    const user = userEvent.setup();
    window.sessionStorage.clear();
    let capturedApiKeyHeader: string | null = null;

    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = typeof input === "string" ? input : input.toString();
      const method = (init?.method ?? "GET").toUpperCase();

      if (url === "/health" && method === "GET") {
        return jsonResponse({
          status: "ok",
          database: "ok",
          pgvector: "0.8.0",
          embedding_provider: "fastembed",
          embedding_model: "BAAI/bge-small-en-v1.5",
          embedding_dim: 384,
          llm_provider: "extractive",
          admin_required: true,
          local_ingestion_enabled: false,
          max_upload_bytes: 4000000,
        });
      }
      if (url === "/api/repos" && method === "GET") {
        return jsonResponse([]);
      }
      if (url === "/api/repos/ingest" && method === "POST") {
        const headers = new Headers(init?.headers);
        capturedApiKeyHeader = headers.get("X-API-Key");
        return jsonResponse(
          {
            repo_id: "repo-gh-1",
            name: "hello-world",
            source_type: "github",
            source_uri: "https://github.com/octocat/hello-world",
            status: "ready",
            chunk_sizes: [256, 512, 1024],
          },
          202
        );
      }
      throw new Error(`Unhandled fetch: ${method} ${url}`);
    });
    vi.stubGlobal("fetch", fetchMock);

    render(<App />);

    const lockButton = await screen.findByTestId("admin-key-toggle");
    expect(lockButton).toHaveTextContent(/locked/i);

    await user.click(screen.getByRole("button", { name: /^repositories$/i }));
    expect(screen.queryByRole("button", { name: /local path/i })).not.toBeInTheDocument();
    expect(screen.getByText(/public read-only mode/i)).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: /unlock admin key/i }));
    await user.type(screen.getByLabelText(/x-api-key/i), "my-secret-admin-key");
    await user.click(screen.getByRole("button", { name: /save key/i }));

    expect(screen.getByTestId("admin-key-toggle")).toHaveTextContent(/admin/i);

    await user.type(
      screen.getByLabelText(/github repository url/i),
      "https://github.com/octocat/hello-world"
    );
    await user.click(screen.getByRole("button", { name: /ingest repository/i }));

    await waitFor(() => {
      expect(capturedApiKeyHeader).toBe("my-secret-admin-key");
    });
    window.sessionStorage.clear();
  });
});
