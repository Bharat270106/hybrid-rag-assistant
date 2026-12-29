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

    expect(screen.getByText("0.03252")).toBeInTheDocument();
    expect(screen.getByText("verify_token")).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: /src\/auth\.py:L10-L20/i }));
    expect(onSelectChunk).toHaveBeenCalledWith(sampleChunks[0]);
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
    expect(within(viewer).getByText(/select a citation badge to inspect source/i)).toBeInTheDocument();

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

    expect(within(viewer).queryByText("src/auth.py")).not.toBeInTheDocument();
    expect(within(viewer).getByText(/select a citation badge to inspect source/i)).toBeInTheDocument();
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
});
