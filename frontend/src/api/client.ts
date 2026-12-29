export interface HealthResponse {
  status: string;
  database: string;
  pgvector: string | null;
  embedding_provider: string;
  embedding_model: string;
  embedding_dim: number;
  llm_provider: string;
  admin_required?: boolean;
  local_ingestion_enabled?: boolean;
  max_upload_bytes?: number;
  detail?: string;
}

export const ADMIN_KEY_STORAGE_KEY = "hybridrag-admin-key";
export const ADMIN_KEY_CHANGED_EVENT = "hybridrag:admin-key-changed";

export function getStoredAdminKey(): string {
  if (typeof window === "undefined") return "";
  try {
    return window.sessionStorage.getItem(ADMIN_KEY_STORAGE_KEY) ?? "";
  } catch {
    return "";
  }
}

export function setStoredAdminKey(key: string): void {
  if (typeof window === "undefined") return;
  const trimmed = key.trim();
  try {
    if (trimmed) {
      window.sessionStorage.setItem(ADMIN_KEY_STORAGE_KEY, trimmed);
    } else {
      window.sessionStorage.removeItem(ADMIN_KEY_STORAGE_KEY);
    }
  } catch {
    // Ignore storage write errors in restricted browser contexts.
  }
  window.dispatchEvent(new Event(ADMIN_KEY_CHANGED_EVENT));
}

function withAdminHeaders(headers?: HeadersInit): Headers {
  const merged = new Headers(headers);
  const key = getStoredAdminKey();
  if (key && !merged.has("X-API-Key")) {
    merged.set("X-API-Key", key);
  }
  return merged;
}

export interface RepositorySummary {
  id: string;
  name: string;
  source_type: "github" | "local" | "upload" | string;
  source_uri: string;
  branch: string | null;
  commit_sha: string | null;
  embedding_model: string;
  embedding_dim: number;
  status: "pending" | "indexing" | "ready" | "failed" | string;
  error_message: string | null;
  file_count: number;
  chunk_count: number;
  created_at: string;
  updated_at: string;
}

export interface DocumentFileInfo {
  file_path: string;
  language: string;
  line_count: number;
  content_hash: string;
}

export interface RepositoryDetail extends RepositorySummary {
  chunk_sizes: number[];
  files: DocumentFileInfo[];
}

export interface FileContentResponse {
  repo_id: string;
  file_path: string;
  language: string;
  line_count: number;
  content_hash: string;
  raw_content: string;
}

export interface DeleteRepositoryResponse {
  deleted: boolean;
  repo_id: string;
}

export interface IngestRepoRequest {
  source_type: "github" | "local";
  source_uri: string;
  branch?: string | null;
  name?: string | null;
  chunk_sizes?: number[];
}

export interface IngestAcceptedResponse {
  repo_id: string;
  name: string;
  source_type: "github" | "local" | "upload";
  source_uri: string;
  status: string;
  chunk_sizes: number[];
}

export type RetrievalStrategy = "hybrid_rrf" | "bm25" | "vector";
export type JudgeMode = "deterministic" | "llm";

export interface RetrievedChunk {
  chunk_id: string;
  repo_id: string;
  file_path: string;
  start_line: number;
  end_line: number;
  symbol_name: string | null;
  content: string;
  bm25_score: number;
  bm25_rank: number | null;
  vector_score: number;
  vector_rank: number | null;
  rrf_score: number;
}

export interface HallucinationCheck {
  judge_mode: JudgeMode;
  total_claims: number;
  unsupported_claims: number;
  fabricated_citations: string[];
  hallucination_rate: number;
}

export interface QueryRequest {
  repo_id: string;
  query: string;
  strategy: RetrievalStrategy;
  top_k: number;
  chunk_size: number;
  rrf_k?: number;
  judge_mode?: JudgeMode;
}

export interface QueryResponse {
  answer: string;
  citations: RetrievedChunk[];
  retrieval_ms: number;
  generation_ms: number;
  total_ms: number;
  hallucination_check: HallucinationCheck;
}

export interface EvalSummaryRow {
  chunk_size: number;
  strategy: RetrievalStrategy | string;
  recall_at_5: number;
  recall_at_10: number;
  mrr_at_10: number;
  latency_p50_ms: number;
  latency_p95_ms: number;
  hallucination_rate: number;
  query_count: number;
}

export interface EvalSummaryObject {
  rows: EvalSummaryRow[];
  metadata?: Record<string, unknown>;
}

export interface EvalPerQueryResult {
  query_id: string;
  category?: string;
  chunk_size: number;
  strategy: string;
  question: string;
  recall_at_5: number;
  recall_at_10: number;
  mrr_at_10: number;
  retrieval_ms: number;
  hallucination_rate: number;
  judge_mode: string;
  total_claims: number;
  unsupported_claims: number;
  fabricated_citations: string[];
  hit_ranks: number[];
  top_citations: string[];
  answer: string;
}

export interface EvalRunRequest {
  chunk_sizes?: number[];
  strategies?: RetrievalStrategy[];
  judge_mode?: JudgeMode;
  top_k?: number;
  rrf_k?: number;
  repo_id?: string | null;
}

export interface EvalRunAcceptedResponse {
  run_id: string;
  id: string;
  status: string;
  repo_id: string | null;
  dataset_name: string;
  judge_mode: string;
  config: Record<string, unknown>;
}

export interface EvalRunSummaryResponse {
  id: string;
  run_id: string;
  repo_id: string | null;
  dataset_name: string;
  judge_mode: string;
  status: "pending" | "running" | "completed" | "failed" | string;
  error_message: string | null;
  config: Record<string, unknown>;
  summary: EvalSummaryObject | EvalSummaryRow[] | null;
  created_at: string;
  completed_at: string | null;
}

export interface EvalRunDetailResponse extends EvalRunSummaryResponse {
  per_query_results: EvalPerQueryResult[] | null;
}

export class ApiError extends Error {
  readonly status: number;

  constructor(message: string, status: number) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

export function extractEvalRows(
  summary: EvalRunSummaryResponse["summary"]
): EvalSummaryRow[] {
  if (!summary) return [];
  if (Array.isArray(summary)) return summary;
  if (Array.isArray(summary.rows)) return summary.rows;
  return [];
}

export function extractEvalMetadata(
  summary: EvalRunSummaryResponse["summary"]
): Record<string, unknown> | null {
  if (!summary || Array.isArray(summary)) return null;
  return summary.metadata ?? null;
}

function extractErrorDetail(data: unknown, status: number): string {
  if (data && typeof data === "object") {
    const record = data as { detail?: unknown; error?: unknown };
    if (typeof record.detail === "string" && record.detail.trim()) {
      return record.detail;
    }
    if (Array.isArray(record.detail)) {
      return record.detail
        .map((item) =>
          typeof item === "object" && item !== null && "msg" in item
            ? String((item as { msg: unknown }).msg)
            : JSON.stringify(item)
        )
        .join("; ");
    }
    if (typeof record.error === "string" && record.error.trim()) {
      return record.error;
    }
  }
  return `Request failed with status ${status}`;
}

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const response = await fetch(url, init);
  if (!response.ok) {
    let data: unknown = null;
    try {
      data = await response.json();
    } catch {
      // Response body was not JSON; retain default message.
    }
    throw new ApiError(extractErrorDetail(data, response.status), response.status);
  }
  return (await response.json()) as T;
}

export async function fetchHealth(): Promise<HealthResponse> {
  const response = await fetch("/health", { method: "GET" });
  let data: unknown = null;
  try {
    data = await response.json();
  } catch {
    data = null;
  }

  if (
    (response.ok || response.status === 503) &&
    data &&
    typeof data === "object" &&
    "status" in data &&
    typeof (data as { status?: unknown }).status === "string" &&
    (data as { status: string }).status.trim()
  ) {
    return data as HealthResponse;
  }

  if (!response.ok) {
    throw new ApiError(extractErrorDetail(data, response.status), response.status);
  }
  throw new ApiError("Invalid health response payload", response.status);
}

export async function listRepos(): Promise<RepositorySummary[]> {
  return requestJson<RepositorySummary[]>("/api/repos", { method: "GET" });
}

export async function getRepo(repoId: string): Promise<RepositoryDetail> {
  return requestJson<RepositoryDetail>(`/api/repos/${encodeURIComponent(repoId)}`, {
    method: "GET",
  });
}

export async function ingestRepo(
  payload: IngestRepoRequest
): Promise<IngestAcceptedResponse> {
  return requestJson<IngestAcceptedResponse>("/api/repos/ingest", {
    method: "POST",
    headers: withAdminHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify(payload),
  });
}

export interface UploadRepoParams {
  name?: string;
  chunkSizes: number[];
  archive?: File | null;
  files?: File[] | null;
}

export async function uploadRepo({
  name,
  chunkSizes,
  archive,
  files,
}: UploadRepoParams): Promise<IngestAcceptedResponse> {
  const formData = new FormData();
  const trimmedName = name?.trim();
  if (trimmedName) {
    formData.append("name", trimmedName);
  }
  formData.append("chunk_sizes", JSON.stringify(chunkSizes));

  if (archive) {
    formData.append("archive", archive, archive.name);
  } else if (files && files.length > 0) {
    for (const file of files) {
      const relativeName =
        (file as File & { webkitRelativePath?: string }).webkitRelativePath ||
        file.name;
      formData.append("files", file, relativeName);
    }
  } else {
    throw new Error("Select a .zip archive or one or more files to upload.");
  }

  return requestJson<IngestAcceptedResponse>("/api/repos/upload", {
    method: "POST",
    headers: withAdminHeaders(),
    body: formData,
  });
}

export async function deleteRepo(repoId: string): Promise<DeleteRepositoryResponse> {
  return requestJson<DeleteRepositoryResponse>(
    `/api/repos/${encodeURIComponent(repoId)}`,
    { method: "DELETE", headers: withAdminHeaders() }
  );
}

export async function fetchRepoFile(
  repoId: string,
  filePath: string
): Promise<FileContentResponse> {
  const encodedPath = encodeURIComponent(filePath);
  return requestJson<FileContentResponse>(
    `/api/repos/${encodeURIComponent(repoId)}/file?path=${encodedPath}`,
    { method: "GET" }
  );
}

export async function runQuery(payload: QueryRequest): Promise<QueryResponse> {
  return requestJson<QueryResponse>("/api/query", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export async function triggerEvalRun(
  payload: EvalRunRequest
): Promise<EvalRunAcceptedResponse> {
  return requestJson<EvalRunAcceptedResponse>("/api/eval/run", {
    method: "POST",
    headers: withAdminHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify(payload),
  });
}

export async function listEvalRuns(): Promise<EvalRunSummaryResponse[]> {
  return requestJson<EvalRunSummaryResponse[]>("/api/eval/runs", { method: "GET" });
}

export async function getEvalRun(runId: string): Promise<EvalRunDetailResponse> {
  return requestJson<EvalRunDetailResponse>(
    `/api/eval/runs/${encodeURIComponent(runId)}`,
    { method: "GET" }
  );
}
