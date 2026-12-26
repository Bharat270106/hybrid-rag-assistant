import { useEffect, useMemo, useRef, useState } from "react";
import {
  AlertCircle,
  ArrowUpRight,
  FolderOpen,
  GitBranch,
  HardDrive,
  Loader2,
  RefreshCw,
  Trash2,
  Upload,
} from "lucide-react";
import {
  deleteRepo,
  ingestRepo,
  uploadRepo,
  type RepositorySummary,
} from "../api/client";

interface RepositoriesPageProps {
  repos: RepositorySummary[];
  loading: boolean;
  error: string | null;
  onRefresh: () => Promise<void>;
  onSelectForAsk: (repoId: string) => void;
}

type IngestMode = "github" | "upload" | "local";
type UploadKind = "zip" | "folder";

const CHUNK_SIZE_OPTIONS = [256, 512, 1024];

const STATUS_BADGE: Record<string, string> = {
  ready: "border-emerald-500/40 bg-emerald-500/10 text-emerald-300",
  indexing: "border-sky-500/40 bg-sky-500/10 text-sky-300",
  pending: "border-amber-500/40 bg-amber-500/10 text-amber-300",
  failed: "border-rose-500/40 bg-rose-500/10 text-rose-300",
};

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export default function RepositoriesPage({
  repos,
  loading,
  error,
  onRefresh,
  onSelectForAsk,
}: RepositoriesPageProps) {
  const [mode, setMode] = useState<IngestMode>("github");
  const [uploadKind, setUploadKind] = useState<UploadKind>("zip");
  const [chunkSizes, setChunkSizes] = useState<number[]>([512]);
  const [repoName, setRepoName] = useState("");
  const [githubUrl, setGithubUrl] = useState("");
  const [githubBranch, setGithubBranch] = useState("");
  const [localPath, setLocalPath] = useState("");
  const [selectedArchive, setSelectedArchive] = useState<File | null>(null);
  const [selectedFiles, setSelectedFiles] = useState<File[]>([]);

  const [submitting, setSubmitting] = useState(false);
  const [formError, setFormError] = useState<string | null>(null);
  const [formSuccess, setFormSuccess] = useState<string | null>(null);
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null);
  const [deletingId, setDeletingId] = useState<string | null>(null);

  const zipInputRef = useRef<HTMLInputElement | null>(null);
  const folderInputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    const input = folderInputRef.current;
    if (!input) return;
    input.setAttribute("webkitdirectory", "");
    input.setAttribute("directory", "");
  }, [mode, uploadKind]);

  const hasActiveJobs = useMemo(
    () => repos.some((repo) => repo.status === "pending" || repo.status === "indexing"),
    [repos]
  );

  useEffect(() => {
    if (!hasActiveJobs) return;
    const timer = window.setInterval(() => {
      void onRefresh();
    }, 2000);
    return () => {
      window.clearInterval(timer);
    };
  }, [hasActiveJobs, onRefresh]);

  const toggleChunkSize = (size: number) => {
    setChunkSizes((prev) => {
      if (prev.includes(size)) {
        return prev.length > 1 ? prev.filter((item) => item !== size) : prev;
      }
      return [...prev, size].sort((a, b) => a - b);
    });
  };

  const resetMessages = () => {
    setFormError(null);
    setFormSuccess(null);
  };

  const handleIngestSubmit = async (event: React.FormEvent) => {
    event.preventDefault();
    resetMessages();

    if (chunkSizes.length === 0) {
      setFormError("Select at least one chunk size.");
      return;
    }

    setSubmitting(true);
    try {
      if (mode === "github") {
        const trimmedUrl = githubUrl.trim();
        if (!trimmedUrl) {
          setFormError("Enter a public GitHub repository URL.");
          setSubmitting(false);
          return;
        }
        const accepted = await ingestRepo({
          source_type: "github",
          source_uri: trimmedUrl,
          branch: githubBranch.trim() || undefined,
          name: repoName.trim() || undefined,
          chunk_sizes: chunkSizes,
        });
        setFormSuccess(`Queued "${accepted.name}" (${accepted.repo_id.slice(0, 8)}).`);
        setGithubUrl("");
        setGithubBranch("");
        setRepoName("");
      } else if (mode === "local") {
        const trimmedPath = localPath.trim();
        if (!trimmedPath) {
          setFormError("Enter a container-mounted repository path under /repos.");
          setSubmitting(false);
          return;
        }
        const accepted = await ingestRepo({
          source_type: "local",
          source_uri: trimmedPath,
          name: repoName.trim() || undefined,
          chunk_sizes: chunkSizes,
        });
        setFormSuccess(`Queued "${accepted.name}" (${accepted.repo_id.slice(0, 8)}).`);
        setLocalPath("");
        setRepoName("");
      } else {
        if (uploadKind === "zip") {
          if (!selectedArchive) {
            setFormError("Choose a .zip archive to upload.");
            setSubmitting(false);
            return;
          }
          const accepted = await uploadRepo({
            name: repoName.trim() || undefined,
            chunkSizes,
            archive: selectedArchive,
          });
          setFormSuccess(`Uploaded "${accepted.name}" and queued indexing.`);
          setSelectedArchive(null);
          if (zipInputRef.current) zipInputRef.current.value = "";
          setRepoName("");
        } else {
          if (selectedFiles.length === 0) {
            setFormError("Choose a folder containing source files to upload.");
            setSubmitting(false);
            return;
          }
          const accepted = await uploadRepo({
            name: repoName.trim() || undefined,
            chunkSizes,
            files: selectedFiles,
          });
          setFormSuccess(
            `Uploaded ${selectedFiles.length} files as "${accepted.name}" and queued indexing.`
          );
          setSelectedFiles([]);
          if (folderInputRef.current) folderInputRef.current.value = "";
          setRepoName("");
        }
      }
      await onRefresh();
    } catch (err) {
      setFormError(err instanceof Error ? err.message : "Failed to start ingestion");
    } finally {
      setSubmitting(false);
    }
  };

  const handleDelete = async (repoId: string) => {
    setDeletingId(repoId);
    try {
      await deleteRepo(repoId);
      setConfirmDeleteId(null);
      await onRefresh();
    } catch (err) {
      setFormError(err instanceof Error ? err.message : "Failed to delete repository");
    } finally {
      setDeletingId(null);
    }
  };

  const totalFolderBytes = useMemo(
    () => selectedFiles.reduce((sum, file) => sum + file.size, 0),
    [selectedFiles]
  );

  return (
    <div className="space-y-6">
      {/* Ingestion Card */}
      <section className="overflow-hidden rounded-xl border border-slate-800 bg-slate-900/80 shadow-lg shadow-black/20">
        <header className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 bg-slate-900 px-5 py-3">
          <h2 className="text-sm font-semibold text-slate-100">Ingest Repository</h2>
          <div className="flex rounded-lg border border-slate-800 bg-slate-950 p-1">
            <button
              type="button"
              onClick={() => {
                setMode("github");
                resetMessages();
              }}
              className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium transition ${
                mode === "github"
                  ? "bg-emerald-500/20 text-emerald-300 ring-1 ring-emerald-500/40"
                  : "text-slate-400 hover:text-slate-200"
              }`}
            >
              <GitBranch className="h-3.5 w-3.5" />
              GitHub URL
            </button>
            <button
              type="button"
              onClick={() => {
                setMode("upload");
                resetMessages();
              }}
              className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium transition ${
                mode === "upload"
                  ? "bg-emerald-500/20 text-emerald-300 ring-1 ring-emerald-500/40"
                  : "text-slate-400 hover:text-slate-200"
              }`}
            >
              <Upload className="h-3.5 w-3.5" />
              Upload .zip / Folder
            </button>
            <button
              type="button"
              onClick={() => {
                setMode("local");
                resetMessages();
              }}
              className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium transition ${
                mode === "local"
                  ? "bg-emerald-500/20 text-emerald-300 ring-1 ring-emerald-500/40"
                  : "text-slate-400 hover:text-slate-200"
              }`}
            >
              <HardDrive className="h-3.5 w-3.5" />
              Local Path
            </button>
          </div>
        </header>

        <form onSubmit={handleIngestSubmit} className="space-y-4 p-5">
          {mode === "github" && (
            <div className="grid gap-4 md:grid-cols-12">
              <div className="md:col-span-6">
                <label
                  htmlFor="gh-url-input"
                  className="mb-1.5 block text-xs font-medium text-slate-300"
                >
                  GitHub Repository URL
                </label>
                <input
                  id="gh-url-input"
                  type="url"
                  required
                  value={githubUrl}
                  onChange={(event) => setGithubUrl(event.target.value)}
                  placeholder="https://github.com/owner/repo"
                  className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 font-mono text-sm text-slate-100 placeholder-slate-500 outline-none focus:border-emerald-500"
                />
              </div>
              <div className="md:col-span-3">
                <label
                  htmlFor="gh-branch-input"
                  className="mb-1.5 block text-xs font-medium text-slate-300"
                >
                  Branch (optional)
                </label>
                <input
                  id="gh-branch-input"
                  type="text"
                  value={githubBranch}
                  onChange={(event) => setGithubBranch(event.target.value)}
                  placeholder="main"
                  className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 font-mono text-sm text-slate-100 placeholder-slate-500 outline-none focus:border-emerald-500"
                />
              </div>
              <div className="md:col-span-3">
                <label
                  htmlFor="repo-name-input"
                  className="mb-1.5 block text-xs font-medium text-slate-300"
                >
                  Display Name (optional)
                </label>
                <input
                  id="repo-name-input"
                  type="text"
                  value={repoName}
                  onChange={(event) => setRepoName(event.target.value)}
                  placeholder="auto-derived"
                  className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100 placeholder-slate-500 outline-none focus:border-emerald-500"
                />
              </div>
            </div>
          )}

          {mode === "upload" && (
            <div className="space-y-4">
              <div className="flex flex-wrap items-center gap-3">
                <div className="flex rounded-lg border border-slate-800 bg-slate-950 p-0.5 text-xs">
                  <button
                    type="button"
                    onClick={() => {
                      setUploadKind("zip");
                      setSelectedFiles([]);
                    }}
                    className={`rounded-md px-3 py-1 font-medium transition ${
                      uploadKind === "zip"
                        ? "bg-slate-800 text-slate-100"
                        : "text-slate-400 hover:text-slate-200"
                    }`}
                  >
                    .zip Archive
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      setUploadKind("folder");
                      setSelectedArchive(null);
                    }}
                    className={`rounded-md px-3 py-1 font-medium transition ${
                      uploadKind === "folder"
                        ? "bg-slate-800 text-slate-100"
                        : "text-slate-400 hover:text-slate-200"
                    }`}
                  >
                    Folder Picker
                  </button>
                </div>
                <span className="text-xs text-slate-500">
                  Max 50 MB archive / 2,000 files; zip-slip protected server-side.
                </span>
              </div>

              <div className="grid gap-4 md:grid-cols-12">
                <div className="md:col-span-8">
                  {uploadKind === "zip" ? (
                    <>
                      <label
                        htmlFor="upload-zip-input"
                        className="mb-1.5 block text-xs font-medium text-slate-300"
                      >
                        .zip Archive
                      </label>
                      <input
                        ref={zipInputRef}
                        id="upload-zip-input"
                        type="file"
                        accept=".zip,application/zip"
                        onChange={(event) => {
                          setSelectedArchive(event.target.files?.[0] ?? null);
                        }}
                        className="block w-full rounded-lg border border-dashed border-slate-700 bg-slate-950 px-3 py-2 text-xs text-slate-300 file:mr-3 file:rounded-md file:border-0 file:bg-slate-800 file:px-3 file:py-1.5 file:text-xs file:font-medium file:text-slate-100 hover:file:bg-slate-700"
                      />
                      {selectedArchive && (
                        <p className="mt-1.5 font-mono text-[11px] text-emerald-300">
                          {selectedArchive.name} ({formatBytes(selectedArchive.size)})
                        </p>
                      )}
                    </>
                  ) : (
                    <>
                      <label
                        htmlFor="upload-folder-input"
                        className="mb-1.5 block text-xs font-medium text-slate-300"
                      >
                        Project Folder
                      </label>
                      <input
                        ref={folderInputRef}
                        id="upload-folder-input"
                        type="file"
                        multiple
                        onChange={(event) => {
                          setSelectedFiles(Array.from(event.target.files ?? []));
                        }}
                        className="block w-full rounded-lg border border-dashed border-slate-700 bg-slate-950 px-3 py-2 text-xs text-slate-300 file:mr-3 file:rounded-md file:border-0 file:bg-slate-800 file:px-3 file:py-1.5 file:text-xs file:font-medium file:text-slate-100 hover:file:bg-slate-700"
                      />
                      {selectedFiles.length > 0 && (
                        <p className="mt-1.5 inline-flex items-center gap-1.5 font-mono text-[11px] text-emerald-300">
                          <FolderOpen className="h-3.5 w-3.5" />
                          {selectedFiles.length} files selected ({formatBytes(totalFolderBytes)})
                        </p>
                      )}
                    </>
                  )}
                </div>

                <div className="md:col-span-4">
                  <label
                    htmlFor="upload-name-input"
                    className="mb-1.5 block text-xs font-medium text-slate-300"
                  >
                    Display Name (optional)
                  </label>
                  <input
                    id="upload-name-input"
                    type="text"
                    value={repoName}
                    onChange={(event) => setRepoName(event.target.value)}
                    placeholder="auto-derived"
                    className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100 placeholder-slate-500 outline-none focus:border-emerald-500"
                  />
                </div>
              </div>
            </div>
          )}

          {mode === "local" && (
            <div className="grid gap-4 md:grid-cols-12">
              <div className="md:col-span-8">
                <label
                  htmlFor="local-path-input"
                  className="mb-1.5 block text-xs font-medium text-slate-300"
                >
                  Container-Mounted Local Path (under <code className="font-mono text-slate-400">/repos</code>)
                </label>
                <input
                  id="local-path-input"
                  type="text"
                  required
                  value={localPath}
                  onChange={(event) => setLocalPath(event.target.value)}
                  placeholder="/repos/my-project"
                  className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 font-mono text-sm text-slate-100 placeholder-slate-500 outline-none focus:border-emerald-500"
                />
              </div>
              <div className="md:col-span-4">
                <label
                  htmlFor="local-name-input"
                  className="mb-1.5 block text-xs font-medium text-slate-300"
                >
                  Display Name (optional)
                </label>
                <input
                  id="local-name-input"
                  type="text"
                  value={repoName}
                  onChange={(event) => setRepoName(event.target.value)}
                  placeholder="auto-derived"
                  className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100 placeholder-slate-500 outline-none focus:border-emerald-500"
                />
              </div>
            </div>
          )}

          <div className="flex flex-wrap items-center justify-between gap-4 border-t border-slate-800 pt-4">
            <div className="flex flex-wrap items-center gap-3">
              <span className="text-xs font-medium text-slate-400">Chunk sizes:</span>
              {CHUNK_SIZE_OPTIONS.map((size) => {
                const checked = chunkSizes.includes(size);
                return (
                  <label
                    key={size}
                    className={`inline-flex cursor-pointer items-center gap-2 rounded-md border px-2.5 py-1 font-mono text-xs transition ${
                      checked
                        ? "border-emerald-500/40 bg-emerald-500/10 text-emerald-300"
                        : "border-slate-700 bg-slate-950 text-slate-400 hover:text-slate-200"
                    }`}
                  >
                    <input
                      type="checkbox"
                      checked={checked}
                      onChange={() => toggleChunkSize(size)}
                      className="accent-emerald-500"
                    />
                    {size}
                  </label>
                );
              })}
            </div>

            <button
              type="submit"
              disabled={submitting}
              className="inline-flex items-center gap-2 rounded-lg bg-emerald-500 px-4 py-2 text-sm font-semibold text-slate-950 transition hover:bg-emerald-400 disabled:opacity-50"
            >
              {submitting && <Loader2 className="h-4 w-4 animate-spin" />}
              {mode === "upload" ? "Upload & Index" : "Ingest Repository"}
            </button>
          </div>

          {formError && (
            <div className="flex items-center gap-2 rounded-lg border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs text-rose-300">
              <AlertCircle className="h-4 w-4 shrink-0" />
              <span>{formError}</span>
            </div>
          )}

          {formSuccess && (
            <div className="rounded-lg border border-emerald-500/30 bg-emerald-500/10 px-3 py-2 text-xs text-emerald-300">
              {formSuccess}
            </div>
          )}
        </form>
      </section>

      {/* Repository List */}
      <section className="overflow-hidden rounded-xl border border-slate-800 bg-slate-900/80 shadow-lg shadow-black/20">
        <header className="flex items-center justify-between border-b border-slate-800 bg-slate-900 px-5 py-3">
          <div className="flex items-center gap-3">
            <h2 className="text-sm font-semibold text-slate-100">Indexed Repositories</h2>
            <span className="rounded-full bg-slate-800 px-2 py-0.5 font-mono text-[11px] text-slate-300">
              {repos.length}
            </span>
            {hasActiveJobs && (
              <span className="inline-flex items-center gap-1.5 font-mono text-[11px] text-sky-300">
                <Loader2 className="h-3 w-3 animate-spin" />
                polling…
              </span>
            )}
          </div>
          <button
            type="button"
            onClick={() => void onRefresh()}
            className="inline-flex items-center gap-1.5 rounded-md border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-slate-300 transition hover:border-slate-600 hover:text-slate-100"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
            Refresh
          </button>
        </header>

        {error && (
          <div className="border-b border-rose-500/30 bg-rose-500/10 px-5 py-2.5 text-xs text-rose-300">
            {error}
          </div>
        )}

        {repos.length === 0 ? (
          <div className="px-5 py-12 text-center text-sm text-slate-500">
            {loading ? "Loading repositories…" : "No repositories indexed yet. Use the form above to add one."}
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full border-collapse text-left text-xs">
              <thead>
                <tr className="border-b border-slate-800 bg-slate-950/60 font-mono text-[11px] uppercase tracking-wider text-slate-400">
                  <th className="px-5 py-2.5 font-medium">Repository</th>
                  <th className="px-4 py-2.5 font-medium">Source</th>
                  <th className="px-4 py-2.5 font-medium">Status</th>
                  <th className="px-4 py-2.5 text-right font-medium">Files</th>
                  <th className="px-4 py-2.5 text-right font-medium">Chunks</th>
                  <th className="px-4 py-2.5 font-medium">Embeddings</th>
                  <th className="px-5 py-2.5 text-right font-medium">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/80">
                {repos.map((repo) => {
                  const statusClass =
                    STATUS_BADGE[repo.status] ??
                    "border-slate-700 bg-slate-800 text-slate-300";
                  const isWorking =
                    repo.status === "pending" || repo.status === "indexing";

                  return (
                    <tr
                      key={repo.id}
                      data-testid={`repo-row-${repo.id}`}
                      className="hover:bg-slate-800/40"
                    >
                      <td className="px-5 py-3">
                        <div className="font-medium text-slate-100">{repo.name}</div>
                        <div
                          className="max-w-xs truncate font-mono text-[11px] text-slate-500"
                          title={repo.source_uri}
                        >
                          {repo.source_uri}
                        </div>
                        {repo.error_message && (
                          <p className="mt-1 max-w-md text-[11px] text-rose-300">
                            {repo.error_message}
                          </p>
                        )}
                      </td>
                      <td className="px-4 py-3">
                        <span className="rounded border border-slate-700 bg-slate-950 px-2 py-0.5 font-mono text-[11px] text-slate-300">
                          {repo.source_type}
                        </span>
                        {repo.branch && (
                          <span className="ml-1.5 font-mono text-[11px] text-slate-500">
                            @{repo.branch}
                          </span>
                        )}
                      </td>
                      <td className="px-4 py-3">
                        <span
                          className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 font-mono text-[11px] font-medium ${statusClass}`}
                        >
                          {isWorking && <Loader2 className="h-3 w-3 animate-spin" />}
                          {repo.status}
                        </span>
                      </td>
                      <td className="px-4 py-3 text-right font-mono tabular-nums text-slate-200">
                        {repo.file_count}
                      </td>
                      <td className="px-4 py-3 text-right font-mono tabular-nums text-slate-200">
                        {repo.chunk_count}
                      </td>
                      <td className="px-4 py-3 font-mono text-[11px] text-slate-400">
                        <div>{repo.embedding_model}</div>
                        <div className="text-slate-600">{repo.embedding_dim}d</div>
                      </td>
                      <td className="px-5 py-3">
                        <div className="flex items-center justify-end gap-2">
                          {repo.status === "ready" && (
                            <button
                              type="button"
                              onClick={() => onSelectForAsk(repo.id)}
                              className="inline-flex items-center gap-1 rounded-md border border-emerald-500/30 bg-emerald-500/10 px-2.5 py-1 text-[11px] font-medium text-emerald-300 transition hover:bg-emerald-500/20"
                            >
                              Ask
                              <ArrowUpRight className="h-3 w-3" />
                            </button>
                          )}

                          {confirmDeleteId === repo.id ? (
                            <div className="flex items-center gap-1">
                              <button
                                type="button"
                                disabled={deletingId === repo.id}
                                onClick={() => void handleDelete(repo.id)}
                                className="rounded-md bg-rose-500 px-2 py-1 text-[11px] font-semibold text-white hover:bg-rose-400 disabled:opacity-50"
                              >
                                {deletingId === repo.id ? "…" : "Confirm"}
                              </button>
                              <button
                                type="button"
                                onClick={() => setConfirmDeleteId(null)}
                                className="rounded-md border border-slate-700 px-2 py-1 text-[11px] text-slate-300 hover:bg-slate-800"
                              >
                                Cancel
                              </button>
                            </div>
                          ) : (
                            <button
                              type="button"
                              aria-label={`Delete ${repo.name}`}
                              onClick={() => setConfirmDeleteId(repo.id)}
                              className="rounded-md border border-transparent p-1.5 text-slate-400 transition hover:border-rose-500/30 hover:bg-rose-500/10 hover:text-rose-300"
                            >
                              <Trash2 className="h-3.5 w-3.5" />
                            </button>
                          )}
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}
