import { useEffect, useMemo, useRef, useState } from "react";
import {
  AlertCircle,
  ArrowUpRight,
  Database,
  FileArchive,
  FolderOpen,
  GitBranch,
  HardDrive,
  Loader2,
  RefreshCw,
  Trash2,
  Upload,
  X,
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
  localIngestionEnabled?: boolean;
  maxUploadBytes?: number;
  adminRequired?: boolean;
  hasAdminKey?: boolean;
  onRequestAdminUnlock?: () => void;
}

type IngestMode = "github" | "upload" | "local";
type UploadKind = "zip" | "folder";

interface DroppedFileSystemEntry {
  isFile: boolean;
  isDirectory: boolean;
  name: string;
}

interface DroppedFileEntry extends DroppedFileSystemEntry {
  file: (
    successCallback: (file: File) => void,
    errorCallback?: (error: DOMException) => void
  ) => void;
}

interface DroppedDirectoryReader {
  readEntries: (
    successCallback: (entries: DroppedFileSystemEntry[]) => void,
    errorCallback?: (error: DOMException) => void
  ) => void;
}

interface DroppedDirectoryEntry extends DroppedFileSystemEntry {
  createReader: () => DroppedDirectoryReader;
}

type WebkitDataTransferItem = Omit<DataTransferItem, "webkitGetAsEntry"> & {
  webkitGetAsEntry?: () => DroppedFileSystemEntry | null;
};

const CHUNK_SIZE_OPTIONS = [256, 512, 1024];

const STATUS_BADGE: Record<string, string> = {
  ready: "border-sage bg-sage-soft text-sage",
  indexing: "border-vector bg-vector-soft text-vector",
  pending: "border-warm bg-warm-soft text-warm",
  failed: "border-terracotta bg-terracotta-soft text-terracotta",
};

const UNSUPPORTED_ARCHIVE_RE = /\.(tar\.gz|tgz|tar|gz|rar|7z)$/i;

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function attachRelativePath(file: File, relativePath: string): File {
  if (!relativePath || relativePath === file.name) return file;
  try {
    Object.defineProperty(file, "webkitRelativePath", {
      value: relativePath,
      configurable: true,
    });
  } catch {
    // Ignore if environment forbids redefining webkitRelativePath.
  }
  return file;
}

function readAllDirectoryEntries(
  reader: DroppedDirectoryReader
): Promise<DroppedFileSystemEntry[]> {
  return new Promise((resolve, reject) => {
    const entries: DroppedFileSystemEntry[] = [];
    const readNextBatch = () => {
      reader.readEntries(
        (batch) => {
          if (batch.length === 0) {
            resolve(entries);
            return;
          }
          entries.push(...batch);
          readNextBatch();
        },
        (err) => reject(err)
      );
    };
    readNextBatch();
  });
}

async function readEntryFiles(
  entry: DroppedFileSystemEntry,
  parentPath = ""
): Promise<File[]> {
  if (entry.isFile) {
    const file = await new Promise<File>((resolve, reject) => {
      (entry as DroppedFileEntry).file(resolve, reject);
    });
    const relativePath = parentPath ? `${parentPath}/${file.name}` : file.name;
    return [attachRelativePath(file, relativePath)];
  }

  if (entry.isDirectory) {
    const nextParent = parentPath ? `${parentPath}/${entry.name}` : entry.name;
    const reader = (entry as DroppedDirectoryEntry).createReader();
    const children = await readAllDirectoryEntries(reader);
    const nestedLists = await Promise.all(
      children.map((child) => readEntryFiles(child, nextParent))
    );
    return nestedLists.flat();
  }

  return [];
}

export default function RepositoriesPage({
  repos,
  loading,
  error,
  onRefresh,
  onSelectForAsk,
  localIngestionEnabled = true,
  maxUploadBytes,
  adminRequired = false,
  hasAdminKey = false,
  onRequestAdminUnlock,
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
  const [isDragOver, setIsDragOver] = useState(false);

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

  const clearUploadSelection = () => {
    setSelectedArchive(null);
    setSelectedFiles([]);
    if (zipInputRef.current) zipInputRef.current.value = "";
    if (folderInputRef.current) folderInputRef.current.value = "";
  };

  const handleDrop = async (event: React.DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    event.stopPropagation();
    setIsDragOver(false);

    // Capture DataTransfer items synchronously before awaiting async FileSystem reads.
    const fallbackFiles = Array.from(event.dataTransfer?.files ?? []);
    const items = Array.from(
      event.dataTransfer?.items ?? []
    ) as WebkitDataTransferItem[];
    const entries = items
      .map((item) =>
        typeof item.webkitGetAsEntry === "function" ? item.webkitGetAsEntry() : null
      )
      .filter((entry): entry is DroppedFileSystemEntry => entry !== null);

    let resolvedFiles: File[] = [];
    let hasDirectory = false;

    if (entries.length > 0) {
      hasDirectory = entries.some((entry) => entry.isDirectory);
      try {
        const nested = await Promise.all(entries.map((entry) => readEntryFiles(entry)));
        resolvedFiles = nested.flat();
      } catch {
        if (hasDirectory) {
          clearUploadSelection();
          setFormSuccess(null);
          setFormError(
            "Could not read the dropped folder. Please try the Folder Picker instead."
          );
          return;
        }
        resolvedFiles = fallbackFiles;
      }
      if (resolvedFiles.length === 0 && !hasDirectory && fallbackFiles.length > 0) {
        resolvedFiles = fallbackFiles;
      }
    } else {
      resolvedFiles = fallbackFiles;
    }

    if (resolvedFiles.length === 0) {
      if (hasDirectory) {
        clearUploadSelection();
        setFormSuccess(null);
        setFormError("The dropped folder contains no files.");
      }
      return;
    }

    const isZipFile = (file: File) => file.name.toLowerCase().endsWith(".zip");

    if (!hasDirectory && resolvedFiles.length === 1 && isZipFile(resolvedFiles[0])) {
      setUploadKind("zip");
      setSelectedArchive(resolvedFiles[0]);
      setSelectedFiles([]);
      if (folderInputRef.current) folderInputRef.current.value = "";
      resetMessages();
      return;
    }

    if (!hasDirectory && resolvedFiles.some(isZipFile)) {
      clearUploadSelection();
      setFormSuccess(null);
      setFormError(
        "Drop either a single .zip archive or source files/folders, not mixed or multiple .zip files."
      );
      return;
    }

    if (
      !hasDirectory &&
      resolvedFiles.length === 1 &&
      UNSUPPORTED_ARCHIVE_RE.test(resolvedFiles[0].name)
    ) {
      clearUploadSelection();
      setFormSuccess(null);
      setFormError(
        "Unsupported archive format. Drop a .zip archive or an uncompressed project folder/files."
      );
      return;
    }

    setUploadKind("folder");
    setSelectedFiles(resolvedFiles);
    setSelectedArchive(null);
    if (zipInputRef.current) zipInputRef.current.value = "";
    resetMessages();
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
        if (!localIngestionEnabled) {
          setFormError("Local path ingestion is disabled in this deployment.");
          setSubmitting(false);
          return;
        }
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
          clearUploadSelection();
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
          clearUploadSelection();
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
    <div className="mx-auto max-w-6xl space-y-6">
      {/* Page Header */}
      <div className="flex flex-wrap items-end justify-between gap-2">
        <div>
          <h2 className="text-lg font-semibold tracking-tight text-ink">Repositories</h2>
          <p className="text-xs text-ink-muted">
            {localIngestionEnabled
              ? "Ingest GitHub repositories, drop a .zip archive or project folder, or mount a local path under /repos."
              : `Ingest public GitHub repositories or upload a .zip archive / folder${maxUploadBytes ? ` (up to ${formatBytes(maxUploadBytes)})` : ""}.`}
          </p>
        </div>
        <span className="inline-flex items-center gap-1.5 rounded-full border border-subtle bg-surface px-2.5 py-1 font-mono text-[11px] text-ink-secondary">
          <Database className="h-3.5 w-3.5 text-sage" />
          {repos.length} indexed
        </span>
      </div>

      {/* Ingestion Card */}
      <section className="overflow-hidden rounded-2xl border border-subtle bg-elevated shadow-sm">
        <header className="flex flex-wrap items-center justify-between gap-3 border-b border-subtle bg-surface px-5 py-3">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-ink">
            Ingest Repository
          </h3>
          <div className="flex flex-wrap rounded-xl border border-subtle bg-canvas p-1">
            <button
              type="button"
              onClick={() => {
                setMode("github");
                resetMessages();
              }}
              className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition ${
                mode === "github"
                  ? "border border-sage bg-sage-soft text-sage shadow-sm"
                  : "border border-transparent text-ink-secondary hover:bg-muted hover:text-ink"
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
              className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition ${
                mode === "upload"
                  ? "border border-sage bg-sage-soft text-sage shadow-sm"
                  : "border border-transparent text-ink-secondary hover:bg-muted hover:text-ink"
              }`}
            >
              <Upload className="h-3.5 w-3.5" />
              Upload .zip / Folder
            </button>
            {localIngestionEnabled && (
              <button
                type="button"
                onClick={() => {
                  setMode("local");
                  resetMessages();
                }}
                className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition ${
                  mode === "local"
                    ? "border border-sage bg-sage-soft text-sage shadow-sm"
                    : "border border-transparent text-ink-secondary hover:bg-muted hover:text-ink"
                }`}
              >
                <HardDrive className="h-3.5 w-3.5" />
                Local Path
              </button>
            )}
          </div>
        </header>

        {adminRequired && !hasAdminKey && (
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-subtle bg-warm-soft px-5 py-2.5 text-xs text-warm">
            <span>
              Public read-only mode: enter the Admin API Key to ingest, upload, or delete
              repositories.
            </span>
            {onRequestAdminUnlock && (
              <button
                type="button"
                onClick={onRequestAdminUnlock}
                className="rounded-lg border border-warm bg-elevated px-2.5 py-1 text-[11px] font-semibold text-warm transition hover:opacity-90"
              >
                Unlock Admin Key
              </button>
            )}
          </div>
        )}

        <form onSubmit={handleIngestSubmit} className="space-y-4 p-5">
          {mode === "github" && (
            <div className="grid gap-4 md:grid-cols-12">
              <div className="md:col-span-6">
                <label
                  htmlFor="gh-url-input"
                  className="mb-1.5 block text-[11px] font-semibold uppercase tracking-wider text-ink-muted"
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
                  className="w-full rounded-xl border border-strong bg-canvas px-3 py-2 font-mono text-sm text-ink placeholder-ink-muted outline-none transition focus:border-sage"
                />
              </div>
              <div className="md:col-span-3">
                <label
                  htmlFor="gh-branch-input"
                  className="mb-1.5 block text-[11px] font-semibold uppercase tracking-wider text-ink-muted"
                >
                  Branch (optional)
                </label>
                <input
                  id="gh-branch-input"
                  type="text"
                  value={githubBranch}
                  onChange={(event) => setGithubBranch(event.target.value)}
                  placeholder="main"
                  className="w-full rounded-xl border border-strong bg-canvas px-3 py-2 font-mono text-sm text-ink placeholder-ink-muted outline-none transition focus:border-sage"
                />
              </div>
              <div className="md:col-span-3">
                <label
                  htmlFor="repo-name-input"
                  className="mb-1.5 block text-[11px] font-semibold uppercase tracking-wider text-ink-muted"
                >
                  Display Name (optional)
                </label>
                <input
                  id="repo-name-input"
                  type="text"
                  value={repoName}
                  onChange={(event) => setRepoName(event.target.value)}
                  placeholder="auto-derived"
                  className="w-full rounded-xl border border-strong bg-canvas px-3 py-2 text-sm text-ink placeholder-ink-muted outline-none transition focus:border-sage"
                />
              </div>
            </div>
          )}

          {mode === "upload" && (
            <div className="space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div className="flex rounded-xl border border-subtle bg-surface p-0.5 text-xs">
                  <button
                    type="button"
                    onClick={() => {
                      setUploadKind("zip");
                      setSelectedFiles([]);
                      resetMessages();
                    }}
                    className={`rounded-lg px-3 py-1 font-medium transition ${
                      uploadKind === "zip"
                        ? "border border-strong bg-elevated text-ink shadow-sm"
                        : "border border-transparent text-ink-secondary hover:text-ink"
                    }`}
                  >
                    .zip Archive
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      setUploadKind("folder");
                      setSelectedArchive(null);
                      resetMessages();
                    }}
                    className={`rounded-lg px-3 py-1 font-medium transition ${
                      uploadKind === "folder"
                        ? "border border-strong bg-elevated text-ink shadow-sm"
                        : "border border-transparent text-ink-secondary hover:text-ink"
                    }`}
                  >
                    Folder Picker
                  </button>
                </div>
                <span className="text-xs text-ink-muted">
                  Max 50 MB archive / 2,000 files; zip-slip protected server-side.
                </span>
              </div>

              <div className="grid gap-4 md:grid-cols-12">
                <div className="md:col-span-8">
                  <div
                    data-testid="upload-dropzone"
                    data-drag-over={isDragOver ? "true" : "false"}
                    onDragEnter={(event) => {
                      event.preventDefault();
                      setIsDragOver(true);
                    }}
                    onDragOver={(event) => {
                      event.preventDefault();
                      if (!isDragOver) setIsDragOver(true);
                    }}
                    onDragLeave={(event) => {
                      const nextTarget = event.relatedTarget as Node | null;
                      if (!nextTarget || !event.currentTarget.contains(nextTarget)) {
                        setIsDragOver(false);
                      }
                    }}
                    onDrop={(event) => {
                      void handleDrop(event);
                    }}
                    className={`rounded-2xl border-2 border-dashed p-4 transition ${
                      isDragOver
                        ? "border-sage bg-sage-soft shadow-sm"
                        : "border-strong bg-canvas hover:border-sage"
                    }`}
                  >
                    <div className="mb-3 flex items-start gap-3">
                      <div
                        className={`flex h-9 w-9 shrink-0 items-center justify-center rounded-xl border ${
                          isDragOver
                            ? "border-sage bg-elevated text-sage"
                            : "border-subtle bg-surface text-ink-secondary"
                        }`}
                      >
                        {uploadKind === "zip" ? (
                          <FileArchive className="h-4 w-4" />
                        ) : (
                          <FolderOpen className="h-4 w-4" />
                        )}
                      </div>
                      <div className="min-w-0 flex-1">
                        <p className="text-xs font-semibold text-ink">
                          {isDragOver
                            ? "Release to stage files for upload"
                            : "Drag & drop a .zip archive or project folder here"}
                        </p>
                        <p className="mt-0.5 text-[11px] text-ink-muted">
                          Automatically switches between .zip archive and multi-file folder mode, or
                          browse using the picker below.
                        </p>
                      </div>
                    </div>

                    {uploadKind === "zip" ? (
                      <div>
                        <label
                          htmlFor="upload-zip-input"
                          className="mb-1.5 block text-[11px] font-semibold uppercase tracking-wider text-ink-muted"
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
                            resetMessages();
                          }}
                          className="block w-full rounded-xl border border-subtle bg-elevated px-3 py-2 text-xs text-ink-secondary file:mr-3 file:rounded-lg file:border-0 file:bg-surface file:px-3 file:py-1.5 file:text-xs file:font-medium file:text-ink hover:file:bg-muted"
                        />
                        {selectedArchive && (
                          <div className="mt-2 flex items-center justify-between gap-2 rounded-xl border border-sage bg-sage-soft px-3 py-1.5">
                            <span className="truncate font-mono text-[11px] text-sage">
                              {selectedArchive.name} ({formatBytes(selectedArchive.size)})
                            </span>
                            <button
                              type="button"
                              aria-label="Clear selected archive"
                              onClick={() => clearUploadSelection()}
                              className="rounded p-0.5 text-sage transition hover:bg-elevated"
                            >
                              <X className="h-3.5 w-3.5" />
                            </button>
                          </div>
                        )}
                      </div>
                    ) : (
                      <div>
                        <label
                          htmlFor="upload-folder-input"
                          className="mb-1.5 block text-[11px] font-semibold uppercase tracking-wider text-ink-muted"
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
                            resetMessages();
                          }}
                          className="block w-full rounded-xl border border-subtle bg-elevated px-3 py-2 text-xs text-ink-secondary file:mr-3 file:rounded-lg file:border-0 file:bg-surface file:px-3 file:py-1.5 file:text-xs file:font-medium file:text-ink hover:file:bg-muted"
                        />
                        {selectedFiles.length > 0 && (
                          <div className="mt-2 flex items-center justify-between gap-2 rounded-xl border border-sage bg-sage-soft px-3 py-1.5">
                            <span className="inline-flex items-center gap-1.5 truncate font-mono text-[11px] text-sage">
                              <FolderOpen className="h-3.5 w-3.5 shrink-0" />
                              {selectedFiles.length} files selected ({formatBytes(totalFolderBytes)})
                            </span>
                            <button
                              type="button"
                              aria-label="Clear selected files"
                              onClick={() => clearUploadSelection()}
                              className="rounded p-0.5 text-sage transition hover:bg-elevated"
                            >
                              <X className="h-3.5 w-3.5" />
                            </button>
                          </div>
                        )}
                      </div>
                    )}
                  </div>
                </div>

                <div className="md:col-span-4">
                  <label
                    htmlFor="upload-name-input"
                    className="mb-1.5 block text-[11px] font-semibold uppercase tracking-wider text-ink-muted"
                  >
                    Display Name (optional)
                  </label>
                  <input
                    id="upload-name-input"
                    type="text"
                    value={repoName}
                    onChange={(event) => setRepoName(event.target.value)}
                    placeholder="auto-derived"
                    className="w-full rounded-xl border border-strong bg-canvas px-3 py-2 text-sm text-ink placeholder-ink-muted outline-none transition focus:border-sage"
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
                  className="mb-1.5 block text-[11px] font-semibold uppercase tracking-wider text-ink-muted"
                >
                  Container-Mounted Local Path (under{" "}
                  <code className="font-mono lowercase text-ink-secondary">/repos</code>)
                </label>
                <input
                  id="local-path-input"
                  type="text"
                  required
                  value={localPath}
                  onChange={(event) => setLocalPath(event.target.value)}
                  placeholder="/repos/my-project"
                  className="w-full rounded-xl border border-strong bg-canvas px-3 py-2 font-mono text-sm text-ink placeholder-ink-muted outline-none transition focus:border-sage"
                />
              </div>
              <div className="md:col-span-4">
                <label
                  htmlFor="local-name-input"
                  className="mb-1.5 block text-[11px] font-semibold uppercase tracking-wider text-ink-muted"
                >
                  Display Name (optional)
                </label>
                <input
                  id="local-name-input"
                  type="text"
                  value={repoName}
                  onChange={(event) => setRepoName(event.target.value)}
                  placeholder="auto-derived"
                  className="w-full rounded-xl border border-strong bg-canvas px-3 py-2 text-sm text-ink placeholder-ink-muted outline-none transition focus:border-sage"
                />
              </div>
            </div>
          )}

          <div className="flex flex-wrap items-center justify-between gap-4 border-t border-subtle pt-4">
            <div className="flex flex-wrap items-center gap-2.5">
              <span className="text-[11px] font-semibold uppercase tracking-wider text-ink-muted">
                Chunk sizes
              </span>
              {CHUNK_SIZE_OPTIONS.map((size) => {
                const checked = chunkSizes.includes(size);
                return (
                  <label
                    key={size}
                    className={`inline-flex cursor-pointer items-center gap-2 rounded-xl border px-3 py-1 font-mono text-xs transition ${
                      checked
                        ? "border-sage bg-sage-soft text-sage"
                        : "border-strong bg-canvas text-ink-secondary hover:bg-muted hover:text-ink"
                    }`}
                  >
                    <input
                      type="checkbox"
                      checked={checked}
                      onChange={() => toggleChunkSize(size)}
                      style={{ accentColor: "var(--accent-primary)" }}
                    />
                    {size}
                  </label>
                );
              })}
            </div>

            <button
              type="submit"
              disabled={submitting}
              className="inline-flex items-center gap-2 rounded-xl bg-sage px-4 py-2 text-sm font-semibold text-elevated shadow-sm transition hover:opacity-90 disabled:cursor-not-allowed disabled:opacity-50"
            >
              {submitting && <Loader2 className="h-4 w-4 animate-spin" />}
              {mode === "upload" ? "Upload & Index" : "Ingest Repository"}
            </button>
          </div>

          {formError && (
            <div className="flex items-center gap-2 rounded-xl border border-terracotta bg-terracotta-soft px-3 py-2 text-xs text-terracotta">
              <AlertCircle className="h-4 w-4 shrink-0" />
              <span>{formError}</span>
            </div>
          )}

          {formSuccess && (
            <div className="rounded-xl border border-sage bg-sage-soft px-3 py-2 text-xs text-sage">
              {formSuccess}
            </div>
          )}
        </form>
      </section>

      {/* Repository List */}
      <section className="overflow-hidden rounded-2xl border border-subtle bg-elevated shadow-sm">
        <header className="flex items-center justify-between border-b border-subtle bg-surface px-5 py-3">
          <div className="flex items-center gap-3">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-ink">
              Indexed Repositories
            </h3>
            <span className="rounded-full border border-subtle bg-elevated px-2 py-0.5 font-mono text-[11px] text-ink-secondary">
              {repos.length}
            </span>
            {hasActiveJobs && (
              <span className="inline-flex items-center gap-1.5 font-mono text-[11px] text-vector">
                <Loader2 className="h-3 w-3 animate-spin" />
                polling…
              </span>
            )}
          </div>
          <button
            type="button"
            onClick={() => void onRefresh()}
            className="inline-flex items-center gap-1.5 rounded-xl border border-strong bg-canvas px-3 py-1.5 text-xs font-medium text-ink-secondary transition hover:bg-muted hover:text-ink"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
            Refresh
          </button>
        </header>

        {error && (
          <div className="border-b border-terracotta bg-terracotta-soft px-5 py-2.5 text-xs text-terracotta">
            {error}
          </div>
        )}

        {repos.length === 0 ? (
          <div className="px-5 py-12 text-center text-sm text-ink-muted">
            {loading
              ? "Loading repositories…"
              : "No repositories indexed yet. Use the form above to add one."}
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full border-collapse text-left text-xs">
              <thead>
                <tr className="border-b border-subtle bg-surface font-mono text-[11px] uppercase tracking-wider text-ink-muted">
                  <th className="px-5 py-2.5 font-medium">Repository</th>
                  <th className="px-4 py-2.5 font-medium">Source</th>
                  <th className="px-4 py-2.5 font-medium">Status</th>
                  <th className="px-4 py-2.5 text-right font-medium">Files</th>
                  <th className="px-4 py-2.5 text-right font-medium">Chunks</th>
                  <th className="px-4 py-2.5 font-medium">Embeddings</th>
                  <th className="px-5 py-2.5 text-right font-medium">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-subtle">
                {repos.map((repo) => {
                  const statusClass =
                    STATUS_BADGE[repo.status] ??
                    "border-subtle bg-surface text-ink-secondary";
                  const isWorking =
                    repo.status === "pending" || repo.status === "indexing";

                  return (
                    <tr
                      key={repo.id}
                      data-testid={`repo-row-${repo.id}`}
                      className="transition hover:bg-surface"
                    >
                      <td className="px-5 py-3">
                        <div className="font-medium text-ink">{repo.name}</div>
                        <div
                          className="max-w-xs truncate font-mono text-[11px] text-ink-muted"
                          title={repo.source_uri}
                        >
                          {repo.source_uri}
                        </div>
                        {repo.error_message && (
                          <p className="mt-1 max-w-md text-[11px] text-terracotta">
                            {repo.error_message}
                          </p>
                        )}
                      </td>
                      <td className="px-4 py-3">
                        <span className="rounded-lg border border-subtle bg-canvas px-2 py-0.5 font-mono text-[11px] text-ink-secondary">
                          {repo.source_type}
                        </span>
                        {repo.branch && (
                          <span className="ml-1.5 font-mono text-[11px] text-ink-muted">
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
                      <td className="px-4 py-3 text-right font-mono tabular-nums text-ink">
                        {repo.file_count}
                      </td>
                      <td className="px-4 py-3 text-right font-mono tabular-nums text-ink">
                        {repo.chunk_count}
                      </td>
                      <td className="px-4 py-3 font-mono text-[11px] text-ink-secondary">
                        <div>{repo.embedding_model}</div>
                        <div className="text-ink-muted">{repo.embedding_dim}d</div>
                      </td>
                      <td className="px-5 py-3">
                        <div className="flex items-center justify-end gap-2">
                          {repo.status === "ready" && (
                            <button
                              type="button"
                              onClick={() => onSelectForAsk(repo.id)}
                              className="inline-flex items-center gap-1 rounded-lg border border-sage bg-sage-soft px-2.5 py-1 text-[11px] font-medium text-sage transition hover:opacity-85"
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
                                className="rounded-lg bg-terracotta px-2 py-1 text-[11px] font-semibold text-elevated transition hover:opacity-90 disabled:opacity-50"
                              >
                                {deletingId === repo.id ? "…" : "Confirm"}
                              </button>
                              <button
                                type="button"
                                onClick={() => setConfirmDeleteId(null)}
                                className="rounded-lg border border-strong bg-canvas px-2 py-1 text-[11px] text-ink-secondary hover:bg-muted hover:text-ink"
                              >
                                Cancel
                              </button>
                            </div>
                          ) : (
                            <button
                              type="button"
                              aria-label={`Delete ${repo.name}`}
                              onClick={() => setConfirmDeleteId(repo.id)}
                              className="rounded-lg border border-transparent p-1.5 text-ink-muted transition hover:border-terracotta hover:bg-terracotta-soft hover:text-terracotta"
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
