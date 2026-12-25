import type {
  ArchProfile,
  CompatibilityReport,
  DiagnosticsReport,
  DiagnosticsRequest,
  DryRunReport,
  ExportMechaResponse,
  HealthResponse,
  ImportMechaRequest,
  JobRecord,
  MethodSpec,
  ModelInspectionResult,
  PreviewCompareRequest,
  PreviewCompareResult,
  PreviewStatus,
  RecipeDocument,
  ScanModelsResponse,
} from "./types.ts";

export class ApiError extends Error {
  public readonly status: number;
  public readonly detail: unknown;

  constructor(status: number, message: string, detail: unknown = null) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
  }
}

async function parseError(response: Response): Promise<ApiError> {
  let detail: unknown = null;
  let message = `HTTP ${String(response.status)}`;
  try {
    const body: unknown = await response.json();
    if (typeof body === "object" && body !== null && "detail" in body) {
      detail = (body as Record<string, unknown>)["detail"];
      if (typeof detail === "string") {
        message = detail;
      } else if (
        typeof detail === "object" &&
        detail !== null &&
        "errors" in detail &&
        Array.isArray((detail as Record<string, unknown>)["errors"])
      ) {
        const errors = (detail as Record<string, unknown>)["errors"] as unknown[];
        const first = errors.find((item): item is string => typeof item === "string");
        if (first) {
          message = first;
        }
      }
    }
  } catch {
    // Non-JSON error response; fall back to HTTP status message.
  }
  return new ApiError(response.status, message, detail);
}

async function requestJson<T>(
  url: string,
  init?: RequestInit,
): Promise<T> {
  const response = await fetch(url, init);
  if (!response.ok) {
    throw await parseError(response);
  }
  return (await response.json()) as T;
}

export function fetchHealth(signal?: AbortSignal): Promise<HealthResponse> {
  return requestJson<HealthResponse>("/api/health", signal ? { signal } : undefined);
}

export function fetchArchitectures(signal?: AbortSignal): Promise<ArchProfile[]> {
  return requestJson<ArchProfile[]>("/api/architectures", signal ? { signal } : undefined);
}

export function fetchMethods(signal?: AbortSignal): Promise<MethodSpec[]> {
  return requestJson<MethodSpec[]>("/api/methods", signal ? { signal } : undefined);
}

export function fetchModels(signal?: AbortSignal): Promise<ModelInspectionResult[]> {
  return requestJson<ModelInspectionResult[]>("/api/models", signal ? { signal } : undefined);
}

export function scanModels(): Promise<ScanModelsResponse> {
  return requestJson<ScanModelsResponse>("/api/models/scan", { method: "POST" });
}

export function validateRecipe(
  recipe: RecipeDocument,
  signal?: AbortSignal,
): Promise<CompatibilityReport> {
  return requestJson<CompatibilityReport>("/api/recipes/validate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(recipe),
    ...(signal ? { signal } : {}),
  });
}

export function dryRunRecipe(recipe: RecipeDocument): Promise<DryRunReport> {
  return requestJson<DryRunReport>("/api/recipes/dry-run", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(recipe),
  });
}

export function exportRecipeMecha(recipe: RecipeDocument): Promise<ExportMechaResponse> {
  return requestJson<ExportMechaResponse>("/api/recipes/export-mecha", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(recipe),
  });
}

export function importRecipeMecha(payload: ImportMechaRequest): Promise<RecipeDocument> {
  return requestJson<RecipeDocument>("/api/recipes/import-mecha", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function analyzeDiagnostics(payload: DiagnosticsRequest): Promise<DiagnosticsReport> {
  return requestJson<DiagnosticsReport>("/api/diagnostics/analyze", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function submitJob(recipe: RecipeDocument): Promise<JobRecord> {
  return requestJson<JobRecord>("/api/jobs", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(recipe),
  });
}

export function listJobs(signal?: AbortSignal): Promise<JobRecord[]> {
  return requestJson<JobRecord[]>("/api/jobs", signal ? { signal } : undefined);
}

export function getJob(jobId: string): Promise<JobRecord> {
  return requestJson<JobRecord>(`/api/jobs/${encodeURIComponent(jobId)}`);
}

export function cancelJob(jobId: string): Promise<JobRecord> {
  return requestJson<JobRecord>(`/api/jobs/${encodeURIComponent(jobId)}/cancel`, {
    method: "POST",
  });
}

export function buildJobWsUrl(jobId: string): string {
  const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
  return `${protocol}//${window.location.host}/ws/jobs/${encodeURIComponent(jobId)}`;
}

export function fetchPreviewStatus(signal?: AbortSignal): Promise<PreviewStatus> {
  return requestJson<PreviewStatus>("/api/preview/status", signal ? { signal } : undefined);
}

export function comparePreviews(payload: PreviewCompareRequest): Promise<PreviewCompareResult> {
  return requestJson<PreviewCompareResult>("/api/preview/compare", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}
