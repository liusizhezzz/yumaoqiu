import type {
  AcceptedResponse,
  AnalysisArtifact,
  ApiPort,
  CreateJobInput,
  JobResponse,
  PersonDetectorConfig,
  ReviewPayload,
  SelectionUpdatePayload,
} from "./types";

type ErrorBody = { detail?: unknown };

export class ApiError extends Error {
  readonly status: number;
  readonly detail: string;

  constructor(status: number, detail: string) {
    super(detail);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
  }
}

export class RequestPreflightError extends Error {
  readonly cause: unknown;

  constructor(cause: unknown) {
    super("request failed before fetch returned a promise");
    this.name = "RequestPreflightError";
    this.cause = cause;
  }
}

export class ApiClient implements ApiPort {
  private readonly baseUrl: string;

  constructor(baseUrl = "") {
    this.baseUrl = baseUrl.replace(/\/$/, "");
  }

  listJobs(signal?: AbortSignal): Promise<JobResponse[]> {
    return this.request<JobResponse[]>("/api/jobs", { signal });
  }

  getJob(jobId: string, signal?: AbortSignal): Promise<JobResponse> {
    return this.request<JobResponse>(`/api/jobs/${encodeURIComponent(jobId)}`, { signal });
  }

  createJob(input: CreateJobInput, signal?: AbortSignal): Promise<JobResponse> {
    const form = new FormData();
    form.append("source", input.source);
    if (input.reference) form.append("reference", input.reference);
    form.append("target_minutes", String(input.targetMinutes));
    form.append("weights", JSON.stringify(input.weights));
    form.append("config", JSON.stringify(input.analysisConfig));
    return this.request<JobResponse>("/api/jobs", {
      method: "POST",
      body: form,
      signal,
      timeoutMs: 10 * 60 * 1000,
    });
  }

  configurePersonDetector(
    jobId: string,
    detector: PersonDetectorConfig,
    signal?: AbortSignal,
  ): Promise<JobResponse> {
    return this.request<JobResponse>(
      `/api/jobs/${encodeURIComponent(jobId)}/analysis-config`,
      {
        method: "PUT",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ person_detector: detector }),
        signal,
      },
    );
  }

  analyzeJob(jobId: string, signal?: AbortSignal): Promise<JobResponse> {
    return this.request<JobResponse>(
      `/api/jobs/${encodeURIComponent(jobId)}/analyze`,
      { method: "POST", signal },
    );
  }

  cancelJob(jobId: string, signal?: AbortSignal): Promise<AcceptedResponse> {
    return this.request<AcceptedResponse>(
      `/api/jobs/${encodeURIComponent(jobId)}/cancel`,
      { method: "POST", signal },
    );
  }

  updateSelection(
    jobId: string,
    payload: SelectionUpdatePayload,
    signal?: AbortSignal,
  ): Promise<JobResponse> {
    return this.request<JobResponse>(
      `/api/jobs/${encodeURIComponent(jobId)}/selection`,
      {
        method: "PUT",
        headers: { "content-type": "application/json" },
        body: JSON.stringify(payload),
        signal,
      },
    );
  }

  async getAnalysis(
    artifactPath: string,
    expectedRevision: number,
    signal?: AbortSignal,
  ): Promise<AnalysisArtifact> {
    const result = await this.request<AnalysisArtifact>(artifactPath, {
      cache: "no-store",
      signal,
    });
    if (result.analysis_revision !== expectedRevision) {
      throw new Error("analysis revision mismatch");
    }
    return result;
  }

  saveReview(
    jobId: string,
    payload: ReviewPayload,
    signal?: AbortSignal,
  ): Promise<JobResponse> {
    return this.request<JobResponse>(`/api/jobs/${encodeURIComponent(jobId)}/rallies`, {
      method: "PUT",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(payload),
      signal,
    });
  }

  renderJob(jobId: string, signal?: AbortSignal): Promise<JobResponse> {
    return this.request<JobResponse>(
      `/api/jobs/${encodeURIComponent(jobId)}/render`,
      { method: "POST", signal },
    );
  }

  artifactUrl(path: string): string {
    if (/^https?:\/\//.test(path)) return path;
    return `${this.baseUrl}${path.startsWith("/") ? path : `/${path}`}`;
  }

  private async request<T>(
    path: string,
    options: RequestInit & { timeoutMs?: number } = {},
  ): Promise<T> {
    const { timeoutMs = 30_000, signal: externalSignal, ...init } = options;
    const controller = new AbortController();
    const timeout = window.setTimeout(
      () => controller.abort(new DOMException("request timed out", "TimeoutError")),
      timeoutMs,
    );
    const abortFromExternal = () =>
      controller.abort(externalSignal?.reason ?? new DOMException("aborted", "AbortError"));
    if (externalSignal?.aborted) abortFromExternal();
    else externalSignal?.addEventListener("abort", abortFromExternal, { once: true });

    try {
      let pendingResponse: Promise<Response>;
      try {
        pendingResponse = fetch(this.artifactUrl(path), {
          ...init,
          signal: controller.signal,
        });
      } catch (cause) {
        throw new RequestPreflightError(cause);
      }
      const response = await pendingResponse;
      if (!response.ok) {
        throw new ApiError(response.status, await parseDetail(response));
      }
      return (await response.json()) as T;
    } catch (error) {
      if (controller.signal.reason instanceof DOMException) {
        throw controller.signal.reason;
      }
      throw error;
    } finally {
      window.clearTimeout(timeout);
      externalSignal?.removeEventListener("abort", abortFromExternal);
    }
  }
}

async function parseDetail(response: Response): Promise<string> {
  try {
    const body = (await response.json()) as ErrorBody;
    if (typeof body.detail === "string") return body.detail;
    if (Array.isArray(body.detail)) {
      return body.detail
        .map((item) => {
          if (typeof item === "object" && item !== null && "msg" in item) {
            return String(item.msg);
          }
          return "请求参数无效";
        })
        .join("；");
    }
  } catch {
    // The server may return an empty or non-JSON body. Do not expose it verbatim.
  }
  return `请求失败（${response.status}）`;
}

export const apiClient = new ApiClient();
