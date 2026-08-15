import { afterEach, describe, expect, it, vi } from "vitest";

import { ApiClient, ApiError } from "./api";

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("ApiClient", () => {
  it("uses the backend's exact multipart field names", async () => {
    const fetchMock = vi.fn().mockResolvedValue(
      new Response(
        JSON.stringify({
          job_id: "job-1",
          target_duration_s: 120,
          weights: {},
          config: {},
          analysis_revision: 0,
          analysis_request_revision: 0,
          render_request_revision: 0,
          status: "queued",
          progress: 0,
          error: null,
          created_at: "2026-08-12",
          updated_at: "2026-08-12",
          artifacts: {},
          review: null,
        }),
        { status: 201, headers: { "content-type": "application/json" } },
      ),
    );
    vi.stubGlobal("fetch", fetchMock);
    const client = new ApiClient("http://127.0.0.1:8000");
    const source = new File(["source"], "match.mp4", { type: "video/mp4" });
    const reference = new File(["reference"], "cut.mov", { type: "video/quicktime" });

    await client.createJob({
      source,
      reference,
      targetMinutes: 2,
      weights: { multishot: 0.1, smash: 0.5, movement: 0.1, shuttle_speed: 0.1, transition: 0.1, placement: 0.1 },
      analysisConfig: { roi: [0, 0, 1920, 1080] },
    });

    const [url, init] = fetchMock.mock.calls[0] as [string, RequestInit];
    const form = init.body as FormData;
    expect(url).toBe("http://127.0.0.1:8000/api/jobs");
    expect(init.method).toBe("POST");
    expect(form.get("source")).toBe(source);
    expect(form.get("reference")).toBe(reference);
    expect(form.get("target_minutes")).toBe("2");
    expect(JSON.parse(String(form.get("weights")))).toEqual({
      multishot: 0.1,
      smash: 0.5,
      movement: 0.1,
      shuttle_speed: 0.1,
      transition: 0.1,
      placement: 0.1,
    });
    expect(JSON.parse(String(form.get("config")))).toEqual({ roi: [0, 0, 1920, 1080] });
    expect(form.has("analysis_config")).toBe(false);
    expect(new Headers(init.headers).has("content-type")).toBe(false);
  });

  it("parses non-2xx detail without leaking an arbitrary response body", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(
        new Response(JSON.stringify({ detail: "review requires a review_ready job" }), {
          status: 409,
          headers: { "content-type": "application/json" },
        }),
      ),
    );

    const failure = await new ApiClient().renderJob("job-1").catch((error) => error);

    expect(failure).toBeInstanceOf(ApiError);
    expect(failure).toMatchObject({
      status: 409,
      detail: "review requires a review_ready job",
    });
  });

  it("honors an external abort signal", async () => {
    const fetchMock = vi.fn((_url: string, init: RequestInit) => {
      return new Promise((_resolve, reject) => {
        init.signal?.addEventListener("abort", () => reject(init.signal?.reason));
      });
    });
    vi.stubGlobal("fetch", fetchMock);
    const controller = new AbortController();
    const pending = new ApiClient().getJob("job-1", controller.signal);

    controller.abort(new DOMException("stopped", "AbortError"));

    await expect(pending).rejects.toMatchObject({ name: "AbortError" });
  });

  it("distinguishes a synchronous fetch preflight failure from an ambiguous network rejection", async () => {
    const syncFailure = new TypeError("request could not be constructed");
    vi.stubGlobal("fetch", vi.fn(() => { throw syncFailure; }));

    const definite = await new ApiClient().analyzeJob("job-1").catch((error) => error);

    expect(definite).toMatchObject({
      name: "RequestPreflightError",
      cause: syncFailure,
    });

    const asyncFailure = new TypeError("Failed to fetch");
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(asyncFailure));

    const ambiguous = await new ApiClient().analyzeJob("job-1").catch((error) => error);

    expect(ambiguous).toBe(asyncFailure);
    expect(ambiguous).toMatchObject({ name: "TypeError" });
  });

  it("persists the exact real YOLO detector configuration before a reanalysis request", async () => {
    const fetchMock = vi.fn().mockResolvedValue(
      new Response(JSON.stringify({ job_id: "job-1" }), {
        status: 200,
        headers: { "content-type": "application/json" },
      }),
    );
    vi.stubGlobal("fetch", fetchMock);

    await new ApiClient().configurePersonDetector("job-1", {
      provider: "ultralytics",
      model: "yolo11n.pt",
      device: "cpu",
    });

    const [url, init] = fetchMock.mock.calls[0] as [string, RequestInit];
    expect(url).toBe("/api/jobs/job-1/analysis-config");
    expect(init).toMatchObject({
      method: "PUT",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        person_detector: { provider: "ultralytics", model: "yolo11n.pt", device: "cpu" },
      }),
    });
  });

  it("rejects a stale analysis payload and disables response caching", async () => {
    const fetchMock = vi.fn().mockResolvedValue(
      new Response(
        JSON.stringify({
          schema: "badminton-highlight-analysis",
          version: 2,
          complete: true,
          job_id: "job-1",
          analysis_revision: 1,
        }),
        { status: 200, headers: { "content-type": "application/json" } },
      ),
    );
    vi.stubGlobal("fetch", fetchMock);

    await expect(
      new ApiClient().getAnalysis(
        "/api/jobs/job-1/artifacts/analysis?analysis_revision=2",
        2,
      ),
    ).rejects.toThrow("analysis revision mismatch");
    expect(fetchMock.mock.calls[0]?.[1]).toMatchObject({ cache: "no-store" });
  });
});
