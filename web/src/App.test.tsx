import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";

import { App } from "./App";
import { ApiClient, ApiError, RequestPreflightError } from "./api";
import type {
  AnalysisArtifact,
  ApiPort,
  CreateJobInput,
  JobResponse,
  ReviewPayload,
} from "./types";

const comprehensiveWeights = {
  multishot: 0.25,
  smash: 0.2,
  movement: 0.15,
  shuttle_speed: 0.2,
  transition: 0.15,
  placement: 0.05,
};

const baseJob: JobResponse = {
  job_id: "job-1",
  target_duration_s: 120,
  weights: comprehensiveWeights,
  config: {},
  analysis_revision: 1,
  analysis_request_revision: 0,
  render_request_revision: 0,
  status: "review_ready",
  progress: 70,
  error: null,
  created_at: "2026-08-12 09:00:00",
  updated_at: "2026-08-12 09:02:00",
  artifacts: { analysis: "/api/jobs/job-1/artifacts/analysis?analysis_revision=1" },
  review: null,
  source_preview: "/api/jobs/job-1/source",
};

const analysis: AnalysisArtifact = {
  schema: "badminton-highlight-analysis",
  version: 2,
  complete: true,
  job_id: "job-1",
  analysis_revision: 1,
  signal_cache_key: "cache-1",
  cache_hits: 0,
  warnings: [],
  participant_tracks: [
    {
      track_id: "participant-0001",
      observations: [
        { time_s: 30, bounds: [0.15, 0.2, 0.2, 0.55], confidence: 0.9, source: "motion_component" },
      ],
      observation_count: 1,
      continuity: 0.9,
      coverage: 0.7,
      source: "motion_component",
      confidence: 0.85,
    },
  ],
  target_selection: {
    status: "not_requested",
    track_id: null,
    confidence: 1,
    reason: "whole-match analysis requested",
  },
  rallies: [
    {
      rally_id: "r0001",
      start: 12,
      end: 62,
      confidence: 0.91,
      hit_times: [15, 19],
      reasons: ["完整回合"],
    },
    {
      rally_id: "r0002",
      start: 90,
      end: 154,
      confidence: 0.87,
      hit_times: [94, 102],
      reasons: ["多拍"],
    },
    {
      rally_id: "r0003",
      start: 170,
      end: 182,
      confidence: 0.74,
      hit_times: [173],
      reasons: [],
    },
  ],
  features: [],
  scored: [
    {
      rally_id: "r0001",
      duration_s: 50,
      score: 0.92,
      source_start_s: 12,
      type_tags: ["smash"],
      confidence: 0.91,
      warnings: [],
      percentiles: { smash: 0.94 },
    },
    {
      rally_id: "r0002",
      duration_s: 64,
      score: 0.83,
      source_start_s: 90,
      type_tags: ["multishot"],
      confidence: 0.87,
      warnings: [],
      percentiles: { multishot: 0.9 },
    },
  ],
  selection: {
    selection_id: "selection-1",
    rally_ids: ["r0001", "r0002"],
    total_duration_s: 114,
    total_score: 1.75,
    type_diversity: 2,
    reasons: ["完整回合"],
  },
};

const realYoloPersonDetector = {
  available: true,
  provider: "ultralytics",
  model: "yolo11n.pt",
  device: "cpu",
  digest: `sha256:${"a".repeat(64)}`,
};

function createApi(overrides: Partial<ApiPort> = {}): ApiPort {
  return {
    listJobs: vi.fn().mockResolvedValue([]),
    getJob: vi.fn().mockResolvedValue(baseJob),
    createJob: vi.fn().mockResolvedValue({ ...baseJob, status: "queued", artifacts: {} }),
    configurePersonDetector: vi.fn().mockImplementation(
      (_jobId, detector) => Promise.resolve({
        ...baseJob,
        config: { ...baseJob.config, person_detector: detector },
      }),
    ),
    analyzeJob: vi.fn().mockResolvedValue({
      ...baseJob,
      status: "queued",
      progress: 0,
      analysis_request_revision: 1,
    }),
    cancelJob: vi
      .fn()
      .mockResolvedValue({ job_id: "job-1", status: "cancellation_requested" }),
    updateSelection: vi.fn().mockResolvedValue(baseJob),
    getAnalysis: vi.fn().mockResolvedValue(analysis),
    saveReview: vi.fn().mockResolvedValue(baseJob),
    renderJob: vi.fn().mockResolvedValue({
      ...baseJob,
      status: "rendering",
      progress: 75,
      render_request_revision: 1,
    }),
    artifactUrl: vi.fn((path: string) => path),
    ...overrides,
  };
}

async function advanceReconciliationTicks(count: number): Promise<void> {
  for (let tick = 0; tick < count; tick += 1) {
    await act(async () => {
      await vi.advanceTimersByTimeAsync(50);
    });
  }
}

function readOnlyStoredSchedulingIntent(): unknown {
  const [key] = Object.keys(window.sessionStorage);
  return key ? JSON.parse(window.sessionStorage.getItem(key) ?? "null") : null;
}

function readOnlyStoredRenderIntent(): unknown {
  const [key] = Object.keys(window.sessionStorage);
  return key ? JSON.parse(window.sessionStorage.getItem(key) ?? "null") : null;
}

describe("local highlight workspace", () => {
  afterEach(() => {
    vi.useRealTimers();
    window.sessionStorage.clear();
  });

  it("shows loading and then an actionable empty workspace", async () => {
    let resolveJobs!: (jobs: JobResponse[]) => void;
    const api = createApi({
      listJobs: vi.fn(
        () => new Promise<JobResponse[]>((resolve) => (resolveJobs = resolve)),
      ),
    });

    render(<App api={api} />);

    expect(screen.getByRole("status", { name: "正在加载本机任务" })).toBeInTheDocument();
    resolveJobs([]);
    expect(await screen.findByText("上传比赛视频开始分析")).toBeInTheDocument();
    expect(screen.getByLabelText("原始比赛视频")).toBeInTheDocument();
  });

  it("recovers from a safe initial-load error", async () => {
    const listJobs = vi
      .fn()
      .mockRejectedValueOnce(new Error("/Users/private/source.mp4"))
      .mockResolvedValueOnce([]);
    const user = userEvent.setup();
    render(<App api={createApi({ listJobs })} />);

    expect(await screen.findByRole("alert")).toHaveTextContent("无法读取本机任务");
    expect(screen.queryByText("/Users/private/source.mp4")).not.toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "重试加载" }));

    expect(await screen.findByText("上传比赛视频开始分析")).toBeInTheDocument();
  });

  it("submits the real YOLO configuration when creating a two-minute smash-focused job", async () => {
    const created = { ...baseJob, status: "queued" as const, artifacts: {} };
    const analyzing = { ...baseJob, status: "analyzing" as const, progress: 20, artifacts: {} };
    const createJob = vi.fn().mockResolvedValue(created);
    const api = createApi({ createJob, getJob: vi.fn().mockResolvedValue(analyzing) });
    const user = userEvent.setup();
    render(<App api={api} pollIntervalMs={60_000} />);

    const source = new File(["video"], "match.mp4", { type: "video/mp4" });
    await user.upload(screen.getByLabelText("原始比赛视频"), source);
    await user.clear(screen.getByLabelText("目标时长（分钟）"));
    await user.type(screen.getByLabelText("目标时长（分钟）"), "2");
    await user.click(screen.getByRole("button", { name: "暴力杀球" }));
    await user.click(screen.getByLabelText("我已确认 ROI 仅覆盖主场地"));
    await user.click(screen.getByRole("button", { name: "创建分析任务" }));

    expect(await screen.findByText("分析中")).toBeInTheDocument();
    const input = createJob.mock.calls[0][0] as CreateJobInput;
    expect(input.source).toBe(source);
    expect(input.targetMinutes).toBe(2);
    expect(input.weights.smash).toBe(0.5);
    expect(input.weights.placement).toBe(0.05);
    expect(input.analysisConfig).toMatchObject({
      person_detector: { provider: "ultralytics", model: "yolo11n.pt", device: "cpu" },
    });
  });

  it("submits confirmed main-court ROI and target-player mode", async () => {
    const createJob = vi.fn().mockResolvedValue({ ...baseJob, status: "queued", artifacts: {} });
    const user = userEvent.setup();
    render(<App api={createApi({ createJob })} pollIntervalMs={60_000} />);

    await user.upload(
      screen.getByLabelText("原始比赛视频"),
      new File(["video"], "match.mp4", { type: "video/mp4" }),
    );
    await user.clear(screen.getByLabelText("主场地 ROI X"));
    await user.type(screen.getByLabelText("主场地 ROI X"), "120");
    await user.clear(screen.getByLabelText("主场地 ROI 宽度"));
    await user.type(screen.getByLabelText("主场地 ROI 宽度"), "1280");
    await user.click(screen.getByRole("radio", { name: "目标球员" }));
    const video = screen.getByLabelText("原始比赛视频播放器") as HTMLVideoElement;
    Object.defineProperties(video, {
      duration: { configurable: true, value: 120 },
      currentTime: { configurable: true, writable: true, value: 30 },
      videoWidth: { configurable: true, value: 1920 },
      videoHeight: { configurable: true, value: 1080 },
    });
    vi.spyOn(video, "getBoundingClientRect").mockReturnValue({
      x: 0, y: 0, left: 0, top: 0, right: 800, bottom: 600, width: 800, height: 600,
      toJSON: () => ({}),
    });
    await user.click(screen.getByRole("button", { name: "选择目标球员" }));
    fireEvent.click(video, { clientX: 400, clientY: 300 });
    await user.click(screen.getByLabelText("我已确认 ROI 仅覆盖主场地"));
    await user.click(screen.getByRole("button", { name: "创建分析任务" }));

    const input = createJob.mock.calls[0][0] as CreateJobInput;
    expect(input.analysisConfig).toMatchObject({
      roi: [120, 0, 1280, 1080],
      mode: "target_player",
      target_point: { x: 0.5, y: 0.5, time_s: 30 },
      person_detector: { provider: "ultralytics", model: "yolo11n.pt", device: "cpu" },
    });
    expect(JSON.stringify(input.analysisConfig)).not.toContain("motion-track-0");
  });

  it("shows real YOLO status only when the completed analysis reports the matching detector", async () => {
    render(
      <App
        api={createApi({
          listJobs: vi.fn().mockResolvedValue([baseJob]),
          getAnalysis: vi.fn().mockResolvedValue({
            ...analysis,
            models: { person_detector: realYoloPersonDetector },
          }),
        })}
      />,
    );

    expect(await screen.findByText("真实 YOLO · yolo11n.pt · CPU")).toBeInTheDocument();
    expect(screen.getByTestId("person-detector-status")).toHaveAttribute("data-status", "active");
  });

  it("shows unavailable real YOLO status without a success badge", async () => {
    render(
      <App
        api={createApi({
          listJobs: vi.fn().mockResolvedValue([baseJob]),
          getAnalysis: vi.fn().mockResolvedValue({
            ...analysis,
            models: {
              person_detector: { ...realYoloPersonDetector, available: false },
            },
          }),
        })}
      />,
    );

    expect(await screen.findByText("实际预计 01:54")).toBeInTheDocument();
    expect(screen.getByText("真实 YOLO 未生效")).toBeInTheDocument();
    expect(screen.getByTestId("person-detector-status")).toHaveAttribute("data-status", "unavailable");
    expect(screen.queryByText("真实 YOLO · yolo11n.pt · CPU")).not.toBeInTheDocument();
  });

  it.each([
    ["missing model state", undefined],
    ["null digest", { ...realYoloPersonDetector, digest: null }],
    ["empty digest", { ...realYoloPersonDetector, digest: "" }],
    ["malformed digest", { ...realYoloPersonDetector, digest: "sha256:not-a-digest" }],
    ["array digest", { ...realYoloPersonDetector, digest: [realYoloPersonDetector.digest] as unknown as string }],
    ["object digest", { ...realYoloPersonDetector, digest: { value: realYoloPersonDetector.digest } as unknown as string }],
    ["number digest", { ...realYoloPersonDetector, digest: 1 as unknown as string }],
    ["wrong provider", { ...realYoloPersonDetector, provider: "motion_component" }],
    ["wrong model", { ...realYoloPersonDetector, model: "yolo11s.pt" }],
    ["wrong device", { ...realYoloPersonDetector, device: "cuda" }],
  ])("does not show a real YOLO success token for %s", async (_caseName, personDetector) => {
    render(
      <App
        api={createApi({
          listJobs: vi.fn().mockResolvedValue([baseJob]),
          getAnalysis: vi.fn().mockResolvedValue({
            ...analysis,
            ...(personDetector === undefined ? {} : { models: { person_detector: personDetector } }),
          }),
        })}
      />,
    );

    expect(await screen.findByText("实际预计 01:54")).toBeInTheDocument();
    expect(screen.getByText("真实 YOLO 未生效")).toBeInTheDocument();
    expect(screen.queryByText("真实 YOLO · yolo11n.pt · CPU")).not.toBeInTheDocument();
  });

  it("hides a completed real YOLO status before deferred reanalysis and keeps it hidden after rejection", async () => {
    let resolveConfiguration!: (job: JobResponse) => void;
    let rejectAnalyze!: (error: Error) => void;
    const configured = {
      ...baseJob,
      config: {
        person_detector: { provider: "ultralytics", model: "yolo11n.pt", device: "cpu" },
      },
    };
    const configurePersonDetector = vi.fn(
      () => new Promise<JobResponse>((resolve) => { resolveConfiguration = resolve; }),
    );
    const analyzeJob = vi.fn(
      () => new Promise<JobResponse>((_resolve, reject) => { rejectAnalyze = reject; }),
    );
    const user = userEvent.setup();
    render(
      <App
        api={createApi({
          listJobs: vi.fn().mockResolvedValue([baseJob]),
          getAnalysis: vi.fn().mockResolvedValue({
            ...analysis,
            models: { person_detector: realYoloPersonDetector },
          }),
          configurePersonDetector,
          analyzeJob,
        })}
      />,
    );

    expect(await screen.findByText("真实 YOLO · yolo11n.pt · CPU")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "应用分析对象并重新分析" }));
    await waitFor(() => expect(configurePersonDetector).toHaveBeenCalledTimes(1));
    expect(screen.queryByText("真实 YOLO · yolo11n.pt · CPU")).not.toBeInTheDocument();

    await act(async () => { resolveConfiguration(configured); });
    await waitFor(() => expect(analyzeJob).toHaveBeenCalledTimes(1));
    expect(screen.queryByText("真实 YOLO · yolo11n.pt · CPU")).not.toBeInTheDocument();

    await act(async () => { rejectAnalyze(new ApiError(409, "scheduler rejected")); });
    expect(await screen.findByRole("alert")).toHaveTextContent("分析对象已更新，但无法开始重新分析");
    expect(screen.queryByText("真实 YOLO · yolo11n.pt · CPU")).not.toBeInTheDocument();
  });

  it("persists the real YOLO detector before retrying a legacy failed job", async () => {
    const legacyFailed = {
      ...baseJob,
      config: { mode: "whole_match" },
      status: "failed" as const,
      error: "legacy analysis failed",
    };
    const configurePersonDetector = vi.fn().mockResolvedValue({
      ...legacyFailed,
      config: {
        mode: "whole_match",
        person_detector: { provider: "ultralytics", model: "yolo11n.pt", device: "cpu" },
      },
    });
    const analyzeJob = vi.fn().mockResolvedValue({
      ...legacyFailed,
      status: "queued" as const,
      error: null,
      analysis_request_revision: 1,
    });
    const user = userEvent.setup();
    render(
      <App
        api={createApi({
          listJobs: vi.fn().mockResolvedValue([legacyFailed]),
          configurePersonDetector,
          analyzeJob,
        })}
      />,
    );

    await user.click(await screen.findByRole("button", { name: "重试分析" }));
    await waitFor(() => expect(analyzeJob).toHaveBeenCalledTimes(1));
    expect(configurePersonDetector).toHaveBeenCalledWith(
      "job-1",
      { provider: "ultralytics", model: "yolo11n.pt", device: "cpu" },
      expect.any(AbortSignal),
    );
    expect(configurePersonDetector.mock.invocationCallOrder[0]).toBeLessThan(
      analyzeJob.mock.invocationCallOrder[0],
    );
  });

  it("rejects clicks in contain letterbox bars and requires a point for target mode", async () => {
    const createJob = vi.fn();
    const user = userEvent.setup();
    render(<App api={createApi({ createJob })} />);
    await user.upload(
      screen.getByLabelText("原始比赛视频"),
      new File(["video"], "match.mp4", { type: "video/mp4" }),
    );
    await user.click(screen.getByRole("radio", { name: "目标球员" }));
    const video = screen.getByLabelText("原始比赛视频播放器") as HTMLVideoElement;
    Object.defineProperties(video, {
      duration: { configurable: true, value: 120 },
      currentTime: { configurable: true, writable: true, value: 12 },
      videoWidth: { configurable: true, value: 1920 },
      videoHeight: { configurable: true, value: 1080 },
    });
    vi.spyOn(video, "getBoundingClientRect").mockReturnValue({
      x: 0, y: 0, left: 0, top: 0, right: 800, bottom: 800, width: 800, height: 800,
      toJSON: () => ({}),
    });
    await user.click(screen.getByRole("button", { name: "选择目标球员" }));
    fireEvent.click(video, { clientX: 400, clientY: 50 });
    expect(screen.getByRole("alert")).toHaveTextContent("黑边区域");
    await user.click(screen.getByLabelText("我已确认 ROI 仅覆盖主场地"));
    await user.click(screen.getByRole("button", { name: "创建分析任务" }));
    expect(createJob).not.toHaveBeenCalled();
    expect(screen.getByText("请先选择目标球员，再创建分析任务。")).toBeInTheDocument();
  });

  it("restores target point, backend source preview, tracks and review-required state", async () => {
    const restoredJob = {
      ...baseJob,
      config: {
        roi: [0, 0, 1920, 1080],
        mode: "target_player",
        target_point: { x: 0.25, y: 0.5, time_s: 30 },
      },
    };
    const reviewRequired = {
      ...analysis,
      target_selection: {
        status: "review_required" as const,
        track_id: null,
        confidence: 0.2,
        reason: "selected point is ambiguous between participant tracks",
      },
    };
    render(
      <App
        api={createApi({
          listJobs: vi.fn().mockResolvedValue([restoredJob]),
          getAnalysis: vi.fn().mockResolvedValue(reviewRequired),
        })}
      />,
    );

    expect(await screen.findByText("当前结果还不是可靠的个人高光")).toBeInTheDocument();
    expect(screen.getByText(/30\.00 秒/)).toBeInTheDocument();
    expect(screen.getByText(/participant-0001/)).toBeInTheDocument();
    expect(screen.getByLabelText("原始比赛视频播放器")).toHaveAttribute(
      "src",
      "/api/jobs/job-1/source",
    );
    expect(screen.getByRole("button", { name: "重新选择并分析" })).toBeInTheDocument();
  });

  it("updates a review-ready target point then re-analyzes the same job", async () => {
    const targetJob = {
      ...baseJob,
      config: { mode: "target_player", target_point: { x: 0.2, y: 0.4, time_s: 10 } },
    };
    const updateSelection = vi.fn().mockResolvedValue({
      ...targetJob,
      config: { mode: "target_player", target_point: { x: 0.7, y: 0.4, time_s: 25 } },
    });
    const analyzeJob = vi.fn().mockResolvedValue({
      ...targetJob,
      config: { mode: "target_player", target_point: { x: 0.7, y: 0.4, time_s: 25 } },
      status: "queued" as const,
      progress: 0,
      analysis_request_revision: 1,
    });
    const configurePersonDetector = vi.fn().mockResolvedValue({
      ...targetJob,
      config: {
        mode: "target_player",
        target_point: { x: 0.7, y: 0.4, time_s: 25 },
        person_detector: { provider: "ultralytics", model: "yolo11n.pt", device: "cpu" },
      },
    });
    const user = userEvent.setup();
    render(
      <App api={createApi({ listJobs: vi.fn().mockResolvedValue([targetJob]), updateSelection, configurePersonDetector, analyzeJob })} />,
    );
    await screen.findByText("实际预计 01:54");
    const video = screen.getByLabelText("原始比赛视频播放器") as HTMLVideoElement;
    Object.defineProperties(video, {
      duration: { configurable: true, value: 120 }, currentTime: { configurable: true, writable: true, value: 25 },
      videoWidth: { configurable: true, value: 1920 }, videoHeight: { configurable: true, value: 1080 },
    });
    vi.spyOn(video, "getBoundingClientRect").mockReturnValue({
      x: 0, y: 0, left: 0, top: 0, right: 800, bottom: 450, width: 800, height: 450,
      toJSON: () => ({}),
    });
    await user.click(screen.getByRole("button", { name: "重新选择目标" }));
    fireEvent.click(video, { clientX: 560, clientY: 180 });
    await user.click(screen.getByRole("button", { name: "重新选择并分析" }));

    expect(updateSelection).toHaveBeenCalledWith(
      "job-1",
      { mode: "target_player", target_point: { x: 0.7, y: 0.4, time_s: 25 } },
      expect.any(AbortSignal),
    );
    expect(configurePersonDetector).toHaveBeenCalledWith(
      "job-1",
      { provider: "ultralytics", model: "yolo11n.pt", device: "cpu" },
      expect.any(AbortSignal),
    );
    expect(configurePersonDetector.mock.invocationCallOrder[0]).toBeLessThan(
      analyzeJob.mock.invocationCallOrder[0],
    );
    expect(analyzeJob).toHaveBeenCalledWith("job-1", expect.any(AbortSignal));
  });

  it("switches a review-ready target job back to whole-match analysis", async () => {
    const targetJob = {
      ...baseJob,
      config: { mode: "target_player", target_point: { x: 0.2, y: 0.4, time_s: 10 } },
    };
    const updateSelection = vi.fn().mockResolvedValue({
      ...targetJob,
      config: { mode: "whole_match" },
    });
    const analyzeJob = vi.fn().mockResolvedValue({
      ...targetJob,
      config: { mode: "whole_match" },
      status: "queued" as const,
      progress: 0,
      analysis_request_revision: 1,
    });
    const user = userEvent.setup();
    render(
      <App api={createApi({ listJobs: vi.fn().mockResolvedValue([targetJob]), updateSelection, analyzeJob })} />,
    );
    await screen.findByText("实际预计 01:54");

    await user.click(screen.getByRole("radio", { name: "全场比赛" }));
    await user.click(screen.getByRole("button", { name: "应用分析对象并重新分析" }));

    expect(updateSelection).toHaveBeenCalledWith(
      "job-1",
      { mode: "whole_match" },
      expect.any(AbortSignal),
    );
    expect(analyzeJob).toHaveBeenCalledWith("job-1", expect.any(AbortSignal));
  });

  it("keeps the completed review when selection-update scheduling rejects", async () => {
    const restored = {
      ...baseJob,
      review: [{ start: 12.35, end: 62 }],
    };
    const updated = {
      ...restored,
      config: { mode: "whole_match" },
      updated_at: "2026-08-12 09:03:00",
    };
    let rejectAnalyze!: (error: Error) => void;
    const analyzeJob = vi.fn(
      () => new Promise<never>((_resolve, reject) => { rejectAnalyze = reject; }),
    );
    const getAnalysis = vi
      .fn()
      .mockResolvedValueOnce(analysis)
      .mockImplementationOnce(() => new Promise<AnalysisArtifact>(() => undefined));
    const user = userEvent.setup();
    render(
      <App
        api={createApi({
          listJobs: vi.fn().mockResolvedValue([restored]),
          getAnalysis,
          updateSelection: vi.fn().mockResolvedValue(updated),
          analyzeJob,
        })}
      />,
    );

    expect(await screen.findByLabelText("回合 r0001 开始时间")).toHaveValue(12.35);
    expect(screen.getByText("participant-0001")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "开始渲染" })).toBeEnabled();

    await user.click(screen.getByRole("button", { name: "应用分析对象并重新分析" }));
    await waitFor(() => expect(analyzeJob).toHaveBeenCalledTimes(1));
    expect(getAnalysis).toHaveBeenCalledTimes(1);
    expect(screen.getByLabelText("回合 r0001 开始时间")).toHaveValue(12.35);
    expect(screen.getByText("participant-0001")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "开始渲染" })).toBeDisabled();

    await act(async () => { rejectAnalyze(new ApiError(409, "scheduler rejected")); });

    expect(screen.getByLabelText("回合 r0001 开始时间")).toHaveValue(12.35);
    expect(screen.getByRole("checkbox", { name: "选择回合 r0002" })).not.toBeChecked();
    expect(screen.getByText("participant-0001")).toBeInTheDocument();
    await waitFor(() => {
      expect(screen.getByRole("button", { name: "开始渲染" })).toBeEnabled();
    });
    expect(getAnalysis).toHaveBeenCalledTimes(1);
    expect(await screen.findByRole("alert")).toHaveTextContent(
      "分析对象已更新，但无法开始重新分析。请刷新任务状态后重试。",
    );
  });

  it("switches review-required with a cleared point back to whole-match analysis", async () => {
    const targetJob = {
      ...baseJob,
      config: { mode: "target_player", target_point: { x: 0.2, y: 0.4, time_s: 10 } },
    };
    const reviewRequired = {
      ...analysis,
      target_selection: {
        status: "review_required" as const,
        track_id: null,
        confidence: 0.2,
        reason: "selected point is ambiguous between participant tracks",
      },
    };
    const updateSelection = vi.fn().mockResolvedValue({
      ...targetJob,
      config: { mode: "whole_match" },
    });
    const analyzeJob = vi.fn().mockResolvedValue({
      ...targetJob,
      config: { mode: "whole_match" },
      status: "queued" as const,
      progress: 0,
      analysis_request_revision: 1,
    });
    const user = userEvent.setup();
    render(
      <App
        api={createApi({
          listJobs: vi.fn().mockResolvedValue([targetJob]),
          getAnalysis: vi.fn().mockResolvedValue(reviewRequired),
          updateSelection,
          analyzeJob,
        })}
      />,
    );

    expect(await screen.findByText("当前结果还不是可靠的个人高光")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "清除选择" }));
    await user.click(screen.getByRole("radio", { name: "全场比赛" }));
    await user.click(screen.getByRole("button", { name: "应用分析对象并重新分析" }));

    expect(updateSelection).toHaveBeenCalledWith(
      "job-1",
      { mode: "whole_match" },
      expect.any(AbortSignal),
    );
    expect(analyzeJob).toHaveBeenCalledWith("job-1", expect.any(AbortSignal));
  });

  it("rejects a stale analysis artifact after polling observes a newer revision", async () => {
    const failed = {
      ...baseJob,
      status: "failed" as const,
      progress: 40,
      error: "analysis failed",
    };
    const completed = {
      ...baseJob,
      analysis_revision: 2,
      artifacts: {
        analysis: "/api/jobs/job-1/artifacts/analysis?analysis_revision=2",
      },
    };
    const stale = {
      ...analysis,
      analysis_revision: 1,
      selection: { ...analysis.selection, selection_id: "stale-selection", rally_ids: ["r0003"] },
    };
    const user = userEvent.setup();
    render(
      <App
        api={createApi({
          listJobs: vi.fn().mockResolvedValue([failed]),
          getJob: vi.fn().mockResolvedValue(completed),
          getAnalysis: vi.fn().mockResolvedValue(stale),
        })}
        pollIntervalMs={5}
      />,
    );

    await user.click(await screen.findByRole("button", { name: "重试分析" }));

    expect(await screen.findByRole("alert")).toHaveTextContent("无法加载分析结果");
    expect(screen.queryByText("实际预计 00:12")).not.toBeInTheDocument();
  });

  it("clears a rendered prior revision before loading and rejecting a stale replacement", async () => {
    const completed = {
      ...baseJob,
      analysis_revision: 2,
      artifacts: {
        analysis: "/api/jobs/job-1/artifacts/analysis?analysis_revision=2",
      },
    };
    const stale = {
      ...analysis,
      analysis_revision: 1,
      selection: { ...analysis.selection, selection_id: "stale-selection", rally_ids: ["r0003"] },
    };
    let resolveJob!: (job: JobResponse) => void;
    let resolveStale!: (artifact: AnalysisArtifact) => void;
    const getJob = vi.fn(
      () => new Promise<JobResponse>((resolve) => { resolveJob = resolve; }),
    );
    const getAnalysis = vi
      .fn()
      .mockResolvedValueOnce(analysis)
      .mockImplementationOnce(
        () => new Promise<AnalysisArtifact>((resolve) => { resolveStale = resolve; }),
      );
    const user = userEvent.setup();
    render(
      <App
        api={createApi({
          listJobs: vi.fn().mockResolvedValue([baseJob]),
          getJob,
          getAnalysis,
        })}
        pollIntervalMs={5}
      />,
    );

    expect(await screen.findByRole("checkbox", { name: "选择回合 r0001" })).toBeChecked();
    expect(screen.getByText("participant-0001")).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "应用分析对象并重新分析" }));

    expect(await screen.findByRole("button", { name: "取消任务" })).toBeInTheDocument();
    expect(screen.queryByRole("checkbox", { name: "选择回合 r0001" })).not.toBeInTheDocument();
    expect(screen.queryByText("participant-0001")).not.toBeInTheDocument();

    await act(async () => { resolveJob(completed); });
    await waitFor(() => expect(getAnalysis).toHaveBeenCalledTimes(2));
    await act(async () => { resolveStale(stale); });

    expect(await screen.findByRole("alert")).toHaveTextContent("无法加载分析结果");
    expect(screen.queryByRole("checkbox", { name: "选择回合 r0001" })).not.toBeInTheDocument();
    expect(screen.queryByText("participant-0001")).not.toBeInTheDocument();
    expect(
      screen.getByRole("button", { name: "应用分析对象并重新分析" }),
    ).toBeEnabled();
  });

  it("rejects a stale analysis artifact while restoring the latest job", async () => {
    const restored = {
      ...baseJob,
      analysis_revision: 2,
      artifacts: {
        analysis: "/api/jobs/job-1/artifacts/analysis?analysis_revision=2",
      },
    };
    const stale = {
      ...analysis,
      analysis_revision: 1,
      selection: { ...analysis.selection, selection_id: "stale-selection", rally_ids: ["r0003"] },
    };

    render(
      <App
        api={createApi({
          listJobs: vi.fn().mockResolvedValue([restored]),
          getAnalysis: vi.fn().mockResolvedValue(stale),
        })}
      />,
    );

    expect(await screen.findByRole("alert")).toHaveTextContent("无法加载分析结果");
    expect(screen.queryByText("实际预计 00:12")).not.toBeInTheDocument();
  });

  it("positions the marker inside the real contain content rectangle", async () => {
    const user = userEvent.setup();
    render(<App api={createApi()} />);
    await user.upload(
      screen.getByLabelText("原始比赛视频"),
      new File(["video"], "portrait.mp4", { type: "video/mp4" }),
    );
    await user.click(screen.getByRole("radio", { name: "目标球员" }));
    const video = screen.getByLabelText("原始比赛视频播放器") as HTMLVideoElement;
    Object.defineProperties(video, {
      currentTime: { configurable: true, writable: true, value: 15 },
      videoWidth: { configurable: true, value: 1000 },
      videoHeight: { configurable: true, value: 1000 },
    });
    vi.spyOn(video, "getBoundingClientRect").mockReturnValue({
      x: 0, y: 0, left: 0, top: 0, right: 800, bottom: 450, width: 800, height: 450,
      toJSON: () => ({}),
    });
    await user.click(screen.getByRole("button", { name: "选择目标球员" }));
    fireEvent.click(video, { clientX: 287.5, clientY: 225 });
    fireEvent.loadedMetadata(video);

    const marker = screen.getByLabelText("目标选择点，15.00 秒");
    expect(marker).toHaveStyle({ left: "287.5px", top: "225px" });
  });

  it("clears an old target point when the uploaded source changes", async () => {
    const user = userEvent.setup();
    render(<App api={createApi()} />);
    const input = screen.getByLabelText("原始比赛视频");
    await user.upload(input, new File(["one"], "first.mp4", { type: "video/mp4" }));
    await user.click(screen.getByRole("radio", { name: "目标球员" }));
    const video = screen.getByLabelText("原始比赛视频播放器") as HTMLVideoElement;
    Object.defineProperties(video, {
      currentTime: { configurable: true, writable: true, value: 15 },
      videoWidth: { configurable: true, value: 1920 },
      videoHeight: { configurable: true, value: 1080 },
    });
    vi.spyOn(video, "getBoundingClientRect").mockReturnValue({
      x: 0, y: 0, left: 0, top: 0, right: 800, bottom: 450, width: 800, height: 450,
      toJSON: () => ({}),
    });
    await user.click(screen.getByRole("button", { name: "选择目标球员" }));
    fireEvent.click(video, { clientX: 400, clientY: 225 });
    expect(screen.getByLabelText("目标选择点，15.00 秒")).toBeInTheDocument();

    await user.upload(input, new File(["two"], "second.mp4", { type: "video/mp4" }));

    expect(screen.queryByLabelText("目标选择点，15.00 秒")).not.toBeInTheDocument();
    expect(screen.getByText("先定位代表帧，再点击画面中的目标球员。")).toBeInTheDocument();
  });

  it("cleans up job polling on unmount", async () => {
    vi.useFakeTimers();
    const analyzing = { ...baseJob, status: "analyzing" as const, progress: 20, artifacts: {} };
    const getJob = vi.fn().mockResolvedValue(analyzing);
    const api = createApi({
      listJobs: vi.fn().mockResolvedValue([analyzing]),
      getJob,
    });

    const view = render(<App api={api} pollIntervalMs={1000} />);
    await act(async () => {
      await Promise.resolve();
      await Promise.resolve();
    });
    const callsAtUnmount = getJob.mock.calls.length;
    expect(callsAtUnmount).toBeGreaterThan(0);
    view.unmount();

    await act(async () => {
      await vi.advanceTimersByTimeAsync(5000);
    });
    expect(getJob).toHaveBeenCalledTimes(callsAtUnmount);
  });

  it("restores a review-ready job and computes selected complete intervals", async () => {
    render(
      <App
        api={createApi({ listJobs: vi.fn().mockResolvedValue([baseJob]) })}
        pollIntervalMs={60_000}
      />,
    );

    expect(await screen.findByText("实际预计 01:54")).toBeInTheDocument();
    expect(screen.getByRole("checkbox", { name: "选择回合 r0001" })).toBeChecked();
    expect(screen.getByRole("checkbox", { name: "选择回合 r0003" })).not.toBeChecked();
    expect(screen.getByLabelText("回合 r0001 开始时间")).toHaveValue(12);
    expect(screen.getByLabelText("回合 r0001 结束时间")).toHaveValue(62);
  });

  it("shows guidance instead of a loading state when analysis has no candidates", async () => {
    const emptyAnalysis: AnalysisArtifact = {
      ...analysis,
      rallies: [],
      scored: [],
      selection: {
        ...analysis.selection,
        rally_ids: [],
        total_duration_s: 0,
        total_score: 0,
        type_diversity: 0,
      },
    };
    render(
      <App
        api={createApi({
          listJobs: vi.fn().mockResolvedValue([baseJob]),
          getAnalysis: vi.fn().mockResolvedValue(emptyAnalysis),
        })}
      />,
    );

    expect(await screen.findByText("未检测到可复核回合")).toBeInTheDocument();
    expect(screen.getByText(/调整 ROI 或重试分析/)).toBeInTheDocument();
    expect(screen.queryByText("正在读取分析结果")).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "开始渲染" })).not.toBeInTheDocument();
  });

  it("restores persisted review intervals over artifact defaults after refresh", async () => {
    const restored = {
      ...baseJob,
      review: [
        { start: 12.35, end: 62 },
        { start: 200, end: 215 },
      ],
    };
    render(
      <App api={createApi({ listJobs: vi.fn().mockResolvedValue([restored]) })} />,
    );

    expect(await screen.findByText("实际预计 01:05")).toBeInTheDocument();
    expect(screen.getByLabelText("回合 r0001 开始时间")).toHaveValue(12.35);
    expect(screen.getByRole("checkbox", { name: "选择回合 r0001" })).toBeChecked();
    expect(screen.getByRole("checkbox", { name: "选择回合 r0002" })).not.toBeChecked();
    expect(screen.getByLabelText("回合 persisted-review-0001 开始时间")).toHaveValue(200);
    expect(
      screen.getByRole("checkbox", { name: "选择回合 persisted-review-0001" }),
    ).toBeChecked();
    expect(screen.getByRole("button", { name: "开始渲染" })).toBeEnabled();
  });

  it("assigns unique persisted review ids when artifact ids use the same prefix", async () => {
    const collidingAnalysis: AnalysisArtifact = {
      ...analysis,
      rallies: [
        ...analysis.rallies,
        {
          rally_id: "persisted-review-0001",
          start: 230,
          end: 240,
          confidence: 0.5,
          hit_times: [],
          reasons: [],
        },
      ],
    };
    const restored = {
      ...baseJob,
      review: [{ start: 200, end: 215 }],
    };
    render(
      <App
        api={createApi({
          listJobs: vi.fn().mockResolvedValue([restored]),
          getAnalysis: vi.fn().mockResolvedValue(collidingAnalysis),
        })}
      />,
    );

    expect(
      await screen.findByRole("checkbox", { name: "选择回合 persisted-review-0002" }),
    ).toBeChecked();
    expect(
      screen.getByRole("checkbox", { name: "选择回合 persisted-review-0001" }),
    ).not.toBeChecked();
    expect(
      screen.getAllByRole("checkbox", { name: /选择回合 persisted-review-000[12]/ }),
    ).toHaveLength(2);
  });

  it("edits a boundary and saves every selected full interval once", async () => {
    const saveReview = vi.fn().mockResolvedValue(baseJob);
    const api = createApi({
      listJobs: vi.fn().mockResolvedValue([baseJob]),
      saveReview,
    });
    const user = userEvent.setup();
    render(<App api={api} pollIntervalMs={60_000} />);

    expect(await screen.findByText("实际预计 01:54")).toBeInTheDocument();
    await user.clear(screen.getByLabelText("回合 r0001 开始时间"));
    await user.type(screen.getByLabelText("回合 r0001 开始时间"), "12.35");
    await user.click(screen.getByRole("button", { name: "保存复核" }));

    expect(await screen.findByText("复核已保存")).toBeInTheDocument();
    const payload = saveReview.mock.calls[0][1] as ReviewPayload;
    expect(payload.rallies).toEqual([
      { start: 12.35, end: 62 },
      { start: 90, end: 154 },
    ]);
    expect(payload.target_minutes).toBe(2);
    expect(payload.weights).toEqual(comprehensiveWeights);
  });

  it("preserves edited review state when saving advances only the job timestamp", async () => {
    const updated = {
      ...baseJob,
      updated_at: "2026-08-12 09:03:00",
      review: [
        { start: 12.35, end: 62 },
        { start: 90, end: 154 },
      ],
    };
    const getAnalysis = vi.fn().mockResolvedValue(analysis);
    const user = userEvent.setup();
    render(
      <App
        api={createApi({
          listJobs: vi.fn().mockResolvedValue([baseJob]),
          getAnalysis,
          saveReview: vi.fn().mockResolvedValue(updated),
        })}
        pollIntervalMs={60_000}
      />,
    );

    await screen.findByText("实际预计 01:54");
    const start = screen.getByLabelText("回合 r0001 开始时间");
    await user.clear(start);
    await user.type(start, "12.35");
    await user.click(screen.getByRole("button", { name: "保存复核" }));

    expect(await screen.findByText("复核已保存")).toBeInTheDocument();
    await waitFor(() => expect(getAnalysis).toHaveBeenCalledTimes(1));
    expect(start).toHaveValue(12.35);
    expect(screen.getByRole("checkbox", { name: "选择回合 r0001" })).toBeChecked();
    expect(screen.getByRole("button", { name: "开始渲染" })).toBeEnabled();
  });

  it("aborts a pending action when the workspace unmounts", async () => {
    let resolveSave!: (job: JobResponse) => void;
    let actionSignal: AbortSignal | undefined;
    const saveReview = vi.fn(
      (_jobId: string, _payload: ReviewPayload, signal?: AbortSignal) => {
        actionSignal = signal;
        return new Promise<JobResponse>((resolve) => {
          resolveSave = resolve;
        });
      },
    );
    const consoleError = vi.spyOn(console, "error").mockImplementation(() => undefined);
    const user = userEvent.setup();
    const view = render(
      <App
        api={createApi({
          listJobs: vi.fn().mockResolvedValue([baseJob]),
          saveReview,
        })}
      />,
    );

    await screen.findByText("实际预计 01:54");
    await user.click(screen.getByRole("button", { name: "保存复核" }));
    expect(actionSignal).toBeDefined();
    expect(actionSignal?.aborted).toBe(false);

    view.unmount();
    expect(actionSignal?.aborted).toBe(true);
    await act(async () => {
      resolveSave(baseJob);
      await Promise.resolve();
    });
    expect(consoleError).not.toHaveBeenCalled();
    consoleError.mockRestore();
  });

  it("reanalyzes changed presets without creating or uploading another job", async () => {
    const createJob = vi.fn();
    const saveReview = vi.fn().mockResolvedValue({
      ...baseJob,
      weights: { ...comprehensiveWeights, multishot: 0.45 },
    });
    const analyzeJob = vi.fn().mockResolvedValue({
      ...baseJob,
      weights: { ...comprehensiveWeights, multishot: 0.45 },
      status: "queued" as const,
      progress: 0,
      analysis_request_revision: 1,
    });
    const configurePersonDetector = vi.fn().mockResolvedValue({
      ...baseJob,
      weights: { ...comprehensiveWeights, multishot: 0.45 },
      config: {
        person_detector: { provider: "ultralytics", model: "yolo11n.pt", device: "cpu" },
      },
    });
    const api = createApi({
      listJobs: vi.fn().mockResolvedValue([baseJob]),
      createJob,
      saveReview,
      configurePersonDetector,
      analyzeJob,
    });
    const user = userEvent.setup();
    render(<App api={api} pollIntervalMs={60_000} />);

    await screen.findByText("实际预计 01:54");
    await user.click(screen.getByRole("button", { name: "多拍" }));
    expect(screen.getByLabelText("多拍权重")).toHaveValue("0.45");
    await user.click(screen.getByRole("button", { name: "保存复核" }));

    await waitFor(() => expect(analyzeJob).toHaveBeenCalledWith("job-1", expect.anything()));
    expect(configurePersonDetector).toHaveBeenCalledWith(
      "job-1",
      { provider: "ultralytics", model: "yolo11n.pt", device: "cpu" },
      expect.any(AbortSignal),
    );
    expect(configurePersonDetector.mock.invocationCallOrder[0]).toBeLessThan(
      analyzeJob.mock.invocationCallOrder[0],
    );
    expect(saveReview).toHaveBeenCalledTimes(1);
    expect(createJob).not.toHaveBeenCalled();
  });

  it("adopts a reweighted selection instead of restoring the old persisted selection", async () => {
    const restored = {
      ...baseJob,
      review: [{ start: 12.35, end: 62 }],
    };
    const analyzing = {
      ...restored,
      status: "analyzing" as const,
      progress: 45,
      analysis_request_revision: 1,
    };
    const completed = {
      ...restored,
      weights: { ...comprehensiveWeights, multishot: 0.45 },
      analysis_revision: 2,
      analysis_request_revision: 1,
      updated_at: "2026-08-12 09:04:00",
    };
    const reweighted: AnalysisArtifact = {
      ...analysis,
      analysis_revision: 2,
      selection: {
        ...analysis.selection,
        selection_id: "selection-reweighted",
        rally_ids: ["r0003"],
        total_duration_s: 12,
      },
    };
    const getAnalysis = vi.fn().mockResolvedValueOnce(analysis).mockResolvedValueOnce(reweighted);
    const getJob = vi.fn().mockResolvedValueOnce(analyzing).mockResolvedValueOnce(completed);
    const saveReview = vi.fn().mockResolvedValue({
      ...completed,
      analysis_revision: restored.analysis_revision,
      analysis_request_revision: restored.analysis_request_revision,
      status: "review_ready" as const,
    });
    const user = userEvent.setup();
    render(
      <App
        api={createApi({
          listJobs: vi.fn().mockResolvedValue([restored]),
          getAnalysis,
          getJob,
          saveReview,
        })}
        pollIntervalMs={5}
      />,
    );

    expect(await screen.findByLabelText("回合 r0001 开始时间")).toHaveValue(12.35);
    await user.click(screen.getByRole("button", { name: "多拍" }));
    await user.click(screen.getByRole("button", { name: "保存复核" }));

    await waitFor(() => expect(getAnalysis).toHaveBeenCalledTimes(2));
    expect(screen.getByRole("checkbox", { name: "选择回合 r0001" })).not.toBeChecked();
    expect(screen.getByRole("checkbox", { name: "选择回合 r0003" })).toBeChecked();
    expect(screen.getByText("实际预计 00:12")).toBeInTheDocument();
  });

  it("keeps the persisted completed review renderable when changed-parameter scheduling rejects", async () => {
    const restored = {
      ...baseJob,
      review: [{ start: 12.35, end: 62 }],
    };
    const updated = {
      ...restored,
      review: [{ start: 12.35, end: 62 }],
      weights: { ...comprehensiveWeights, multishot: 0.45 },
      updated_at: "2026-08-12 09:03:00",
    };
    const reviewed = {
      ...updated,
      updated_at: "2026-08-12 09:04:00",
    };
    const completed = {
      ...reviewed,
      analysis_revision: 2,
      artifacts: {
        analysis: "/api/jobs/job-1/artifacts/analysis?analysis_revision=2",
      },
      updated_at: "2026-08-12 09:05:00",
    };
    const replacement: AnalysisArtifact = {
      ...analysis,
      analysis_revision: 2,
      selection: {
        ...analysis.selection,
        selection_id: "selection-after-rejected-schedule",
        rally_ids: ["r0002"],
        total_duration_s: 64,
      },
    };
    let rejectAnalyze!: (error: Error) => void;
    const analyzeJob = vi
      .fn()
      .mockImplementationOnce(
        () => new Promise<never>((_resolve, reject) => { rejectAnalyze = reject; }),
      )
      .mockResolvedValueOnce({
        ...reviewed,
        status: "queued",
        progress: 0,
        analysis_request_revision: 1,
      });
    const getAnalysis = vi
      .fn()
      .mockResolvedValueOnce(analysis)
      .mockResolvedValueOnce(replacement);
    const saveReview = vi.fn().mockResolvedValueOnce(updated).mockResolvedValueOnce(reviewed);
    const user = userEvent.setup();
    render(
      <App
        api={createApi({
          listJobs: vi.fn().mockResolvedValue([restored]),
          getJob: vi.fn().mockResolvedValue(completed),
          getAnalysis,
          saveReview,
          updateSelection: vi.fn().mockResolvedValue(reviewed),
          analyzeJob,
        })}
        pollIntervalMs={5}
      />,
    );

    expect(await screen.findByLabelText("回合 r0001 开始时间")).toHaveValue(12.35);
    await user.click(screen.getByRole("button", { name: "多拍" }));
    await user.click(screen.getByRole("button", { name: "保存复核" }));
    await waitFor(() => expect(analyzeJob).toHaveBeenCalledTimes(1));
    expect(saveReview).toHaveBeenCalledWith(
      "job-1",
      expect.objectContaining({
        selection_override: [{ start: 12.35, end: 62 }],
        boundary_edits: [],
        target_minutes: 2,
        weights: {
          multishot: 0.45,
          smash: 0.1,
          movement: 0.15,
          shuttle_speed: 0.1,
          transition: 0.15,
          placement: 0.05,
        },
      }),
      expect.any(AbortSignal),
    );
    expect(getAnalysis).toHaveBeenCalledTimes(1);
    expect(screen.getByLabelText("回合 r0001 开始时间")).toHaveValue(12.35);
    expect(screen.getByText("participant-0001")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "开始渲染" })).toBeDisabled();

    await act(async () => {
      await Promise.resolve();
      rejectAnalyze(new ApiError(409, "scheduler rejected"));
    });

    expect(screen.getByLabelText("回合 r0001 开始时间")).toHaveValue(12.35);
    expect(screen.getByRole("checkbox", { name: "选择回合 r0002" })).not.toBeChecked();
    expect(screen.getByText("实际预计 00:50")).toBeInTheDocument();
    expect(screen.getByText("participant-0001")).toBeInTheDocument();
    await waitFor(() => {
      expect(screen.getByRole("button", { name: "开始渲染" })).toBeEnabled();
    });
    expect(getAnalysis).toHaveBeenCalledTimes(1);
    expect(await screen.findByRole("alert")).toHaveTextContent(
      "复核已保存，但无法开始重新分析。请刷新任务状态后重试。",
    );

    await user.click(screen.getByRole("button", { name: "应用分析对象并重新分析" }));

    await waitFor(() => expect(getAnalysis).toHaveBeenCalledTimes(2));
    expect(screen.getByLabelText("回合 r0001 开始时间")).toHaveValue(12.35);
    expect(screen.getByRole("checkbox", { name: "选择回合 r0001" })).toBeChecked();
    expect(screen.getByRole("checkbox", { name: "选择回合 r0002" })).not.toBeChecked();
  });

  it("does not let a competing render abort changed-parameter scheduling", async () => {
    const restored = {
      ...baseJob,
      review: [{ start: 12.35, end: 62 }],
    };
    const updated = {
      ...restored,
      review: [{ start: 12.35, end: 62 }],
      weights: {
        multishot: 0.45,
        smash: 0.1,
        movement: 0.15,
        shuttle_speed: 0.1,
        transition: 0.15,
        placement: 0.05,
      },
    };
    let scheduleSignal: AbortSignal | undefined;
    let rejectSchedule!: (error: Error) => void;
    const analyzeJob = vi.fn((_jobId: string, signal?: AbortSignal) => {
      scheduleSignal = signal;
      return new Promise<JobResponse>((_resolve, reject) => {
        rejectSchedule = reject;
      });
    });
    const renderJob = vi.fn();
    const user = userEvent.setup();
    render(
      <App
        api={createApi({
          listJobs: vi.fn().mockResolvedValue([restored]),
          saveReview: vi.fn().mockResolvedValue(updated),
          analyzeJob,
          renderJob,
        })}
        pollIntervalMs={5}
      />,
    );

    await screen.findByLabelText("回合 r0001 开始时间");
    await user.click(screen.getByRole("button", { name: "多拍" }));
    await user.click(screen.getByRole("button", { name: "保存复核" }));
    await waitFor(() => expect(analyzeJob).toHaveBeenCalledTimes(1));

    const renderButton = screen.getByRole("button", { name: "开始渲染" });
    expect(renderButton).toBeDisabled();
    expect(screen.getByRole("button", { name: "保存复核" })).toBeDisabled();
    expect(scheduleSignal?.aborted).toBe(false);
    await user.click(renderButton);
    expect(renderJob).not.toHaveBeenCalled();
    expect(scheduleSignal?.aborted).toBe(false);

    await act(async () => rejectSchedule(new ApiError(409, "scheduler rejected")));
  });

  it("reconciles a timed-out accepted schedule by request revision without reposting", async () => {
    const failed = {
      ...baseJob,
      status: "failed" as const,
      progress: 40,
      error: "analysis failed",
      analysis_request_revision: 4,
    };
    const completed = {
      ...baseJob,
      analysis_revision: 2,
      analysis_request_revision: 5,
      artifacts: {
        analysis: "/api/jobs/job-1/artifacts/analysis?analysis_revision=2",
      },
    };
    const replacement: AnalysisArtifact = {
      ...analysis,
      analysis_revision: 2,
      selection: {
        ...analysis.selection,
        selection_id: "selection-after-timeout",
        rally_ids: ["r0003"],
        total_duration_s: 12,
      },
    };
    const analyzeJob = vi.fn().mockRejectedValue(
      new DOMException("request timed out", "TimeoutError"),
    );
    const getJob = vi
      .fn()
      .mockResolvedValueOnce(failed)
      .mockResolvedValueOnce(completed);
    const getAnalysis = vi.fn().mockResolvedValue(replacement);
    const user = userEvent.setup();
    render(
      <App
        api={createApi({
          listJobs: vi.fn().mockResolvedValue([failed]),
          analyzeJob,
          getJob,
          getAnalysis,
        })}
        pollIntervalMs={5}
      />,
    );

    await user.click(await screen.findByRole("button", { name: "重试分析" }));
    await waitFor(() => expect(analyzeJob).toHaveBeenCalledTimes(1));

    expect(await screen.findByText("实际预计 00:12")).toBeInTheDocument();
    expect(screen.getByRole("checkbox", { name: "选择回合 r0003" })).toBeChecked();
    expect(analyzeJob).toHaveBeenCalledTimes(1);
    expect(getJob).toHaveBeenCalledTimes(2);
    expect(getAnalysis).toHaveBeenCalledWith(
      completed.artifacts.analysis,
      2,
      expect.any(AbortSignal),
    );
    expect(window.sessionStorage.length).toBe(0);
  });

  it("reconciles a network-lost accepted schedule by request revision without reposting", async () => {
    const failed = {
      ...baseJob,
      status: "failed" as const,
      progress: 40,
      error: "analysis failed",
      analysis_request_revision: 8,
    };
    const accepted = {
      ...failed,
      status: "analyzing" as const,
      progress: 25,
      error: null,
      analysis_request_revision: 9,
    };
    const wrongJob = {
      ...accepted,
      job_id: "job-other",
      analysis_request_revision: 99,
    };
    const completed = {
      ...baseJob,
      analysis_revision: 2,
      analysis_request_revision: 9,
      artifacts: {
        analysis: "/api/jobs/job-1/artifacts/analysis?analysis_revision=2",
      },
    };
    const replacement: AnalysisArtifact = {
      ...analysis,
      analysis_revision: 2,
      selection: {
        ...analysis.selection,
        selection_id: "selection-after-network-loss",
        rally_ids: ["r0003"],
        total_duration_s: 12,
      },
    };
    const analyzeJob = vi.fn().mockRejectedValue(new TypeError("Failed to fetch"));
    const getJob = vi
      .fn()
      .mockResolvedValueOnce(wrongJob)
      .mockResolvedValueOnce(accepted)
      .mockResolvedValueOnce(completed);
    const getAnalysis = vi.fn().mockResolvedValue(replacement);
    const user = userEvent.setup();
    render(
      <App
        api={createApi({
          listJobs: vi.fn().mockResolvedValue([failed]),
          analyzeJob,
          getJob,
          getAnalysis,
        })}
        pollIntervalMs={5}
      />,
    );

    await user.click(await screen.findByRole("button", { name: "重试分析" }));

    expect(await screen.findByText("实际预计 00:12")).toBeInTheDocument();
    expect(screen.getByRole("checkbox", { name: "选择回合 r0003" })).toBeChecked();
    expect(analyzeJob).toHaveBeenCalledTimes(1);
    expect(getJob).toHaveBeenCalledTimes(3);
    expect(getAnalysis).toHaveBeenCalledWith(
      completed.artifacts.analysis,
      2,
      expect.any(AbortSignal),
    );
  });

  it("terminates ambiguous scheduling at the baseline and offers GET-only recovery", async () => {
    const restored = {
      ...baseJob,
      review: [{ start: 12.35, end: 62 }],
      analysis_request_revision: 6,
    };
    const updated = {
      ...restored,
      config: { mode: "whole_match" },
    };
    const analyzeJob = vi.fn().mockRejectedValue(new TypeError("Failed to fetch"));
    const getJob = vi.fn().mockResolvedValue(updated);
    const user = userEvent.setup();
    render(
      <App
        api={createApi({
          listJobs: vi.fn().mockResolvedValue([restored]),
          updateSelection: vi.fn().mockResolvedValue(updated),
          getAnalysis: vi.fn().mockResolvedValue({
            ...analysis,
            models: { person_detector: realYoloPersonDetector },
          }),
          analyzeJob,
          getJob,
        })}
        pollIntervalMs={50}
      />,
    );

    expect(await screen.findByLabelText("回合 r0001 开始时间")).toHaveValue(12.35);
    expect(screen.getByText("participant-0001")).toBeInTheDocument();
    expect(screen.getByText("真实 YOLO · yolo11n.pt · CPU")).toBeInTheDocument();
    vi.useFakeTimers();

    fireEvent.click(screen.getByRole("button", { name: "应用分析对象并重新分析" }));
    await advanceReconciliationTicks(6);

    expect(screen.getByRole("alert")).toHaveTextContent("无法确认重新分析是否已开始");
    expect(screen.getByRole("button", { name: "重新检查状态" })).toBeEnabled();
    expect(screen.getByLabelText("回合 r0001 开始时间")).toHaveValue(12.35);
    expect(screen.getByText("participant-0001")).toBeInTheDocument();
    expect(screen.queryByText("真实 YOLO · yolo11n.pt · CPU")).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "创建分析任务" })).toBeDisabled();
    expect(screen.getByRole("button", { name: "保存复核" })).toBeDisabled();
    expect(analyzeJob).toHaveBeenCalledTimes(1);
    expect(getJob).toHaveBeenCalledTimes(3);
  });

  it("ends busy presentation when a new queued job remains unresolved at baseline", async () => {
    const created = {
      ...baseJob,
      analysis_revision: 0,
      analysis_request_revision: 0,
      status: "queued" as const,
      progress: 0,
      artifacts: {},
      review: null,
    };
    const analyzeJob = vi.fn().mockRejectedValue(new TypeError("Failed to fetch"));
    const getJob = vi.fn().mockResolvedValue(created);
    const user = userEvent.setup();
    render(
      <App
        api={createApi({
          listJobs: vi.fn().mockResolvedValue([]),
          createJob: vi.fn().mockResolvedValue(created),
          analyzeJob,
          getJob,
        })}
        pollIntervalMs={50}
      />,
    );

    await screen.findByText("上传比赛视频开始分析");
    await user.upload(
      screen.getByLabelText("原始比赛视频"),
      new File(["video"], "match.mp4", { type: "video/mp4" }),
    );
    await user.click(screen.getByLabelText("我已确认 ROI 仅覆盖主场地"));
    vi.useFakeTimers();

    fireEvent.click(screen.getByRole("button", { name: "创建分析任务" }));
    await advanceReconciliationTicks(6);

    expect(screen.getByRole("button", { name: "重新检查状态" })).toBeEnabled();
    expect(screen.getByRole("button", { name: "创建分析任务" })).toBeDisabled();
    expect(screen.queryByRole("button", { name: "取消任务" })).not.toBeInTheDocument();
    expect(analyzeJob).toHaveBeenCalledTimes(1);
    expect(getJob).toHaveBeenCalledTimes(3);
  });

  it("persists the created-job recovery guard before an unresolved analyze POST can settle", async () => {
    const created = {
      ...baseJob,
      analysis_revision: 0,
      analysis_request_revision: 0,
      status: "queued" as const,
      progress: 0,
      artifacts: {},
      review: null,
    };
    const analyzeJob = vi.fn(
      () => new Promise<JobResponse>(() => undefined),
    );
    const initial = render(
      <App
        api={createApi({
          listJobs: vi.fn().mockResolvedValue([]),
          createJob: vi.fn().mockResolvedValue(created),
          analyzeJob,
        })}
        pollIntervalMs={50}
      />,
    );

    await screen.findByText("上传比赛视频开始分析");
    await userEvent.upload(
      screen.getByLabelText("原始比赛视频"),
      new File(["video"], "match.mp4", { type: "video/mp4" }),
    );
    await userEvent.click(screen.getByLabelText("我已确认 ROI 仅覆盖主场地"));
    await userEvent.click(screen.getByRole("button", { name: "创建分析任务" }));
    await waitFor(() => expect(analyzeJob).toHaveBeenCalledTimes(1));

    expect(readOnlyStoredSchedulingIntent()).toEqual({
      version: 1,
      jobId: "job-1",
      baselineAnalysisRevision: 0,
      baselineRequestRevision: 0,
      adoptSelection: false,
    });

    initial.unmount();
    const refreshedGetJob = vi.fn(
      () => new Promise<JobResponse>(() => undefined),
    );
    render(
      <App
        api={createApi({
          listJobs: vi.fn().mockResolvedValue([created]),
          analyzeJob,
          getJob: refreshedGetJob,
        })}
        pollIntervalMs={50}
      />,
    );

    expect(await screen.findByRole("button", { name: "重新检查状态" })).toBeEnabled();
    expect(screen.getByRole("alert")).toHaveTextContent("无法确认重新分析是否已开始");
    expect(screen.queryByRole("button", { name: "取消任务" })).not.toBeInTheDocument();
    expect(refreshedGetJob).not.toHaveBeenCalled();
    expect(analyzeJob).toHaveBeenCalledTimes(1);
  });

  it.each([1, 2])(
    "restores recovery after refresh during automatic reconciliation GET %i",
    async (pendingObservation) => {
      const created = {
        ...baseJob,
        analysis_revision: 0,
        analysis_request_revision: 3,
        status: "queued" as const,
        progress: 0,
        artifacts: {},
        review: null,
      };
      const analyzeJob = vi.fn().mockRejectedValue(new TypeError("Failed to fetch"));
      let pendingGetSignal: AbortSignal | undefined;
      const getJob = vi.fn((_jobId: string, signal?: AbortSignal) => {
        const observation = getJob.mock.calls.length;
        if (observation < pendingObservation) return Promise.resolve(created);
        pendingGetSignal = signal;
        return new Promise<JobResponse>(() => undefined);
      });
      const initial = render(
        <App
          api={createApi({
            listJobs: vi.fn().mockResolvedValue([]),
            createJob: vi.fn().mockResolvedValue(created),
            analyzeJob,
            getJob,
          })}
          pollIntervalMs={50}
        />,
      );

      await screen.findByText("上传比赛视频开始分析");
      await userEvent.upload(
        screen.getByLabelText("原始比赛视频"),
        new File(["video"], "match.mp4", { type: "video/mp4" }),
      );
      await userEvent.click(screen.getByLabelText("我已确认 ROI 仅覆盖主场地"));
      vi.useFakeTimers();
      fireEvent.click(screen.getByRole("button", { name: "创建分析任务" }));
      await act(async () => {
        await Promise.resolve();
        await Promise.resolve();
      });
      if (pendingObservation === 2) await advanceReconciliationTicks(1);
      expect(getJob).toHaveBeenCalledTimes(pendingObservation);
      expect(pendingGetSignal?.aborted).toBe(false);
      expect(readOnlyStoredSchedulingIntent()).toEqual({
        version: 1,
        jobId: "job-1",
        baselineAnalysisRevision: 0,
        baselineRequestRevision: 3,
        adoptSelection: false,
      });

      initial.unmount();
      expect(pendingGetSignal?.aborted).toBe(true);
      const refreshedGetJob = vi.fn(
        () => new Promise<JobResponse>(() => undefined),
      );
      render(
        <App
          api={createApi({
            listJobs: vi.fn().mockResolvedValue([created]),
            analyzeJob,
            getJob: refreshedGetJob,
          })}
          pollIntervalMs={50}
        />,
      );
      await act(async () => {
        await Promise.resolve();
        await Promise.resolve();
      });

      expect(screen.getByRole("button", { name: "重新检查状态" })).toBeEnabled();
      expect(screen.getByText("当前状态：待确认")).toBeInTheDocument();
      expect(screen.queryByRole("button", { name: "取消任务" })).not.toBeInTheDocument();
      expect(refreshedGetJob).not.toHaveBeenCalled();
      expect(analyzeJob).toHaveBeenCalledTimes(1);
    },
  );

  it("clears the pre-POST guard on definitive rejection and retains its authoritative snapshot", async () => {
    const restored = {
      ...baseJob,
      review: [{ start: 12.35, end: 62 }],
      analysis_request_revision: 20,
    };
    const updated = {
      ...restored,
      config: { mode: "whole_match" },
      source_preview: "/api/jobs/job-1/updated-source",
    };
    let rejectAnalyze!: (error: Error) => void;
    const analyzeJob = vi.fn(
      () => new Promise<never>((_resolve, reject) => { rejectAnalyze = reject; }),
    );
    render(
      <App
        api={createApi({
          listJobs: vi.fn().mockResolvedValue([restored]),
          updateSelection: vi.fn().mockResolvedValue(updated),
          analyzeJob,
        })}
      />,
    );

    await screen.findByLabelText("回合 r0001 开始时间");
    await userEvent.click(screen.getByRole("button", { name: "应用分析对象并重新分析" }));
    await waitFor(() => expect(analyzeJob).toHaveBeenCalledTimes(1));
    expect(readOnlyStoredSchedulingIntent()).toEqual({
      version: 1,
      jobId: "job-1",
      baselineAnalysisRevision: 1,
      baselineRequestRevision: 20,
      adoptSelection: false,
    });

    await act(async () => rejectAnalyze(new ApiError(409, "scheduler rejected")));

    expect(window.sessionStorage.length).toBe(0);
    expect(screen.getByLabelText("原始比赛视频播放器")).toHaveAttribute(
      "src",
      "/api/jobs/job-1/updated-source",
    );
    expect(screen.getByText("当前状态：待复核")).toBeInTheDocument();
  });

  it("clears the pre-POST guard when a normal response accepts scheduling", async () => {
    const failed = {
      ...baseJob,
      status: "failed" as const,
      error: "analysis failed",
      analysis_request_revision: 30,
    };
    const accepted = {
      ...failed,
      status: "queued" as const,
      error: null,
      progress: 0,
      analysis_request_revision: 31,
    };
    let resolveAnalyze!: (job: JobResponse) => void;
    const analyzeJob = vi.fn(
      () => new Promise<JobResponse>((resolve) => { resolveAnalyze = resolve; }),
    );
    const getJob = vi.fn(
      () => new Promise<JobResponse>(() => undefined),
    );
    render(
      <App
        api={createApi({
          listJobs: vi.fn().mockResolvedValue([failed]),
          analyzeJob,
          getJob,
        })}
        pollIntervalMs={50}
      />,
    );

    await userEvent.click(await screen.findByRole("button", { name: "重试分析" }));
    await waitFor(() => expect(analyzeJob).toHaveBeenCalledTimes(1));
    expect(readOnlyStoredSchedulingIntent()).toEqual({
      version: 1,
      jobId: "job-1",
      baselineAnalysisRevision: 1,
      baselineRequestRevision: 30,
      adoptSelection: false,
    });

    await act(async () => resolveAnalyze(accepted));

    expect(window.sessionStorage.length).toBe(0);
    expect(screen.getByText("当前状态：排队中")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "取消任务" })).toBeInTheDocument();
    expect(analyzeJob).toHaveBeenCalledTimes(1);
  });

  it("does not schedule when the refresh recovery guard cannot be written", async () => {
    const restored = {
      ...baseJob,
      review: [{ start: 12.35, end: 62 }],
      analysis_request_revision: 40,
    };
    const updated = {
      ...restored,
      config: { mode: "whole_match" },
    };
    const analyzeJob = vi.fn(
      () => new Promise<JobResponse>(() => undefined),
    );
    render(
      <App
        api={createApi({
          listJobs: vi.fn().mockResolvedValue([restored]),
          updateSelection: vi.fn().mockResolvedValue(updated),
          analyzeJob,
        })}
      />,
    );

    expect(await screen.findByLabelText("回合 r0001 开始时间")).toHaveValue(12.35);
    vi.spyOn(Storage.prototype, "setItem").mockImplementation(() => {
      throw new DOMException("quota exceeded", "QuotaExceededError");
    });
    await userEvent.click(screen.getByRole("button", { name: "应用分析对象并重新分析" }));

    expect(analyzeJob).not.toHaveBeenCalled();
    expect(screen.getByRole("alert")).toHaveTextContent("无法保存刷新恢复信息");
    expect(screen.getByLabelText("回合 r0001 开始时间")).toHaveValue(12.35);
    expect(screen.getByText("participant-0001")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "应用分析对象并重新分析" })).toBeEnabled();
    expect(screen.getByRole("button", { name: "保存复核" })).toBeEnabled();
    expect(screen.queryByRole("button", { name: "取消任务" })).not.toBeInTheDocument();
  });

  it("does not schedule when the recovery guard cannot be read back exactly", async () => {
    const failed = {
      ...baseJob,
      status: "failed" as const,
      error: "analysis failed",
      analysis_request_revision: 41,
    };
    const analyzeJob = vi.fn(
      () => new Promise<JobResponse>(() => undefined),
    );
    render(
      <App
        api={createApi({
          listJobs: vi.fn().mockResolvedValue([failed]),
          analyzeJob,
        })}
      />,
    );

    const retry = await screen.findByRole("button", { name: "重试分析" });
    vi.spyOn(Storage.prototype, "getItem").mockReturnValue(null);
    await userEvent.click(retry);

    expect(analyzeJob).not.toHaveBeenCalled();
    expect(screen.getByRole("alert")).toHaveTextContent("无法保存刷新恢复信息");
    expect(retry).toBeEnabled();
    expect(screen.queryByRole("button", { name: "取消任务" })).not.toBeInTheDocument();
  });

  it("removes a stale same-job guard when replacement persistence fails", async () => {
    const restored = {
      ...baseJob,
      review: [{ start: 12.35, end: 62 }],
      analysis_request_revision: 6,
    };
    const updated = {
      ...restored,
      config: { mode: "whole_match" },
    };
    const storageKey = "badminton-highlight-editor:unresolved-scheduling:v1";
    const analyzeJob = vi.fn(
      () => new Promise<JobResponse>(() => undefined),
    );
    const initial = render(
      <App
        api={createApi({
          listJobs: vi.fn().mockResolvedValue([restored]),
          updateSelection: vi.fn().mockResolvedValue(updated),
          analyzeJob,
        })}
      />,
    );
    await screen.findByLabelText("回合 r0001 开始时间");
    window.sessionStorage.setItem(storageKey, JSON.stringify({
      version: 1,
      jobId: "job-1",
      baselineAnalysisRevision: 1,
      baselineRequestRevision: 5,
      adoptSelection: false,
    }));
    const setItemSpy = vi.spyOn(Storage.prototype, "setItem").mockImplementation(() => {
      throw new DOMException("storage denied", "SecurityError");
    });

    await userEvent.click(screen.getByRole("button", { name: "应用分析对象并重新分析" }));

    expect(analyzeJob).not.toHaveBeenCalled();
    expect(window.sessionStorage.getItem(storageKey)).toBeNull();
    expect(screen.getByRole("alert")).toHaveTextContent("无法保存刷新恢复信息");
    initial.unmount();
    setItemSpy.mockRestore();
    const refreshedGetJob = vi.fn(
      () => new Promise<JobResponse>(() => undefined),
    );
    render(
      <App
        api={createApi({
          listJobs: vi.fn().mockResolvedValue([restored]),
          analyzeJob,
          getJob: refreshedGetJob,
        })}
      />,
    );

    await screen.findByLabelText("回合 r0001 开始时间");
    expect(screen.queryByRole("button", { name: "重新检查状态" })).not.toBeInTheDocument();
    expect(refreshedGetJob).not.toHaveBeenCalled();
    expect(analyzeJob).not.toHaveBeenCalled();
  });

  it("clears the guard when the real API fails synchronously before fetch invocation", async () => {
    const restored = {
      ...baseJob,
      review: [{ start: 12.35, end: 62 }],
      analysis_request_revision: 50,
    };
    const updated = {
      ...restored,
      config: { mode: "whole_match" },
    };
    const fetchMock = vi.fn(() => {
      throw new TypeError("request could not be constructed");
    });
    vi.stubGlobal("fetch", fetchMock);
    const getJob = vi.fn().mockResolvedValue(updated);
    const realClient = new ApiClient();
    const analyzeJob = vi.fn(realClient.analyzeJob.bind(realClient));
    render(
      <App
        api={createApi({
          listJobs: vi.fn().mockResolvedValue([restored]),
          updateSelection: vi.fn().mockResolvedValue(updated),
          analyzeJob,
          getJob,
        })}
        pollIntervalMs={5}
      />,
    );

    expect(await screen.findByLabelText("回合 r0001 开始时间")).toHaveValue(12.35);
    await userEvent.click(screen.getByRole("button", { name: "应用分析对象并重新分析" }));

    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(analyzeJob).toHaveBeenCalledTimes(1);
    expect(getJob).not.toHaveBeenCalled();
    expect(window.sessionStorage.length).toBe(0);
    expect(screen.getByRole("alert")).toHaveTextContent("无法在本机开始分析请求");
    expect(screen.getByLabelText("回合 r0001 开始时间")).toHaveValue(12.35);
    expect(screen.getByRole("button", { name: "应用分析对象并重新分析" })).toBeEnabled();
    expect(screen.queryByRole("button", { name: "重新检查状态" })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "取消任务" })).not.toBeInTheDocument();
  });

  it("restores GET-only queued-baseline recovery after a page refresh without polling or reposting", async () => {
    const created = {
      ...baseJob,
      analysis_revision: 0,
      analysis_request_revision: 0,
      status: "queued" as const,
      progress: 0,
      artifacts: {},
      review: null,
    };
    const analyzeJob = vi.fn().mockRejectedValue(new TypeError("Failed to fetch"));
    const initialGetJob = vi.fn().mockResolvedValue(created);
    const initial = render(
      <App
        api={createApi({
          listJobs: vi.fn().mockResolvedValue([]),
          createJob: vi.fn().mockResolvedValue(created),
          analyzeJob,
          getJob: initialGetJob,
        })}
        pollIntervalMs={50}
      />,
    );

    await screen.findByText("上传比赛视频开始分析");
    await userEvent.upload(
      screen.getByLabelText("原始比赛视频"),
      new File(["video"], "match.mp4", { type: "video/mp4" }),
    );
    await userEvent.click(screen.getByLabelText("我已确认 ROI 仅覆盖主场地"));
    vi.useFakeTimers();
    fireEvent.click(screen.getByRole("button", { name: "创建分析任务" }));
    await advanceReconciliationTicks(6);
    expect(screen.getByRole("button", { name: "重新检查状态" })).toBeEnabled();

    initial.unmount();
    const refreshedGetJob = vi.fn(
      () => new Promise<JobResponse>(() => undefined),
    );
    render(
      <App
        api={createApi({
          listJobs: vi.fn().mockResolvedValue([created]),
          analyzeJob,
          getJob: refreshedGetJob,
        })}
        pollIntervalMs={50}
      />,
    );
    await act(async () => {
      await Promise.resolve();
      await Promise.resolve();
    });
    await advanceReconciliationTicks(4);

    expect(screen.getByRole("alert")).toHaveTextContent("无法确认重新分析是否已开始");
    expect(screen.getByRole("button", { name: "重新检查状态" })).toBeEnabled();
    expect(screen.queryByRole("button", { name: "取消任务" })).not.toBeInTheDocument();
    expect(refreshedGetJob).not.toHaveBeenCalled();
    expect(analyzeJob).toHaveBeenCalledTimes(1);
  });

  it("presents bounded queued-baseline settlement as unconfirmed instead of queued progress", async () => {
    const created = {
      ...baseJob,
      analysis_revision: 0,
      analysis_request_revision: 0,
      status: "queued" as const,
      progress: 0,
      artifacts: {},
      review: null,
    };
    const analyzeJob = vi.fn().mockRejectedValue(new TypeError("Failed to fetch"));
    const getJob = vi.fn().mockResolvedValue(created);
    render(
      <App
        api={createApi({
          listJobs: vi.fn().mockResolvedValue([]),
          createJob: vi.fn().mockResolvedValue(created),
          analyzeJob,
          getJob,
        })}
        pollIntervalMs={50}
      />,
    );

    await screen.findByText("上传比赛视频开始分析");
    await userEvent.upload(
      screen.getByLabelText("原始比赛视频"),
      new File(["video"], "match.mp4", { type: "video/mp4" }),
    );
    await userEvent.click(screen.getByLabelText("我已确认 ROI 仅覆盖主场地"));
    vi.useFakeTimers();
    fireEvent.click(screen.getByRole("button", { name: "创建分析任务" }));
    await advanceReconciliationTicks(6);

    expect(screen.getAllByText("待确认").length).toBeGreaterThanOrEqual(1);
    expect(screen.getByRole("alert")).toHaveTextContent("无法确认重新分析是否已开始");
    expect(screen.queryByText("排队中")).not.toBeInTheDocument();
    expect(screen.queryByLabelText("后端任务进度")).not.toBeInTheDocument();
    expect(screen.queryByText("后端报告进度")).not.toBeInTheDocument();
  });

  it("accepts an advanced same-job watermark through manual GET after refresh", async () => {
    const created = {
      ...baseJob,
      analysis_revision: 0,
      analysis_request_revision: 4,
      status: "queued" as const,
      progress: 0,
      artifacts: {},
      review: null,
    };
    const accepted = {
      ...created,
      analysis_request_revision: 5,
      status: "analyzing" as const,
      progress: 20,
    };
    const analyzeJob = vi.fn().mockRejectedValue(new TypeError("Failed to fetch"));
    const initial = render(
      <App
        api={createApi({
          listJobs: vi.fn().mockResolvedValue([]),
          createJob: vi.fn().mockResolvedValue(created),
          analyzeJob,
          getJob: vi.fn().mockResolvedValue(created),
        })}
        pollIntervalMs={50}
      />,
    );

    await screen.findByText("上传比赛视频开始分析");
    await userEvent.upload(
      screen.getByLabelText("原始比赛视频"),
      new File(["video"], "match.mp4", { type: "video/mp4" }),
    );
    await userEvent.click(screen.getByLabelText("我已确认 ROI 仅覆盖主场地"));
    vi.useFakeTimers();
    fireEvent.click(screen.getByRole("button", { name: "创建分析任务" }));
    await advanceReconciliationTicks(6);
    initial.unmount();

    const refreshedGetJob = vi
      .fn()
      .mockResolvedValueOnce(accepted)
      .mockImplementation(() => new Promise<JobResponse>(() => undefined));
    render(
      <App
        api={createApi({
          listJobs: vi.fn().mockResolvedValue([created]),
          analyzeJob,
          getJob: refreshedGetJob,
        })}
        pollIntervalMs={50}
      />,
    );
    await act(async () => {
      await Promise.resolve();
      await Promise.resolve();
    });
    fireEvent.click(screen.getByRole("button", { name: "重新检查状态" }));
    await act(async () => {
      await Promise.resolve();
      await Promise.resolve();
    });

    expect(screen.queryByRole("button", { name: "重新检查状态" })).not.toBeInTheDocument();
    expect(screen.getAllByText("分析中").length).toBeGreaterThanOrEqual(1);
    expect(refreshedGetJob).toHaveBeenCalledTimes(2);
    expect(analyzeJob).toHaveBeenCalledTimes(1);
  });

  it("keeps a refreshed unresolved intent isolated from a wrong-job manual snapshot", async () => {
    const created = {
      ...baseJob,
      analysis_revision: 0,
      analysis_request_revision: 7,
      status: "queued" as const,
      progress: 0,
      artifacts: {},
      review: null,
    };
    const wrongJob = {
      ...created,
      job_id: "job-other",
      analysis_request_revision: 99,
      status: "analyzing" as const,
      progress: 80,
    };
    const analyzeJob = vi.fn().mockRejectedValue(new TypeError("Failed to fetch"));
    const initial = render(
      <App
        api={createApi({
          listJobs: vi.fn().mockResolvedValue([]),
          createJob: vi.fn().mockResolvedValue(created),
          analyzeJob,
          getJob: vi.fn().mockResolvedValue(created),
        })}
        pollIntervalMs={50}
      />,
    );

    await screen.findByText("上传比赛视频开始分析");
    await userEvent.upload(
      screen.getByLabelText("原始比赛视频"),
      new File(["video"], "match.mp4", { type: "video/mp4" }),
    );
    await userEvent.click(screen.getByLabelText("我已确认 ROI 仅覆盖主场地"));
    vi.useFakeTimers();
    fireEvent.click(screen.getByRole("button", { name: "创建分析任务" }));
    await advanceReconciliationTicks(6);
    initial.unmount();

    const refreshedGetJob = vi.fn().mockResolvedValue(wrongJob);
    render(
      <App
        api={createApi({
          listJobs: vi.fn().mockResolvedValue([created]),
          analyzeJob,
          getJob: refreshedGetJob,
        })}
        pollIntervalMs={50}
      />,
    );
    await act(async () => {
      await Promise.resolve();
      await Promise.resolve();
    });
    fireEvent.click(screen.getByRole("button", { name: "重新检查状态" }));
    await act(async () => {
      await Promise.resolve();
      await Promise.resolve();
    });

    expect(screen.getByRole("button", { name: "重新检查状态" })).toBeEnabled();
    expect(screen.getByRole("alert")).toHaveTextContent("无法确认重新分析是否已开始");
    expect(screen.queryByText("分析中")).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "取消任务" })).not.toBeInTheDocument();
    expect(window.sessionStorage.length).toBe(1);
    expect(analyzeJob).toHaveBeenCalledTimes(1);
  });

  it("does not accept an advanced same-job watermark with an incompatible terminal status", async () => {
    const created = {
      ...baseJob,
      analysis_revision: 0,
      analysis_request_revision: 9,
      status: "queued" as const,
      progress: 0,
      artifacts: {},
      review: null,
    };
    const incompatible = {
      ...created,
      analysis_request_revision: 10,
      status: "failed" as const,
      error: "analysis failed",
    };
    const analyzeJob = vi.fn().mockRejectedValue(new TypeError("Failed to fetch"));
    const initial = render(
      <App
        api={createApi({
          listJobs: vi.fn().mockResolvedValue([]),
          createJob: vi.fn().mockResolvedValue(created),
          analyzeJob,
          getJob: vi.fn().mockResolvedValue(created),
        })}
        pollIntervalMs={50}
      />,
    );

    await screen.findByText("上传比赛视频开始分析");
    await userEvent.upload(
      screen.getByLabelText("原始比赛视频"),
      new File(["video"], "match.mp4", { type: "video/mp4" }),
    );
    await userEvent.click(screen.getByLabelText("我已确认 ROI 仅覆盖主场地"));
    vi.useFakeTimers();
    fireEvent.click(screen.getByRole("button", { name: "创建分析任务" }));
    await advanceReconciliationTicks(6);
    initial.unmount();

    const refreshedGetJob = vi.fn().mockResolvedValue(incompatible);
    render(
      <App
        api={createApi({
          listJobs: vi.fn().mockResolvedValue([created]),
          analyzeJob,
          getJob: refreshedGetJob,
        })}
        pollIntervalMs={50}
      />,
    );
    await act(async () => {
      await Promise.resolve();
      await Promise.resolve();
    });
    fireEvent.click(screen.getByRole("button", { name: "重新检查状态" }));
    await act(async () => {
      await Promise.resolve();
      await Promise.resolve();
    });

    expect(screen.queryByRole("button", { name: "重新检查状态" })).not.toBeInTheDocument();
    expect(screen.getByText("当前状态：处理失败")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "重试分析" })).toBeEnabled();
    expect(screen.queryByRole("button", { name: "取消任务" })).not.toBeInTheDocument();
    expect(window.sessionStorage.length).toBe(0);
    expect(refreshedGetJob).toHaveBeenCalledTimes(1);
    expect(analyzeJob).toHaveBeenCalledTimes(1);
  });

  it("clears refreshed recovery when the public job no longer exists", async () => {
    const created = {
      ...baseJob,
      analysis_revision: 0,
      analysis_request_revision: 11,
      status: "queued" as const,
      progress: 0,
      artifacts: {},
      review: null,
    };
    const analyzeJob = vi.fn().mockRejectedValue(new TypeError("Failed to fetch"));
    const initial = render(
      <App
        api={createApi({
          listJobs: vi.fn().mockResolvedValue([]),
          createJob: vi.fn().mockResolvedValue(created),
          analyzeJob,
          getJob: vi.fn().mockResolvedValue(created),
        })}
        pollIntervalMs={50}
      />,
    );

    await screen.findByText("上传比赛视频开始分析");
    await userEvent.upload(
      screen.getByLabelText("原始比赛视频"),
      new File(["video"], "match.mp4", { type: "video/mp4" }),
    );
    await userEvent.click(screen.getByLabelText("我已确认 ROI 仅覆盖主场地"));
    vi.useFakeTimers();
    fireEvent.click(screen.getByRole("button", { name: "创建分析任务" }));
    await advanceReconciliationTicks(6);
    initial.unmount();

    render(
      <App
        api={createApi({
          listJobs: vi.fn().mockResolvedValue([created]),
          analyzeJob,
          getJob: vi.fn().mockRejectedValue(new ApiError(404, "job not found")),
        })}
        pollIntervalMs={50}
      />,
    );
    await act(async () => {
      await Promise.resolve();
      await Promise.resolve();
    });
    fireEvent.click(screen.getByRole("button", { name: "重新检查状态" }));
    await act(async () => {
      await Promise.resolve();
      await Promise.resolve();
    });

    expect(screen.queryByRole("button", { name: "重新检查状态" })).not.toBeInTheDocument();
    expect(screen.getByText("上传比赛视频开始分析")).toBeInTheDocument();
    expect(window.sessionStorage.length).toBe(0);
    expect(analyzeJob).toHaveBeenCalledTimes(1);
  });

  it("keeps an unresolved completed result when a manual GET remains at baseline", async () => {
    const restored = {
      ...baseJob,
      review: [{ start: 12.35, end: 62 }],
      analysis_request_revision: 10,
    };
    const updated = { ...restored, config: { mode: "whole_match" } };
    const analyzeJob = vi.fn().mockRejectedValue(
      new DOMException("request timed out", "TimeoutError"),
    );
    const getJob = vi.fn().mockResolvedValue(updated);
    render(
      <App
        api={createApi({
          listJobs: vi.fn().mockResolvedValue([restored]),
          updateSelection: vi.fn().mockResolvedValue(updated),
          analyzeJob,
          getJob,
        })}
        pollIntervalMs={50}
      />,
    );

    expect(await screen.findByLabelText("回合 r0001 开始时间")).toHaveValue(12.35);
    vi.useFakeTimers();
    fireEvent.click(screen.getByRole("button", { name: "应用分析对象并重新分析" }));
    await advanceReconciliationTicks(6);
    const callsAfterAutomaticCheck = getJob.mock.calls.length;

    fireEvent.click(screen.getByRole("button", { name: "重新检查状态" }));
    await act(async () => { await Promise.resolve(); });

    expect(getJob).toHaveBeenCalledTimes(callsAfterAutomaticCheck + 1);
    expect(screen.getByRole("alert")).toHaveTextContent("无法确认重新分析是否已开始");
    expect(screen.getByRole("button", { name: "重新检查状态" })).toBeEnabled();
    expect(screen.getByLabelText("回合 r0001 开始时间")).toHaveValue(12.35);
    expect(screen.getByText("participant-0001")).toBeInTheDocument();
    expect(analyzeJob).toHaveBeenCalledTimes(1);
  });

  it("adopts a later advanced same-job watermark through manual GET without reposting", async () => {
    const restored = {
      ...baseJob,
      review: [{ start: 12.35, end: 62 }],
      analysis_request_revision: 14,
    };
    const updated = { ...restored, config: { mode: "whole_match" } };
    const accepted = {
      ...updated,
      status: "analyzing" as const,
      progress: 20,
      analysis_request_revision: 15,
    };
    const analyzeJob = vi.fn().mockRejectedValue(new TypeError("Failed to fetch"));
    const getJob = vi
      .fn()
      .mockResolvedValueOnce(updated)
      .mockResolvedValueOnce(updated)
      .mockResolvedValueOnce(updated)
      .mockResolvedValueOnce(accepted)
      .mockImplementation(() => new Promise<JobResponse>(() => undefined));
    const getAnalysis = vi.fn().mockResolvedValue(analysis);
    render(
      <App
        api={createApi({
          listJobs: vi.fn().mockResolvedValue([restored]),
          updateSelection: vi.fn().mockResolvedValue(updated),
          analyzeJob,
          getJob,
          getAnalysis,
        })}
        pollIntervalMs={50}
      />,
    );

    expect(await screen.findByLabelText("回合 r0001 开始时间")).toHaveValue(12.35);
    vi.useFakeTimers();
    fireEvent.click(screen.getByRole("button", { name: "应用分析对象并重新分析" }));
    await advanceReconciliationTicks(6);

    fireEvent.click(screen.getByRole("button", { name: "重新检查状态" }));
    await act(async () => {
      await Promise.resolve();
      await Promise.resolve();
    });
    await act(async () => { await Promise.resolve(); });

    expect(screen.queryByRole("button", { name: "重新检查状态" })).not.toBeInTheDocument();
    expect(screen.getByText("分析中")).toBeInTheDocument();
    expect(screen.queryByText("participant-0001")).not.toBeInTheDocument();
    expect(screen.queryByRole("checkbox", { name: "选择回合 r0001" })).not.toBeInTheDocument();
    expect(getAnalysis).toHaveBeenCalledTimes(1);
    expect(analyzeJob).toHaveBeenCalledTimes(1);
  });

  it("does not resolve ambiguous scheduling from a wrong-job higher watermark", async () => {
    const restored = {
      ...baseJob,
      review: [{ start: 12.35, end: 62 }],
      analysis_request_revision: 18,
    };
    const updated = { ...restored, config: { mode: "whole_match" } };
    const wrongJob = {
      ...updated,
      job_id: "job-other",
      status: "analyzing" as const,
      analysis_request_revision: 99,
    };
    const analyzeJob = vi.fn().mockRejectedValue(new TypeError("Failed to fetch"));
    const getJob = vi.fn().mockResolvedValue(wrongJob);
    render(
      <App
        api={createApi({
          listJobs: vi.fn().mockResolvedValue([restored]),
          updateSelection: vi.fn().mockResolvedValue(updated),
          analyzeJob,
          getJob,
        })}
        pollIntervalMs={50}
      />,
    );

    expect(await screen.findByLabelText("回合 r0001 开始时间")).toHaveValue(12.35);
    vi.useFakeTimers();
    fireEvent.click(screen.getByRole("button", { name: "应用分析对象并重新分析" }));
    await advanceReconciliationTicks(6);

    expect(screen.getByRole("button", { name: "重新检查状态" })).toBeEnabled();
    expect(screen.getByRole("alert")).toHaveTextContent("无法确认重新分析是否已开始");
    expect(screen.getByLabelText("回合 r0001 开始时间")).toHaveValue(12.35);
    expect(analyzeJob).toHaveBeenCalledTimes(1);
  });

  it("waits for analyze work before accepting a new review-ready snapshot", async () => {
    const failed = {
      ...baseJob,
      status: "failed" as const,
      progress: 40,
      error: "analysis failed",
    };
    const analyzing = {
      ...baseJob,
      status: "analyzing" as const,
      progress: 45,
      updated_at: "2026-08-12 09:03:00",
    };
    const completed = {
      ...baseJob,
      analysis_revision: 2,
      updated_at: "2026-08-12 09:04:00",
    };
    const refreshedAnalysis: AnalysisArtifact = {
      ...analysis,
      analysis_revision: 2,
      selection: {
        ...analysis.selection,
        selection_id: "selection-2",
        rally_ids: ["r0003"],
      },
    };
    const events: string[] = [];
    const getJob = vi
      .fn()
      .mockImplementationOnce(async () => {
        events.push("old-review-1");
        return baseJob;
      })
      .mockImplementationOnce(async () => {
        events.push("old-review-2");
        return baseJob;
      })
      .mockImplementationOnce(async () => {
        events.push("analyzing");
        return analyzing;
      })
      .mockImplementationOnce(async () => {
        events.push("new-review");
        return completed;
      });
    const getAnalysis = vi.fn().mockImplementation(async () => {
      events.push("analysis");
      return refreshedAnalysis;
    });
    const user = userEvent.setup();
    render(
      <App
        api={createApi({
          listJobs: vi.fn().mockResolvedValue([failed]),
          getJob,
          getAnalysis,
        })}
        pollIntervalMs={5}
      />,
    );

    await user.click(await screen.findByRole("button", { name: "重试分析" }));

    await waitFor(() => expect(getJob).toHaveBeenCalledTimes(4));
    expect(await screen.findByText("实际预计 00:12")).toBeInTheDocument();
    expect(screen.getByRole("checkbox", { name: "选择回合 r0001" })).not.toBeChecked();
    expect(screen.getByRole("checkbox", { name: "选择回合 r0003" })).toBeChecked();
    expect(getAnalysis).toHaveBeenCalledTimes(1);
    expect(events).toEqual([
      "old-review-1",
      "old-review-2",
      "analyzing",
      "new-review",
      "analysis",
    ]);
  });

  it("accepts fast analysis completion when review-ready advances past the schedule baseline", async () => {
    const failed = {
      ...baseJob,
      status: "failed" as const,
      progress: 40,
      error: "analysis failed",
    };
    const completed = {
      ...baseJob,
      analysis_revision: 2,
      updated_at: "2026-08-12 09:03:00",
    };
    const refreshedAnalysis: AnalysisArtifact = {
      ...analysis,
      analysis_revision: 2,
      selection: {
        ...analysis.selection,
        selection_id: "selection-fast",
        rally_ids: ["r0003"],
      },
    };
    const getJob = vi.fn().mockResolvedValue(completed);
    const getAnalysis = vi.fn().mockResolvedValue(refreshedAnalysis);
    const user = userEvent.setup();
    render(
      <App
        api={createApi({
          listJobs: vi.fn().mockResolvedValue([failed]),
          getJob,
          getAnalysis,
        })}
        pollIntervalMs={5}
      />,
    );

    await user.click(await screen.findByRole("button", { name: "重试分析" }));

    expect(await screen.findByText("实际预计 00:12")).toBeInTheDocument();
    expect(screen.getByRole("checkbox", { name: "选择回合 r0003" })).toBeChecked();
    expect(screen.getByRole("button", { name: "保存复核" })).toBeEnabled();
    expect(getJob).toHaveBeenCalledTimes(1);
    expect(getAnalysis).toHaveBeenCalledTimes(1);
  });

  it("accepts fast same-second completion by analysis revision", async () => {
    const failed = {
      ...baseJob,
      status: "failed" as const,
      progress: 40,
      error: "analysis failed",
      analysis_revision: 4,
    };
    const completed = {
      ...baseJob,
      updated_at: failed.updated_at,
      analysis_revision: 5,
    };
    const refreshedAnalysis: AnalysisArtifact = {
      ...analysis,
      analysis_revision: 5,
      selection: { ...analysis.selection, selection_id: "selection-revision", rally_ids: ["r0003"] },
    };
    const getJob = vi.fn().mockResolvedValue(completed);
    const getAnalysis = vi.fn().mockResolvedValue(refreshedAnalysis);
    const user = userEvent.setup();
    render(
      <App
        api={createApi({ listJobs: vi.fn().mockResolvedValue([failed]), getJob, getAnalysis })}
        pollIntervalMs={5}
      />,
    );

    await user.click(await screen.findByRole("button", { name: "重试分析" }));

    expect(await screen.findByText("实际预计 00:12")).toBeInTheDocument();
    expect(screen.getByRole("checkbox", { name: "选择回合 r0003" })).toBeChecked();
    expect(getAnalysis).toHaveBeenCalledTimes(1);
  });

  it("seeks the local video to a rally start", async () => {
    const user = userEvent.setup();
    const { container } = render(
      <App api={createApi({ listJobs: vi.fn().mockResolvedValue([baseJob]) })} />,
    );
    await screen.findByText("实际预计 01:54");
    const video = container.querySelector("video");
    expect(video).not.toBeNull();

    await user.click(screen.getByRole("button", { name: "播放回合 r0001" }));
    expect(video?.currentTime).toBe(12);
  });

  it("renders and exposes the registered highlight download", async () => {
    const succeeded = {
      ...baseJob,
      status: "succeeded" as const,
      progress: 100,
      artifacts: {
        analysis: "/api/jobs/job-1/artifacts/analysis",
        highlight: "/api/jobs/job-1/artifacts/highlight",
      },
    };
    const getJob = vi.fn().mockResolvedValue(succeeded);
    const api = createApi({
      listJobs: vi.fn().mockResolvedValue([baseJob]),
      saveReview: vi.fn().mockResolvedValue(baseJob),
      getJob,
    });
    const user = userEvent.setup();
    render(<App api={api} pollIntervalMs={5} />);

    await screen.findByText("实际预计 01:54");
    await user.click(screen.getByRole("button", { name: "保存复核" }));
    await user.click(screen.getByRole("button", { name: "开始渲染" }));

    const download = await screen.findByRole("link", { name: "下载高光视频" });
    expect(download).toHaveAttribute("href", "/api/jobs/job-1/artifacts/highlight");
    expect(download).toHaveAttribute("download");
  });

  it("reconciles a lost render response by an advanced same-job watermark without reposting", async () => {
    const reviewed = {
      ...baseJob,
      render_request_revision: 4,
      review: [{ start: 12, end: 62 }],
    };
    const accepted = {
      ...reviewed,
      render_request_revision: 5,
      status: "rendering" as const,
      progress: 80,
    };
    const renderJob = vi.fn().mockRejectedValue(new TypeError("Failed to fetch"));
    const getJob = vi
      .fn()
      .mockResolvedValueOnce(reviewed)
      .mockResolvedValueOnce(accepted)
      .mockImplementation(() => new Promise<JobResponse>(() => undefined));
    render(
      <App
        api={createApi({
          listJobs: vi.fn().mockResolvedValue([reviewed]),
          renderJob,
          getJob,
        })}
        pollIntervalMs={50}
      />,
    );

    await screen.findByText("实际预计 00:50");
    vi.useFakeTimers();
    fireEvent.click(screen.getByRole("button", { name: "开始渲染" }));
    await act(async () => {
      await Promise.resolve();
      await Promise.resolve();
    });
    await advanceReconciliationTicks(1);

    expect(screen.getAllByText("渲染中").length).toBeGreaterThanOrEqual(1);
    expect(screen.queryByRole("button", { name: "重新检查状态" })).not.toBeInTheDocument();
    expect(window.sessionStorage.length).toBe(0);
    expect(renderJob).toHaveBeenCalledTimes(1);
  });

  it("prevents a second render POST while the first request is unresolved", async () => {
    const reviewed = {
      ...baseJob,
      review: [{ start: 12, end: 62 }],
    };
    let resolveRender!: (job: JobResponse) => void;
    const renderJob = vi.fn(
      () => new Promise<JobResponse>((resolve) => { resolveRender = resolve; }),
    );
    const api = createApi({
      listJobs: vi.fn().mockResolvedValue([reviewed]),
      renderJob,
    });
    render(<App api={api} />);

    await screen.findByText("实际预计 00:50");
    const button = screen.getByRole("button", { name: "开始渲染" });
    fireEvent.click(button);
    fireEvent.click(button);

    expect(renderJob).toHaveBeenCalledTimes(1);
    expect(button).toBeDisabled();
    resolveRender({
      ...reviewed,
      status: "rendering",
      progress: 80,
      render_request_revision: 1,
    });
    await act(async () => { await Promise.resolve(); });
  });

  it("keeps an advanced render watermark unresolved when its status is incompatible", async () => {
    const reviewed = {
      ...baseJob,
      render_request_revision: 9,
      review: [{ start: 12, end: 62 }],
    };
    const incompatible = {
      ...reviewed,
      render_request_revision: 10,
      status: "failed" as const,
      error: "render failed",
    };
    const renderJob = vi.fn().mockRejectedValue(new TypeError("Failed to fetch"));
    const getJob = vi.fn().mockResolvedValue(incompatible);
    render(
      <App
        api={createApi({
          listJobs: vi.fn().mockResolvedValue([reviewed]),
          renderJob,
          getJob,
        })}
        pollIntervalMs={50}
      />,
    );

    await screen.findByText("实际预计 00:50");
    vi.useFakeTimers();
    fireEvent.click(screen.getByRole("button", { name: "开始渲染" }));
    await advanceReconciliationTicks(3);
    fireEvent.click(screen.getByRole("button", { name: "重新检查状态" }));
    await act(async () => { await Promise.resolve(); });

    expect(screen.getByRole("button", { name: "重新检查状态" })).toBeEnabled();
    expect(screen.getByText("当前状态：待确认")).toBeInTheDocument();
    expect(screen.queryByText("处理失败")).not.toBeInTheDocument();
    expect(window.sessionStorage.length).toBe(1);
    expect(renderJob).toHaveBeenCalledTimes(1);
  });

  it("restores unresolved render recovery after refresh without automatic GET or reposting", async () => {
    const reviewed = {
      ...baseJob,
      render_request_revision: 4,
      review: [{ start: 12, end: 62 }],
    };
    const renderJob = vi.fn().mockRejectedValue(new TypeError("Failed to fetch"));
    const initial = render(
      <App
        api={createApi({
          listJobs: vi.fn().mockResolvedValue([reviewed]),
          renderJob,
          getJob: vi.fn().mockResolvedValue(reviewed),
        })}
        pollIntervalMs={50}
      />,
    );

    await screen.findByText("实际预计 00:50");
    vi.useFakeTimers();
    fireEvent.click(screen.getByRole("button", { name: "开始渲染" }));
    await advanceReconciliationTicks(3);
    expect(screen.getByRole("button", { name: "重新检查状态" })).toBeEnabled();

    initial.unmount();
    const refreshedGetJob = vi.fn(
      () => new Promise<JobResponse>(() => undefined),
    );
    render(
      <App
        api={createApi({
          listJobs: vi.fn().mockResolvedValue([reviewed]),
          renderJob,
          getJob: refreshedGetJob,
        })}
        pollIntervalMs={50}
      />,
    );
    await act(async () => {
      await Promise.resolve();
      await Promise.resolve();
    });
    expect(screen.getByRole("button", { name: "重新检查状态" })).toBeEnabled();
    await advanceReconciliationTicks(3);

    expect(screen.getByRole("alert")).toHaveTextContent("无法确认渲染是否已开始");
    expect(refreshedGetJob).not.toHaveBeenCalled();
    expect(renderJob).toHaveBeenCalledTimes(1);
  });

  it("adopts an advanced same-job render watermark through manual GET after refresh", async () => {
    const reviewed = {
      ...baseJob,
      render_request_revision: 6,
      review: [{ start: 12, end: 62 }],
    };
    const accepted = {
      ...reviewed,
      render_request_revision: 7,
      status: "rendering" as const,
      progress: 80,
    };
    const storageKey = "badminton-highlight-editor:unresolved-render:v1";
    window.sessionStorage.setItem(storageKey, JSON.stringify({
      version: 1,
      jobId: "job-1",
      baselineRequestRevision: 6,
    }));
    const getJob = vi.fn().mockResolvedValue(accepted);
    const renderJob = vi.fn();
    render(
      <App
        api={createApi({
          listJobs: vi.fn().mockResolvedValue([reviewed]),
          getJob,
          renderJob,
        })}
      />,
    );

    expect(await screen.findByRole("button", { name: "重新检查状态" })).toBeEnabled();
    expect(getJob).not.toHaveBeenCalled();
    await userEvent.click(screen.getByRole("button", { name: "重新检查状态" }));

    expect(await screen.findByText("当前状态：渲染中")).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "重新检查状态" })).not.toBeInTheDocument();
    expect(window.sessionStorage.length).toBe(0);
    expect(renderJob).not.toHaveBeenCalled();
  });

  it("keeps an equal render watermark unresolved through manual GET", async () => {
    const reviewed = {
      ...baseJob,
      render_request_revision: 8,
      review: [{ start: 12, end: 62 }],
    };
    const storageKey = "badminton-highlight-editor:unresolved-render:v1";
    window.sessionStorage.setItem(storageKey, JSON.stringify({
      version: 1,
      jobId: "job-1",
      baselineRequestRevision: 8,
    }));
    const getJob = vi.fn().mockResolvedValue(reviewed);
    const renderJob = vi.fn();
    render(
      <App
        api={createApi({
          listJobs: vi.fn().mockResolvedValue([reviewed]),
          getJob,
          renderJob,
        })}
      />,
    );

    await userEvent.click(await screen.findByRole("button", { name: "重新检查状态" }));

    expect(screen.getByText("当前状态：待确认")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "重新检查状态" })).toBeEnabled();
    expect(window.sessionStorage.getItem(storageKey)).not.toBeNull();
    expect(renderJob).not.toHaveBeenCalled();
  });

  it("keeps a refreshed render intent isolated from a wrong-job manual snapshot", async () => {
    const reviewed = {
      ...baseJob,
      render_request_revision: 9,
      review: [{ start: 12, end: 62 }],
    };
    const wrongJob = {
      ...reviewed,
      job_id: "job-other",
      render_request_revision: 99,
      status: "rendering" as const,
      progress: 80,
    };
    const storageKey = "badminton-highlight-editor:unresolved-render:v1";
    window.sessionStorage.setItem(storageKey, JSON.stringify({
      version: 1,
      jobId: "job-1",
      baselineRequestRevision: 9,
    }));
    const renderJob = vi.fn();
    render(
      <App
        api={createApi({
          listJobs: vi.fn().mockResolvedValue([reviewed]),
          getJob: vi.fn().mockResolvedValue(wrongJob),
          renderJob,
        })}
      />,
    );

    await userEvent.click(await screen.findByRole("button", { name: "重新检查状态" }));

    expect(screen.getByText("当前状态：待确认")).toBeInTheDocument();
    expect(screen.queryByText("渲染中")).not.toBeInTheDocument();
    expect(window.sessionStorage.getItem(storageKey)).not.toBeNull();
    expect(renderJob).not.toHaveBeenCalled();
  });

  it("clears the render guard on a definitive API rejection", async () => {
    const reviewed = {
      ...baseJob,
      render_request_revision: 10,
      review: [{ start: 12, end: 62 }],
    };
    let rejectRender!: (error: Error) => void;
    const renderJob = vi.fn(
      () => new Promise<never>((_resolve, reject) => { rejectRender = reject; }),
    );
    const getJob = vi.fn();
    render(
      <App
        api={createApi({
          listJobs: vi.fn().mockResolvedValue([reviewed]),
          renderJob,
          getJob,
        })}
      />,
    );

    await screen.findByText("实际预计 00:50");
    await userEvent.click(screen.getByRole("button", { name: "开始渲染" }));
    await waitFor(() => expect(renderJob).toHaveBeenCalledTimes(1));
    expect(readOnlyStoredRenderIntent()).toEqual({
      version: 1,
      jobId: "job-1",
      baselineRequestRevision: 10,
    });

    await act(async () => rejectRender(new ApiError(409, "review rejected")));

    expect(window.sessionStorage.length).toBe(0);
    expect(screen.getByText("当前状态：待复核")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "开始渲染" })).toBeEnabled();
    expect(screen.getByRole("alert")).toHaveTextContent("无法开始渲染。请先保存有效的回合复核。");
    expect(getJob).not.toHaveBeenCalled();
  });

  it("clears the render guard on a local RequestPreflightError without reconciliation", async () => {
    const reviewed = {
      ...baseJob,
      render_request_revision: 11,
      review: [{ start: 12, end: 62 }],
    };
    const getJob = vi.fn();
    const renderJob = vi.fn().mockRejectedValue(
      new RequestPreflightError(new TypeError("request could not be constructed")),
    );
    render(
      <App
        api={createApi({
          listJobs: vi.fn().mockResolvedValue([reviewed]),
          renderJob,
          getJob,
        })}
      />,
    );

    await screen.findByText("实际预计 00:50");
    await userEvent.click(screen.getByRole("button", { name: "开始渲染" }));

    expect(await screen.findByRole("alert")).toHaveTextContent("无法在本机开始渲染请求");
    expect(window.sessionStorage.length).toBe(0);
    expect(screen.getByText("当前状态：待复核")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "开始渲染" })).toBeEnabled();
    expect(getJob).not.toHaveBeenCalled();
  });

  it("does not post render when its recovery guard cannot be written and clears a stale guard", async () => {
    const reviewed = {
      ...baseJob,
      render_request_revision: 12,
      review: [{ start: 12, end: 62 }],
    };
    const storageKey = "badminton-highlight-editor:unresolved-render:v1";
    const renderJob = vi.fn();
    render(
      <App
        api={createApi({
          listJobs: vi.fn().mockResolvedValue([reviewed]),
          renderJob,
        })}
      />,
    );

    await screen.findByText("实际预计 00:50");
    window.sessionStorage.setItem(storageKey, JSON.stringify({
      version: 1,
      jobId: "job-1",
      baselineRequestRevision: 11,
    }));
    const setItemSpy = vi.spyOn(Storage.prototype, "setItem").mockImplementation(() => {
      throw new DOMException("storage denied", "SecurityError");
    });
    await userEvent.click(screen.getByRole("button", { name: "开始渲染" }));
    setItemSpy.mockRestore();

    expect(renderJob).not.toHaveBeenCalled();
    expect(window.sessionStorage.getItem(storageKey)).toBeNull();
    expect(screen.getByRole("alert")).toHaveTextContent("无法保存渲染恢复信息");
    expect(screen.getByRole("button", { name: "开始渲染" })).toBeEnabled();
  });

  it("does not post render when its recovery guard cannot be read back exactly", async () => {
    const reviewed = {
      ...baseJob,
      render_request_revision: 13,
      review: [{ start: 12, end: 62 }],
    };
    const renderJob = vi.fn();
    render(
      <App
        api={createApi({
          listJobs: vi.fn().mockResolvedValue([reviewed]),
          renderJob,
        })}
      />,
    );

    await screen.findByText("实际预计 00:50");
    const getItemSpy = vi.spyOn(Storage.prototype, "getItem").mockReturnValue(null);
    await userEvent.click(screen.getByRole("button", { name: "开始渲染" }));
    getItemSpy.mockRestore();

    expect(renderJob).not.toHaveBeenCalled();
    expect(screen.getByRole("alert")).toHaveTextContent("无法保存渲染恢复信息");
    expect(screen.getByRole("button", { name: "开始渲染" })).toBeEnabled();
  });

  it("exposes analysis report and individual rally downloads", async () => {
    const succeeded = {
      ...baseJob,
      status: "succeeded" as const,
      progress: 100,
      artifacts: {
        ...baseJob.artifacts,
        highlight: "/api/jobs/job-1/artifacts/highlight",
        report: "/api/jobs/job-1/artifacts/report",
        "clip-0001": "/api/jobs/job-1/artifacts/clip-0001",
      },
    };
    render(<App api={createApi({ listJobs: vi.fn().mockResolvedValue([succeeded]) })} />);

    expect(await screen.findByRole("link", { name: "下载分析报告" })).toHaveAttribute(
      "href",
      "/api/jobs/job-1/artifacts/report",
    );
    expect(screen.getByRole("link", { name: "下载单回合 1" })).toHaveAttribute(
      "href",
      "/api/jobs/job-1/artifacts/clip-0001",
    );
  });

  it("keeps polling render when the scheduler initially returns the old review-ready snapshot", async () => {
    const succeeded = {
      ...baseJob,
      status: "succeeded" as const,
      progress: 100,
      updated_at: "2026-08-12 09:03:00",
      artifacts: {
        analysis: "/api/jobs/job-1/artifacts/analysis",
        highlight: "/api/jobs/job-1/artifacts/highlight",
      },
    };
    const getJob = vi
      .fn()
      .mockResolvedValueOnce(baseJob)
      .mockResolvedValueOnce(baseJob)
      .mockResolvedValueOnce(succeeded);
    const api = createApi({
      listJobs: vi.fn().mockResolvedValue([baseJob]),
      saveReview: vi.fn().mockResolvedValue(baseJob),
      getJob,
    });
    const user = userEvent.setup();
    render(<App api={api} pollIntervalMs={5} />);

    await screen.findByText("实际预计 01:54");
    await user.click(screen.getByRole("button", { name: "保存复核" }));
    await user.click(screen.getByRole("button", { name: "开始渲染" }));

    expect(await screen.findByRole("link", { name: "下载高光视频" })).toBeInTheDocument();
    expect(getJob).toHaveBeenCalledTimes(3);
  });

  it("validates positive target duration and labels all six weights", async () => {
    const api = createApi();
    const user = userEvent.setup();
    render(<App api={api} />);

    for (const label of ["多拍权重", "杀球权重", "移动权重", "球速权重", "转换权重", "落点权重"]) {
      expect(screen.getByLabelText(label)).toBeInTheDocument();
    }
    await user.upload(
      screen.getByLabelText("原始比赛视频"),
      new File(["video"], "match.mp4", { type: "video/mp4" }),
    );
    await user.clear(screen.getByLabelText("目标时长（分钟）"));
    await user.type(screen.getByLabelText("目标时长（分钟）"), "0");
    await user.click(screen.getByRole("button", { name: "创建分析任务" }));

    expect(await screen.findByRole("alert")).toHaveTextContent("目标时长必须大于 0");
    expect(api.createJob).not.toHaveBeenCalled();
  });
});
