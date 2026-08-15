import {
  ArrowClockwise,
  CheckCircle,
  DownloadSimple,
  FilmSlate,
  HardDrives,
  Lightning,
} from "@phosphor-icons/react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { MouseEvent as ReactMouseEvent } from "react";

import { ApiError, RequestPreflightError, apiClient } from "./api";
import { AnalysisControls, COMPREHENSIVE_WEIGHTS } from "./components/AnalysisControls";
import { ProgressPanel, statusLabels } from "./components/ProgressPanel";
import { RallyReview } from "./components/RallyReview";
import { UploadPanel } from "./components/UploadPanel";
import type {
  AnalysisArtifact,
  ApiPort,
  JobResponse,
  PersonDetectorConfig,
  RallyInterval,
  ReviewedRally,
  ScoreWeights,
  TargetPoint,
} from "./types";

interface AppProps {
  api?: ApiPort;
  pollIntervalMs?: number;
}

type Operation = "analyze" | "render" | null;

interface AnalysisSelectionIntent {
  jobId: string;
  requestRevision: number;
  baselineAnalysisRevision: number;
}

interface UnresolvedSchedulingIntent {
  authoritative: JobResponse;
  baselineAnalysisRevision: number;
  baselineRequestRevision: number;
  successKind: SchedulingSuccessKind;
  adoptSelection: boolean;
}

type SchedulingSuccessKind = "selection_updated" | "review_saved" | null;

interface PersistedSchedulingIntent {
  version: 1;
  jobId: string;
  baselineAnalysisRevision: number;
  baselineRequestRevision: number;
  adoptSelection: boolean;
}

interface UnresolvedRenderIntent {
  authoritative: JobResponse;
  baselineRequestRevision: number;
}

interface PersistedRenderIntent {
  version: 1;
  jobId: string;
  baselineRequestRevision: number;
}

const runningStatuses = new Set(["queued", "preprocessing", "analyzing", "rendering"]);
const analyzingStatuses = new Set(["queued", "preprocessing", "analyzing"]);
const automaticReconciliationAttempts = 3;
const schedulingIntentStorageKey =
  "badminton-highlight-editor:unresolved-scheduling:v1";
const renderIntentStorageKey =
  "badminton-highlight-editor:unresolved-render:v1";
const unresolvedSchedulingMessage =
  "无法确认重新分析是否已开始。当前结果已保留，请重新检查状态。";
const schedulingIntentStorageError =
  "无法保存刷新恢复信息，请检查浏览器存储权限或空间后重试。";
const requestPreflightError =
  "无法在本机开始分析请求，请刷新后重试。";
const unresolvedRenderMessage =
  "无法确认渲染是否已开始。当前结果已保留，请重新检查状态。";
const renderIntentStorageError =
  "无法保存渲染恢复信息，请检查浏览器存储权限或空间后重试。";
const renderRequestPreflightError =
  "无法在本机开始渲染请求，请刷新后重试。";
const realYoloPersonDetectorConfig = {
  provider: "ultralytics",
  model: "yolo11n.pt",
  device: "cpu",
} satisfies PersonDetectorConfig;

export function App({ api = apiClient, pollIntervalMs = 1500 }: AppProps) {
  const [loading, setLoading] = useState(true);
  const [job, setJob] = useState<JobResponse | null>(null);
  const [analysis, setAnalysis] = useState<AnalysisArtifact | null>(null);
  const [detectorStatusCurrent, setDetectorStatusCurrent] = useState(false);
  const [rallies, setRallies] = useState<ReviewedRally[]>([]);
  const [source, setSource] = useState<File | null>(null);
  const [reference, setReference] = useState<File | null>(null);
  const [targetMinutes, setTargetMinutes] = useState("1");
  const [weights, setWeights] = useState<ScoreWeights>(COMPREHENSIVE_WEIGHTS);
  const [roi, setRoi] = useState<[string, string, string, string]>(["0", "0", "1920", "1080"]);
  const [analysisMode, setAnalysisMode] = useState<"whole_match" | "target_player">("whole_match");
  const [targetPoint, setTargetPoint] = useState<TargetPoint | null>(null);
  const [targetMarkerPosition, setTargetMarkerPosition] = useState<{ left: number; top: number } | null>(null);
  const [selectingTarget, setSelectingTarget] = useState(false);
  const [targetSelectionError, setTargetSelectionError] = useState<string | null>(null);
  const [roiConfirmed, setRoiConfirmed] = useState(false);
  const [operation, setOperation] = useState<Operation>(null);
  const [analysisRunGeneration, setAnalysisRunGeneration] = useState(0);
  const [creating, setCreating] = useState(false);
  const [schedulingPending, setSchedulingPending] = useState(false);
  const [unresolvedScheduling, setUnresolvedScheduling] =
    useState<UnresolvedSchedulingIntent | null>(null);
  const [checkingScheduling, setCheckingScheduling] = useState(false);
  const [unresolvedRender, setUnresolvedRender] =
    useState<UnresolvedRenderIntent | null>(null);
  const [checkingRender, setCheckingRender] = useState(false);
  const [renderPending, setRenderPending] = useState(false);
  const [reviewSaved, setReviewSaved] = useState(false);
  const analysisSelectionIntent = useRef<AnalysisSelectionIntent | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);
  const [successMessage, setSuccessMessage] = useState<string | null>(null);
  const videoRef = useRef<HTMLVideoElement>(null);
  const analysisLoadedFor = useRef<string | null>(null);
  const analysisBaselineRevision = useRef<number | null>(null);
  const actionControllerRef = useRef<AbortController | null>(null);
  const schedulingPendingRef = useRef(false);
  const unresolvedSchedulingRef = useRef<UnresolvedSchedulingIntent | null>(null);
  const unresolvedRenderRef = useRef<UnresolvedRenderIntent | null>(null);
  const renderPendingRef = useRef(false);
  const objectUrlRef = useRef<string | null>(null);
  const [sourcePreview, setSourcePreview] = useState<string | undefined>();

  const loadJobs = useCallback(
    async (signal?: AbortSignal) => {
      setLoading(true);
      setLoadError(null);
      try {
        const jobs = await api.listJobs(signal);
        const current = jobs.at(-1) ?? null;
        setJob(current);
        const persisted = readPersistedSchedulingIntent();
        const persistedRender = readPersistedRenderIntent();
        if (!current) {
          clearPersistedSchedulingIntent();
          clearPersistedRenderIntent();
          unresolvedSchedulingRef.current = null;
          setUnresolvedScheduling(null);
          unresolvedRenderRef.current = null;
          setUnresolvedRender(null);
          setOperation(null);
          return;
        }
        if (persistedRender?.jobId === current.job_id) {
          if (isAdvancedRenderSnapshot(current, persistedRender)) {
            clearPersistedRenderIntent();
            unresolvedRenderRef.current = null;
            setUnresolvedRender(null);
            setCheckingRender(false);
            setActionError(null);
            setOperation(current.status === "rendering" ? "render" : null);
          } else if (isRestorableRenderBaseline(current, persistedRender)) {
            const unresolved = unresolvedRenderFromPersisted(current, persistedRender);
            unresolvedRenderRef.current = unresolved;
            setUnresolvedRender(unresolved);
            setOperation(null);
            setSuccessMessage(null);
            setActionError(unresolvedRenderMessage);
          } else {
            clearPersistedRenderIntent();
            unresolvedRenderRef.current = null;
            setUnresolvedRender(null);
            setOperation(operationFor(current));
          }
          if (persisted) clearPersistedSchedulingIntent();
          unresolvedSchedulingRef.current = null;
          setUnresolvedScheduling(null);
        } else if (persisted?.jobId === current.job_id) {
          if (persistedRender) clearPersistedRenderIntent();
          if (isAdvancedSchedulingSnapshot(current, persisted)) {
            clearPersistedSchedulingIntent();
            unresolvedSchedulingRef.current = null;
            setUnresolvedScheduling(null);
            setActionError(null);
            analysisSelectionIntent.current = persisted.adoptSelection
              ? {
                  jobId: current.job_id,
                  requestRevision: current.analysis_request_revision,
                  baselineAnalysisRevision: persisted.baselineAnalysisRevision,
                }
              : null;
            analysisLoadedFor.current = null;
            analysisBaselineRevision.current = persisted.baselineAnalysisRevision;
            setAnalysis(null);
            setRallies([]);
            setReviewSaved(false);
            setAnalysisRunGeneration((generation) => generation + 1);
            const alreadyCompleted =
              current.status === "review_ready" &&
              current.analysis_revision > persisted.baselineAnalysisRevision;
            setOperation(alreadyCompleted ? null : operationFor(current) ?? "analyze");
            setSuccessMessage(null);
          } else if (isRestorableSchedulingBaseline(current, persisted)) {
            const unresolved = unresolvedFromPersisted(current, persisted);
            unresolvedSchedulingRef.current = unresolved;
            setUnresolvedScheduling(unresolved);
            analysisBaselineRevision.current = persisted.baselineAnalysisRevision;
            setOperation(null);
            setSuccessMessage(null);
            setActionError(unresolvedSchedulingMessage);
          } else {
            clearPersistedSchedulingIntent();
            unresolvedSchedulingRef.current = null;
            setUnresolvedScheduling(null);
            setOperation(operationFor(current));
          }
        } else {
          if (persisted) clearPersistedSchedulingIntent();
          if (persistedRender) clearPersistedRenderIntent();
          unresolvedSchedulingRef.current = null;
          setUnresolvedScheduling(null);
          unresolvedRenderRef.current = null;
          setUnresolvedRender(null);
          setOperation(operationFor(current));
        }
        if (current) {
          setTargetMinutes(trimNumber(current.target_duration_s / 60));
          setWeights(completeWeights(current.weights));
          restoreAnalysisConfig(current.config, setRoi, setAnalysisMode, setTargetPoint);
          if (!unresolvedSchedulingRef.current && operationFor(current) === "analyze") {
            analysisBaselineRevision.current = current.analysis_revision;
          }
        }
      } catch (error) {
        if (!isAbort(error)) setLoadError("无法读取本机任务。请确认后端服务已启动。");
      } finally {
        if (!signal?.aborted) setLoading(false);
      }
    },
    [api],
  );

  useEffect(() => {
    const controller = new AbortController();
    void loadJobs(controller.signal);
    return () => controller.abort();
  }, [loadJobs]);

  useEffect(
    () => () => {
      actionControllerRef.current?.abort();
    },
    [],
  );

  const beginAction = (): AbortController | null => {
    if (schedulingPendingRef.current) return null;
    actionControllerRef.current?.abort();
    const controller = new AbortController();
    actionControllerRef.current = controller;
    return controller;
  };

  const discardLoadedAnalysis = useCallback(() => {
    setAnalysis(null);
    setDetectorStatusCurrent(false);
    setRallies([]);
    setReviewSaved(false);
  }, []);

  const acceptScheduledAnalysis = (
    accepted: JobResponse,
    baselineAnalysisRevision: number,
    successKind: SchedulingSuccessKind = null,
    adoptSelection = false,
  ) => {
    clearPersistedSchedulingIntent();
    unresolvedSchedulingRef.current = null;
    setUnresolvedScheduling(null);
    setCheckingScheduling(false);
    setActionError(null);
    analysisSelectionIntent.current = adoptSelection
      ? {
          jobId: accepted.job_id,
          requestRevision: accepted.analysis_request_revision,
          baselineAnalysisRevision,
        }
      : null;
    analysisLoadedFor.current = null;
    analysisBaselineRevision.current = baselineAnalysisRevision;
    discardLoadedAnalysis();
    setAnalysisRunGeneration((generation) => generation + 1);
    const alreadyCompleted =
      accepted.status === "review_ready" &&
      accepted.analysis_revision > baselineAnalysisRevision;
    setOperation(alreadyCompleted ? null : "analyze");
    setJob(accepted);
    setSuccessMessage(successMessageFor(successKind));
  };

  const waitForAcceptedScheduling = async (
    jobId: string,
    baselineRequestRevision: number,
    signal: AbortSignal,
  ): Promise<JobResponse | null> => {
    for (let attempt = 0; attempt < automaticReconciliationAttempts; attempt += 1) {
      if (signal.aborted) return null;
      try {
        const current = await api.getJob(jobId, signal);
        if (
          current.job_id === jobId &&
          Number.isInteger(current.analysis_request_revision) &&
          current.analysis_request_revision > baselineRequestRevision &&
          isCompatibleSchedulingStatus(current.status)
        ) return current;
      } catch (error) {
        if (isAbort(error)) return null;
      }
      if (attempt === automaticReconciliationAttempts - 1) return null;
      const continued = await waitForDelay(pollIntervalMs, signal);
      if (!continued) return null;
    }
    return null;
  };

  const scheduleAnalysis = async (
    authoritative: JobResponse,
    controller: AbortController,
    options: {
      successKind?: SchedulingSuccessKind;
      rejection: string;
      adoptSelection?: boolean;
    },
  ): Promise<boolean> => {
    setDetectorStatusCurrent(false);
    const baselineAnalysisRevision = authoritative.analysis_revision;
    const baselineRequestRevision = authoritative.analysis_request_revision;
    const unresolved = {
      authoritative,
      baselineAnalysisRevision,
      baselineRequestRevision,
      successKind: options.successKind ?? null,
      adoptSelection: options.adoptSelection ?? false,
    };
    if (!persistSchedulingIntent(unresolved)) {
      schedulingPendingRef.current = false;
      setSchedulingPending(false);
      unresolvedSchedulingRef.current = null;
      setUnresolvedScheduling(null);
      setCheckingScheduling(false);
      analysisSelectionIntent.current = null;
      setJob(authoritative);
      setSuccessMessage(null);
      setActionError(schedulingIntentStorageError);
      return false;
    }
    schedulingPendingRef.current = true;
    setSchedulingPending(true);
    let accepted: JobResponse | null = null;
    try {
      let configured: JobResponse;
      try {
        configured = await api.configurePersonDetector(
          authoritative.job_id,
          realYoloPersonDetectorConfig,
          controller.signal,
        );
        if (
          controller.signal.aborted ||
          configured.job_id !== authoritative.job_id ||
          !hasRealYoloPersonDetectorConfig(configured.config)
        ) {
          throw new Error("real YOLO configuration was not authoritatively persisted");
        }
      } catch (error) {
        if (controller.signal.aborted) return false;
        clearPersistedSchedulingIntent();
        analysisSelectionIntent.current = null;
        setJob(authoritative);
        setSuccessMessage(null);
        setActionError("无法确认真实 YOLO 配置是否已保存，请刷新任务状态后重试。");
        return false;
      }
      try {
        const response = await api.analyzeJob(configured.job_id, controller.signal);
        if (controller.signal.aborted) return false;
        if (
          response.job_id !== authoritative.job_id ||
          !Number.isInteger(response.analysis_request_revision) ||
          response.analysis_request_revision <= baselineRequestRevision
        ) {
          throw new Error("analysis scheduling response did not advance its request revision");
        }
        accepted = response;
      } catch (error) {
        if (controller.signal.aborted) {
          return false;
        }
        if (error instanceof RequestPreflightError) {
          clearPersistedSchedulingIntent();
          analysisSelectionIntent.current = null;
          setJob(authoritative);
          if (analysis) {
            setRallies(
              restoreReviewedRallies(
                analysis,
                authoritative.review,
                authoritative.boundary_edits ?? [],
              ),
            );
          }
          setReviewSaved(Boolean(authoritative.review?.length));
          setSuccessMessage(authoritative.review?.length ? "复核已保存" : null);
          setActionError(requestPreflightError);
          return false;
        }
        if (!(error instanceof ApiError)) {
          accepted = await waitForAcceptedScheduling(
            authoritative.job_id,
            baselineRequestRevision,
            controller.signal,
          );
          if (!accepted) {
            setJob(authoritative);
            unresolvedSchedulingRef.current = unresolved;
            setUnresolvedScheduling(unresolved);
            setSuccessMessage(null);
            setActionError(unresolvedSchedulingMessage);
            return false;
          }
        } else {
          clearPersistedSchedulingIntent();
          analysisSelectionIntent.current = null;
          setJob(authoritative);
          if (analysis) {
            setRallies(
              restoreReviewedRallies(
                analysis,
                authoritative.review,
                authoritative.boundary_edits ?? [],
              ),
            );
          }
          setReviewSaved(Boolean(authoritative.review?.length));
          setSuccessMessage(authoritative.review?.length ? "复核已保存" : null);
          setActionError(options.rejection);
          return false;
        }
      }
      acceptScheduledAnalysis(
        accepted,
        baselineAnalysisRevision,
        options.successKind ?? null,
        options.adoptSelection ?? false,
      );
      return true;
    } finally {
      schedulingPendingRef.current = false;
      setSchedulingPending(false);
    }
  };

  const reconcileUnresolvedScheduling = async () => {
    const intent = unresolvedScheduling;
    if (!intent || checkingScheduling) return;
    const controller = beginAction();
    if (!controller) return;
    setCheckingScheduling(true);
    try {
      const current = await api.getJob(intent.authoritative.job_id, controller.signal);
      if (controller.signal.aborted || unresolvedSchedulingRef.current !== intent) return;
      if (isAdvancedSchedulingSnapshot(current, persistedFromUnresolved(intent))) {
        acceptScheduledAnalysis(
          current,
          intent.baselineAnalysisRevision,
          intent.successKind,
          intent.adoptSelection,
        );
        return;
      }
      if (current.job_id !== intent.authoritative.job_id) {
        setActionError(unresolvedSchedulingMessage);
      } else if (!isRestorableSchedulingBaseline(current, persistedFromUnresolved(intent))) {
        clearPersistedSchedulingIntent();
        unresolvedSchedulingRef.current = null;
        setUnresolvedScheduling(null);
        setJob(current);
        setOperation(operationFor(current));
        setActionError("任务状态已变化，请按当前公开状态继续。");
        return;
      }
      setActionError(unresolvedSchedulingMessage);
    } catch (error) {
      if (error instanceof ApiError && error.status === 404) {
        clearPersistedSchedulingIntent();
        unresolvedSchedulingRef.current = null;
        setUnresolvedScheduling(null);
        setJob(null);
        setOperation(null);
        discardLoadedAnalysis();
        setReviewSaved(false);
        setSuccessMessage(null);
        setActionError("原任务已不存在，请重新创建任务。");
      } else if (!isAbort(error)) {
        setActionError(unresolvedSchedulingMessage);
      }
    } finally {
      if (!controller.signal.aborted) setCheckingScheduling(false);
      if (actionControllerRef.current === controller) actionControllerRef.current = null;
    }
  };

  const acceptScheduledRender = (accepted: JobResponse) => {
    clearPersistedRenderIntent();
    unresolvedRenderRef.current = null;
    setUnresolvedRender(null);
    setCheckingRender(false);
    setActionError(null);
    setJob(accepted);
    setOperation(accepted.status === "rendering" ? "render" : null);
  };

  const waitForAcceptedRender = async (
    jobId: string,
    baselineRequestRevision: number,
    signal: AbortSignal,
  ): Promise<JobResponse | null> => {
    const intent: PersistedRenderIntent = {
      version: 1,
      jobId,
      baselineRequestRevision,
    };
    for (let attempt = 0; attempt < automaticReconciliationAttempts; attempt += 1) {
      if (signal.aborted) return null;
      try {
        const current = await api.getJob(jobId, signal);
        if (isAdvancedRenderSnapshot(current, intent)) return current;
      } catch (error) {
        if (isAbort(error)) return null;
      }
      if (attempt === automaticReconciliationAttempts - 1) return null;
      const continued = await waitForDelay(pollIntervalMs, signal);
      if (!continued) return null;
    }
    return null;
  };

  const reconcileUnresolvedRender = async () => {
    const intent = unresolvedRender;
    if (!intent || checkingRender) return;
    const controller = beginAction();
    if (!controller) return;
    setCheckingRender(true);
    try {
      const current = await api.getJob(intent.authoritative.job_id, controller.signal);
      if (controller.signal.aborted || unresolvedRenderRef.current !== intent) return;
      const persisted = persistedRenderFromUnresolved(intent);
      if (isAdvancedRenderSnapshot(current, persisted)) {
        acceptScheduledRender(current);
        return;
      }
      if (current.job_id !== intent.authoritative.job_id) {
        setActionError(unresolvedRenderMessage);
      } else if (!isRestorableRenderBaseline(current, persisted)) {
        setActionError(unresolvedRenderMessage);
      }
      setActionError(unresolvedRenderMessage);
    } catch (error) {
      if (error instanceof ApiError && error.status === 404) {
        clearPersistedRenderIntent();
        unresolvedRenderRef.current = null;
        setUnresolvedRender(null);
        setJob(null);
        setOperation(null);
        discardLoadedAnalysis();
        setReviewSaved(false);
        setSuccessMessage(null);
        setActionError("原任务已不存在，请重新创建任务。");
      } else if (!isAbort(error)) {
        setActionError(unresolvedRenderMessage);
      }
    } finally {
      if (!controller.signal.aborted) setCheckingRender(false);
      if (actionControllerRef.current === controller) actionControllerRef.current = null;
    }
  };

  useEffect(() => {
    if (!source) {
      if (objectUrlRef.current) URL.revokeObjectURL(objectUrlRef.current);
      objectUrlRef.current = null;
      setSourcePreview(undefined);
      return;
    }
    const url = URL.createObjectURL(source);
    objectUrlRef.current = url;
    setSourcePreview(url);
    return () => {
      URL.revokeObjectURL(url);
      if (objectUrlRef.current === url) objectUrlRef.current = null;
    };
  }, [source]);

  const previewSource = sourcePreview ?? (
    job?.source_preview ? api.artifactUrl(job.source_preview) : undefined
  );

  const refreshTargetMarker = useCallback(() => {
    const video = videoRef.current;
    setTargetMarkerPosition(
      video && targetPoint ? targetMarkerPositionFor(video, targetPoint) : null,
    );
  }, [targetPoint]);

  useEffect(() => {
    refreshTargetMarker();
    const video = videoRef.current;
    const observer =
      video && typeof ResizeObserver !== "undefined"
        ? new ResizeObserver(refreshTargetMarker)
        : null;
    if (video && observer) observer.observe(video);
    window.addEventListener("resize", refreshTargetMarker);
    return () => {
      observer?.disconnect();
      window.removeEventListener("resize", refreshTargetMarker);
    };
  }, [previewSource, refreshTargetMarker]);

  const selectTargetFromVideo = (event: ReactMouseEvent<HTMLVideoElement>) => {
    if (!selectingTarget) return;
    const video = event.currentTarget;
    const point = normalizedVideoPoint(video, event.clientX, event.clientY);
    if (!point) {
      setTargetSelectionError("请选择视频画面内容，黑边区域不能用于目标选择。");
      return;
    }
    setTargetPoint(point);
    setTargetMarkerPosition(targetMarkerPositionFor(video, point));
    setSelectingTarget(false);
    setTargetSelectionError(null);
    setActionError(null);
  };

  useEffect(() => {
    if (
      !job ||
      operation === "analyze" ||
      job.status !== "review_ready" ||
      !job.artifacts.analysis
    ) return;
    const artifactPath = job.artifacts.analysis;
    const expectedRevision = job.analysis_revision;
    const artifactIdentity = `${job.job_id}:${expectedRevision}:${artifactPath}:${analysisRunGeneration}`;
    if (analysisLoadedFor.current === artifactIdentity) return;
    const controller = new AbortController();
    analysisLoadedFor.current = artifactIdentity;
    discardLoadedAnalysis();
    if (!unresolvedSchedulingRef.current && !unresolvedRenderRef.current) {
      setActionError(null);
    }
    api
      .getAnalysis(artifactPath, expectedRevision, controller.signal)
      .then((result) => {
        if (controller.signal.aborted) return;
        if (
          result.schema !== "badminton-highlight-analysis" ||
          !result.complete ||
          result.job_id !== job.job_id ||
          result.analysis_revision !== expectedRevision
        ) {
          throw new Error("invalid analysis artifact");
        }
        setAnalysis(result);
        setDetectorStatusCurrent(true);
        const intent = analysisSelectionIntent.current;
        const adoptSelection = Boolean(
          intent &&
          intent.jobId === job.job_id &&
          intent.requestRevision === job.analysis_request_revision &&
          expectedRevision > intent.baselineAnalysisRevision,
        );
        setRallies(
          restoreReviewedRallies(
            result,
            adoptSelection ? null : job.review,
            job.boundary_edits ?? [],
          ),
        );
        if (adoptSelection) analysisSelectionIntent.current = null;
        setReviewSaved(!adoptSelection && Boolean(job.review?.length));
      })
      .catch((error) => {
        if (!isAbort(error)) {
          const intent = analysisSelectionIntent.current;
          if (
            intent?.jobId === job.job_id &&
            intent.requestRevision === job.analysis_request_revision
          ) {
            analysisSelectionIntent.current = null;
          }
          analysisLoadedFor.current = null;
          discardLoadedAnalysis();
          setActionError("无法加载分析结果，请重试分析。");
        }
      });
    return () => controller.abort();
  }, [analysisRunGeneration, api, discardLoadedAnalysis, job, operation]);

  useEffect(() => {
    if (
      schedulingPending ||
      unresolvedScheduling ||
      unresolvedRender ||
      !job ||
      (!operation && !runningStatuses.has(job.status))
    ) return;
    const controller = new AbortController();
    let timer: number | undefined;
    const poll = async () => {
      try {
        const next = await api.getJob(job.job_id, controller.signal);
        if (controller.signal.aborted) return;
        setJob(next);
        const intent = analysisSelectionIntent.current;
        if (
          intent?.jobId === next.job_id &&
          intent.requestRevision !== next.analysis_request_revision
        ) {
          analysisSelectionIntent.current = null;
        }
        if (next.status === "failed") {
          analysisSelectionIntent.current = null;
          setOperation(null);
          setActionError("任务处理失败。可调整参数后重试。");
          return;
        }
        if (next.status === "cancelled") {
          analysisSelectionIntent.current = null;
          setOperation(null);
          return;
        }
        if (
          next.status === "succeeded" ||
          (next.status === "review_ready" &&
            operation !== "render" &&
            (operation !== "analyze" ||
              (analysisBaselineRevision.current !== null &&
                next.analysis_revision > analysisBaselineRevision.current)))
        ) {
          setOperation(null);
          return;
        }
        timer = window.setTimeout(poll, pollIntervalMs);
      } catch (error) {
        if (!isAbort(error)) {
          setOperation(null);
          setActionError("无法刷新任务状态，请稍后重试。");
        }
      }
    };

    void poll();
    return () => {
      controller.abort();
      if (timer !== undefined) window.clearTimeout(timer);
    };
  }, [
    analysisRunGeneration,
    api,
    job?.job_id,
    operation,
    pollIntervalMs,
    schedulingPending,
    unresolvedScheduling,
    unresolvedRender,
  ]);

  const createJob = async () => {
    clearPersistedSchedulingIntent();
    setActionError(null);
    setSuccessMessage(null);
    const duration = Number(targetMinutes);
    if (!source) {
      setActionError("请选择原始比赛视频。");
      return;
    }
    if (!Number.isFinite(duration) || duration <= 0) {
      setActionError("目标时长必须大于 0。");
      return;
    }
    if (sumWeights(weights) <= 0) {
      setActionError("六项权重之和必须大于 0。");
      return;
    }
    const numericRoi = roi.map(Number);
    if (!roiConfirmed || numericRoi.some((value) => !Number.isInteger(value) || value < 0) || numericRoi[2] <= 0 || numericRoi[3] <= 0) {
      setActionError("请填写并确认有效的主场地 ROI。");
      return;
    }
    if (analysisMode === "target_player" && !targetPoint) {
      setActionError("请先选择目标球员，再创建分析任务。");
      return;
    }

    const controller = beginAction();
    if (!controller) return;
    setCreating(true);
    try {
      const created = await api.createJob(
        {
          source,
          reference: reference ?? undefined,
          targetMinutes: duration,
          weights,
          analysisConfig: {
            roi: numericRoi,
            mode: analysisMode,
            person_detector: realYoloPersonDetectorConfig,
            ...(analysisMode === "target_player" && targetPoint ? { target_point: targetPoint } : {}),
          },
        },
        controller.signal,
      );
      if (controller.signal.aborted) return;
      setJob(created);
      setAnalysis(null);
      setRallies([]);
      setReviewSaved(false);
      analysisLoadedFor.current = null;
      analysisBaselineRevision.current = created.analysis_revision;
      await scheduleAnalysis(created, controller, {
        rejection: "任务已创建，但无法开始分析。请刷新任务状态后重试。",
      });
    } catch (error) {
      if (!isAbort(error)) setActionError("无法创建分析任务。请检查视频格式和后端服务。");
    } finally {
      if (!controller.signal.aborted) setCreating(false);
      if (actionControllerRef.current === controller) actionControllerRef.current = null;
    }
  };

  const updateSelectionAndAnalyze = async () => {
    if (!job) return;
    if (analysisMode === "target_player" && !targetPoint) {
      setActionError("请先在代表帧中重新选择目标球员。");
      return;
    }
    setActionError(null);
    const controller = beginAction();
    if (!controller) return;
    try {
      const updated = await api.updateSelection(
        job.job_id,
        analysisMode === "whole_match"
          ? { mode: "whole_match" }
          : { mode: "target_player", target_point: targetPoint! },
        controller.signal,
      );
      if (controller.signal.aborted) return;
      const accepted = await scheduleAnalysis(updated, controller, {
        successKind: "selection_updated",
        rejection: "分析对象已更新，但无法开始重新分析。请刷新任务状态后重试。",
      });
      if (accepted && analysisMode === "whole_match") {
        setTargetPoint(null);
        setTargetMarkerPosition(null);
        setSelectingTarget(false);
      }
    } catch (error) {
      if (!isAbort(error)) setActionError("无法更新目标点，请刷新任务状态后重试。");
    } finally {
      if (actionControllerRef.current === controller) actionControllerRef.current = null;
    }
  };

  const saveReview = async () => {
    if (!job) return;
    setActionError(null);
    setSuccessMessage(null);
    const duration = Number(targetMinutes);
    const selected = rallies
      .filter((rally) => rally.selected)
      .map(({ start, end }) => ({ start, end }));
    const reviewError = validateReview(selected, duration, weights);
    if (reviewError) {
      setActionError(reviewError);
      return;
    }

    const controller = beginAction();
    if (!controller) return;
    try {
      const changedParameters =
        Math.abs(duration * 60 - job.target_duration_s) > 0.001 ||
        !sameWeights(weights, completeWeights(job.weights));
      const updated = await api.saveReview(
        job.job_id,
        changedParameters
          ? {
              selection_override: selected,
              boundary_edits: [],
              target_minutes: duration,
              weights,
            }
          : { rallies: selected, target_minutes: duration, weights },
        controller.signal,
      );
      if (controller.signal.aborted) return;
      setReviewSaved(true);
      setSuccessMessage("复核已保存");
      if (changedParameters) {
        await scheduleAnalysis(updated, controller, {
          successKind: "review_saved",
          rejection: "复核已保存，但无法开始重新分析。请刷新任务状态后重试。",
          adoptSelection: true,
        });
      } else {
        setJob(updated);
      }
    } catch (error) {
      if (!isAbort(error)) setActionError("无法保存复核。请检查区间是否完整且互不重叠。");
    } finally {
      if (actionControllerRef.current === controller) actionControllerRef.current = null;
    }
  };

  const renderHighlight = async () => {
    if (!job || renderPendingRef.current) return;
    clearPersistedSchedulingIntent();
    clearPersistedRenderIntent();
    setActionError(null);
    setSuccessMessage(null);
    const controller = beginAction();
    if (!controller) return;
    renderPendingRef.current = true;
    setRenderPending(true);
    const authoritative = job;
    const baselineRequestRevision = authoritative.render_request_revision;
    const unresolved = { authoritative, baselineRequestRevision };
    if (!persistRenderIntent(unresolved)) {
      renderPendingRef.current = false;
      setRenderPending(false);
      if (actionControllerRef.current === controller) actionControllerRef.current = null;
      setActionError(renderIntentStorageError);
      return;
    }
    try {
      let accepted: JobResponse | null = null;
      try {
        const response = await api.renderJob(authoritative.job_id, controller.signal);
        if (controller.signal.aborted) return;
        if (!isAdvancedRenderSnapshot(response, persistedRenderFromUnresolved(unresolved))) {
          throw new Error("render scheduling response did not advance its request revision");
        }
        accepted = response;
      } catch (error) {
        if (controller.signal.aborted) return;
        if (error instanceof RequestPreflightError) {
          clearPersistedRenderIntent();
          setJob(authoritative);
          setActionError(renderRequestPreflightError);
          return;
        }
        if (error instanceof ApiError) {
          clearPersistedRenderIntent();
          setJob(authoritative);
          setActionError("无法开始渲染。请先保存有效的回合复核。");
          return;
        }
        accepted = await waitForAcceptedRender(
          authoritative.job_id,
          baselineRequestRevision,
          controller.signal,
        );
        if (!accepted) {
          setJob(authoritative);
          unresolvedRenderRef.current = unresolved;
          setUnresolvedRender(unresolved);
          setActionError(unresolvedRenderMessage);
          return;
        }
      }
      acceptScheduledRender(accepted);
    } catch (error) {
      if (!isAbort(error)) setActionError("无法开始渲染。请先保存有效的回合复核。");
    } finally {
      renderPendingRef.current = false;
      setRenderPending(false);
      if (actionControllerRef.current === controller) actionControllerRef.current = null;
    }
  };

  const cancelJob = async () => {
    if (!job) return;
    clearPersistedSchedulingIntent();
    setActionError(null);
    const controller = beginAction();
    if (!controller) return;
    try {
      await api.cancelJob(job.job_id, controller.signal);
      if (controller.signal.aborted) return;
      setSuccessMessage("已请求取消，等待当前处理阶段安全停止");
    } catch (error) {
      if (!isAbort(error)) setActionError("当前任务无法取消，可能已结束。");
    } finally {
      if (actionControllerRef.current === controller) actionControllerRef.current = null;
    }
  };

  const retryAnalyze = async () => {
    if (!job) return;
    setActionError(null);
    const controller = beginAction();
    if (!controller) return;
    try {
      await scheduleAnalysis(job, controller, {
        rejection: "无法重试分析，请刷新任务状态后再试。",
      });
    } finally {
      if (actionControllerRef.current === controller) actionControllerRef.current = null;
    }
  };

  const actualDuration = useMemo(
    () => rallies.filter((rally) => rally.selected).reduce((sum, rally) => sum + rally.end - rally.start, 0),
    [rallies],
  );
  const selectedCount = rallies.filter((rally) => rally.selected).length;
  const mutationsLocked = unresolvedScheduling !== null || unresolvedRender !== null;
  const activeWork = schedulingPending || renderPending || Boolean(operation) || Boolean(
    !mutationsLocked && job && runningStatuses.has(job.status),
  );
  const isRunning = mutationsLocked || activeWork;
  const highlightPath = job?.artifacts.highlight;
  const reportPath = job?.artifacts.report;
  const clipArtifacts = Object.entries(job?.artifacts ?? {}).filter(([name]) => name.startsWith("clip-"));
  const personDetector = (
    detectorStatusCurrent &&
    analysis &&
    job &&
    analysis.job_id === job.job_id &&
    analysis.analysis_revision === job.analysis_revision
  ) ? analysis.models?.person_detector : undefined;

  return (
    <div className="app-shell">
      <header className="top-bar">
        <a className="brand" href="#workspace" aria-label="界内高光工作台首页">
          <span className="brand-mark" aria-hidden="true"><Lightning size={18} weight="fill" /></span>
          <span><strong>界内</strong><small>羽毛球高光工作台</small></span>
        </a>
        <div className="local-indicator"><HardDrives size={17} aria-hidden="true" />本机处理</div>
        <div className="header-status" aria-live="polite">
          {job
            ? `当前状态：${mutationsLocked ? "待确认" : statusLabels[job.status]}`
            : loading
              ? "读取任务"
              : "未创建任务"}
        </div>
      </header>

      <main id="workspace" className="workspace">
        <aside className="left-rail">
          <UploadPanel
            source={source}
            reference={reference}
            busy={creating || activeWork}
            locked={mutationsLocked}
            onSourceChange={(file) => {
              setSource(file);
              setTargetPoint(null);
              setTargetMarkerPosition(null);
              setSelectingTarget(false);
              setTargetSelectionError(null);
              setActionError(null);
            }}
            onReferenceChange={setReference}
            onCreate={() => void createJob()}
          />
          <AnalysisControls
            targetMinutes={targetMinutes}
            weights={weights}
            roi={roi}
            mode={analysisMode}
            personDetector={personDetector}
            roiConfirmed={roiConfirmed}
            disabled={creating || isRunning}
            onTargetMinutesChange={(value) => { setTargetMinutes(value); setReviewSaved(false); }}
            onWeightsChange={(value) => { setWeights(value); setReviewSaved(false); }}
            onRoiChange={setRoi}
            onModeChange={setAnalysisMode}
            onRoiConfirmedChange={setRoiConfirmed}
          />
          {!job && actionError ? <p className="inline-error rail-error" role="alert">{actionError}</p> : null}
        </aside>

        <section className="main-stage" aria-label="视频与回合复核">
          {loading ? (
            <div className="loading-state" role="status" aria-label="正在加载本机任务">
              <span className="skeleton skeleton-title" />
              <span className="skeleton skeleton-video" />
              <span className="skeleton skeleton-row" />
            </div>
          ) : loadError ? (
            <div className="empty-state error-state">
              <h1>本机任务暂不可用</h1>
              <p role="alert">{loadError}</p>
              <button className="secondary-button" type="button" onClick={() => void loadJobs()}>
                <ArrowClockwise size={18} aria-hidden="true" />重试加载
              </button>
            </div>
          ) : !job ? (
            sourcePreview ? (
              <div className="preanalysis-preview">
                <div className="video-panel">
                  <video
                    ref={videoRef}
                    className={`source-video${selectingTarget ? " target-selecting" : ""}`}
                    controls
                    preload="metadata"
                    src={sourcePreview}
                    aria-label="原始比赛视频播放器"
                    onClick={selectTargetFromVideo}
                    onLoadedMetadata={refreshTargetMarker}
                  />
                  {targetPoint && targetMarkerPosition ? (
                    <span
                      className="target-marker"
                      style={{ left: `${targetMarkerPosition.left}px`, top: `${targetMarkerPosition.top}px` }}
                      aria-label={`目标选择点，${targetPoint.time_s.toFixed(2)} 秒`}
                    />
                  ) : null}
                </div>
                {analysisMode === "target_player" ? (
                  <section className="target-selection-panel" aria-labelledby="preanalysis-target-title">
                    <div>
                      <h1 id="preanalysis-target-title">选择目标球员</h1>
                      <p>{targetPoint ? `已选择 ${targetPoint.time_s.toFixed(2)} 秒画面中的目标位置。` : "先定位代表帧，再点击画面中的目标球员。"}</p>
                    </div>
                    <div className="target-selection-actions">
                      <button type="button" className="secondary-button" onClick={() => { setSelectingTarget(true); setTargetSelectionError(null); }}>
                        {targetPoint ? "重新选择目标" : "选择目标球员"}
                      </button>
                      {targetPoint ? <button type="button" className="secondary-button" onClick={() => setTargetPoint(null)}>清除选择</button> : null}
                    </div>
                    {targetSelectionError ? <p className="inline-error" role="alert">{targetSelectionError}</p> : null}
                  </section>
                ) : null}
              </div>
            ) : (
              <div className="empty-state">
                <FilmSlate size={40} weight="duotone" aria-hidden="true" />
                <h1>上传比赛视频开始分析</h1>
                <p>素材仅发送到当前分析节点，分析完成后可按完整回合复核边界。</p>
              </div>
            )
          ) : (
            <>
              <div className="video-panel">
                <video
                  ref={videoRef}
                  className={`source-video${selectingTarget ? " target-selecting" : ""}`}
                  controls
                  preload="metadata"
                  src={previewSource}
                  aria-label="原始比赛视频播放器"
                  onClick={selectTargetFromVideo}
                  onLoadedMetadata={refreshTargetMarker}
                />
                {targetPoint && targetMarkerPosition ? (
                  <span
                    className="target-marker"
                    style={{ left: `${targetMarkerPosition.left}px`, top: `${targetMarkerPosition.top}px` }}
                    aria-label={`目标选择点，${targetPoint.time_s.toFixed(2)} 秒`}
                  />
                ) : null}
                {!previewSource ? (
                  <div className="video-unavailable">
                    <FilmSlate size={32} aria-hidden="true" />
                    <span>源视频预览暂不可用。</span>
                  </div>
                ) : null}
              </div>
              {analysisMode === "target_player" ? (
                <section className="target-selection-panel" aria-labelledby="target-selection-title">
                  <div>
                    <h2 id="target-selection-title">目标球员</h2>
                    <p>
                      {targetPoint
                        ? `已选择 ${targetPoint.time_s.toFixed(2)} 秒画面中的位置，横向 ${(targetPoint.x * 100).toFixed(1)}%，纵向 ${(targetPoint.y * 100).toFixed(1)}%。`
                        : "先拖动视频到代表帧，再进入选择模式并点击球员。"}
                    </p>
                  </div>
                  <div className="target-selection-actions">
                    <button
                      type="button"
                      className="secondary-button"
                      disabled={!previewSource || isRunning}
                      onClick={() => { setSelectingTarget(true); setTargetSelectionError(null); }}
                    >
                      {targetPoint ? "重新选择目标" : "选择目标球员"}
                    </button>
                    {targetPoint ? (
                      <button
                        type="button"
                        className="secondary-button"
                        disabled={isRunning}
                        onClick={() => { setTargetPoint(null); setSelectingTarget(false); }}
                      >
                        清除选择
                      </button>
                    ) : null}
                  </div>
                  {targetSelectionError ? <p className="inline-error" role="alert">{targetSelectionError}</p> : null}
                </section>
              ) : null}
              {job.status === "review_ready" && analysis?.target_selection.status !== "review_required" ? (
                <div className="selection-apply-actions">
                  <button
                    type="button"
                    className="secondary-button"
                    disabled={isRunning || (analysisMode === "target_player" && !targetPoint)}
                    onClick={() => void updateSelectionAndAnalyze()}
                  >
                    {analysisMode === "target_player" ? "重新选择并分析" : "应用分析对象并重新分析"}
                  </button>
                </div>
              ) : null}
              <ProgressPanel
                job={job}
                operation={operation}
                actionsDisabled={schedulingPending || mutationsLocked}
                error={actionError || (job.status === "failed" ? job.error : null)}
                unresolved={mutationsLocked}
                checkingUnresolved={checkingScheduling || checkingRender}
                onCancel={() => void cancelJob()}
                onRetry={() => void retryAnalyze()}
                onReconcile={() => void (
                  unresolvedRender
                    ? reconcileUnresolvedRender()
                    : reconcileUnresolvedScheduling()
                )}
              />
              {successMessage ? <p className="success-message" role="status"><CheckCircle size={18} weight="fill" aria-hidden="true" />{successMessage}</p> : null}
              {analysis && rallies.length ? (
                <RallyReview
                  rallies={rallies}
                  scored={analysis.scored}
                  videoRef={videoRef}
                  disabled={isRunning}
                  onChange={(rallyId, patch) => {
                    setRallies((items) => items.map((item) => item.rally_id === rallyId ? { ...item, ...patch } : item));
                    setReviewSaved(false);
                    setSuccessMessage(null);
                  }}
                />
              ) : analysis && analysis.rallies.length === 0 ? (
                <div className="empty-state analysis-empty-state" role="status">
                  <h2>未检测到可复核回合</h2>
                  <p>请调整 ROI 或重试分析，再检查画面范围与素材质量。</p>
                </div>
              ) : job.status === "review_ready" && !actionError ? (
                <div className="artifact-loading" role="status">正在读取分析结果</div>
              ) : null}
              {analysis ? (
                <section className="participant-summary" aria-labelledby="participant-summary-title">
                  <div className="section-heading">
                    <h2 id="participant-summary-title">参与者轨迹</h2>
                    <span>{analysis.participant_tracks.length} 条</span>
                  </div>
                  {analysis.participant_tracks.length ? (
                    <ul>
                      {analysis.participant_tracks.map((track) => (
                        <li key={track.track_id}>
                          <strong>{track.track_id}</strong>
                          <span>{track.observation_count} 次观测 · 连续性 {(track.continuity * 100).toFixed(0)}% · {track.source}</span>
                        </li>
                      ))}
                    </ul>
                  ) : <p>没有可用的参与者轨迹证据。</p>}
                  {analysis.target_selection.status === "locked" ? (
                    <div className="selection-state locked-state" role="status">
                      <strong>目标球员已锁定</strong>
                      <span>{analysis.target_selection.track_id} · 置信度 {(analysis.target_selection.confidence * 100).toFixed(0)}%</span>
                    </div>
                  ) : analysis.target_selection.status === "review_required" ? (
                    <div className="selection-state review-required-state" role="alert">
                      <strong>当前结果还不是可靠的个人高光</strong>
                      <span>目标证据存在歧义，请重新选择代表帧并分析；当前结果保持未个性化。</span>
                      <button
                        type="button"
                        className="primary-button"
                        disabled={
                          isRunning ||
                          (analysisMode === "target_player" && !targetPoint)
                        }
                        onClick={() => void updateSelectionAndAnalyze()}
                      >
                        {analysisMode === "target_player"
                          ? "重新选择并分析"
                          : "应用分析对象并重新分析"}
                      </button>
                    </div>
                  ) : null}
                </section>
              ) : null}
            </>
          )}
        </section>

        <aside className="output-rail" aria-label="输出摘要">
          <section className="output-summary">
            <div className="section-heading"><h2>输出摘要</h2><span>{selectedCount} 个回合</span></div>
            <dl>
              <div><dt>目标</dt><dd>{formatDuration(Number(targetMinutes) * 60 || 0)}</dd></div>
              <div><dt>选中成片</dt><dd>实际预计 {formatDuration(actualDuration)}</dd></div>
              <div><dt>缓存</dt><dd>{analysis ? (analysis.cache_hits > 0 ? "已复用" : "首次提取") : "-"}</dd></div>
            </dl>
            {analysis?.warnings.length ? (
              <p className="warning-copy">分析警告 {analysis.warnings.length} 项，请在复核表逐项确认。</p>
            ) : null}
            {reportPath ? (
              <a className="secondary-button full-button" href={api.artifactUrl(reportPath)} download>
                <DownloadSimple size={18} aria-hidden="true" />下载分析报告
              </a>
            ) : null}
            {analysis && analysis.rallies.length > 0 && job?.status === "review_ready" ? (
              <div className="output-actions">
                <button className="secondary-button full-button" type="button" disabled={isRunning} onClick={() => void saveReview()}>
                  保存复核
                </button>
                <button className="primary-button full-button" type="button" disabled={isRunning || !reviewSaved} onClick={() => void renderHighlight()}>
                  开始渲染
                </button>
              </div>
            ) : null}
            {highlightPath ? (
              <div className="download-panel">
                <CheckCircle size={22} weight="fill" aria-hidden="true" />
                <strong>高光视频已完成</strong>
                <video className="highlight-video" controls preload="metadata" src={api.artifactUrl(highlightPath)} aria-label="高光视频播放器" />
                <a className="primary-button full-button" href={api.artifactUrl(highlightPath)} download>
                  <DownloadSimple size={18} weight="bold" aria-hidden="true" />下载高光视频
                </a>
                {clipArtifacts.map(([name, path], index) => (
                  <a className="secondary-button full-button" href={api.artifactUrl(path)} download key={name}>
                    下载单回合 {index + 1}
                  </a>
                ))}
              </div>
            ) : null}
          </section>
        </aside>
      </main>
    </div>
  );
}

function successMessageFor(kind: SchedulingSuccessKind): string | null {
  if (kind === "selection_updated") {
    return "分析对象已更新，正在复用信号缓存重新分析";
  }
  if (kind === "review_saved") {
    return "复核已保存，正在使用缓存重新分析";
  }
  return null;
}

function persistedFromUnresolved(
  intent: UnresolvedSchedulingIntent,
): PersistedSchedulingIntent {
  return {
    version: 1,
    jobId: intent.authoritative.job_id,
    baselineAnalysisRevision: intent.baselineAnalysisRevision,
    baselineRequestRevision: intent.baselineRequestRevision,
    adoptSelection: intent.adoptSelection,
  };
}

function unresolvedFromPersisted(
  authoritative: JobResponse,
  persisted: PersistedSchedulingIntent,
): UnresolvedSchedulingIntent {
  return {
    authoritative,
    baselineAnalysisRevision: persisted.baselineAnalysisRevision,
    baselineRequestRevision: persisted.baselineRequestRevision,
    successKind: null,
    adoptSelection: persisted.adoptSelection,
  };
}

function isAdvancedSchedulingSnapshot(
  job: JobResponse,
  intent: PersistedSchedulingIntent,
): boolean {
  return (
    job.job_id === intent.jobId &&
    Number.isInteger(job.analysis_request_revision) &&
    job.analysis_request_revision > intent.baselineRequestRevision &&
    isCompatibleSchedulingStatus(job.status)
  );
}

function isRestorableSchedulingBaseline(
  job: JobResponse,
  intent: PersistedSchedulingIntent,
): boolean {
  return (
    job.job_id === intent.jobId &&
    Number.isInteger(job.analysis_request_revision) &&
    job.analysis_request_revision === intent.baselineRequestRevision &&
    Number.isInteger(job.analysis_revision) &&
    job.analysis_revision >= intent.baselineAnalysisRevision &&
    isCompatibleSchedulingStatus(job.status)
  );
}

function isCompatibleSchedulingStatus(status: JobResponse["status"]): boolean {
  return ["queued", "preprocessing", "analyzing", "review_ready"].includes(status);
}

function persistSchedulingIntent(intent: UnresolvedSchedulingIntent): boolean {
  const serialized = JSON.stringify(persistedFromUnresolved(intent));
  try {
    window.sessionStorage.removeItem(schedulingIntentStorageKey);
    window.sessionStorage.setItem(schedulingIntentStorageKey, serialized);
    const stored = window.sessionStorage.getItem(schedulingIntentStorageKey);
    if (stored !== serialized) throw new Error("persisted intent readback mismatch");
    const value = JSON.parse(stored) as unknown;
    if (!isPersistedSchedulingIntent(value)) {
      throw new Error("invalid persisted intent readback");
    }
    return true;
  } catch {
    clearPersistedSchedulingIntent();
    return false;
  }
}

function readPersistedSchedulingIntent(): PersistedSchedulingIntent | null {
  let raw: string | null = null;
  try {
    raw = window.sessionStorage.getItem(schedulingIntentStorageKey);
  } catch {
    return null;
  }
  if (!raw) return null;
  try {
    const value = JSON.parse(raw) as unknown;
    if (!isPersistedSchedulingIntent(value)) throw new Error("invalid persisted intent");
    return value;
  } catch {
    clearPersistedSchedulingIntent();
    return null;
  }
}

function isPersistedSchedulingIntent(
  value: unknown,
): value is PersistedSchedulingIntent {
  if (!value || typeof value !== "object" || Array.isArray(value)) return false;
  const record = value as Record<string, unknown>;
  const keys = Object.keys(record).sort();
  const expectedKeys = [
    "adoptSelection",
    "baselineAnalysisRevision",
    "baselineRequestRevision",
    "jobId",
    "version",
  ];
  return (
    keys.length === expectedKeys.length &&
    keys.every((key, index) => key === expectedKeys[index]) &&
    record.version === 1 &&
    typeof record.jobId === "string" &&
    record.jobId.length > 0 &&
    record.jobId.length <= 256 &&
    Number.isInteger(record.baselineAnalysisRevision) &&
    (record.baselineAnalysisRevision as number) >= 0 &&
    Number.isInteger(record.baselineRequestRevision) &&
    (record.baselineRequestRevision as number) >= 0 &&
    typeof record.adoptSelection === "boolean"
  );
}

function clearPersistedSchedulingIntent(): void {
  try {
    window.sessionStorage.removeItem(schedulingIntentStorageKey);
  } catch {
    // Storage cleanup is best-effort; malformed values never become acceptance evidence.
  }
}

function persistedRenderFromUnresolved(
  intent: UnresolvedRenderIntent,
): PersistedRenderIntent {
  return {
    version: 1,
    jobId: intent.authoritative.job_id,
    baselineRequestRevision: intent.baselineRequestRevision,
  };
}

function unresolvedRenderFromPersisted(
  authoritative: JobResponse,
  persisted: PersistedRenderIntent,
): UnresolvedRenderIntent {
  return {
    authoritative,
    baselineRequestRevision: persisted.baselineRequestRevision,
  };
}

function isAdvancedRenderSnapshot(
  job: JobResponse,
  intent: PersistedRenderIntent,
): boolean {
  return (
    job.job_id === intent.jobId &&
    Number.isInteger(job.render_request_revision) &&
    job.render_request_revision > intent.baselineRequestRevision &&
    ["rendering", "succeeded"].includes(job.status)
  );
}

function isRestorableRenderBaseline(
  job: JobResponse,
  intent: PersistedRenderIntent,
): boolean {
  return (
    job.job_id === intent.jobId &&
    Number.isInteger(job.render_request_revision) &&
    job.render_request_revision === intent.baselineRequestRevision &&
    job.status === "review_ready"
  );
}

function persistRenderIntent(intent: UnresolvedRenderIntent): boolean {
  const serialized = JSON.stringify(persistedRenderFromUnresolved(intent));
  try {
    window.sessionStorage.removeItem(renderIntentStorageKey);
    window.sessionStorage.setItem(renderIntentStorageKey, serialized);
    const stored = window.sessionStorage.getItem(renderIntentStorageKey);
    if (stored !== serialized) throw new Error("persisted intent readback mismatch");
    const value = JSON.parse(stored) as unknown;
    if (!isPersistedRenderIntent(value)) {
      throw new Error("invalid persisted intent readback");
    }
    return true;
  } catch {
    clearPersistedRenderIntent();
    return false;
  }
}

function readPersistedRenderIntent(): PersistedRenderIntent | null {
  let raw: string | null = null;
  try {
    raw = window.sessionStorage.getItem(renderIntentStorageKey);
  } catch {
    return null;
  }
  if (!raw) return null;
  try {
    const value = JSON.parse(raw) as unknown;
    if (!isPersistedRenderIntent(value)) throw new Error("invalid persisted intent");
    return value;
  } catch {
    clearPersistedRenderIntent();
    return null;
  }
}

function isPersistedRenderIntent(value: unknown): value is PersistedRenderIntent {
  if (!value || typeof value !== "object" || Array.isArray(value)) return false;
  const record = value as Record<string, unknown>;
  const keys = Object.keys(record).sort();
  const expectedKeys = ["baselineRequestRevision", "jobId", "version"];
  return (
    keys.length === expectedKeys.length &&
    keys.every((key, index) => key === expectedKeys[index]) &&
    record.version === 1 &&
    typeof record.jobId === "string" &&
    record.jobId.length > 0 &&
    record.jobId.length <= 256 &&
    Number.isInteger(record.baselineRequestRevision) &&
    (record.baselineRequestRevision as number) >= 0
  );
}

function clearPersistedRenderIntent(): void {
  try {
    window.sessionStorage.removeItem(renderIntentStorageKey);
  } catch {
    // Storage cleanup is best-effort; malformed values never become acceptance evidence.
  }
}

function completeWeights(value: Record<string, number>): ScoreWeights {
  return {
    multishot: value.multishot ?? 0,
    smash: value.smash ?? 0,
    movement: value.movement ?? 0,
    shuttle_speed: value.shuttle_speed ?? 0,
    transition: value.transition ?? 0,
    placement: value.placement ?? 0,
  };
}

function restoreAnalysisConfig(
  config: Record<string, unknown>,
  setRoi: (value: [string, string, string, string]) => void,
  setMode: (value: "whole_match" | "target_player") => void,
  setPoint: (value: TargetPoint | null) => void,
): void {
  const rawRoi = config.roi;
  if (
    Array.isArray(rawRoi) && rawRoi.length === 4 &&
    rawRoi.every((value) => typeof value === "number" && Number.isInteger(value))
  ) {
    setRoi(rawRoi.map(String) as [string, string, string, string]);
  }
  const mode = config.mode;
  setMode(mode === "target_player" ? "target_player" : "whole_match");
  const rawPoint = config.target_point;
  if (
    typeof rawPoint === "object" && rawPoint !== null &&
    "x" in rawPoint && "y" in rawPoint && "time_s" in rawPoint &&
    typeof rawPoint.x === "number" && typeof rawPoint.y === "number" &&
    typeof rawPoint.time_s === "number"
  ) {
    setPoint({ x: rawPoint.x, y: rawPoint.y, time_s: rawPoint.time_s });
  } else {
    setPoint(null);
  }
}

function hasRealYoloPersonDetectorConfig(config: Record<string, unknown>): boolean {
  const detector = config.person_detector;
  return (
    typeof detector === "object" &&
    detector !== null &&
    "provider" in detector &&
    "model" in detector &&
    "device" in detector &&
    detector.provider === "ultralytics" &&
    detector.model === "yolo11n.pt" &&
    detector.device === "cpu"
  );
}

export function normalizedVideoPoint(
  video: HTMLVideoElement,
  clientX: number,
  clientY: number,
): TargetPoint | null {
  const layout = videoContentRect(video);
  if (!layout || !Number.isFinite(video.currentTime)) return null;
  const rect = video.getBoundingClientRect();
  const left = rect.left + layout.left;
  const top = rect.top + layout.top;
  if (
    clientX < left || clientX > left + layout.width ||
    clientY < top || clientY > top + layout.height
  ) return null;
  return {
    x: Math.max(0, Math.min(1, (clientX - left) / layout.width)),
    y: Math.max(0, Math.min(1, (clientY - top) / layout.height)),
    time_s: video.currentTime,
  };
}

export function videoContentRect(
  video: HTMLVideoElement,
): { left: number; top: number; width: number; height: number } | null {
  const rect = video.getBoundingClientRect();
  if (
    rect.width <= 0 || rect.height <= 0 || video.videoWidth <= 0 ||
    video.videoHeight <= 0
  ) return null;
  const scale = Math.min(rect.width / video.videoWidth, rect.height / video.videoHeight);
  const width = video.videoWidth * scale;
  const height = video.videoHeight * scale;
  return {
    left: (rect.width - width) / 2,
    top: (rect.height - height) / 2,
    width,
    height,
  };
}

function targetMarkerPositionFor(
  video: HTMLVideoElement,
  point: TargetPoint,
): { left: number; top: number } | null {
  const layout = videoContentRect(video);
  if (!layout) return null;
  return {
    left: layout.left + point.x * layout.width,
    top: layout.top + point.y * layout.height,
  };
}

function restoreReviewedRallies(
  artifact: AnalysisArtifact,
  review: RallyInterval[] | null,
  boundaryEdits: import("./types").BoundaryEdit[] = [],
): ReviewedRally[] {
  if (!review) {
    const selectedIds = new Set(artifact.selection.rally_ids);
    return artifact.rallies.map((rally) => ({
      ...rally,
      ...matchingBoundaryEdit(rally, boundaryEdits),
      selected: selectedIds.has(rally.rally_id),
    }));
  }

  const restored = artifact.rallies.map((rally) => ({ ...rally, selected: false }));
  const matched = new Set<number>();
  const rallyIds = new Set(restored.map((rally) => rally.rally_id));
  let syntheticIndex = 0;
  for (const interval of review) {
    let bestIndex = -1;
    let bestOverlap = 0;
    restored.forEach((rally, index) => {
      if (matched.has(index)) return;
      const overlap = Math.min(interval.end, rally.end) - Math.max(interval.start, rally.start);
      if (overlap > bestOverlap) {
        bestOverlap = overlap;
        bestIndex = index;
      }
    });
    if (bestIndex >= 0) {
      matched.add(bestIndex);
      restored[bestIndex] = {
        ...restored[bestIndex],
        start: interval.start,
        end: interval.end,
        selected: true,
      };
      continue;
    }
    let syntheticId: string;
    do {
      syntheticIndex += 1;
      syntheticId = `persisted-review-${syntheticIndex.toString().padStart(4, "0")}`;
    } while (rallyIds.has(syntheticId));
    rallyIds.add(syntheticId);
    restored.push({
      rally_id: syntheticId,
      start: interval.start,
      end: interval.end,
      confidence: 0,
      hit_times: [],
      reasons: [],
      selected: true,
    });
  }
  return restored;
}

function matchingBoundaryEdit(
  rally: AnalysisArtifact["rallies"][number],
  edits: import("./types").BoundaryEdit[],
): Partial<ReviewedRally> {
  const edit = edits.find(
    (item) => item.rally_id === rally.rally_id && item.revision === rally.revision,
  );
  return edit ? { start: edit.start, end: edit.end } : {};
}

function sumWeights(weights: ScoreWeights): number {
  return Object.values(weights).reduce((sum, weight) => sum + weight, 0);
}

function sameWeights(left: ScoreWeights, right: ScoreWeights): boolean {
  return (Object.keys(left) as Array<keyof ScoreWeights>).every(
    (key) => Math.abs(left[key] - right[key]) < 0.0001,
  );
}

function validateReview(
  rallies: Array<{ start: number; end: number }>,
  targetMinutes: number,
  weights: ScoreWeights,
): string | null {
  if (!Number.isFinite(targetMinutes) || targetMinutes <= 0) return "目标时长必须大于 0。";
  if (sumWeights(weights) <= 0) return "六项权重之和必须大于 0。";
  if (!rallies.length) return "至少选择一个完整回合。";
  const ordered = [...rallies].sort((left, right) => left.start - right.start);
  if (ordered.some(({ start, end }) => !Number.isFinite(start) || !Number.isFinite(end) || start < 0 || end <= start)) {
    return "每个回合都必须包含有效的开始和结束时间。";
  }
  if (ordered.some((rally, index) => index > 0 && rally.start < ordered[index - 1].end)) {
    return "选中的完整回合不能重叠。";
  }
  return null;
}

function operationFor(job: JobResponse): Operation {
  if (job.status === "rendering") return "render";
  if (["queued", "preprocessing", "analyzing"].includes(job.status)) return "analyze";
  return null;
}

function trimNumber(value: number): string {
  return Number(value.toFixed(2)).toString();
}

function formatDuration(seconds: number): string {
  const safe = Math.max(0, Math.round(seconds));
  const minutes = Math.floor(safe / 60).toString().padStart(2, "0");
  const remainder = (safe % 60).toString().padStart(2, "0");
  return `${minutes}:${remainder}`;
}

function isAbort(error: unknown): boolean {
  return error instanceof DOMException && ["AbortError", "TimeoutError"].includes(error.name);
}

function waitForDelay(delayMs: number, signal: AbortSignal): Promise<boolean> {
  if (signal.aborted) return Promise.resolve(false);
  return new Promise((resolve) => {
    const timer = window.setTimeout(() => {
      signal.removeEventListener("abort", abort);
      resolve(true);
    }, delayMs);
    const abort = () => {
      window.clearTimeout(timer);
      resolve(false);
    };
    signal.addEventListener("abort", abort, { once: true });
  });
}
