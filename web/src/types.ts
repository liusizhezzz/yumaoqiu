export type JobStatus =
  | "queued"
  | "preprocessing"
  | "analyzing"
  | "review_ready"
  | "rendering"
  | "succeeded"
  | "failed"
  | "cancelled";

export type WeightKey =
  | "multishot"
  | "smash"
  | "movement"
  | "shuttle_speed"
  | "transition"
  | "placement";

export type ScoreWeights = Record<WeightKey, number>;

export interface JobResponse {
  job_id: string;
  target_duration_s: number;
  weights: Record<string, number>;
  config: Record<string, unknown>;
  analysis_revision: number;
  analysis_request_revision: number;
  render_request_revision: number;
  status: JobStatus;
  progress: number;
  error: string | null;
  created_at: string;
  updated_at: string;
  artifacts: Record<string, string>;
  review: RallyInterval[] | null;
  boundary_edits?: BoundaryEdit[];
  source_preview: string;
}

export interface TargetPoint {
  x: number;
  y: number;
  time_s: number;
}

export interface SelectionUpdatePayload {
  mode: "whole_match" | "target_player";
  target_point?: TargetPoint;
}

export interface AcceptedResponse {
  job_id: string;
  status: string;
}

export interface CreateJobInput {
  source: File;
  reference?: File;
  targetMinutes: number;
  weights: ScoreWeights;
  analysisConfig: Record<string, unknown>;
}

export interface RallyInterval {
  start: number;
  end: number;
}

export interface ReviewPayload {
  rallies?: RallyInterval[];
  selection_override?: RallyInterval[] | null;
  boundary_edits?: BoundaryEdit[];
  target_minutes: number;
  weights: ScoreWeights;
}

export interface AnalysisRally extends RallyInterval {
  rally_id: string;
  confidence: number;
  hit_times: number[];
  reasons: string[];
  revision?: string;
}

export interface BoundaryEdit extends RallyInterval {
  rally_id: string;
  revision: string;
}

export interface ScoredRally {
  rally_id: string;
  duration_s: number;
  score: number;
  source_start_s: number;
  type_tags: string[];
  confidence: number;
  warnings: string[];
  reasons?: string[];
  percentiles: Record<string, number>;
}

export interface AnalysisArtifact {
  schema: "badminton-highlight-analysis";
  version: number;
  complete: boolean;
  job_id: string;
  analysis_revision: number;
  signal_cache_key: string;
  cache_hits: number;
  models?: {
    person_detector?: PersonDetectorModelStatus;
  };
  warnings: string[];
  participant_tracks: ParticipantTrack[];
  target_selection: {
    status: "not_requested" | "locked" | "review_required";
    track_id: string | null;
    confidence: number;
    reason: string;
  };
  rallies: AnalysisRally[];
  features: Array<{
    rally_id: string;
    duration_s: number;
    values: Record<string, number | null>;
    reliability: Record<string, number>;
  }>;
  scored: ScoredRally[];
  selection: {
    selection_id: string;
    rally_ids: string[];
    total_duration_s: number;
    total_score: number;
    type_diversity: number;
    reasons: string[];
  };
}

export interface PersonDetectorModelStatus {
  available: boolean;
  provider: string;
  model: string;
  device: string;
  digest: string | null;
}

export interface PersonDetectorConfig {
  provider: "ultralytics";
  model: "yolo11n.pt";
  device: "cpu";
}

export interface ParticipantTrack {
  track_id: string;
  observations: Array<{
    time_s: number;
    bounds: [number, number, number, number];
    confidence: number;
    source: string;
  }>;
  observation_count: number;
  continuity: number;
  coverage: number;
  source: string;
  confidence: number;
}

export interface ReviewedRally extends AnalysisRally {
  selected: boolean;
}

export interface ApiPort {
  listJobs(signal?: AbortSignal): Promise<JobResponse[]>;
  getJob(jobId: string, signal?: AbortSignal): Promise<JobResponse>;
  createJob(input: CreateJobInput, signal?: AbortSignal): Promise<JobResponse>;
  configurePersonDetector(
    jobId: string,
    detector: PersonDetectorConfig,
    signal?: AbortSignal,
  ): Promise<JobResponse>;
  analyzeJob(jobId: string, signal?: AbortSignal): Promise<JobResponse>;
  cancelJob(jobId: string, signal?: AbortSignal): Promise<AcceptedResponse>;
  updateSelection(
    jobId: string,
    payload: SelectionUpdatePayload,
    signal?: AbortSignal,
  ): Promise<JobResponse>;
  getAnalysis(
    artifactPath: string,
    expectedRevision: number,
    signal?: AbortSignal,
  ): Promise<AnalysisArtifact>;
  saveReview(
    jobId: string,
    payload: ReviewPayload,
    signal?: AbortSignal,
  ): Promise<JobResponse>;
  renderJob(jobId: string, signal?: AbortSignal): Promise<JobResponse>;
  artifactUrl(path: string): string;
}
