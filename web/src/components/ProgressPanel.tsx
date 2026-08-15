import { ArrowClockwise, ArrowCounterClockwise, Stop } from "@phosphor-icons/react";

import type { JobResponse } from "../types";

export const statusLabels: Record<JobResponse["status"], string> = {
  queued: "排队中",
  preprocessing: "预处理中",
  analyzing: "分析中",
  review_ready: "待复核",
  rendering: "渲染中",
  succeeded: "已完成",
  failed: "处理失败",
  cancelled: "已取消",
};

interface ProgressPanelProps {
  job: JobResponse | null;
  operation: "analyze" | "render" | null;
  actionsDisabled?: boolean;
  error: string | null;
  unresolved?: boolean;
  checkingUnresolved?: boolean;
  onCancel(): void;
  onReconcile(): void;
  onRetry(): void;
}

export function ProgressPanel({
  job,
  operation,
  actionsDisabled = false,
  error,
  unresolved = false,
  checkingUnresolved = false,
  onCancel,
  onReconcile,
  onRetry,
}: ProgressPanelProps) {
  const running = !unresolved && (Boolean(operation) || Boolean(
    job && ["queued", "preprocessing", "analyzing", "rendering"].includes(job.status),
  ));

  return (
    <section className="progress-panel" aria-labelledby="progress-title">
      <div className="section-heading">
        <h2 id="progress-title">任务状态</h2>
        {job ? (
          <span className={`status-chip status-${unresolved ? "unconfirmed" : job.status}`}>
            {unresolved ? "待确认" : statusLabels[job.status]}
          </span>
        ) : null}
      </div>
      {job ? (
        <>
          {!unresolved ? (
            <>
              <div className="progress-meta">
                <span>后端报告进度</span>
                <strong>{Math.round(job.progress)}%</strong>
              </div>
              <progress max="100" value={job.progress} aria-label="后端任务进度" />
            </>
          ) : null}
          <p className="job-id">任务 {job.job_id}</p>
        </>
      ) : (
        <p className="muted-copy">尚未创建任务。</p>
      )}
      {error ? <p className="inline-error" role="alert">{error}</p> : null}
      {unresolved ? (
        <button
          className="secondary-button"
          type="button"
          disabled={checkingUnresolved}
          onClick={onReconcile}
        >
          <ArrowClockwise size={17} aria-hidden="true" />
          {checkingUnresolved ? "正在检查" : "重新检查状态"}
        </button>
      ) : null}
      {job?.status === "failed" ? (
        <button className="secondary-button" type="button" disabled={actionsDisabled || unresolved} onClick={onRetry}>
          <ArrowCounterClockwise size={17} aria-hidden="true" />
          重试分析
        </button>
      ) : null}
      {job && running ? (
        <button className="secondary-button danger-button" type="button" disabled={actionsDisabled} onClick={onCancel}>
          <Stop size={17} weight="fill" aria-hidden="true" />
          取消任务
        </button>
      ) : null}
    </section>
  );
}
