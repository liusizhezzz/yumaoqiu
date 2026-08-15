import { Play, Warning } from "@phosphor-icons/react";
import type { RefObject } from "react";

import type { ReviewedRally, ScoredRally } from "../types";

interface RallyReviewProps {
  rallies: ReviewedRally[];
  scored: ScoredRally[];
  videoRef: RefObject<HTMLVideoElement | null>;
  disabled?: boolean;
  onChange(rallyId: string, patch: Partial<ReviewedRally>): void;
}

export function RallyReview({ rallies, scored, videoRef, disabled = false, onChange }: RallyReviewProps) {
  const scoreById = new Map(scored.map((item) => [item.rally_id, item]));
  const timelineEnd = Math.max(1, ...rallies.map((rally) => rally.end));

  const play = (rally: ReviewedRally) => {
    if (!videoRef.current) return;
    videoRef.current.currentTime = rally.start;
    void videoRef.current.play().catch(() => undefined);
  };

  return (
    <section className="review-panel" aria-labelledby="review-title">
      <div className="section-heading review-heading">
        <div>
          <h2 id="review-title">回合复核</h2>
          <p>勾选完整回合并微调源视频边界。</p>
        </div>
        <span>{rallies.length} 个候选</span>
      </div>

      <div className="timeline-scroll" aria-label="回合时间轴">
        <div className="timeline" style={{ minWidth: `${Math.max(680, timelineEnd * 3)}px` }}>
          {rallies.map((rally) => {
            const left = (rally.start / timelineEnd) * 100;
            const width = Math.max(0.8, ((rally.end - rally.start) / timelineEnd) * 100);
            return (
              <button
                type="button"
                key={rally.rally_id}
                className={`timeline-rally${rally.selected ? " selected" : ""}`}
                style={{ left: `${left}%`, width: `${width}%` }}
                aria-label={`在时间轴播放回合 ${rally.rally_id}`}
                disabled={disabled}
                onClick={() => play(rally)}
              >
                <span>{rally.rally_id}</span>
              </button>
            );
          })}
        </div>
      </div>

      <div className="rally-table-wrap">
        <table className="rally-table">
          <thead>
            <tr>
              <th scope="col">选中</th>
              <th scope="col">回合</th>
              <th scope="col">起点 / 秒</th>
              <th scope="col">终点 / 秒</th>
              <th scope="col">得分</th>
              <th scope="col">标签</th>
              <th scope="col">入选理由</th>
              <th scope="col">播放</th>
            </tr>
          </thead>
          <tbody>
            {rallies.map((rally) => {
              const scoredRally = scoreById.get(rally.rally_id);
              return (
                <tr key={rally.rally_id} className={rally.selected ? "selected-row" : ""}>
                  <td>
                    <input
                      className="selection-checkbox"
                      type="checkbox"
                      checked={rally.selected}
                      aria-label={`选择回合 ${rally.rally_id}`}
                      disabled={disabled}
                      onChange={(event) => onChange(rally.rally_id, { selected: event.target.checked })}
                    />
                  </td>
                  <th scope="row">{rally.rally_id}</th>
                  <td>
                    <label className="visually-hidden" htmlFor={`start-${rally.rally_id}`}>
                      回合 {rally.rally_id} 开始时间
                    </label>
                    <input
                      id={`start-${rally.rally_id}`}
                      className="time-input"
                      type="number"
                      min="0"
                      step="0.01"
                      value={rally.start}
                      disabled={disabled}
                      onChange={(event) => onChange(rally.rally_id, { start: Number(event.target.value) })}
                    />
                  </td>
                  <td>
                    <label className="visually-hidden" htmlFor={`end-${rally.rally_id}`}>
                      回合 {rally.rally_id} 结束时间
                    </label>
                    <input
                      id={`end-${rally.rally_id}`}
                      className="time-input"
                      type="number"
                      min="0.01"
                      step="0.01"
                      value={rally.end}
                      disabled={disabled}
                      onChange={(event) => onChange(rally.rally_id, { end: Number(event.target.value) })}
                    />
                  </td>
                  <td className="mono-value">{scoredRally ? scoredRally.score.toFixed(2) : "-"}</td>
                  <td>{scoredRally?.type_tags.join(" / ") || "未分类"}</td>
                  <td>
                    {scoredRally?.reasons?.length ? (
                      <ul className="reason-list">
                        {scoredRally.reasons.map((reason) => <li key={reason}>{reason}</li>)}
                      </ul>
                    ) : "证据不足，需人工判断"}
                  </td>
                  <td>
                    <button
                      className="icon-button"
                      type="button"
                      aria-label={`播放回合 ${rally.rally_id}`}
                      disabled={disabled}
                      onClick={() => play(rally)}
                    >
                      <Play size={18} weight="fill" aria-hidden="true" />
                    </button>
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      {rallies.some((rally) => rally.reasons.length === 0) ? (
        <p className="review-note"><Warning size={16} aria-hidden="true" />无理由标签的候选仍需人工判断。</p>
      ) : null}
    </section>
  );
}
