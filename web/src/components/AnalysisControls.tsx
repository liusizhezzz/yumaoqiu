import type { PersonDetectorModelStatus, ScoreWeights, WeightKey } from "../types";

export const COMPREHENSIVE_WEIGHTS: ScoreWeights = {
  multishot: 0.25,
  smash: 0.2,
  movement: 0.15,
  shuttle_speed: 0.2,
  transition: 0.15,
  placement: 0.05,
};

const presets: Array<{ name: string; weights: ScoreWeights }> = [
  { name: "综合", weights: COMPREHENSIVE_WEIGHTS },
  {
    name: "多拍",
    weights: {
      multishot: 0.45,
      smash: 0.1,
      movement: 0.15,
      shuttle_speed: 0.1,
      transition: 0.15,
      placement: 0.05,
    },
  },
  {
    name: "暴力杀球",
    weights: {
      multishot: 0.1,
      smash: 0.5,
      movement: 0.1,
      shuttle_speed: 0.15,
      transition: 0.1,
      placement: 0.05,
    },
  },
  {
    name: "攻防转换",
    weights: {
      multishot: 0.15,
      smash: 0.1,
      movement: 0.2,
      shuttle_speed: 0.1,
      transition: 0.4,
      placement: 0.05,
    },
  },
];

const fields: Array<{ key: WeightKey; label: string }> = [
  { key: "multishot", label: "多拍" },
  { key: "smash", label: "杀球" },
  { key: "movement", label: "移动" },
  { key: "shuttle_speed", label: "球速" },
  { key: "transition", label: "转换" },
  { key: "placement", label: "落点" },
];

interface AnalysisControlsProps {
  targetMinutes: string;
  weights: ScoreWeights;
  disabled?: boolean;
  roi: [string, string, string, string];
  mode: "whole_match" | "target_player";
  personDetector?: PersonDetectorModelStatus;
  roiConfirmed: boolean;
  onTargetMinutesChange(value: string): void;
  onWeightsChange(weights: ScoreWeights): void;
  onRoiChange(roi: [string, string, string, string]): void;
  onModeChange(mode: "whole_match" | "target_player"): void;
  onRoiConfirmedChange(value: boolean): void;
}

export function AnalysisControls({
  targetMinutes,
  weights,
  disabled = false,
  roi,
  mode,
  personDetector,
  roiConfirmed,
  onTargetMinutesChange,
  onWeightsChange,
  onRoiChange,
  onModeChange,
  onRoiConfirmedChange,
}: AnalysisControlsProps) {
  const realYoloActive =
    personDetector?.available === true &&
    personDetector.provider === "ultralytics" &&
    personDetector.model === "yolo11n.pt" &&
    personDetector.device === "cpu" &&
    typeof personDetector.digest === "string" &&
    /^sha256:[0-9a-f]{64}$/.test(personDetector.digest);

  return (
    <section className="control-section" aria-labelledby="analysis-controls-title">
      <div className="section-heading">
        <h2 id="analysis-controls-title">高光参数</h2>
        <span>六维评分</span>
      </div>

      <label className="field-block" htmlFor="target-minutes">
        <span>目标时长（分钟）</span>
        <input
          id="target-minutes"
          type="number"
          min="0.1"
          step="0.1"
          inputMode="decimal"
          value={targetMinutes}
          disabled={disabled}
          onChange={(event) => onTargetMinutesChange(event.target.value)}
        />
      </label>

      <fieldset className="compact-fieldset">
        <legend>主场地 ROI（像素）</legend>
        <div className="roi-grid">
          {(["X", "Y", "宽度", "高度"] as const).map((label, index) => (
            <label key={label}>
              <span>{`主场地 ROI ${label}`}</span>
              <input
                type="number"
                min="0"
                aria-label={`主场地 ROI ${label}`}
                value={roi[index]}
                disabled={disabled}
                onChange={(event) => {
                  const next = [...roi] as [string, string, string, string];
                  next[index] = event.target.value;
                  onRoiChange(next);
                }}
              />
            </label>
          ))}
        </div>
      </fieldset>
      <fieldset className="compact-fieldset mode-fieldset">
        <legend>分析对象</legend>
        <label><input type="radio" name="analysis-mode" checked={mode === "whole_match"} disabled={disabled} onChange={() => onModeChange("whole_match")} />全场比赛</label>
        <label><input type="radio" name="analysis-mode" checked={mode === "target_player"} disabled={disabled} onChange={() => onModeChange("target_player")} />目标球员</label>
      </fieldset>
      <label className="confirmation-field">
        <input type="checkbox" checked={roiConfirmed} disabled={disabled} onChange={(event) => onRoiConfirmedChange(event.target.checked)} />
        我已确认 ROI 仅覆盖主场地
      </label>
      {mode === "target_player" ? <p className="control-note">目标模式使用本机运动轨迹基线；身份置信度不足会强制人工复核，不声明双打与单打同等准确。</p> : null}
      <p
        className="control-note"
        data-status={realYoloActive ? "active" : "unavailable"}
        data-testid="person-detector-status"
      >
        {realYoloActive ? "真实 YOLO · yolo11n.pt · CPU" : "真实 YOLO 未生效"}
      </p>

      <div className="preset-group" aria-label="评分风格">
        {presets.map((preset) => (
          <button
            className="preset-button"
            type="button"
            key={preset.name}
            disabled={disabled}
            onClick={() => onWeightsChange({ ...preset.weights })}
          >
            {preset.name}
          </button>
        ))}
      </div>

      <div className="weight-list">
        {fields.map(({ key, label }) => {
          const id = `weight-${key}`;
          return (
            <div className="weight-field" key={key}>
              <label htmlFor={id}>{label}权重</label>
              <output htmlFor={id}>{weights[key].toFixed(2)}</output>
              <input
                id={id}
                type="range"
                min="0"
                max="1"
                step="0.05"
                value={weights[key]}
                disabled={disabled}
                onChange={(event) =>
                  onWeightsChange({ ...weights, [key]: Number(event.target.value) })
                }
              />
            </div>
          );
        })}
      </div>
    </section>
  );
}
