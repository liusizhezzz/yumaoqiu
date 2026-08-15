import { FileVideo, UploadSimple } from "@phosphor-icons/react";

interface UploadPanelProps {
  source: File | null;
  reference: File | null;
  busy: boolean;
  locked?: boolean;
  onSourceChange(file: File | null): void;
  onReferenceChange(file: File | null): void;
  onCreate(): void;
}

export function UploadPanel({
  source,
  reference,
  busy,
  locked = false,
  onSourceChange,
  onReferenceChange,
  onCreate,
}: UploadPanelProps) {
  return (
    <section className="control-section upload-section" aria-labelledby="upload-title">
      <div className="section-heading">
        <h2 id="upload-title">输入素材</h2>
        <FileVideo size={18} weight="duotone" aria-hidden="true" />
      </div>
      <label className="file-field" htmlFor="source-video">
        <span>原始比赛视频</span>
        <input
          id="source-video"
          aria-label="原始比赛视频"
          type="file"
          accept="video/mp4,video/quicktime,video/x-m4v,video/x-matroska,video/webm"
          disabled={busy || locked}
          onChange={(event) => onSourceChange(event.target.files?.[0] ?? null)}
        />
        <span className="file-value">{source?.name ?? "选择完整比赛录像"}</span>
      </label>

      <label className="file-field" htmlFor="reference-video">
        <span>参考集锦（可选）</span>
        <input
          id="reference-video"
          aria-label="参考集锦（可选）"
          type="file"
          accept="video/mp4,video/quicktime,video/x-m4v,video/x-matroska,video/webm"
          disabled={busy || locked}
          onChange={(event) => onReferenceChange(event.target.files?.[0] ?? null)}
        />
        <span className="file-value">{reference?.name ?? "用于对照剪辑节奏"}</span>
      </label>

      <button className="primary-button full-button" type="button" disabled={busy || locked} onClick={onCreate}>
        <UploadSimple size={18} weight="bold" aria-hidden="true" />
        {busy ? "正在创建" : "创建分析任务"}
      </button>
    </section>
  );
}
