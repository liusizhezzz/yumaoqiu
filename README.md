# 羽毛球好球剪辑器

本地优先的固定机位羽毛球视频分析与高光剪辑工作台。V1 以人物动作和音画对齐的击球候选切分完整回合，在同一视频内做相对评分，允许人工复核边界后再通过 FFmpeg 渲染、探测并验证输出。

## 安装

需要 Python 3.12、[uv](https://docs.astral.sh/uv/)、FFmpeg/FFprobe，以及 Node.js/npm。

```bash
uv sync --extra dev
cd web
npm install
cd ..
```

可选姿态或羽毛球模型不属于默认安装；未配置时分析会在 JSON 的 `warnings` 中明确降级，不会伪造这些信号。

## 明矾 CPU 执行脚本

仓库已提供隔离的明矾同步、用户态安装和两阶段验证脚本：

```bash
bash scripts/mingfan/sync_remote.sh SOURCE_VIDEO REFERENCE_VIDEO
bash scripts/mingfan/setup_remote.sh
bash scripts/mingfan/validate_remote.sh short
bash scripts/mingfan/validate_remote.sh full
```

同步脚本只接受两个由调用者明确给出的普通视频文件，并从“明确源码扩展 + 严格 UTF-8 文本 + 精确根文件”正向白名单生成 NUL manifest 和项目 revision；Git、环境文件、缓存、任意二进制媒体/权重、私有目录、生成结果以及 symlink/特殊文件会在首次网络调用前被拒绝。项目与两个媒体文件先进入唯一 staging 目录，再在共享、进程退出自动释放的 `flock` 下原子发布；普通传输、SSH、锁或发布失败会以保留原退出码的 best-effort 清理移除该次唯一 staging。若发布后的回滚本身不完整，脚本改为保留 backup 与 staging，并只输出固定 JSON 和本地已知的 32 位 recovery token，供人工恢复时定位；不会透传 SSH 或远端原始诊断。远端只使用指定 ProxyJump 路线和三个隔离根目录，逐级拒绝 symlink 逃逸；依赖安装使用用户态 `uv`，包括 `uv sync` 在内的重任务均受 nice、CPU 核和线程数限制，模型推理显式使用 CPU。

`short` 在任何 FFmpeg 或分析工作前先原子撤销旧 gate，并在写入前检查 `.venv`、temp/config/cache、storage `jobs`、SQLite 主文件与辅助文件等具体路径。FFmpeg 只写唯一私有临时文件，再安全替换固定短片；analyze/render 显式绑定受控 SQLite 路径，`uv` 环境也显式绑定项目 `.venv`。version 3 `short-gate.json` 绑定原始源、60 秒短片、实际模型字节、项目 revision、配置/权重/目标时长以及全部产物路径和 digest，并从 analysis/rallies/selection/report 重新核对窗口、回合、hit、coverage 和 selection；所有轨迹与观测也必须来自 `yolo_person`。`full` 获取同一把锁后重新计算这些当前身份与质量事实；gate 缺失、失败或任一身份/产物不一致时退出码为 `3`。每次验证先写私有阶段日志，再原子发布唯一运行日志和 latest 日志。

如果 short 只有一个覆盖整个窗口的回合，gate 会默认失败。唯一例外是人工实际查看后自行放置的 `validation/short-human-review.json`；脚本不会创建或补写该文件。artifact 必须使用 `mingfan-short-quality-human-review` version 1、明确给出 `continuous_play_confirmed`、reviewer、UTC reviewed_at 和非空解释，并逐项绑定 job、原始/短片 SHA-256、`start_s=0` 的窗口时长、project revision、模型、contract、config、weights 与全部分析产物 digest。`verify-gate` 会重新读取并核对该 artifact 的内容和 SHA-256；缺失、过期、错配或事后修改均不能授权 full。

Task 7 的当前修复波只执行本地静态检查和桩命令行为测试，没有重新同步项目或媒体、安装依赖、下载模型，也没有运行修复后的 60 秒或全片验证。此前远端实测及其证据缺口见 `docs/validation/2026-08-14-mingfan-real-yolo.md`；历史结果不能替代 gate v3 所需的 post-fix short。因此代码门通过不代表新的 Real-YOLO 门、样例门、浏览器门或云端产品门通过；每一门仍须分别记录退出码、阶段 JSONL、模型 digest 和产物证据。

## 启动本机工作台

```bash
bash scripts/dev.sh
```

默认地址：

- API health：`http://127.0.0.1:8000/api/health`
- UI：`http://127.0.0.1:5173`

脚本只清理由它启动的两个子进程。可用 `BADMINTON_API_PORT`、`BADMINTON_WEB_PORT`、`BADMINTON_STORAGE_ROOT` 覆盖默认值。也可只启动 API：

```bash
uv run badminton-highlight serve --host 127.0.0.1 --port 8000 --storage-root storage
```

网页流程是上传原片和可选参考片、设置时长与权重、启动分析、复核完整回合、保存切点、渲染、播放和下载。分析结束状态是 `review_ready`；只有经过复核与媒体验证的渲染才进入 `succeeded`。

## 命令行

所有业务命令输出机器可读 JSON；错误写入 stderr 并返回非零退出码。

```bash
# 媒体探测
uv run badminton-highlight probe /path/to/source.mp4

# 从同源纯剪切短片恢复 reference EDL
uv run badminton-highlight recover-edl \
  --source /path/to/source.mp4 \
  --highlight /path/to/reference.mp4 \
  --output results/reference-edl.json

# 对指定窗口抽取动作、音频和融合击球候选
uv run badminton-highlight extract-signals /path/to/source.mp4 \
  --start 0 --end 60 --roi 0,0,960,544

# 创建真实持久化 job，复制源片到 job workspace，并运行 Pipeline
uv run badminton-highlight analyze /path/to/source.mp4 \
  --target-seconds 60 \
  --weights '{"multishot":0.25,"smash":0.20,"movement":0.15,"shuttle_speed":0.20,"transition":0.15,"placement":0.05}' \
  --config '{"roi":[0,0,960,544]}' \
  --storage-root storage

# 对 review_ready job 使用 analysis selection，或加 --review review.json
uv run badminton-highlight render --job-id JOB_ID --storage-root storage

# 失败 job 可复用已校验 signal cache 恢复到 review_ready
uv run badminton-highlight analyze --job-id JOB_ID --storage-root storage

# 有人工完整回合真值时计算 recall 与切点误差
uv run badminton-highlight evaluate \
  --truth truth.json --predictions predictions.json --iou-threshold 0.5

# 有空闲区间真值和 top-10 人工标签时同时评测
uv run badminton-highlight evaluate --predictions predictions.json \
  --retained retained.json --idle-truth idle.json \
  --acceptance-labels acceptance.json

# 没有 --truth 时指标固定输出 not_evaluated
uv run badminton-highlight evaluate --predictions predictions.json
```

`BADMINTON_STORAGE_ROOT` 和 `BADMINTON_DATABASE` 可替代相应 CLI option。`render` 不接收非 `review_ready` job；默认 selection 直接读取持久化 analysis artifact，并通过同一 `AnalysisPipeline.render` 完成渲染和媒体验证。

## 自动与真实样例验证

```bash
uv run ruff check .
uv run pytest -q
cd web && npm test -- --run && npm run build
cd ..
bash scripts/verify_sample.sh
```

样例脚本将每阶段的日志、精确退出码和耗时写入 `results/task-8-sample/`。样例位置可用 `BADMINTON_SAMPLE_DIR` 覆盖。真实媒体是私有数据，不纳入 Git；详见 [`docs/sample-data.md`](docs/sample-data.md)。

## 证据边界

- Code gate：自动测试、lint 与构建。
- Sample gate：真实长短片 probe、reference EDL、全长分析以及在有选择结果时的渲染与媒体验证。
- Local browser gate：真实浏览器中的上传、刷新恢复、复核、权重修改、渲染、播放和下载。
- Cloud gate：V1 固定为 `out_of_scope`。

Code gate 不会提升其他 gate。reference EDL coverage 描述短片中成功映射回原片的时长比例，不是 rally recall。没有人工标注的完整回合真值、空闲片段真值和 top-10 认可标签时，相应指标必须是 `not_evaluated`。

当前实测记录见 [`docs/validation/2026-08-12-baseline.md`](docs/validation/2026-08-12-baseline.md)。产品和算法边界见 [`docs/superpowers/specs/2026-08-11-badminton-highlight-editor-design.md`](docs/superpowers/specs/2026-08-11-badminton-highlight-editor-design.md)。
