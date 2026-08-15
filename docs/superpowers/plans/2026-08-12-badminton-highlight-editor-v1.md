# 羽毛球好球剪辑器 V1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 构建一个可在本机浏览器中上传羽毛球视频、恢复人工参考剪辑、自动切分候选回合、按本场相对精彩度和目标分钟数选片、复核并导出横屏集锦的可运行 V1。

**Architecture:** Python 核心包封装媒体、信号、回合、评分、EDL、存储和任务编排，FastAPI 提供本地任务 API，React/Vite 提供上传、权重、进度、时间轴复核和导出界面。人物运动是必选基线，音频只作为同步校验，姿态和羽毛球通过可替换适配器增强；模型不可用时显式降级，绝不伪造检测结果。

**Tech Stack:** Python 3.12, uv, FastAPI, Pydantic, SQLite, NumPy, SciPy, OpenCV, FFmpeg/FFprobe, optional Ultralytics YOLO Pose, pytest, React 19, TypeScript, Vite, Vitest.

## Global Constraints

- 项目根目录固定为 `/path/to/badminton-highlight-editor`。
- 输入以固定机位、低清横屏、单打为主；完整场地四角不是运行前提。
- 人物动作是主切分信号，音频只在与主场动作时间对齐后确认，羽毛球是机会性增强信号。
- 羽毛球或姿态缺失必须降低置信度并继续运行，不能用虚构坐标或把“未检测到”解释为“没有发生”。
- 所有集锦只使用完整回合；目标时长相同时优先不超过用户目标。
- 默认边界为首次有效击球前 `0.35s`、回合结束后 `0.5s`，不保留聊天、庆祝和捡球。
- 同场回合先转为稳健百分位再评分；缺失特征按可靠性重归一化。
- 原始视频、模型权重、缓存和生成产物不进入 Git。
- AI-YuJian-AI 只选择性参考；复制 Apache-2.0 代码时保留归属和变更说明。
- 代码门、真实样例门、本机浏览器门和云端门分别报告，禁止跨门宣称完成。
- 每个实现任务遵循测试先行，并以独立 Git 提交结束。

## Planned File Structure

```text
badminton-highlight-editor/
├── pyproject.toml
├── uv.lock
├── .python-version
├── src/badminton_highlight/
│   ├── domain.py              # 跨模块数据合同
│   ├── media.py               # FFprobe、转码和媒体验证
│   ├── edl.py                 # EDL、渲染和参考剪辑恢复
│   ├── signals.py             # 运动、音频和可选模型信号
│   ├── rally.py               # 事件融合与回合状态机
│   ├── scoring.py             # 相对评分和目标时长选择
│   ├── storage.py             # SQLite 和任务目录
│   ├── pipeline.py            # 阶段编排和缓存
│   ├── evaluation.py          # 真实样例指标
│   ├── cli.py
│   └── api/
│       ├── app.py
│       ├── models.py
│       └── jobs.py
├── tests/
├── web/src/
│   ├── App.tsx
│   ├── api.ts
│   ├── types.ts
│   └── components/
├── scripts/dev.sh
├── scripts/verify_sample.sh
└── docs/validation/
```

---

### Task 1: Python 骨架与领域合同

**Files:**
- Create: `.python-version`
- Create: `pyproject.toml`
- Create: `src/badminton_highlight/__init__.py`
- Create: `src/badminton_highlight/domain.py`
- Create: `tests/test_domain.py`

**Interfaces:**
- Produces: `TimeRange`, `SignalEvent`, `Rally`, `FeatureVector`, `ScoreWeights`, `Selection`, `JobStatus`。
- Invariant: 所有时间单位为秒，区间采用 `[start, end)`，`end > start >= 0`。

- [ ] **Step 1: 写领域失败测试**

```python
def test_time_range_rejects_empty_duration() -> None:
    with pytest.raises(ValueError, match="end must be greater"):
        TimeRange(2.0, 2.0)


def test_weights_normalize() -> None:
    result = ScoreWeights(multishot=2, smash=2, movement=1, shuttle_speed=0, transition=0, placement=0).normalized()
    assert result.multishot == pytest.approx(0.4)
    assert result.movement == pytest.approx(0.2)


def test_missing_feature_is_not_fake_zero() -> None:
    vector = FeatureVector("r1", 4.0, {"shuttle_speed": None}, {"shuttle_speed": 0.0})
    assert vector.values["shuttle_speed"] is None
```

- [ ] **Step 2: 运行测试确认包不存在**

Run: `uv run pytest tests/test_domain.py -v`
Expected: FAIL with `ModuleNotFoundError`。

- [ ] **Step 3: 定义项目与数据模型**

```toml
[project]
name = "badminton-highlight-editor"
version = "0.1.0"
requires-python = ">=3.12,<3.14"
dependencies = ["fastapi>=0.115,<1", "httpx>=0.28,<1", "numpy>=2,<3", "opencv-python-headless>=4.10,<5", "pydantic>=2.10,<3", "python-multipart>=0.0.20,<1", "scipy>=1.14,<2", "uvicorn>=0.34,<1"]

[project.optional-dependencies]
ml = ["torch>=2.5,<3", "ultralytics>=8.3,<9"]
dev = ["pytest>=8.3,<9", "pytest-cov>=6,<7", "ruff>=0.9,<1"]

[project.scripts]
badminton-highlight = "badminton_highlight.cli:main"

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.pytest.ini_options]
pythonpath = ["src"]
testpaths = ["tests"]
```

```python
@dataclass(frozen=True)
class TimeRange:
    start: float
    end: float

    def __post_init__(self) -> None:
        if self.start < 0:
            raise ValueError("start must be non-negative")
        if self.end <= self.start:
            raise ValueError("end must be greater than start")

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass(frozen=True)
class SignalEvent:
    kind: str
    time_s: float
    confidence: float
    actor_id: str | None = None
    value: float | None = None
    source: str = "unknown"
```

`Rally` 保存 `rally_id/interval/confidence/hit_times/reasons`；`FeatureVector` 保存可空特征和逐项可靠性；`ScoreWeights.normalized()` 拒绝负数和全零权重；`JobStatus` 精确定义规格中的八个状态。

- [ ] **Step 4: 锁定 Python 3.12 并通过测试**

Run: `uv python pin 3.12 && uv sync --extra dev && uv run pytest tests/test_domain.py -v`
Expected: PASS。

- [ ] **Step 5: 提交**

```bash
git add .python-version pyproject.toml uv.lock src tests/test_domain.py
git commit -m "feat: add core domain contracts"
```

### Task 2: 媒体探测与完整回合 EDL 渲染

**Files:**
- Create: `src/badminton_highlight/media.py`
- Create: `src/badminton_highlight/edl.py`
- Create: `src/badminton_highlight/cli.py`
- Create: `tests/conftest.py`
- Create: `tests/test_media.py`
- Create: `tests/test_edl.py`

**Interfaces:**
- Produces: `probe_media(Path) -> MediaInfo`。
- Produces: `verify_media(Path, expected_duration_s, require_audio) -> VerificationResult`。
- Produces: `EditDecisionList` and `render_edl(edl, output, clips_dir) -> RenderReport`。
- Invariant: EDL 按源时间排序且不重叠；每段音频边界使用 30ms 淡入淡出。

- [ ] **Step 1: 用 FFmpeg 合成素材并写失败测试**

```python
def test_probe_reports_real_streams(source_video: Path) -> None:
    info = probe_media(source_video)
    assert (info.width, info.height) == (320, 180)
    assert info.has_audio is True
    assert info.duration_s == pytest.approx(3.0, abs=0.1)


def test_edl_rejects_overlap(source_video: Path) -> None:
    with pytest.raises(ValueError, match="overlap"):
        EditDecisionList(source_video, (EdlSegment("a", TimeRange(0, 1)), EdlSegment("b", TimeRange(0.5, 2))))


def test_render_preserves_audio_and_duration(source_video: Path, tmp_path: Path) -> None:
    edl = EditDecisionList(source_video, (EdlSegment("a", TimeRange(0.1, 0.8)), EdlSegment("b", TimeRange(1.4, 2.2))))
    report = render_edl(edl, tmp_path / "highlight.mp4", tmp_path / "clips")
    assert report.verification.ok
    assert report.actual_duration_s == pytest.approx(1.5, abs=0.15)
```

- [ ] **Step 2: 确认模块缺失时失败**

Run: `uv run pytest tests/test_media.py tests/test_edl.py -v`
Expected: FAIL importing media/edl。

- [ ] **Step 3: 实现真实 FFprobe 和 FFmpeg 管线**

```python
def probe_media(path: Path) -> MediaInfo:
    result = subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)], capture_output=True, text=True)
    if result.returncode != 0:
        raise MediaError(result.stderr.strip() or "ffprobe failed")
    payload = json.loads(result.stdout)
    video = next(stream for stream in payload["streams"] if stream["codec_type"] == "video")
    audio = next((stream for stream in payload["streams"] if stream["codec_type"] == "audio"), None)
    numerator, denominator = video["avg_frame_rate"].split("/")
    return MediaInfo(path, float(payload["format"]["duration"]), int(video["width"]), int(video["height"]),
                     float(numerator) / float(denominator), video["codec_name"], audio is not None,
                     int(audio["sample_rate"]) if audio else None, int(audio["channels"]) if audio else None)
```

每个 EDL 段先提取为统一 `1280×720 H.264 yuv420p`，保留宽高比并填充黑边；有音轨时使用 `afade`，无音轨时 `-an`。再使用 concat demuxer 拼接，最后调用 `verify_media` 验证实际时长和音轨。

- [ ] **Step 4: 运行测试和真实样例只读 probe**

Run: `uv run pytest tests/test_media.py tests/test_edl.py -v`
Expected: PASS。

Run: `uv run badminton-highlight probe '<长视频路径>'`
Expected: JSON 显示约 555.45 秒、960×544、约 30fps、单声道音轨。

- [ ] **Step 5: 提交**

```bash
git add src/badminton_highlight/media.py src/badminton_highlight/edl.py src/badminton_highlight/cli.py tests
git commit -m "feat: probe media and render edit lists"
```

### Task 3: 纯剪切参考 EDL 恢复

**Files:**
- Modify: `src/badminton_highlight/edl.py`
- Modify: `src/badminton_highlight/cli.py`
- Modify: `tests/test_edl.py`

**Interfaces:**
- Produces: `recover_reference_edl(source, highlight, work_dir) -> ReferenceEdlResult`。
- Result: 单调递增的 `ReferenceMatch`、未匹配区间、覆盖率和逐段置信度。

- [ ] **Step 1: 写重复背景和单调约束失败测试**

```python
def test_recovery_uses_sequence_and_monotonic_order(repeated_source: Path, tmp_path: Path) -> None:
    expected = (TimeRange(1.0, 2.0), TimeRange(4.0, 5.2), TimeRange(7.0, 8.0))
    manual = render_ranges(repeated_source, expected, tmp_path / "manual.mp4")
    result = recover_reference_edl(repeated_source, manual, tmp_path / "work")
    assert result.coverage > 0.9
    assert [match.interval.start for match in result.matches] == pytest.approx([1, 4, 7], abs=0.3)
    assert all(left.interval.end <= right.interval.start for left, right in pairwise(result.matches))
```

- [ ] **Step 2: 确认恢复 API 缺失时失败**

Run: `uv run pytest tests/test_edl.py::test_recovery_uses_sequence_and_monotonic_order -v`
Expected: FAIL importing `recover_reference_edl`。

- [ ] **Step 3: 实现硬切检测、连续描述符和单调动态规划**

```python
def frame_descriptor(frame: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (32, 18), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    edges = cv2.Sobel(small, cv2.CV_32F, 1, 1)
    vector = np.concatenate((small.ravel(), np.abs(edges).ravel()))
    return (vector - vector.mean()) / (vector.std() + 1e-6)
```

先以 2fps 计算连续序列相似度；对候选跳点分别向前后细化到 30fps。动态规划只允许源时间前进，对跳跃加入惩罚，恢复段必须不重叠。低于置信阈值的高光区间进入 `unmatched`，不得编造源时间。

- [ ] **Step 4: 测试并在真实长短视频输出基线**

Run: `uv run pytest tests/test_edl.py -v`
Expected: PASS。

Run: `uv run badminton-highlight recover-edl --source '<长视频>' --highlight '<短视频>' --output storage/reference/reference_edl.json`
Expected: 输出非空、严格单调、含逐段置信度和 coverage；低置信度明确列出。

- [ ] **Step 5: 提交**

```bash
git add src/badminton_highlight/edl.py src/badminton_highlight/cli.py tests/test_edl.py
git commit -m "feat: recover manual highlight timelines"
```

### Task 4: 运动、音频信号与回合状态机

**Files:**
- Create: `src/badminton_highlight/signals.py`
- Create: `src/badminton_highlight/rally.py`
- Create: `tests/test_signals.py`
- Create: `tests/test_rally.py`

**Interfaces:**
- Produces: `extract_motion_events`, `extract_audio_events`, `fuse_hit_candidates`。
- Produces: `PoseProvider` protocol and optional `UltralyticsPoseProvider`。
- Produces: `segment_rallies(events, RallyConfig, duration) -> tuple[Rally, ...]`。

- [ ] **Step 1: 写邻场声音、漏球和捡球失败测试**

```python
def test_audio_without_swing_is_not_a_hit() -> None:
    audio = (SignalEvent("audio_impact", 1.0, 0.95, value=0.9, source="audio"),)
    assert fuse_hit_candidates((), audio, ()) == ()


def test_synchronized_audio_and_swing_confirm_hit() -> None:
    motion = (SignalEvent("swing", 1.08, 0.8, "near", source="motion"),)
    audio = (SignalEvent("audio_impact", 1.0, 0.95, value=0.9, source="audio"),)
    assert fuse_hit_candidates(motion, audio, (), tolerance_s=0.2)[0].kind == "confirmed_hit"


def test_missing_shuttle_does_not_end_rally() -> None:
    events = (hit(2.0, "near"), hit(2.7, "far"), SignalEvent("shuttle_missing", 3.0, 1, source="shuttle"), hit(3.5, "near"), hit(4.2, "far"))
    rallies = segment_rallies(events, RallyConfig(), 8.0)
    assert len(rallies) == 1
    assert len(rallies[0].hit_times) == 4


def test_pickup_after_single_swing_is_rejected() -> None:
    events = (hit(2.0, "near"), SignalEvent("pickup", 2.4, 0.9, "near", source="motion"))
    assert segment_rallies(events, RallyConfig(), 4.0) == ()
```

- [ ] **Step 2: 确认模块缺失时失败**

Run: `uv run pytest tests/test_signals.py tests/test_rally.py -v`
Expected: FAIL importing signals/rally。

- [ ] **Step 3: 实现真实光流、音频瞬态、时间门控和状态机**

`extract_motion_events` 在主场 ROI 以 10fps 计算 Farnebäck 光流和前景能量，输出活动峰和快速方向变化；`extract_audio_events` 通过 FFmpeg 解码 16kHz PCM，计算 20ms RMS、高频谱通量和局部 MAD z-score，只输出候选。确认击球至少需要一个视觉动作或羽毛球变向，音频只能提高其置信度。

```python
@dataclass(frozen=True)
class RallyConfig:
    pre_roll_s: float = 0.35
    post_roll_s: float = 0.5
    max_hit_gap_s: float = 2.0
    end_silence_s: float = 1.2
    min_hits: int = 2
```

状态 reducer 实现 `IDLE → SERVE_CANDIDATE → RALLY_ACTIVE → END_CANDIDATE`；新击球可重开结束候选，`pickup/relaxed` 加速结束确认，`shuttle_missing` 不触发结束。输出开头和结尾裁到视频范围。

- [ ] **Step 4: 运行测试与真实 30 秒窗口冒烟**

Run: `uv run pytest tests/test_signals.py tests/test_rally.py -v`
Expected: PASS。

Run: `uv run badminton-highlight extract-signals '<长视频>' --start 60 --end 90 --roi 0,0,960,544`
Expected: 输出单调时间戳、真实 motion/audio 候选，并明确报告 pose/shuttle 未启用。

- [ ] **Step 5: 提交**

```bash
git add src/badminton_highlight/signals.py src/badminton_highlight/rally.py tests/test_signals.py tests/test_rally.py
git commit -m "feat: segment rallies from multimodal activity"
```

### Task 5: 相对精彩度、目标时长和任务持久化

**Files:**
- Create: `src/badminton_highlight/scoring.py`
- Create: `src/badminton_highlight/storage.py`
- Create: `tests/test_scoring.py`
- Create: `tests/test_storage.py`

**Interfaces:**
- Produces: `score_features(features, weights) -> tuple[ScoredRally, ...]`。
- Produces: `select_for_duration(scored, target_duration_s) -> Selection`。
- Produces: `JobRepository` and `JobWorkspace`。

- [ ] **Step 1: 写缺失特征、完整回合和重启恢复测试**

```python
def test_missing_shuttle_is_reweighted_not_zeroed() -> None:
    scored = score_features((feature("a", multishot=9, shuttle_speed=None), feature("b", multishot=2, shuttle_speed=12)), ScoreWeights())
    assert scored[0].rally_id == "a"
    assert "shuttle_speed unavailable" in scored[0].warnings


def test_duration_selection_prefers_not_exceeding_on_tie() -> None:
    selection = select_for_duration((scored("a", 7, .9, 10), scored("b", 5, .8, 20), scored("c", 4, .7, 30)), 10)
    assert selection.rally_ids == ("b", "c")
    assert selection.total_duration_s == 9


def test_interrupted_job_is_recovered_as_failed(tmp_path: Path) -> None:
    repository = JobRepository(tmp_path / "jobs.sqlite3")
    job = repository.create("match.mp4", 60, ScoreWeights())
    repository.update_status(job.job_id, JobStatus.ANALYZING, 40)
    assert repository.recover_interrupted() == 1
    assert repository.get(job.job_id).status == JobStatus.FAILED
```

- [ ] **Step 2: 确认模块缺失时失败**

Run: `uv run pytest tests/test_scoring.py tests/test_storage.py -v`
Expected: FAIL importing scoring/storage。

- [ ] **Step 3: 实现稳健百分位、动态规划和 SQLite WAL**

百分位使用 `scipy.stats.rankdata`；总分仅对存在且可靠性大于零的项重新归一化。目标时长以 0.1 秒离散动态规划，比较键为绝对时差、是否超时、负总分、负类型多样性，最后按源时间排序。

SQLite 使用参数化 SQL、WAL 和规范 JSON。`JobWorkspace.create()` 建立 `source/proxy/calibration/cache/analysis/clips/exports`。状态、进度、错误、配置和产物索引均持久化；启动时将中断的非终态任务标成 `failed` 并保留原因。

- [ ] **Step 4: 运行测试**

Run: `uv run pytest tests/test_scoring.py tests/test_storage.py -v`
Expected: PASS。

- [ ] **Step 5: 提交**

```bash
git add src/badminton_highlight/scoring.py src/badminton_highlight/storage.py tests/test_scoring.py tests/test_storage.py
git commit -m "feat: score rallies and persist jobs"
```

### Task 6: 分析管线与 FastAPI

**Files:**
- Create: `src/badminton_highlight/pipeline.py`
- Create: `src/badminton_highlight/api/__init__.py`
- Create: `src/badminton_highlight/api/models.py`
- Create: `src/badminton_highlight/api/jobs.py`
- Create: `src/badminton_highlight/api/app.py`
- Create: `tests/test_pipeline.py`
- Create: `tests/test_api.py`

**Interfaces:**
- Produces: `AnalysisPipeline.analyze(job_id)` and `render(job_id, reviewed_rallies)`。
- API: create/list/get/analyze/cancel/review/render/artifact endpoints。
- Cache key: source SHA-256 + model manifest + analysis config；改变权重不重跑底层信号。

- [ ] **Step 1: 写降级、缓存、状态门和路径安全测试**

```python
def test_weight_change_reuses_signal_cache(pipeline, job) -> None:
    first = pipeline.analyze(job.job_id)
    pipeline.repository.update_weights(job.job_id, ScoreWeights(smash=1, multishot=0, shuttle_speed=0, movement=0, transition=0, placement=0))
    second = pipeline.analyze(job.job_id)
    assert first.signal_cache_key == second.signal_cache_key
    assert second.cache_hits >= 1


def test_unavailable_models_are_reported_not_fabricated(pipeline_without_models, job) -> None:
    result = pipeline_without_models.analyze(job.job_id)
    assert "pose model unavailable" in result.warnings
    assert all(vector.values["shuttle_speed"] is None for vector in result.features)


def test_render_before_review_ready_returns_conflict(client, created_job) -> None:
    assert client.post(f"/api/jobs/{created_job}/render").status_code == 409


def test_artifact_path_traversal_is_rejected(client, created_job) -> None:
    assert client.get(f"/api/jobs/{created_job}/artifacts/../../jobs.sqlite3").status_code in {400, 404}
```

- [ ] **Step 2: 确认模块缺失时失败**

Run: `uv run pytest tests/test_pipeline.py tests/test_api.py -v`
Expected: FAIL importing pipeline/api。

- [ ] **Step 3: 实现阶段编排、原子产物和串行 JobManager**

分析阶段依次写 `preprocessing/analyzing/review_ready`，渲染阶段写 `rendering/succeeded`；渲染失败进入 `failed`，不能把只有分析结果的任务标为成功。JSON 先写同目录临时文件再 `os.replace`。缓存不完整时整项丢弃重算。

FastAPI `POST /api/jobs` 接收 source、可选 reference、目标分钟数和权重；`PUT /api/jobs/{id}/rallies` 保存人工边界；产物下载只能解析数据库登记且位于本任务目录内的文件。后台执行器一次只跑一个重任务，取消标志在帧批次边界检查。

- [ ] **Step 4: 运行测试**

Run: `uv run pytest tests/test_pipeline.py tests/test_api.py -v`
Expected: PASS。

- [ ] **Step 5: 提交**

```bash
git add src/badminton_highlight/pipeline.py src/badminton_highlight/api tests/test_pipeline.py tests/test_api.py
git commit -m "feat: expose the local analysis workflow"
```

### Task 7: React 本机工作台

**Files:**
- Create: `web/package.json`
- Create: `web/index.html`
- Create: `web/tsconfig.json`
- Create: `web/vite.config.ts`
- Create: `web/vitest.setup.ts`
- Create: `web/src/main.tsx`
- Create: `web/src/types.ts`
- Create: `web/src/api.ts`
- Create: `web/src/App.tsx`
- Create: `web/src/App.test.tsx`
- Create: `web/src/components/UploadPanel.tsx`
- Create: `web/src/components/AnalysisControls.tsx`
- Create: `web/src/components/ProgressPanel.tsx`
- Create: `web/src/components/RallyReview.tsx`
- Create: `web/src/styles.css`

**Interfaces:**
- Consumes: Task 6 API。
- Produces: upload → analyze → review → render；改变权重不重新上传或提取信号。

- [ ] **Step 1: 写主流程失败测试**

```tsx
it("creates a two-minute smash-focused job", async () => {
  const user = userEvent.setup();
  render(<App api={fakeApi()} />);
  await user.upload(screen.getByLabelText("原始比赛视频"), new File(["video"], "match.mp4", { type: "video/mp4" }));
  await user.clear(screen.getByLabelText("目标时长（分钟）"));
  await user.type(screen.getByLabelText("目标时长（分钟）"), "2");
  await user.click(screen.getByRole("button", { name: "暴力杀球" }));
  await user.click(screen.getByRole("button", { name: "创建分析任务" }));
  expect(await screen.findByText("分析中")).toBeInTheDocument();
});


it("edits a rally boundary and shows actual duration", async () => {
  render(<App api={reviewReadyApi()} />);
  expect(await screen.findByText("实际预计 01:54")).toBeInTheDocument();
  await userEvent.clear(screen.getByLabelText("回合 r0001 开始时间"));
  await userEvent.type(screen.getByLabelText("回合 r0001 开始时间"), "12.35");
  await userEvent.click(screen.getByRole("button", { name: "保存复核" }));
  expect(await screen.findByText("复核已保存")).toBeInTheDocument();
});
```

- [ ] **Step 2: 安装依赖并确认组件缺失**

Run: `cd web && npm install && npm test -- --run`
Expected: FAIL because App/components do not exist。

- [ ] **Step 3: 实现紧凑的上传、控制、进度和时间轴复核**

视觉方向：深墨绿底、羽毛球白和荧光黄绿状态色、紧凑数据层级和横向时间轴；不使用营销 Hero、紫色渐变或装饰卡片堆叠。所有输入和操作有可访问标签。桌面优先精细复核，窄屏保留上传、状态和播放能力。

- [ ] **Step 4: 测试并生产构建**

Run: `cd web && npm test -- --run && npm run build`
Expected: PASS and Vite emits `dist/`。

- [ ] **Step 5: 提交**

```bash
git add web
git commit -m "feat: add local highlight review workspace"
```

### Task 8: 评测、真实样例与最终交付门

**Files:**
- Create: `src/badminton_highlight/evaluation.py`
- Modify: `src/badminton_highlight/cli.py`
- Create: `tests/test_evaluation.py`
- Create: `scripts/dev.sh`
- Create: `scripts/verify_sample.sh`
- Create: `docs/sample-data.md`
- Create: `docs/validation/2026-08-12-baseline.md`
- Modify: `README.md`

**Interfaces:**
- CLI: `serve`, `probe`, `recover-edl`, `extract-signals`, `analyze`, `render`, `evaluate`。
- Metrics: rally recall、边界中位绝对误差、p90、保留片段空闲占比、可用时的 top-10 接受率。

- [ ] **Step 1: 写指标与证据分层失败测试**

```python
def test_rally_metrics_report_recall_and_boundary_errors() -> None:
    result = evaluate_rallies((TimeRange(1, 3), TimeRange(5, 8)), (TimeRange(.8, 3.2), TimeRange(5.4, 8.2)), .5)
    assert result.recall == 1.0
    assert result.boundary_median_abs_error_s == pytest.approx(.2)
    assert result.boundary_p90_abs_error_s == pytest.approx(.4)


def test_code_success_does_not_promote_sample_or_browser_gate() -> None:
    result = ValidationSummary(True, None, False, False)
    assert result.code_gate == "passed"
    assert result.sample_gate == "not_evaluated"
    assert result.browser_gate == "not_evaluated"
    assert result.cloud_gate == "out_of_scope"
```

- [ ] **Step 2: 确认评测模块缺失时失败**

Run: `uv run pytest tests/test_evaluation.py -v`
Expected: FAIL importing evaluation。

- [ ] **Step 3: 实现指标、运行脚本和验证文档模板**

`evaluate_rallies` 通过最大 IoU 匹配真值与预测，边界误差合并每个匹配的 start/end 绝对误差后计算 median/p90。`scripts/verify_sample.sh` 引用真实本地长短视频，依次 probe、恢复 EDL、分析和媒体验证，保留每条命令退出码。验证文档只记录实际数值，低于目标标为 `failed`，没有真值标为 `not_evaluated`。

- [ ] **Step 4: 运行全套自动验证**

Run: `uv run ruff check . && uv run pytest -q`
Expected: PASS。

Run: `cd web && npm test -- --run && npm run build`
Expected: PASS。

- [ ] **Step 5: 运行真实样例和浏览器检查**

Run: `bash scripts/verify_sample.sh`
Expected: 脚本成功只代表命令成功；reference EDL coverage 和实际告警写入文档，不把它冒充回合召回率。

Run: `bash scripts/dev.sh`
Expected: API `http://127.0.0.1:8000/api/health`、UI `http://127.0.0.1:5173` 可访问。

Browser checks: 上传长视频、设置 1 分钟、启动分析、刷新后保留状态、进入复核、修改边界和权重、渲染、播放并下载集锦。未检查或失败步骤逐条保留。

- [ ] **Step 6: 提交验证资料**

```bash
git add src/badminton_highlight/evaluation.py src/badminton_highlight/cli.py tests/test_evaluation.py scripts docs/sample-data.md docs/validation/2026-08-12-baseline.md README.md
git commit -m "test: validate the local highlight workflow"
```

- [ ] **Step 7: 最终审计**

Run each separately and record exact exit code:

```bash
uv run ruff check .
uv run pytest -q
cd web && npm test -- --run
npm run build
cd .. && bash scripts/verify_sample.sh
git status --short --branch
```

交付说明分别报告：Code gate、Sample gate、Local browser gate、Cloud gate。云端固定为 `out_of_scope`；没有人工完整回合真值时，回合 recall 和切点误差固定为 `not_evaluated`，不能由 reference EDL coverage 替代。

## Plan Self-Review

- Spec coverage: 媒体、参考 EDL、人物/声音/球信号、回合、评分、完整时长、存储、API、网页、导出、评测、降级和证据门均有任务。
- Scope: 云端部署和 V2 电影效果排除；双打不宣称与单打同等准确率。
- Type consistency: Task 1 定义的领域类型供所有后续任务复用。
- Completeness scan: 不存在悬空步骤或未定义实现；可选模型通过显式错误降级。
- Execution choice: 用户已明确要求计划后直接执行，采用 `superpowers:executing-plans` 在当前会话分批完成。
