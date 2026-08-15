# Real YOLO + Mingfan Execution Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Enable fail-closed real Ultralytics YOLO11n person detection with SHA-256-bound model identity, then run the badminton analysis and rendering workflow on the isolated Mingfan CPU node.

**Architecture:** Resolve a logical model name against a controlled model root before cache lookup, bind the weight digest to cache and public provenance, and pass a strict resolved detector specification into the existing signal adapter. Submit real-YOLO configuration from the current web workflow. Deploy the monolith to Mingfan through user-space scripts and validate a 60-second gate before the 555-second sample.

**Tech Stack:** Python 3.12, uv, Ultralytics 8.3, PyTorch CPU, OpenCV, FFmpeg/FFprobe, FastAPI, SQLite, React 19, TypeScript, Bash, SSH ProxyJump, rsync.

## Global Constraints

- Work only in `/path/to/badminton-highlight-editor`; do not merge `main` automatically.
- Explicit `person_detector.provider=ultralytics` is fail-closed; it never silently uses `motion_component`.
- Unconfigured legacy jobs retain the existing explicitly warned fallback.
- Default logical model is `yolo11n.pt`; only `[A-Za-z0-9][A-Za-z0-9._-]{0,127}` basenames are accepted.
- Models resolve only under `BADMINTON_MODEL_ROOT`, default `~/.cache/badminton-highlight-editor/models`.
- Cache identity includes provider, logical model, device, and `sha256:<64 lowercase hex>`.
- Public JSON contains no absolute model/video paths, usernames, home directories, or private filenames.
- Mingfan uses CPU; do not install ROCm, drivers, kernels, or system-wide Python packages.
- Remote writes stay below `~/projects/badminton-highlight-editor-v1`, `~/data/badminton-highlight-editor`, and `~/.cache/badminton-highlight-editor/models`.
- Heavy remote work is single-job, `nice -n 10`, cores `0-7`, and eight BLAS/OpenMP threads.
- Do not touch other Mingfan projects, containers, services, models, or data.
- The 555-second run requires a passed 60-second Real-YOLO gate.
- Reference coverage is not recall; unavailable truth metrics remain `not_evaluated`.
- Code, Real-YOLO, Sample, Browser, and Cloud/public-product gates are separate.

## Planned File Structure

```text
src/badminton_highlight/model_identity.py
src/badminton_highlight/signals.py
src/badminton_highlight/pipeline.py
tests/test_model_identity.py
tests/test_signals.py
tests/test_pipeline.py
web/src/App.tsx
web/src/App.test.tsx
web/src/types.ts
web/src/components/AnalysisControls.tsx
scripts/mingfan/common.sh
scripts/mingfan/sync_remote.sh
scripts/mingfan/setup_remote.sh
scripts/mingfan/validate_remote.sh
tests/test_mingfan_scripts.py
docs/validation/2026-08-14-mingfan-real-yolo.md
```

---

### Task 1: Resolve and hash real YOLO weights before cache lookup

**Files:**
- Create: `src/badminton_highlight/model_identity.py`
- Create: `tests/test_model_identity.py`
- Modify: `src/badminton_highlight/pipeline.py:95-220,948-1010`
- Modify: `tests/test_pipeline.py:430-530,1340-1440`

**Interfaces:**
- Produces: `ResolvedPersonDetector(provider: str, model_name: str, weight_path: Path, weight_digest: str, device: str)`.
- Produces: `resolve_person_detector(config: Mapping[str, object], model_root: Path) -> ResolvedPersonDetector | None`.
- Produces: `ResolvedPersonDetector.public_manifest() -> dict[str, str]`.
- Changes: `PersonDetectorFactory.__call__(spec: ResolvedPersonDetector) -> object`.

- [ ] **Step 1: Write strict resolution and digest tests**

```python
def test_same_name_changed_bytes_change_digest(tmp_path: Path) -> None:
    root = tmp_path / "models"
    root.mkdir()
    weight = root / "yolo11n.pt"
    weight.write_bytes(b"first")
    first = resolve_person_detector(
        {"person_detector": {"provider": "ultralytics", "model": "yolo11n.pt", "device": "cpu"}}, root
    )
    weight.write_bytes(b"second")
    second = resolve_person_detector(
        {"person_detector": {"provider": "ultralytics", "model": "yolo11n.pt", "device": "cpu"}}, root
    )
    assert first is not None and second is not None
    assert first.weight_digest != second.weight_digest


@pytest.mark.parametrize("name", ["../secret.pt", "/tmp/model.pt", "nested/model.pt", "C:\\secret.pt"])
def test_model_name_cannot_escape_root(tmp_path: Path, name: str) -> None:
    with pytest.raises(ModelIdentityError, match="logical model name"):
        resolve_person_detector(
            {"person_detector": {"provider": "ultralytics", "model": name}}, tmp_path
        )
```

- [ ] **Step 2: Verify RED**

Run: `uv run pytest -q tests/test_model_identity.py`

Expected: FAIL because `badminton_highlight.model_identity` is absent.

- [ ] **Step 3: Implement the resolved specification**

```python
_MODEL_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")

@dataclass(frozen=True)
class ResolvedPersonDetector:
    provider: str
    model_name: str
    weight_path: Path
    weight_digest: str
    device: str

    def public_manifest(self) -> dict[str, str]:
        return {
            "provider": self.provider,
            "model": self.model_name,
            "device": self.device,
            "digest": f"sha256:{self.weight_digest}",
        }
```

`resolve_person_detector` returns `None` only when the config key is absent. Explicit configuration accepts only provider `ultralytics`, device `cpu`, an allowed basename, a regular non-symlink file below the resolved root, and a complete SHA-256 read. Other explicit cases raise `ModelIdentityError`.

- [ ] **Step 4: Bind digest to cache/report identity**

Make `_effective_model_manifest` consume `ResolvedPersonDetector | None`. Use the resolved public manifest for configured YOLO and the existing motion-component identity only when unconfigured. Construct the detector from the resolved specification, never raw job JSON.

- [ ] **Step 5: Verify GREEN and privacy**

Run: `uv run pytest -q tests/test_model_identity.py tests/test_pipeline.py -k "model or cache_identity or public_config or report"`

Expected: PASS; changing same-name bytes changes the signal cache key, and model-root paths do not occur in result/report JSON.

- [ ] **Step 6: Commit**

```bash
git add src/badminton_highlight/model_identity.py src/badminton_highlight/pipeline.py tests/test_model_identity.py tests/test_pipeline.py
git commit -m "feat: bind yolo weights to cache identity"
```

---

### Task 2: Make configured YOLO inference real and fail-closed

**Files:**
- Modify: `src/badminton_highlight/signals.py:30-125,500-625`
- Modify: `src/badminton_highlight/pipeline.py:535-625,1490-1550`
- Modify: `tests/test_signals.py:150-245,430-490`
- Modify: `tests/test_pipeline.py`

**Interfaces:**
- Consumes: `ResolvedPersonDetector`.
- Changes: `UltralyticsPersonDetector(weight_path: Path, *, device: str = "cpu", model_factory: Callable[[str], object] | None = None)`.
- Changes: `extract_motion_events(..., person_detector: object | None = None, require_person_detector: bool = False) -> MotionExtractionResult`.
- Produces analysis JSON `models.person_detector` with availability, provider, model, device, and digest.

- [ ] **Step 1: Write failure-boundary and device tests**

```python
def test_required_detector_failure_does_not_fallback(video_path: Path) -> None:
    class BrokenDetector:
        def detect(self, frame: np.ndarray) -> tuple[()]:
            raise PersonDetectorError("inference failed")
    with pytest.raises(PersonDetectorError, match="inference failed"):
        extract_motion_events(
            video_path, 0.0, 1.0, (0, 0, 64, 48),
            person_detector=BrokenDetector(), require_person_detector=True,
        )

def test_detector_passes_cpu_device_to_ultralytics() -> None:
    model = FakeModel()
    detector = UltralyticsPersonDetector(Path("weights.pt"), device="cpu", model_factory=lambda _: model)
    detector.detect(np.zeros((48, 64, 3), dtype=np.uint8))
    assert model.predict_kwargs["device"] == "cpu"
```

- [ ] **Step 2: Verify RED**

Run: `uv run pytest -q tests/test_signals.py -k "required_detector or cpu_device"`

Expected: FAIL because configured failures still fallback and device is not forwarded.

- [ ] **Step 3: Implement strict inference**

Pass `device=self.device` to `predict`. Re-raise `PersonDetectorError` when `require_person_detector=True`; retain warning/fallback only when false. Pipeline sets strict mode exactly when Task 1 resolved explicit config.

- [ ] **Step 4: Publish truthful model state**

Add this shape to `_analysis_payload` and validate it with `_validate_public_json`:

```python
"models": {"person_detector": {
    **resolved.public_manifest(), "available": True,
}}
```

Unconfigured fallback instead reports provider `motion_component`, model `none`, device `cpu`, digest `None`, available `False`.

- [ ] **Step 5: Verify GREEN**

Run: `uv run pytest -q tests/test_signals.py tests/test_pipeline.py`

Expected: PASS; legacy fallback remains green and explicit YOLO failures publish no fallback result.

- [ ] **Step 6: Commit**

```bash
git add src/badminton_highlight/signals.py src/badminton_highlight/pipeline.py tests/test_signals.py tests/test_pipeline.py
git commit -m "feat: require configured yolo inference"
```

---

### Task 3: Submit and display real-YOLO configuration in the Web workflow

**Files:**
- Modify: `web/src/types.ts:102-135`
- Modify: `web/src/App.tsx:89-130,760-810,1030-1205`
- Modify: `web/src/components/AnalysisControls.tsx:58-180`
- Modify: `web/src/App.test.tsx:200-310`

**Interfaces:**
- Upload config: `person_detector: {provider: "ultralytics", model: "yolo11n.pt", device: "cpu"}`.
- Analysis result: `models.person_detector.available/provider/model/device/digest`.

- [ ] **Step 1: Write Web contract tests**

```typescript
expect(input.analysisConfig).toMatchObject({
  person_detector: { provider: "ultralytics", model: "yolo11n.pt", device: "cpu" },
});
expect(await screen.findByText("真实 YOLO · yolo11n.pt · CPU")).toBeInTheDocument();
```

Add an unavailable-model case asserting `真实 YOLO 未生效` and no success badge.

- [ ] **Step 2: Verify RED**

Run: `cd web && npm test -- --run src/App.test.tsx -t "real YOLO" --reporter=dot`

Expected: FAIL because upload config and result types lack model status.

- [ ] **Step 3: Implement default config and compact status**

Submit the exact detector object above. Show status using existing secondary tokens without navigation/palette changes. Replace “素材仅发送到当前本机后端” with “素材仅发送到当前分析节点”. Preserve 44px targets and focus styles.

- [ ] **Step 4: Verify full Web GREEN**

Run: `cd web && npm test -- --run --reporter=dot && npm run build`

Expected: all tests and the production build exit 0.

- [ ] **Step 5: Commit**

```bash
git add web/src/types.ts web/src/App.tsx web/src/components/AnalysisControls.tsx web/src/App.test.tsx
git commit -m "feat: enable real yolo in web jobs"
```

---

### Task 4: Add isolated Mingfan setup, sync, and validation scripts

**Files:**
- Create: `scripts/mingfan/common.sh`
- Create: `scripts/mingfan/sync_remote.sh`
- Create: `scripts/mingfan/setup_remote.sh`
- Create: `scripts/mingfan/validate_remote.sh`
- Create: `tests/test_mingfan_scripts.py`
- Modify: `README.md`

**Interfaces:**
- `common.sh` exports the exact jump route and isolated directories from Global Constraints.
- `sync_remote.sh SOURCE_VIDEO REFERENCE_VIDEO` transfers an allow-listed project tree and exactly those media files.
- `setup_remote.sh` creates the user-space environment, installs `dev,ml`, downloads `yolo11n.pt`, and prints only redacted version/digest/device evidence.
- `validate_remote.sh short|full` records JSONL stages and exact exits below the remote data root.

- [ ] **Step 1: Write static safety tests**

```python
def test_sync_excludes_private_and_generated_trees() -> None:
    script = Path("scripts/mingfan/sync_remote.sh").read_text()
    for excluded in (".git", ".env", "storage", "results", ".superpowers"):
        assert f"--exclude={excluded}" in script

def test_full_validation_requires_persisted_short_gate() -> None:
    script = Path("scripts/mingfan/validate_remote.sh").read_text()
    assert "short-gate.json" in script
    assert "real_yolo_gate" in script
    assert "exit 3" in script
```

- [ ] **Step 2: Verify RED**

Run: `uv run pytest -q tests/test_mingfan_scripts.py`

Expected: FAIL because the scripts are absent.

- [ ] **Step 3: Implement exact SSH/rsync containment**

Use:

```bash
ssh -o BatchMode=yes -o ConnectTimeout=15 \
  -J jump@203.0.113.10 -p 22022 badminton@::1
```

Set model/data directories to mode `0700`. Allow-list `src`, `web`, `scripts`, `docs`, `pyproject.toml`, `uv.lock`, `.python-version`, and `README.md`; exclude `.git`, `.env`, `storage`, `results`, `.superpowers`, caches, and weights.

- [ ] **Step 4: Implement user-space setup**

Run remote `/home/badminton/.local/bin/uv sync --extra dev --extra ml`, never sudo/system pip. Download the model from inside the controlled root; compute SHA-256 and run one blank-frame `device=cpu` prediction. The final JSON line contains versions, device, logical model and digest, not its path.

- [ ] **Step 5: Implement the short/full validation commands**

Short mode creates a 60-second source and runs:

```bash
nice -n 10 taskset -c 0-7 env \
  OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 \
  BADMINTON_MODEL_ROOT="$MINGFAN_MODEL_ROOT" \
  uv run badminton-highlight analyze "$SHORT_VIDEO" \
  --target-seconds 30 \
  --weights '{"multishot":0.25,"smash":0.20,"movement":0.15,"shuttle_speed":0.20,"transition":0.15,"placement":0.05}' \
  --config '{"roi":[0,0,960,544],"person_detector":{"provider":"ultralytics","model":"yolo11n.pt","device":"cpu"}}' \
  --storage-root "$SHORT_STORAGE"
```

`short-gate.json` passes only with a non-empty `sha256:` digest, no fallback warning, at least one `yolo_person` observation, and complete result/report. Full mode exits 3 unless the persisted short gate passed.

- [ ] **Step 6: Verify scripts GREEN**

Run: `uv run pytest -q tests/test_mingfan_scripts.py && bash -n scripts/mingfan/*.sh && git diff --check`

Expected: PASS.

- [ ] **Step 7: Commit**

```bash
git add scripts/mingfan tests/test_mingfan_scripts.py README.md
git commit -m "feat: add mingfan yolo runner"
```

---

### Task 5: Deploy and pass the 60-second Real-YOLO gate

**Files:**
- Create: `docs/validation/2026-08-14-mingfan-real-yolo.md`
- Generated ignored evidence: `results/mingfan-real-yolo/short/`

**Interfaces:**
- Consumes Task 4 scripts and the two user-approved videos.
- Produces remote `short-gate.json`, stage logs, analysis/report artifacts, and a local readback copy.

- [ ] **Step 1: Sync code and exactly two videos**

```bash
bash scripts/mingfan/sync_remote.sh \
  /path/to/private/sample/source.mp4 \
  /path/to/private/sample/reference.mp4
```

Expected: exit 0; unrelated Desktop files and excluded project trees are not transferred.

- [ ] **Step 2: Install dependencies and weights**

Run: `bash scripts/mingfan/setup_remote.sh`

Expected: exit 0 with Python 3.12, Ultralytics/PyTorch versions, `cpu`, and a non-empty SHA-256.

- [ ] **Step 3: Run the short gate**

Run: `bash scripts/mingfan/validate_remote.sh short`

Expected: exit 0 and `short-gate.json.real_yolo_gate == "passed"`.

- [ ] **Step 4: Read back exact evidence**

Copy only the gate JSON, logs, analysis JSON and report JSON to `results/mingfan-real-yolo/short/`. Record elapsed seconds, job ID, digest, warnings, `yolo_person` observation count, tracks/coverage, hits, rallies, selection, remote load and disk use. Do not call accuracy evaluated.

- [ ] **Step 5: Commit the measured document**

```bash
git add docs/validation/2026-08-14-mingfan-real-yolo.md
git commit -m "test: verify mingfan real yolo gate"
```

---

### Task 6: Run full sample, render, and tunneled browser validation

**Files:**
- Modify: `docs/validation/2026-08-14-mingfan-real-yolo.md`
- Generated ignored evidence: `results/mingfan-real-yolo/full/`

**Interfaces:**
- Requires: Task 5 `short-gate.json.real_yolo_gate == "passed"`.
- Produces: full analysis/selection/render/clips/probe and a browser checklist.

- [ ] **Step 1: Run full remote validation**

Run: `bash scripts/mingfan/validate_remote.sh full`

Expected: analyze exit 0, more than one bounded rally, at least one selected rally, render exit 0, final probe exit 0, and valid 1280×720/H.264/yuv420p/AAC outputs when source audio exists.

- [ ] **Step 2: Read back structured results**

Copy only JSON reports, logs, final highlight, and probe output into `results/mingfan-real-yolo/full/`. Confirm report digest matches the installed model digest; cache hit is permitted only for identical source/model/config.

- [ ] **Step 3: Bind remote services to loopback and tunnel**

```bash
ssh -N -J jump@203.0.113.10 -p 22022 \
  -L 18080:127.0.0.1:8000 -L 15173:127.0.0.1:5173 badminton@::1
```

Do not open public listeners or firewall rules.

- [ ] **Step 4: Complete the real browser workflow**

At `http://127.0.0.1:15173`, verify upload, ROI, model badge, analysis, refresh, target-player click and letterbox mapping, mode switch, review-required recovery, weight reanalysis, boundary review, render, playback, downloads, and bounded “重新检查状态” recovery. Record every item passed/failed/not-run.

- [ ] **Step 5: Preserve evidence boundaries**

Update the validation document with Code, Real-YOLO, Sample, Browser, and Cloud/public-product gates. Recall, boundary error, idle ratio, top-10 acceptance, doubles parity and real-user validation remain `not_evaluated` without matching evidence.

- [ ] **Step 6: Commit measured full/browser evidence**

```bash
git add docs/validation/2026-08-14-mingfan-real-yolo.md
git commit -m "test: validate remote yolo highlight workflow"
```

---

### Task 7: Independent review and fresh verification

**Files:**
- Modify only files required by one permitted final-review fix wave, if any.

**Interfaces:**
- Reviews the design, this plan, Tasks 1-6, and measured evidence.

- [ ] **Step 1: Request independent whole-change review**

Review `22c668a..HEAD` for path safety, digest correctness, fail-closed behavior, fallback compatibility, cache/report identity, UI truthfulness, remote containment, and evidence boundaries. Static review does not substitute for remote evidence.

- [ ] **Step 2: Apply at most one fix wave and one scoped re-review**

Use TDD for confirmed Critical/Important findings. Park only non-load-bearing residuals with explicit rulings; stop on a load-bearing residual.

- [ ] **Step 3: Run fresh local gates**

```bash
uv run ruff check .
uv run pytest -q
cd web && npm test -- --run --reporter=dot
npm run build
cd ..
bash -n scripts/mingfan/*.sh
git diff --check
git status --short --branch
```

Expected: every command exits 0 and the tracked worktree is clean.

- [ ] **Step 4: Recheck the remote boundary**

Confirm no job remains running, no public listener opened, only approved directories/files were created, no public JSON exposes model/video paths, and no credentials were printed or committed.

- [ ] **Step 5: Finish without automatic merge**

Use `superpowers:finishing-a-development-branch` and present: local merge to `main`, push/create PR, or keep branch. Report all gates separately.

## Plan Self-Review

- Spec coverage: digest, strict YOLO, legacy fallback, Web truthfulness, remote isolation/resource limits, short/full/browser gates and evidence boundaries map to Tasks 1-7.
- Placeholder scan: no incomplete instructions remain.
- Type consistency: `ResolvedPersonDetector` is defined in Task 1, consumed and serialized by Task 2, then typed by Task 3.
- Scope: ROCm, public cloud, multi-user upload, shuttle training, doubles parity and accuracy claims remain excluded.
- Safety: no sudo, no public ports, allow-listed transfer, and short-gate enforcement before full run.
