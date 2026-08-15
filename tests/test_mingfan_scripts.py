from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import stat
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts" / "mingfan"


def _write_executable(path: Path, content: str) -> None:
    path.write_text(content, encoding="utf-8")
    path.chmod(0o755)


def _write_flock_stub(bin_dir: Path) -> None:
    _write_executable(bin_dir / "flock", "#!/usr/bin/env bash\nexit 0\n")


def _install_identity_tool(remote_project: Path) -> None:
    target = remote_project / "scripts" / "mingfan" / "remote_identity.py"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes((SCRIPTS / "remote_identity.py").read_bytes())
    target.chmod(0o700)


def _load_identity_module(name: str) -> object:
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / "remote_identity.py")
    assert spec is not None and spec.loader is not None
    identity = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(identity)
    return identity


def _quality_gate_fixture(
    tmp_path: Path, *, whole_window: bool
) -> dict[str, object]:
    identity = _load_identity_module(f"mingfan_remote_identity_{tmp_path.name}")
    data_root = tmp_path / "data"
    input_root = data_root / "input"
    validation_root = data_root / "validation"
    storage = data_root / "short"
    project = tmp_path / "project"
    model_root = tmp_path / "models"
    for directory in (input_root, validation_root, storage, project, model_root):
        directory.mkdir(parents=True, exist_ok=True)
    (project / "README.md").write_text("fixture project\n", encoding="utf-8")
    source = input_root / "source.mp4"
    short_video = input_root / "source-short-60s.mp4"
    model = model_root / "yolo11n.pt"
    source.write_bytes(b"original-source")
    short_video.write_bytes(b"short-source-window")
    model.write_bytes(b"controlled-yolo-model")

    job_id = "1" * 32
    relative_root = Path("analysis/revisions/0000000001")
    artifact_root = storage / "jobs" / job_id / relative_root
    artifact_root.mkdir(parents=True)
    artifacts = {
        "analysis": str(relative_root / "result.json"),
        "rallies": str(relative_root / "rallies.json"),
        "features": str(relative_root / "features.jsonl"),
        "selection": str(relative_root / "selection.json"),
        "edl": str(relative_root / "edl.json"),
        "report": str(relative_root / "report.json"),
    }
    if whole_window:
        rallies = [
            {
                "rally_id": "rally-0001",
                "start": 0.0,
                "end": 60.0,
                "hit_times": [1.0, 20.0, 59.0],
                "confidence": 0.8,
                "reasons": [],
                "revision": 0,
            }
        ]
        selection = {
            "selection_id": "duration-empty",
            "rally_ids": [],
            "reasons": ["no complete rally fits"],
            "total_duration_s": 0.0,
            "total_score": 0.0,
            "type_diversity": 0,
        }
    else:
        rallies = [
            {
                "rally_id": "rally-0001",
                "start": 1.0,
                "end": 20.0,
                "hit_times": [2.0, 19.0],
                "confidence": 0.8,
                "reasons": [],
                "revision": 0,
            },
            {
                "rally_id": "rally-0002",
                "start": 30.0,
                "end": 50.0,
                "hit_times": [31.0, 49.0],
                "confidence": 0.8,
                "reasons": [],
                "revision": 0,
            },
        ]
        selection = {
            "selection_id": "duration-one",
            "rally_ids": ["rally-0001"],
            "reasons": ["complete rally selected"],
            "total_duration_s": 19.0,
            "total_score": 0.8,
            "type_diversity": 0,
        }

    model_digest = "sha256:" + hashlib.sha256(model.read_bytes()).hexdigest()
    detector = {
        "provider": "ultralytics",
        "model": "yolo11n.pt",
        "device": "cpu",
        "digest": model_digest,
    }
    analysis = {
        "complete": True,
        "job_id": job_id,
        "models": {"person_detector": {**detector, "available": True}},
        "warnings": [],
        "participant_tracks": [
            {
                "source": "yolo_person",
                "observations": [
                    {"source": "yolo_person"},
                    {"source": "yolo_person"},
                ],
            }
        ],
        "rallies": rallies,
        "selection": selection,
    }
    config = {
        "roi": [0, 0, 960, 544],
        "person_detector": {
            "provider": "ultralytics",
            "model": "yolo11n.pt",
            "device": "cpu",
        },
    }
    weights = {
        "multishot": 0.25,
        "smash": 0.2,
        "movement": 0.15,
        "shuttle_speed": 0.2,
        "transition": 0.15,
        "placement": 0.05,
    }
    report = {
        "complete": True,
        "job_id": job_id,
        "task": {"job_id": job_id},
        "source": {
            "identity": {
                "algorithm": "sha256",
                "digest": hashlib.sha256(short_video.read_bytes()).hexdigest(),
            },
            "media": {"duration_s": 60.0, "frame_rate": 30.0},
        },
        "effective_config": {"analysis": config},
        "selection_parameters": {"target_duration_s": 30, "weights": weights},
        "selected_rally_count": len(selection["rally_ids"]),
        "models": {
            "available": {
                "person_detector": {"identity": detector, "digest": model_digest}
            }
        },
        "warnings": [],
        "artifacts": artifacts,
    }
    artifact_paths = {
        name: artifact_root / Path(relative).name for name, relative in artifacts.items()
    }
    artifact_paths["analysis"].write_text(json.dumps(analysis), encoding="utf-8")
    artifact_paths["rallies"].write_text(
        json.dumps({"rallies": rallies}), encoding="utf-8"
    )
    artifact_paths["features"].write_text("{}\n", encoding="utf-8")
    artifact_paths["selection"].write_text(json.dumps(selection), encoding="utf-8")
    artifact_paths["edl"].write_text("{}", encoding="utf-8")
    artifact_paths["report"].write_text(json.dumps(report), encoding="utf-8")
    raw = validation_root / "analyze.json"
    raw.write_text(
        json.dumps({"job_id": job_id, "artifacts": artifacts, "warnings": []}),
        encoding="utf-8",
    )
    config_text = json.dumps(config, separators=(",", ":"), sort_keys=True)
    weights_text = json.dumps(weights, separators=(",", ":"), sort_keys=True)
    contract_digest = "sha256:" + hashlib.sha256(
        (
            config_text
            + "\0"
            + weights_text
            + "\0short=30\0full=60"
        ).encode()
    ).hexdigest()
    gate = validation_root / "short-gate.json"
    human_review = validation_root / "short-human-review.json"
    arguments = SimpleNamespace(
        raw=str(raw),
        gate=str(gate),
        storage=str(storage),
        data_root=str(data_root),
        model_root=str(model_root),
        project=str(project),
        source=str(source),
        short_video=str(short_video),
        model=str(model),
        human_review=str(human_review),
        config=config_text,
        weights=weights_text,
    )
    return {
        "identity": identity,
        "arguments": arguments,
        "gate": gate,
        "human_review": human_review,
        "artifact_paths": artifact_paths,
        "job_id": job_id,
        "source": source,
        "short_video": short_video,
        "model": model,
        "project": project,
        "config": config,
        "weights": weights,
        "contract_digest": contract_digest,
    }


def _bound_human_review(fixture: dict[str, object]) -> dict[str, object]:
    artifact_paths = fixture["artifact_paths"]
    assert isinstance(artifact_paths, dict)
    artifacts = {
        name: "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
        for name, path in artifact_paths.items()
    }
    identity = fixture["identity"]
    project = fixture["project"]
    assert isinstance(project, Path)
    source = fixture["source"]
    short_video = fixture["short_video"]
    model = fixture["model"]
    assert isinstance(source, Path)
    assert isinstance(short_video, Path)
    assert isinstance(model, Path)
    return {
        "schema": "mingfan-short-quality-human-review",
        "version": 1,
        "decision": "continuous_play_confirmed",
        "reviewer": "reviewer-01",
        "reviewed_at": "2026-08-15T00:00:00Z",
        "explanation": (
            "The complete short window was viewed and shows uninterrupted live play."
        ),
        "job_id": fixture["job_id"],
        "original_source_sha256": "sha256:"
        + hashlib.sha256(source.read_bytes()).hexdigest(),
        "short_source_sha256": "sha256:"
        + hashlib.sha256(short_video.read_bytes()).hexdigest(),
        "short_window": {"start_s": 0.0, "duration_s": 60.0},
        "project_revision": identity.project_revision(project)[0],
        "model_sha256": "sha256:" + hashlib.sha256(model.read_bytes()).hexdigest(),
        "contract_sha256": fixture["contract_digest"],
        "config": fixture["config"],
        "weights": fixture["weights"],
        "artifact_sha256": artifacts,
    }


def _publication_rollback_fixture(tmp_path: Path) -> dict[str, object]:
    identity = _load_identity_module(f"mingfan_remote_identity_rollback_{tmp_path.name}")
    project = tmp_path / "project"
    data = tmp_path / "data"
    input_root = data / "input"
    staging_parent = project / ".incoming" / ("a" * 32)
    staging_project = staging_parent / "project"
    staging_data = data / ".incoming" / ("a" * 32)
    staging_project.mkdir(parents=True)
    staging_data.mkdir(parents=True)
    input_root.mkdir(parents=True)
    (project / "README.md").write_text("old project\n")
    (input_root / "source.mp4").write_bytes(b"old-source")
    (input_root / "reference.mp4").write_bytes(b"old-reference")
    (staging_project / "README.md").write_text("new project\n")
    (staging_data / "source.mp4").write_bytes(b"new-source")
    (staging_data / "reference.mp4").write_bytes(b"new-reference")
    arguments = SimpleNamespace(
        staging_project=str(staging_project),
        staging_data=str(staging_data),
        project=str(project),
        data=str(data),
        revision=identity.project_revision(staging_project)[0],
        source_size=len(b"new-source"),
        source_digest="sha256:" + hashlib.sha256(b"new-source").hexdigest(),
        reference_size=len(b"new-reference"),
        reference_digest="sha256:"
        + hashlib.sha256(b"new-reference").hexdigest(),
    )
    return {
        "identity": identity,
        "arguments": arguments,
        "project": project,
        "data": data,
        "input_root": input_root,
        "staging_parent": staging_parent,
        "staging_data": staging_data,
        "staging_project": staging_project,
        "project_backup": project / f".publish-backup-{'a' * 32}",
        "data_backup": data / f".publish-backup-{'a' * 32}",
    }


def _validation_harness(tmp_path: Path) -> tuple[dict[str, str], dict[str, Path]]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    remote_data = tmp_path / "remote-data"
    remote_project = tmp_path / "remote-project"
    remote_model = tmp_path / "remote-model"
    (remote_data / "input").mkdir(parents=True)
    remote_model.mkdir()
    remote_project.mkdir()
    _install_identity_tool(remote_project)
    (remote_data / "input" / "source.mp4").write_bytes(b"approved-original-source")
    (remote_model / "yolo11n.pt").write_bytes(b"controlled-model-bytes")
    stdin_log = tmp_path / "remote.sh"
    event_log = tmp_path / "events.log"
    call_log = tmp_path / "calls.jsonl"
    _write_executable(
        bin_dir / "ssh",
        """#!/usr/bin/env bash
cat > "$STDIN_LOG"
sed \
  -e "s#/home/badminton/data/badminton-highlight-editor#$REMOTE_DATA#g" \
  -e "s#/home/badminton/projects/badminton-highlight-editor-v1#$REMOTE_PROJECT#g" \
  -e "s#/home/badminton/.cache/badminton-highlight-editor/models#$REMOTE_MODEL#g" \
  -e "s#/home/badminton/.local/bin/uv#$FAKE_UV#g" \
  "$STDIN_LOG" | bash -s -- "${@: -1}"
""",
    )
    _write_executable(
        bin_dir / "flock",
        "#!/usr/bin/env bash\nprintf 'lock\\n' >> \"$EVENT_LOG\"\nexit 0\n",
    )
    _write_executable(bin_dir / "nice", '#!/usr/bin/env bash\nshift 2\nexec "$@"\n')
    _write_executable(bin_dir / "taskset", '#!/usr/bin/env bash\nshift 2\nexec "$@"\n')
    _write_executable(
        bin_dir / "ffmpeg",
        """#!/usr/bin/env bash
printf 'ffmpeg\n' >> "$EVENT_LOG"
input=""
previous=""
for argument in "$@"; do
  if [[ "$previous" == "-i" ]]; then input="$argument"; fi
  previous="$argument"
done
cp "$input" "${@: -1}"
""",
    )
    _write_executable(
        bin_dir / "uv",
        f"""#!{sys.executable}
import hashlib
import json
import os
import pathlib
import sys

args = sys.argv[1:]
command = args[2]
with open(os.environ["EVENT_LOG"], "a") as stream:
    stream.write(command + "\\n")
with open(os.environ["CALL_LOG"], "a") as stream:
    stream.write(json.dumps({{"args": args, "env": {{key: os.environ.get(key) for key in (
        "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
        "BADMINTON_MODEL_ROOT", "UV_PROJECT_ENVIRONMENT",
    )}}}}) + "\\n")
failure = os.environ.get("FAIL_COMMAND")
if failure == command:
    raise SystemExit(int(os.environ["FAIL_EXIT"]))
if command == "render":
    print(json.dumps({{"status": "succeeded"}}))
    raise SystemExit(0)
if command != "analyze":
    raise SystemExit(2)
storage = pathlib.Path(args[args.index("--storage-root") + 1])
target = int(args[args.index("--target-seconds") + 1])
config = json.loads(args[args.index("--config") + 1])
weights = json.loads(args[args.index("--weights") + 1])
source = pathlib.Path(args[3])
job_id = ("1" if target == 30 else "2") * 32
relative_root = pathlib.Path("analysis/revisions/0000000001")
artifact_root = storage / "jobs" / job_id / relative_root
artifact_root.mkdir(parents=True)
artifacts = {{
    "analysis": str(relative_root / "result.json"),
    "rallies": str(relative_root / "rallies.json"),
    "features": str(relative_root / "features.jsonl"),
    "selection": str(relative_root / "selection.json"),
    "edl": str(relative_root / "edl.json"),
    "report": str(relative_root / "report.json"),
}}
model_digest = "sha256:" + hashlib.sha256(
    pathlib.Path(os.environ["BADMINTON_MODEL_ROOT"], "yolo11n.pt").read_bytes()
).hexdigest()
detector = {{
    "provider": "ultralytics", "model": "yolo11n.pt", "device": "cpu",
    "digest": model_digest,
}}
rallies = [
    {{"rally_id": "rally-0001", "start": 1.0, "end": 20.0,
      "hit_times": [2.0, 19.0], "confidence": 0.8, "reasons": [], "revision": 0}},
    {{"rally_id": "rally-0002", "start": 30.0, "end": 50.0,
      "hit_times": [31.0, 49.0], "confidence": 0.8, "reasons": [], "revision": 0}},
]
selection = {{
    "selection_id": "duration-one", "rally_ids": ["rally-0001"],
    "reasons": ["complete rally selected"], "total_duration_s": 19.0,
    "total_score": 0.8, "type_diversity": 0,
}}
analysis = {{
    "complete": True, "job_id": job_id,
    "models": {{"person_detector": {{**detector, "available": True}}}},
    "warnings": [],
    "participant_tracks": [{{
        "source": os.environ.get("TRACK_SOURCE", "yolo_person"),
        "observations": [
            {{"source": os.environ.get("OBSERVATION_SOURCE", "yolo_person")}},
            {{"source": os.environ.get("OBSERVATION_SOURCE", "yolo_person")}},
        ],
    }}],
    "rallies": rallies,
    "selection": selection,
}}
source_digest = hashlib.sha256(source.read_bytes()).hexdigest()
report = {{
    "complete": True, "job_id": job_id, "task": {{"job_id": job_id}},
    "source": {{
        "identity": {{"algorithm": "sha256", "digest": source_digest}},
        "media": {{"duration_s": 60.0, "frame_rate": 30.0}},
    }},
    "effective_config": {{"analysis": config}},
    "selection_parameters": {{"target_duration_s": target, "weights": weights}},
    "models": {{"available": {{"person_detector": {{
        "identity": detector, "digest": model_digest,
    }}}}}},
    "selected_rally_count": 1,
    "warnings": [], "artifacts": artifacts,
}}
(artifact_root / "result.json").write_text(json.dumps(analysis))
(artifact_root / "report.json").write_text(json.dumps(report))
(artifact_root / "rallies.json").write_text(json.dumps({{"rallies": rallies}}))
(artifact_root / "selection.json").write_text(json.dumps(selection))
(artifact_root / "edl.json").write_text("{{}}")
(artifact_root / "features.jsonl").write_text("{{}}\\n")
print(json.dumps({{"job_id": job_id, "artifacts": artifacts, "warnings": []}}))
""",
    )
    env = {
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "REMOTE_DATA": str(remote_data),
        "REMOTE_PROJECT": str(remote_project),
        "REMOTE_MODEL": str(remote_model),
        "FAKE_UV": str(bin_dir / "uv"),
        "STDIN_LOG": str(stdin_log),
        "EVENT_LOG": str(event_log),
        "CALL_LOG": str(call_log),
    }
    paths = {
        "data": remote_data,
        "project": remote_project,
        "model": remote_model,
        "events": event_log,
        "calls": call_log,
    }
    return env, paths


def _setup_model_harness(
    tmp_path: Path, *, failure: str = "", replace_after_acquire: bool = False
) -> tuple[dict[str, str], dict[str, Path]]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake_modules = tmp_path / "fake-modules"
    ultralytics = fake_modules / "ultralytics"
    ultralytics.mkdir(parents=True)
    model_bytes = b"controlled-yolo-model-bytes"
    model_source = tmp_path / "model-source.bin"
    model_source.write_bytes(model_bytes)
    replacement_source = tmp_path / "replacement-source.bin"
    replacement_source.write_bytes(b"same-path-replacement-model-bytes")
    uv_log = tmp_path / "uv.json"
    model_log = tmp_path / "model.jsonl"
    stdin_log = tmp_path / "remote.sh"
    remote_data = tmp_path / "remote-data"
    remote_project = tmp_path / "remote-project"
    remote_model = tmp_path / "remote-model"
    (fake_modules / "numpy.py").write_text(
        "uint8 = 'uint8'\n"
        "def zeros(shape, dtype=None):\n"
        "    return {'shape': list(shape), 'dtype': dtype}\n"
    )
    (fake_modules / "torch.py").write_text(
        "__version__ = 'stub-torch'\n"
        "def set_num_threads(value):\n"
        "    assert value == 8\n"
    )
    (ultralytics / "__init__.py").write_text(
        """import hashlib
import json
import os
from pathlib import Path

__version__ = "stub-ultralytics"

def _record(payload):
    with open(os.environ["MODEL_LOG"], "a") as stream:
        stream.write(json.dumps(payload, sort_keys=True) + "\\n")

class YOLO:
    def __init__(self, name):
        _record({
            "stage": "acquire", "name": name, "cwd": os.getcwd(),
            "nice": os.environ.get("NICE_WRAPPED"),
            "taskset": os.environ.get("TASKSET_WRAPPED"),
            "threads": [os.environ.get(key) for key in (
                "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"
            )],
        })
        if os.environ.get("MODEL_FAILURE") == "acquire":
            raise SystemExit(29)
        path = Path(name)
        if not path.exists():
            path.write_bytes(Path(os.environ["MODEL_SOURCE"]).read_bytes())
        self.loaded_digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if os.environ.get("MODEL_REPLACE_AFTER_ACQUIRE") == "1" and name == "yolo11n.pt":
            path.write_bytes(Path(os.environ["REPLACEMENT_SOURCE"]).read_bytes())

    def predict(self, *, source, device, verbose, save):
        _record({
            "stage": "predict", "shape": source["shape"], "device": device,
            "verbose": verbose, "save": save,
            "loaded_digest": self.loaded_digest,
            "nice": os.environ.get("NICE_WRAPPED"),
            "taskset": os.environ.get("TASKSET_WRAPPED"),
        })
        if os.environ.get("MODEL_FAILURE") == "predict":
            raise SystemExit(31)
        return []
"""
    )
    _write_flock_stub(bin_dir)
    _write_executable(
        bin_dir / "nice",
        '#!/usr/bin/env bash\nshift 2\nexport NICE_WRAPPED=1\nexec "$@"\n',
    )
    _write_executable(
        bin_dir / "taskset",
        '#!/usr/bin/env bash\nshift 2\nexport TASKSET_WRAPPED=0-7\nexec "$@"\n',
    )
    _write_executable(
        bin_dir / "ssh",
        """#!/usr/bin/env bash
cat > "$STDIN_LOG"
sed \
  -e "s#/home/badminton/data/badminton-highlight-editor#$REMOTE_DATA#g" \
  -e "s#/home/badminton/projects/badminton-highlight-editor-v1#$REMOTE_PROJECT#g" \
  -e "s#/home/badminton/.cache/badminton-highlight-editor/models#$REMOTE_MODEL#g" \
  -e "s#/home/badminton/.local/bin/uv#$FAKE_UV#g" \
  "$STDIN_LOG" | bash -s
""",
    )
    _write_executable(
        bin_dir / "uv",
        f"""#!{sys.executable}
import json
import os
import pathlib
import sys

pathlib.Path(os.environ["UV_LOG"]).write_text(json.dumps({{
    "argv": sys.argv[1:],
    "env": {{key: os.environ.get(key) for key in (
        "NICE_WRAPPED", "TASKSET_WRAPPED", "OMP_NUM_THREADS",
        "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "UV_PROJECT_ENVIRONMENT",
    )}},
}}))
python = pathlib.Path(os.environ["UV_PROJECT_ENVIRONMENT"]) / "bin" / "python"
python.parent.mkdir(parents=True, exist_ok=True)
python.write_text({("#!" + sys.executable + chr(10) + "import os, sys" + chr(10) + "os.execv(" + repr(sys.executable) + ", [" + repr(sys.executable) + ", *sys.argv[1:]])" + chr(10))!r})
python.chmod(0o700)
""",
    )
    env = {
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "PYTHONPATH": os.pathsep.join((str(fake_modules), str(ROOT / "src"))),
        "REMOTE_DATA": str(remote_data),
        "REMOTE_PROJECT": str(remote_project),
        "REMOTE_MODEL": str(remote_model),
        "FAKE_UV": str(bin_dir / "uv"),
        "STDIN_LOG": str(stdin_log),
        "UV_LOG": str(uv_log),
        "MODEL_LOG": str(model_log),
        "MODEL_SOURCE": str(model_source),
        "REPLACEMENT_SOURCE": str(replacement_source),
        "MODEL_REPLACE_AFTER_ACQUIRE": "1" if replace_after_acquire else "0",
        "MODEL_FAILURE": failure,
    }
    return env, {
        "data": remote_data,
        "project": remote_project,
        "model": remote_model,
        "uv_log": uv_log,
        "model_log": model_log,
        "model_source": model_source,
        "replacement_source": replacement_source,
    }


def _sync_wrapper_harness(
    tmp_path: Path, *, scenario: str
) -> tuple[dict[str, str], dict[str, Path]]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    remote_project = tmp_path / "remote-project"
    remote_data = tmp_path / "remote-data"
    remote_model = tmp_path / "remote-model"
    source = tmp_path / "source.mp4"
    reference = tmp_path / "reference.mp4"
    source.write_bytes(b"private-source")
    reference.write_bytes(b"private-reference")
    ssh_count = tmp_path / "ssh-count"
    rsync_count = tmp_path / "rsync-count"
    flock_count = tmp_path / "flock-count"
    _write_executable(
        bin_dir / "flock",
        """#!/usr/bin/env bash
call=1
if [[ -f "$FLOCK_COUNT" ]]; then call=$(( $(<"$FLOCK_COUNT") + 1 )); fi
printf '%s' "$call" > "$FLOCK_COUNT"
if [[ "$SYNC_SCENARIO" == "lock_contention" ]]; then exit 1; fi
exit 0
""",
    )
    _write_executable(
        bin_dir / "ssh",
        f"""#!{sys.executable}
import os
import pathlib
import subprocess
import sys

counter = pathlib.Path(os.environ["SSH_COUNT"])
call = int(counter.read_text()) + 1 if counter.exists() else 1
counter.write_text(str(call))
payload = sys.stdin.read()
scenario = os.environ["SYNC_SCENARIO"]
if scenario == "cleanup_ssh" and call == 3:
    raise SystemExit(99)
if scenario == "publication_ssh" and call == 3:
    raise SystemExit(44)
if scenario == "publication_rollback_incomplete" and call == 3:
    print(
        f"rollback failed near private path {{os.environ['REMOTE_DATA']}}/input/source.mp4",
        file=sys.stderr,
    )
    raise SystemExit(6)
for old, new in (
    ("/home/badminton/projects/badminton-highlight-editor-v1", os.environ["REMOTE_PROJECT"]),
    ("/home/badminton/data/badminton-highlight-editor", os.environ["REMOTE_DATA"]),
    ("/home/badminton/.cache/badminton-highlight-editor/models", os.environ["REMOTE_MODEL"]),
):
    payload = payload.replace(old, new)
completed = subprocess.run(["bash", "-s"], input=payload, text=True, env=os.environ)
if scenario == "concurrent_replacement" and call == 2 and completed.returncode == 0:
    live = pathlib.Path(os.environ["REMOTE_DATA"]) / "input" / "source.mp4"
    live.write_bytes(b"concurrent-replacement")
if scenario == "initial_staging_ssh" and call == 1:
    raise SystemExit(43)
raise SystemExit(completed.returncode)
""",
    )
    _write_executable(
        bin_dir / "rsync",
        f"""#!{sys.executable}
import os
import pathlib
import shutil
import sys

counter = pathlib.Path(os.environ["RSYNC_COUNT"])
call = int(counter.read_text()) + 1 if counter.exists() else 1
counter.write_text(str(call))
scenario = os.environ["SYNC_SCENARIO"]
if scenario == "project_rsync" and call == 1:
    raise SystemExit(40)
if scenario in {{"source_rsync", "cleanup_ssh"}} and call == 2:
    raise SystemExit(42)
args = sys.argv[1:]
source = pathlib.Path(args[-2])
remote = args[-1].split(":", 1)[1]
for old, new in (
    ("/home/badminton/projects/badminton-highlight-editor-v1", os.environ["REMOTE_PROJECT"]),
    ("/home/badminton/data/badminton-highlight-editor", os.environ["REMOTE_DATA"]),
):
    if remote.startswith(old):
        remote = new + remote[len(old):]
destination = pathlib.Path(remote)
files_from = next((value.split("=", 1)[1] for value in args if value.startswith("--files-from=")), None)
if files_from:
    destination.mkdir(parents=True, exist_ok=True)
    for raw in pathlib.Path(files_from).read_bytes().split(b"\\0"):
        if raw:
            relative = pathlib.Path(raw.decode())
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source / relative, target)
else:
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
""",
    )
    env = {
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "REMOTE_DATA": str(remote_data),
        "REMOTE_PROJECT": str(remote_project),
        "REMOTE_MODEL": str(remote_model),
        "SSH_COUNT": str(ssh_count),
        "RSYNC_COUNT": str(rsync_count),
        "FLOCK_COUNT": str(flock_count),
        "SYNC_SCENARIO": scenario,
    }
    return env, {
        "project": remote_project,
        "data": remote_data,
        "model": remote_model,
        "source": source,
        "reference": reference,
        "ssh_count": ssh_count,
        "rsync_count": rsync_count,
        "flock_count": flock_count,
    }


def _run(
    script: str,
    *arguments: str,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    process_env = os.environ.copy()
    if env:
        process_env.update(env)
    return subprocess.run(
        ["bash", str(SCRIPTS / script), *arguments],
        cwd=ROOT,
        env=process_env,
        text=True,
        capture_output=True,
        check=False,
    )


def _read_nul_calls(path: Path) -> list[list[str]]:
    fields = path.read_bytes().split(b"\0")
    calls: list[list[str]] = []
    current: list[str] = []
    for field in fields:
        if not field:
            if current:
                calls.append(current)
                current = []
            continue
        current.append(field.decode())
    return calls


def test_sync_rejects_non_regular_media_before_any_remote_call(tmp_path: Path) -> None:
    """Catch a missing local preflight that could sync a directory or named pipe."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    marker = tmp_path / "called"
    for command in ("ssh", "rsync"):
        _write_executable(
            bin_dir / command,
            f"#!/usr/bin/env bash\ntouch {marker!s}\nexit 99\n",
        )
    valid = tmp_path / "reference video.mp4"
    valid.write_bytes(b"reference")

    completed = _run(
        "sync_remote.sh",
        str(tmp_path),
        str(valid),
        env={"PATH": f"{bin_dir}:{os.environ['PATH']}"},
    )

    assert completed.returncode == 2
    assert completed.stdout == ""
    assert not marker.exists()
    assert str(tmp_path) not in completed.stderr


def test_sync_uses_exact_route_allowlist_and_two_quoted_media(tmp_path: Path) -> None:
    """Catch route drift, broad project sync, or word-splitting of caller media."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    ssh_log = tmp_path / "ssh.calls"
    rsync_log = tmp_path / "rsync.calls"
    _write_executable(
        bin_dir / "ssh",
        """#!/usr/bin/env bash
printf '%s\\0' "$@" >> "$SSH_LOG"
printf '\\0' >> "$SSH_LOG"
call=1
if [[ -f "$SSH_TEST_COUNT" ]]; then call=$(( $(<"$SSH_TEST_COUNT") + 1 )); fi
printf '%s' "$call" > "$SSH_TEST_COUNT"
if (( call == 2 )); then exit 3; fi
""",
    )
    _write_executable(
        bin_dir / "rsync",
        """#!/usr/bin/env bash
printf '%s\\0' "$@" >> "$RSYNC_LOG"
printf '\\0' >> "$RSYNC_LOG"
""",
    )
    source = tmp_path / "source clip [approved].mp4"
    reference = tmp_path / "reference clip approved.mp4"
    source.write_bytes(b"source")
    reference.write_bytes(b"reference")
    path = f"{bin_dir}:{os.environ['PATH']}"

    completed = _run(
        "sync_remote.sh",
        str(source),
        str(reference),
        env={
            "PATH": path,
            "SSH_LOG": str(ssh_log),
            "RSYNC_LOG": str(rsync_log),
            "SSH_TEST_COUNT": str(tmp_path / "ssh-count"),
        },
    )
    assert completed.returncode == 0, completed.stderr

    ssh_calls = _read_nul_calls(ssh_log)
    assert len(ssh_calls) == 3
    for call in ssh_calls:
        assert call == [
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=15",
            "-J",
            "jump@203.0.113.10",
            "-p",
            "22022",
            "badminton@::1",
            "bash -s",
        ]

    calls = _read_nul_calls(rsync_log)
    assert len(calls) == 3
    project_call, source_call, reference_call = calls
    assert "--from0" in project_call
    assert any(value.startswith("--files-from=") for value in project_call)
    for excluded in (
        ".git",
        ".env",
        "storage",
        "results",
        ".superpowers",
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        ".venv",
        "node_modules",
        "dist",
        "cache",
        "caches",
        "weights",
        "private",
        "generated",
    ):
        assert f"--exclude={excluded}" in project_call
    assert "/.incoming/" in project_call[-1]
    assert project_call[-1].endswith("/project/")
    assert source_call[-2] == str(source)
    assert "/.incoming/" in source_call[-1]
    assert source_call[-1].endswith("/source.mp4")
    assert reference_call[-2] == str(reference)
    assert "/.incoming/" in reference_call[-1]
    assert reference_call[-1].endswith("/reference.mp4")


def test_sync_runs_with_macos_openrsync(tmp_path: Path) -> None:
    """Catch GNU-only options or IPv6 syntax that macOS openrsync rejects."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    _write_executable(
        bin_dir / "ssh",
        """#!/usr/bin/env bash
call=1
if [[ -f "$SSH_TEST_COUNT" ]]; then call=$(( $(<"$SSH_TEST_COUNT") + 1 )); fi
printf '%s' "$call" > "$SSH_TEST_COUNT"
if (( call == 2 )); then exit 3; fi
exit 0
""",
    )
    _write_executable(
        bin_dir / "rsync",
        """#!/usr/bin/env bash
for argument in "$@"; do
  if [[ "$argument" == "--protect-args" ]]; then
    exit 1
  fi
  if [[ "$argument" == "--chmod=F600" ]]; then
    exit 1
  fi
done
if [[ "${@: -1}" == *"@[::1]:"* ]]; then
  exit 255
fi
if [[ "${@: -1}" != badminton@mingfan-rsync-host:* ]]; then
  exit 255
fi
if [[ " $* " != *" --rsh=ssh -o BatchMode=yes -o ConnectTimeout=15 -o HostName=::1 -J jump@203.0.113.10 -p 22022 "* ]]; then
  exit 255
fi
if [[ "${@: -2}" == *".mp4" && " $* " != *" --chmod=Fu=rw,Fgo= "* ]]; then
  exit 1
fi
exit 0
""",
    )
    source = tmp_path / "source clip [approved].mp4"
    reference = tmp_path / "reference clip approved.mp4"
    source.write_bytes(b"source")
    reference.write_bytes(b"reference")

    completed = _run(
        "sync_remote.sh",
        str(source),
        str(reference),
        env={
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "SSH_TEST_COUNT": str(tmp_path / "ssh-count"),
        },
    )

    assert completed.returncode == 0, completed.stderr


@pytest.mark.parametrize(
    ("payload_name", "payload"),
    [
        ("payload.MKV", b"media"),
        ("payload.PT", b"model"),
        ("payload.gguf", b"model"),
        ("payload.H5", b"model"),
        ("payload.keras", b"model"),
        ("payload.tflite", b"model"),
        ("payload.pb", b"model"),
        ("payload.engine", b"model"),
        ("payload.weights", b"model"),
        ("payload.mpeg", b"media"),
        ("payload.MPG", b"media"),
        ("payload.wmv", b"media"),
        ("payload.flv", b"media"),
        ("binary-disguised-as-text.md", b"text-prefix\x00\xffbinary"),
    ],
)
def test_sync_rejects_forbidden_project_payload_before_network(
    tmp_path: Path, payload_name: str, payload: bytes
) -> None:
    """Catch an open-ended suffix filter admitting renamed or new binary payloads."""
    forbidden = ROOT / "docs" / f"_mingfan_contract_{payload_name}"
    forbidden.write_bytes(payload)
    try:
        bin_dir = tmp_path / "bin"
        bin_dir.mkdir()
        marker = tmp_path / "external-called"
        for command in ("ssh", "rsync"):
            _write_executable(
                bin_dir / command,
                f"#!/usr/bin/env bash\ntouch {marker!s}\nexit 0\n",
            )
        source = tmp_path / "source.mp4"
        reference = tmp_path / "reference.mp4"
        source.write_bytes(b"source")
        reference.write_bytes(b"reference")

        completed = _run(
            "sync_remote.sh",
            str(source),
            str(reference),
            env={"PATH": f"{bin_dir}:{os.environ['PATH']}"},
        )

        assert completed.returncode == 2
        assert not marker.exists()
        assert forbidden.name not in completed.stderr
    finally:
        forbidden.unlink(missing_ok=True)


def test_sync_stages_then_publishes_project_and_two_media_under_lock(
    tmp_path: Path,
) -> None:
    """Catch staging that never safely publishes, or publication before the lock."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    remote_project = tmp_path / "remote-project"
    remote_data = tmp_path / "remote-data"
    remote_model = tmp_path / "remote-model"
    event_log = tmp_path / "events.log"
    stdin_log = tmp_path / "remote.sh"
    source = tmp_path / "source approved.mp4"
    reference = tmp_path / "reference approved.mp4"
    source.write_bytes(b"source-payload")
    reference.write_bytes(b"reference-payload")
    _write_executable(
        bin_dir / "flock",
        "#!/usr/bin/env bash\nprintf 'lock\\n' >> \"$EVENT_LOG\"\nexit 0\n",
    )
    _write_executable(
        bin_dir / "ssh",
        """#!/usr/bin/env bash
cat > "$STDIN_LOG"
printf 'ssh\n' >> "$EVENT_LOG"
sed \
  -e "s#/home/badminton/data/badminton-highlight-editor#$REMOTE_DATA#g" \
  -e "s#/home/badminton/projects/badminton-highlight-editor-v1#$REMOTE_PROJECT#g" \
  -e "s#/home/badminton/.cache/badminton-highlight-editor/models#$REMOTE_MODEL#g" \
  "$STDIN_LOG" | bash -s
""",
    )
    _write_executable(
        bin_dir / "rsync",
        f"""#!{sys.executable}
import os
import pathlib
import shutil
import sys

args = sys.argv[1:]
with open(os.environ["EVENT_LOG"], "a") as stream:
    stream.write("rsync\\n")
source = pathlib.Path(args[-2])
remote = args[-1].split(":" , 1)[1]
for old, new in (
    ("/home/badminton/projects/badminton-highlight-editor-v1", os.environ["REMOTE_PROJECT"]),
    ("/home/badminton/data/badminton-highlight-editor", os.environ["REMOTE_DATA"]),
):
    if remote.startswith(old):
        remote = new + remote[len(old):]
destination = pathlib.Path(remote)
files_from = next((item.split("=", 1)[1] for item in args if item.startswith("--files-from=")), None)
if files_from:
    destination.mkdir(parents=True, exist_ok=True)
    for raw in pathlib.Path(files_from).read_bytes().split(b"\\0"):
        if not raw:
            continue
        relative = pathlib.Path(raw.decode())
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source / relative, target)
else:
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
""",
    )
    env = {
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "REMOTE_DATA": str(remote_data),
        "REMOTE_PROJECT": str(remote_project),
        "REMOTE_MODEL": str(remote_model),
        "STDIN_LOG": str(stdin_log),
        "EVENT_LOG": str(event_log),
    }

    completed = _run("sync_remote.sh", str(source), str(reference), env=env)

    assert completed.returncode == 0, completed.stderr
    assert (remote_data / "input" / "source.mp4").read_bytes() == b"source-payload"
    assert (
        remote_data / "input" / "reference.mp4"
    ).read_bytes() == b"reference-payload"
    assert (remote_project / "scripts" / "mingfan" / "remote_identity.py").is_file()
    for path in (
        remote_project,
        remote_project / "scripts",
        remote_project / "scripts" / "mingfan",
        remote_data,
        remote_data / "input",
        remote_model,
    ):
        assert stat.S_IMODE(path.stat().st_mode) == 0o700
    for path in (
        remote_project / "scripts" / "mingfan" / "remote_identity.py",
        remote_data / "input" / "source.mp4",
        remote_data / "input" / "reference.mp4",
    ):
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert not list((remote_project / ".incoming").iterdir())
    assert not list((remote_data / ".incoming").iterdir())
    assert event_log.read_text().splitlines() == [
        "ssh",
        "rsync",
        "ssh",
        "lock",
        "rsync",
        "rsync",
        "ssh",
        "lock",
    ]


def test_sync_reuses_identical_live_media_without_media_rsync(tmp_path: Path) -> None:
    """Catch a reuse branch that still sends either identical private payload."""
    env, paths = _sync_wrapper_harness(tmp_path, scenario="identical_media")
    input_root = paths["data"] / "input"
    paths["project"].mkdir()
    input_root.mkdir(parents=True)
    (paths["project"] / "README.md").write_text("old-project\n")
    live_source = input_root / "source.mp4"
    live_reference = input_root / "reference.mp4"
    live_source.write_bytes(paths["source"].read_bytes())
    live_reference.write_bytes(paths["reference"].read_bytes())
    source_inode = live_source.stat().st_ino
    reference_inode = live_reference.stat().st_ino

    completed = _run(
        "sync_remote.sh", str(paths["source"]), str(paths["reference"]), env=env
    )

    assert completed.returncode == 0, completed.stderr
    assert int(paths["rsync_count"].read_text()) == 1
    assert int(paths["flock_count"].read_text()) == 2
    assert live_source.stat().st_ino == source_inode
    assert live_reference.stat().st_ino == reference_inode
    assert live_source.read_bytes() == b"private-source"
    assert live_reference.read_bytes() == b"private-reference"
    assert (paths["project"] / "README.md").read_text() != "old-project\n"


def test_sync_mismatched_live_media_still_transfers_exactly_two(
    tmp_path: Path,
) -> None:
    """Catch ordinary live mismatches being reused or only partly refreshed."""
    env, paths = _sync_wrapper_harness(tmp_path, scenario="mismatched_media")
    input_root = paths["data"] / "input"
    input_root.mkdir(parents=True)
    (input_root / "source.mp4").write_bytes(b"old-source")
    (input_root / "reference.mp4").write_bytes(b"old-reference")

    completed = _run(
        "sync_remote.sh", str(paths["source"]), str(paths["reference"]), env=env
    )

    assert completed.returncode == 0, completed.stderr
    assert int(paths["rsync_count"].read_text()) == 3
    assert int(paths["flock_count"].read_text()) == 2
    assert (input_root / "source.mp4").read_bytes() == b"private-source"
    assert (input_root / "reference.mp4").read_bytes() == b"private-reference"


def test_sync_rejects_concurrent_replacement_after_reuse_check(
    tmp_path: Path,
) -> None:
    """Catch publication trusting a reuse decision after its lock was released."""
    env, paths = _sync_wrapper_harness(tmp_path, scenario="concurrent_replacement")
    input_root = paths["data"] / "input"
    paths["project"].mkdir()
    input_root.mkdir(parents=True)
    (paths["project"] / "README.md").write_text("old-project\n")
    (input_root / "source.mp4").write_bytes(paths["source"].read_bytes())
    (input_root / "reference.mp4").write_bytes(paths["reference"].read_bytes())

    completed = _run(
        "sync_remote.sh", str(paths["source"]), str(paths["reference"]), env=env
    )

    assert completed.returncode == 2
    assert int(paths["rsync_count"].read_text()) == 1
    assert int(paths["flock_count"].read_text()) == 2
    assert (paths["project"] / "README.md").read_text() == "old-project\n"
    assert (input_root / "source.mp4").read_bytes() == b"concurrent-replacement"
    assert (input_root / "reference.mp4").read_bytes() == b"private-reference"


def test_sync_unsafe_live_media_fails_closed_before_media_rsync(
    tmp_path: Path,
) -> None:
    """Catch a live symlink being treated as an ordinary transferable mismatch."""
    env, paths = _sync_wrapper_harness(tmp_path, scenario="unsafe_live_media")
    input_root = paths["data"] / "input"
    input_root.mkdir(parents=True)
    escaped = tmp_path / "escaped-source"
    escaped.write_bytes(b"outside")
    os.symlink(escaped, input_root / "source.mp4")
    (input_root / "reference.mp4").write_bytes(b"old-reference")

    completed = _run(
        "sync_remote.sh", str(paths["source"]), str(paths["reference"]), env=env
    )

    assert completed.returncode == 2
    assert int(paths["rsync_count"].read_text()) == 1
    assert escaped.read_bytes() == b"outside"
    assert (input_root / "source.mp4").is_symlink()


@pytest.mark.parametrize(
    ("failure", "expected_exit"),
    [("reference_rsync", 41), ("lock_contention", 75)],
)
def test_sync_failure_removes_all_unique_remote_staging(
    tmp_path: Path, failure: str, expected_exit: int
) -> None:
    """Catch failed transfer or lock acquisition retaining staged private media."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    remote_project = tmp_path / "remote-project"
    remote_data = tmp_path / "remote-data"
    remote_model = tmp_path / "remote-model"
    source = tmp_path / "source.mp4"
    reference = tmp_path / "reference.mp4"
    source.write_bytes(b"private-source")
    reference.write_bytes(b"private-reference")
    call_count = tmp_path / "rsync-count"
    _write_executable(
        bin_dir / "flock",
        """#!/usr/bin/env bash
if [[ "$SYNC_FAILURE" == "lock_contention" ]]; then exit 1; fi
exit 0
""",
    )
    _write_executable(
        bin_dir / "ssh",
        """#!/usr/bin/env bash
payload="$(mktemp)"
cat > "$payload"
sed \
  -e "s#/home/badminton/data/badminton-highlight-editor#$REMOTE_DATA#g" \
  -e "s#/home/badminton/projects/badminton-highlight-editor-v1#$REMOTE_PROJECT#g" \
  -e "s#/home/badminton/.cache/badminton-highlight-editor/models#$REMOTE_MODEL#g" \
  "$payload" | bash -s
exit_code=$?
rm -f "$payload"
exit "$exit_code"
""",
    )
    _write_executable(
        bin_dir / "rsync",
        f"""#!{sys.executable}
import os
import pathlib
import shutil
import sys

counter = pathlib.Path(os.environ["RSYNC_COUNT"])
call = int(counter.read_text()) + 1 if counter.exists() else 1
counter.write_text(str(call))
if os.environ["SYNC_FAILURE"] == "reference_rsync" and call == 3:
    raise SystemExit(41)
args = sys.argv[1:]
source = pathlib.Path(args[-2])
remote = args[-1].split(\":\", 1)[1]
for old, new in (
    (\"/home/badminton/projects/badminton-highlight-editor-v1\", os.environ[\"REMOTE_PROJECT\"]),
    (\"/home/badminton/data/badminton-highlight-editor\", os.environ[\"REMOTE_DATA\"]),
):
    if remote.startswith(old):
        remote = new + remote[len(old):]
destination = pathlib.Path(remote)
files_from = next((value.split(\"=\", 1)[1] for value in args if value.startswith(\"--files-from=\")), None)
if files_from:
    destination.mkdir(parents=True, exist_ok=True)
    for raw in pathlib.Path(files_from).read_bytes().split(b\"\\0\"):
        if raw:
            relative = pathlib.Path(raw.decode())
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source / relative, target)
else:
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
""",
    )
    env = {
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "REMOTE_DATA": str(remote_data),
        "REMOTE_PROJECT": str(remote_project),
        "REMOTE_MODEL": str(remote_model),
        "RSYNC_COUNT": str(call_count),
        "SYNC_FAILURE": failure,
    }

    completed = _run("sync_remote.sh", str(source), str(reference), env=env)

    assert completed.returncode == expected_exit
    for incoming in (remote_project / ".incoming", remote_data / ".incoming"):
        assert not incoming.exists() or not list(incoming.iterdir())
    assert str(source) not in completed.stderr
    assert str(reference) not in completed.stderr


@pytest.mark.parametrize(
    ("scenario", "expected_exit", "expected_ssh_calls", "cleanup_succeeds"),
    [
        ("project_rsync", 40, 2, True),
        ("source_rsync", 42, 3, True),
        ("initial_staging_ssh", 43, 2, True),
        ("publication_ssh", 44, 4, True),
        ("cleanup_ssh", 42, 3, False),
    ],
)
def test_sync_wrapper_preserves_primary_exit_and_runs_contained_cleanup(
    tmp_path: Path,
    scenario: str,
    expected_exit: int,
    expected_ssh_calls: int,
    cleanup_succeeds: bool,
) -> None:
    """Execute every top-level staging failure and its EXIT cleanup behavior."""
    env, paths = _sync_wrapper_harness(tmp_path, scenario=scenario)

    completed = _run(
        "sync_remote.sh", str(paths["source"]), str(paths["reference"]), env=env
    )

    assert completed.returncode == expected_exit
    assert completed.stdout == ""
    assert f"exit {expected_exit}" in completed.stderr
    assert str(paths["source"]) not in completed.stderr
    assert str(paths["reference"]) not in completed.stderr
    assert int(paths["ssh_count"].read_text()) == expected_ssh_calls
    incoming_roots = (paths["project"] / ".incoming", paths["data"] / ".incoming")
    remaining = [
        sorted(path.name for path in root.iterdir()) if root.exists() else []
        for root in incoming_roots
    ]
    if cleanup_succeeds:
        assert remaining == [[], []]
    else:
        assert len(remaining[0]) == len(remaining[1]) == 1
        assert remaining[0] == remaining[1]
        assert re.fullmatch(r"[0-9a-f]{32}", remaining[0][0]) is not None


def test_sync_wrapper_preserves_incomplete_rollback_sources_and_reports_token(
    tmp_path: Path,
) -> None:
    """Catch the outer EXIT trap deleting recovery staging after rollback fails."""
    env, paths = _sync_wrapper_harness(
        tmp_path, scenario="publication_rollback_incomplete"
    )

    completed = _run(
        "sync_remote.sh", str(paths["source"]), str(paths["reference"]), env=env
    )

    assert completed.returncode == 6
    assert completed.stdout == ""
    assert int(paths["ssh_count"].read_text()) == 3
    incoming_roots = (paths["project"] / ".incoming", paths["data"] / ".incoming")
    remaining = [sorted(path.name for path in root.iterdir()) for root in incoming_roots]
    assert len(remaining[0]) == len(remaining[1]) == 1
    assert remaining[0] == remaining[1]
    recovery_token = remaining[0][0]
    assert re.fullmatch(r"[0-9a-f]{32}", recovery_token) is not None
    diagnostic = json.loads(completed.stderr)
    assert diagnostic == {
        "stage": "publication",
        "status": "failed",
        "exit_code": 6,
        "reason": "rollback_incomplete",
        "recovery_token": recovery_token,
        "recovery_sources": "retained",
    }
    assert str(paths["data"]) not in completed.stderr


def test_sync_wrapper_unsafe_live_state_fails_before_publication_and_cleans_staging(
    tmp_path: Path,
) -> None:
    """Catch an unsafe live input reaching transfer or publication mutation."""
    env, paths = _sync_wrapper_harness(tmp_path, scenario="publication_rollback")
    input_root = paths["data"] / "input"
    paths["project"].mkdir()
    input_root.mkdir(parents=True)
    (paths["project"] / "README.md").write_text("old-project\n")
    (input_root / "source.mp4").write_bytes(b"old-source")
    escaped_reference = tmp_path / "outside-reference"
    escaped_reference.write_bytes(b"outside-reference")
    os.symlink(escaped_reference, input_root / "reference.mp4")

    completed = _run(
        "sync_remote.sh", str(paths["source"]), str(paths["reference"]), env=env
    )

    assert completed.returncode == 2
    assert completed.stdout == ""
    assert completed.stderr == "remote media identity check failed with exit 2\n"
    assert int(paths["ssh_count"].read_text()) == 3
    assert int(paths["rsync_count"].read_text()) == 1
    assert (paths["project"] / "README.md").read_text() == "old-project\n"
    assert (input_root / "source.mp4").read_bytes() == b"old-source"
    assert (input_root / "reference.mp4").is_symlink()
    assert escaped_reference.read_bytes() == b"outside-reference"
    for entry in ("src", "web", "scripts", "docs", "pyproject.toml", "uv.lock"):
        assert not (paths["project"] / entry).exists()
    for incoming in (paths["project"] / ".incoming", paths["data"] / ".incoming"):
        assert not incoming.exists() or not list(incoming.iterdir())


def test_publish_sync_rolls_back_live_project_and_media_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Catch partial publication deleting the previous live project or source."""
    project = tmp_path / "project"
    data = tmp_path / "data"
    input_root = data / "input"
    staging_parent = project / ".incoming" / ("a" * 32)
    staging_project = staging_parent / "project"
    staging_data = data / ".incoming" / ("a" * 32)
    staging_project.mkdir(parents=True)
    staging_data.mkdir(parents=True)
    input_root.mkdir(parents=True)
    (project / "README.md").write_text("old project\n")
    (input_root / "source.mp4").write_bytes(b"old-source")
    (input_root / "reference.mp4").write_bytes(b"old-reference")
    (staging_project / "README.md").write_text("new project\n")
    (staging_data / "source.mp4").write_bytes(b"new-source")
    (staging_data / "reference.mp4").write_bytes(b"new-reference")
    revision = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS / "remote_identity.py"),
            "project-revision",
            str(staging_project),
        ],
        text=True,
        capture_output=True,
        check=True,
    ).stdout.strip()

    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "mingfan_remote_identity_for_rollback", SCRIPTS / "remote_identity.py"
    )
    assert spec is not None and spec.loader is not None
    identity = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(identity)
    real_replace = os.replace

    def fail_reference_publish(source: object, destination: object) -> None:
        if Path(source) == staging_data / "reference.mp4":
            raise OSError("injected reference publication failure")
        real_replace(source, destination)

    monkeypatch.setattr(identity.os, "replace", fail_reference_publish)
    arguments = SimpleNamespace(
        staging_project=str(staging_project),
        staging_data=str(staging_data),
        project=str(project),
        data=str(data),
        revision=revision,
        source_size=len(b"new-source"),
        source_digest="sha256:" + hashlib.sha256(b"new-source").hexdigest(),
        reference_size=len(b"new-reference"),
        reference_digest="sha256:"
        + hashlib.sha256(b"new-reference").hexdigest(),
    )

    with pytest.raises(OSError, match="injected reference publication failure"):
        identity.publish_sync(arguments)

    assert (project / "README.md").read_text() == "old project\n"
    assert (input_root / "source.mp4").read_bytes() == b"old-source"
    assert (input_root / "reference.mp4").read_bytes() == b"old-reference"
    assert not staging_parent.exists()
    assert not staging_data.exists()


def test_publish_sync_attempts_all_rollback_work_when_published_removal_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Catch one failed new-entry removal aborting all later recovery work."""
    fixture = _publication_rollback_fixture(tmp_path)
    identity = fixture["identity"]
    arguments = fixture["arguments"]
    staging_data = fixture["staging_data"]
    input_root = fixture["input_root"]
    project = fixture["project"]
    assert isinstance(staging_data, Path)
    assert isinstance(input_root, Path)
    assert isinstance(project, Path)
    real_replace = os.replace
    real_unlink = Path.unlink
    removal_attempts: list[Path] = []
    restoration_attempts: list[Path] = []

    def fail_reference_publish(source: object, destination: object) -> None:
        source_path = Path(source)
        if source_path == staging_data / "reference.mp4":
            raise OSError("injected publication failure with private details")
        if ".publish-backup-" in source_path.as_posix():
            restoration_attempts.append(source_path)
        real_replace(source, destination)

    def fail_first_removal(path: Path, *, missing_ok: bool = False) -> None:
        removal_attempts.append(path)
        if path == input_root / "source.mp4":
            raise OSError("injected removal failure with private details")
        real_unlink(path, missing_ok=missing_ok)

    monkeypatch.setattr(identity.os, "replace", fail_reference_publish)
    monkeypatch.setattr(Path, "unlink", fail_first_removal)

    with pytest.raises(identity.IdentityError) as raised:
        identity.publish_sync(arguments)

    assert isinstance(raised.value, identity.RollbackIncompleteError)
    assert removal_attempts == [input_root / "source.mp4", project / "README.md"]
    assert [path.name for path in restoration_attempts] == [
        "reference.mp4",
        "source.mp4",
        "README.md",
    ]
    assert (project / "README.md").read_text() == "old project\n"
    assert (input_root / "source.mp4").read_bytes() == b"old-source"
    assert (input_root / "reference.mp4").read_bytes() == b"old-reference"
    assert fixture["project_backup"].is_dir()
    assert fixture["data_backup"].is_dir()
    assert fixture["staging_parent"].is_dir()
    assert fixture["staging_data"].is_dir()
    diagnostic = str(raised.value)
    assert "rollback incomplete" in diagnostic
    assert str(tmp_path) not in diagnostic
    assert "private details" not in diagnostic


def test_publish_sync_retains_every_recovery_source_when_saved_restore_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Catch one failed saved-entry restore deleting backups or skipping siblings."""
    fixture = _publication_rollback_fixture(tmp_path)
    identity = fixture["identity"]
    arguments = fixture["arguments"]
    staging_data = fixture["staging_data"]
    data_backup = fixture["data_backup"]
    input_root = fixture["input_root"]
    project = fixture["project"]
    assert isinstance(staging_data, Path)
    assert isinstance(data_backup, Path)
    assert isinstance(input_root, Path)
    assert isinstance(project, Path)
    real_replace = os.replace
    restoration_attempts: list[Path] = []

    def fail_source_restore(source: object, destination: object) -> None:
        source_path = Path(source)
        if source_path == staging_data / "reference.mp4":
            raise OSError("injected publication failure with private details")
        if ".publish-backup-" in source_path.as_posix():
            restoration_attempts.append(source_path)
        if source_path == data_backup / "source.mp4":
            raise OSError("injected restore failure with private details")
        real_replace(source, destination)

    monkeypatch.setattr(identity.os, "replace", fail_source_restore)

    with pytest.raises(identity.IdentityError) as raised:
        identity.publish_sync(arguments)

    assert isinstance(raised.value, identity.RollbackIncompleteError)
    assert [path.name for path in restoration_attempts] == [
        "reference.mp4",
        "source.mp4",
        "README.md",
    ]
    assert (project / "README.md").read_text() == "old project\n"
    assert not (input_root / "source.mp4").exists()
    assert (data_backup / "source.mp4").read_bytes() == b"old-source"
    assert (input_root / "reference.mp4").read_bytes() == b"old-reference"
    assert fixture["project_backup"].is_dir()
    assert fixture["data_backup"].is_dir()
    assert fixture["staging_parent"].is_dir()
    assert fixture["staging_data"].is_dir()
    diagnostic = str(raised.value)
    assert "rollback incomplete" in diagnostic
    assert str(tmp_path) not in diagnostic
    assert "private details" not in diagnostic


def test_short_gate_rejects_one_rally_covering_the_whole_window_without_selection(
    tmp_path: Path,
) -> None:
    """Catch the exact one-rally/zero-selection pseudo-rally shape passing."""
    fixture = _quality_gate_fixture(tmp_path, whole_window=True)
    identity = fixture["identity"]

    assert identity.build_gate(fixture["arguments"]) == 4
    gate = json.loads(fixture["gate"].read_text())
    assert gate["status"] == "failed"
    assert gate["real_yolo_gate"] == "failed"


def test_short_gate_records_revalidatable_non_whole_window_quality_facts(
    tmp_path: Path,
) -> None:
    """Catch a pass that does not bind its actual rally/hit/selection facts."""
    fixture = _quality_gate_fixture(tmp_path, whole_window=False)
    identity = fixture["identity"]

    assert identity.build_gate(fixture["arguments"]) == 0
    gate = json.loads(fixture["gate"].read_text())
    assert gate["version"] == 3
    assert gate["quality"] == {
        "window_duration_s": 60.0,
        "rally_count": 2,
        "hit_count": 4,
        "rally_coverage_s": 39.0,
        "rally_coverage_ratio": 0.65,
        "selected_rally_count": 1,
        "selected_duration_s": 19.0,
        "whole_window_single_rally": False,
    }
    assert gate["human_review"] == {"used": False}


def test_short_gate_rejects_missing_human_review_for_whole_window_exception(
    tmp_path: Path,
) -> None:
    """Catch an implicit exception when no separately authored review exists."""
    fixture = _quality_gate_fixture(tmp_path, whole_window=True)
    identity = fixture["identity"]

    assert not fixture["human_review"].exists()
    assert identity.build_gate(fixture["arguments"]) == 4


@pytest.mark.parametrize(
    "mutation",
    [
        "original_source",
        "short_source",
        "window",
        "project",
        "model",
        "config",
        "weights",
        "contract",
        "artifact",
        "job",
        "explanation",
        "reviewer",
        "reviewed_at",
    ],
)
def test_short_gate_rejects_stale_or_mismatched_human_review(
    tmp_path: Path, mutation: str
) -> None:
    """Catch human review being reused beyond the exact reviewed evidence."""
    fixture = _quality_gate_fixture(tmp_path, whole_window=True)
    identity = fixture["identity"]
    review = _bound_human_review(fixture)
    if mutation == "original_source":
        review["original_source_sha256"] = "sha256:" + "a" * 64
    elif mutation == "short_source":
        review["short_source_sha256"] = "sha256:" + "a" * 64
    elif mutation == "window":
        review["short_window"] = {"start_s": 1.0, "duration_s": 59.0}
    elif mutation == "project":
        review["project_revision"] = "sha256:" + "a" * 64
    elif mutation == "model":
        review["model_sha256"] = "sha256:" + "a" * 64
    elif mutation == "config":
        review["config"] = {"roi": [1, 1, 10, 10]}
    elif mutation == "weights":
        review["weights"] = {"smash": 1.0}
    elif mutation == "contract":
        review["contract_sha256"] = "sha256:" + "a" * 64
    elif mutation == "artifact":
        review["artifact_sha256"]["analysis"] = "sha256:" + "a" * 64
    elif mutation == "job":
        review["job_id"] = "2" * 32
    elif mutation == "explanation":
        review["explanation"] = "   "
    elif mutation == "reviewer":
        review["reviewer"] = ""
    else:
        review["reviewed_at"] = "not-a-timestamp"
    fixture["human_review"].write_text(json.dumps(review), encoding="utf-8")

    assert identity.build_gate(fixture["arguments"]) == 4


def test_short_gate_accepts_valid_exactly_bound_human_review_exception(
    tmp_path: Path,
) -> None:
    """Catch a valid explicit exception not being digest-bound into the gate."""
    fixture = _quality_gate_fixture(tmp_path, whole_window=True)
    identity = fixture["identity"]
    review = _bound_human_review(fixture)
    review_path = fixture["human_review"]
    review_path.write_text(json.dumps(review), encoding="utf-8")

    assert identity.build_gate(fixture["arguments"]) == 0
    gate = json.loads(fixture["gate"].read_text())
    assert gate["quality"]["whole_window_single_rally"] is True
    assert gate["human_review"] == {
        "used": True,
        "decision": "continuous_play_confirmed",
        "artifact_sha256": "sha256:"
        + hashlib.sha256(review_path.read_bytes()).hexdigest(),
    }


def test_verify_gate_rejects_tampered_persisted_quality_facts(tmp_path: Path) -> None:
    """Catch full authorization trusting a forged persisted quality summary."""
    fixture = _quality_gate_fixture(tmp_path, whole_window=False)
    identity = fixture["identity"]
    assert identity.build_gate(fixture["arguments"]) == 0
    gate_path = fixture["gate"]
    gate = json.loads(gate_path.read_text())
    gate["quality"] = {
        "window_duration_s": 60.0,
        "rally_count": 2,
        "hit_count": 5,
        "rally_coverage_s": 39.0,
        "rally_coverage_ratio": 0.65,
        "selected_rally_count": 1,
        "selected_duration_s": 19.0,
        "whole_window_single_rally": False,
    }
    gate["human_review"] = {"used": False}
    gate_path.write_text(json.dumps(gate), encoding="utf-8")

    assert identity.verify_gate(fixture["arguments"]) == 3


def test_verify_gate_rejects_changed_bound_human_review_artifact(
    tmp_path: Path,
) -> None:
    """Catch full authorization after the reviewed explanation was replaced."""
    fixture = _quality_gate_fixture(tmp_path, whole_window=True)
    identity = fixture["identity"]
    review = _bound_human_review(fixture)
    review_path = fixture["human_review"]
    review_path.write_text(json.dumps(review), encoding="utf-8")
    assert identity.build_gate(fixture["arguments"]) == 0
    review["explanation"] = "A different explanation was substituted after approval."
    review_path.write_text(json.dumps(review), encoding="utf-8")

    assert identity.verify_gate(fixture["arguments"]) == 3


@pytest.mark.parametrize("entry_kind", ["symlink", "fifo"])
def test_project_manifest_rejects_symlink_and_special_entries(
    tmp_path: Path, entry_kind: str
) -> None:
    """Catch manifest generation following links or accepting non-regular content."""
    project = tmp_path / "project"
    docs = project / "docs"
    docs.mkdir(parents=True)
    (project / "pyproject.toml").write_text("[project]\nname='fixture'\n")
    entry = docs / "unsafe-entry"
    if entry_kind == "symlink":
        target = tmp_path / "outside"
        target.write_text("outside")
        os.symlink(target, entry)
    else:
        os.mkfifo(entry)
    manifest = tmp_path / "manifest"

    completed = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS / "remote_identity.py"),
            "project-manifest",
            str(project),
            str(manifest),
        ],
        text=True,
        capture_output=True,
        check=False,
    )

    assert completed.returncode == 2
    assert not manifest.exists()


def test_setup_sends_contained_user_space_cpu_bootstrap(tmp_path: Path) -> None:
    """Catch setup that writes outside owned roots or invokes privileged tooling."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    argv_log = tmp_path / "argv.json"
    stdin_log = tmp_path / "remote.sh"
    _write_executable(
        bin_dir / "ssh",
        """#!/usr/bin/env bash
python3 -c 'import json, os, sys; open(os.environ["ARGV_LOG"], "w").write(json.dumps(sys.argv[1:]))' "$@"
cat > "$STDIN_LOG"
printf '%s\\n' '{"device":"cpu","digest":"sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","model":"yolo11n.pt"}'
""",
    )

    completed = _run(
        "setup_remote.sh",
        env={
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "ARGV_LOG": str(argv_log),
            "STDIN_LOG": str(stdin_log),
        },
    )

    assert completed.returncode == 0, completed.stderr
    assert json.loads(completed.stdout) == {
        "device": "cpu",
        "digest": "sha256:" + "a" * 64,
        "model": "yolo11n.pt",
    }
    assert json.loads(argv_log.read_text()) == [
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=15",
        "-J",
        "jump@203.0.113.10",
        "-p",
        "22022",
        "badminton@::1",
        "bash -s",
    ]
    remote = stdin_log.read_text()
    assert "/home/badminton/.local/bin/uv sync --extra dev --extra ml" in remote
    assert "yolo11n.pt" in remote
    assert "sha256" in remote
    assert 'device="cpu"' in remote
    assert "nice -n 10 taskset -c 0-7 env" in remote
    assert "OMP_NUM_THREADS=8" in remote
    assert "MKL_NUM_THREADS=8" in remote
    assert "OPENBLAS_NUM_THREADS=8" in remote
    assert "remote_safe_directory" in remote
    assert "sudo" not in remote
    assert "pip install" not in remote
    assert "rocm" not in remote.lower()


@pytest.mark.parametrize(
    ("script", "arguments", "stage"),
    [
        ("setup_remote.sh", (), "setup"),
        ("validate_remote.sh", ("short",), "validation"),
    ],
)
def test_setup_and_validation_wrappers_redact_raw_ssh_diagnostics(
    tmp_path: Path, script: str, arguments: tuple[str, ...], stage: str
) -> None:
    """Catch local SSH configuration paths escaping into retained wrapper output."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    private_config = tmp_path / "operator-private" / ".ssh" / "config"
    _write_executable(
        bin_dir / "ssh",
        """#!/usr/bin/env bash
cat >/dev/null
printf 'ssh: failed while reading %s\n' "$PRIVATE_SSH_CONFIG" >&2
exit 255
""",
    )

    completed = _run(
        script,
        *arguments,
        env={
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "PRIVATE_SSH_CONFIG": str(private_config),
        },
    )

    assert completed.returncode == 255
    assert completed.stdout == ""
    assert str(private_config) not in completed.stderr
    diagnostic = json.loads(completed.stderr)
    assert diagnostic["stage"] == stage
    assert diagnostic["status"] == "failed"
    assert diagnostic["exit_code"] == 255


@pytest.mark.parametrize("mutation_phase", ["during_hash", "after_hash"])
def test_stable_file_identity_rejects_deterministic_hash_time_mutation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mutation_phase: str
) -> None:
    """Catch descriptor or pathname mutation escaping the stable identity checks."""
    identity = _load_identity_module(f"mingfan_stable_identity_{mutation_phase}")
    path = tmp_path / "media.mp4"
    path.write_bytes(b"original-media-bytes")
    replacement = tmp_path / "replacement.mp4"
    replacement.write_bytes(b"replacement-media-bytes")
    real_read = identity.os.read
    mutated = False

    def mutating_read(descriptor: int, count: int) -> bytes:
        nonlocal mutated
        chunk = real_read(descriptor, count)
        if mutation_phase == "during_hash" and chunk and not mutated:
            path.write_bytes(b"mutated-media-with-a-different-size")
            mutated = True
        elif mutation_phase == "after_hash" and not chunk and not mutated:
            os.replace(replacement, path)
            mutated = True
        return chunk

    monkeypatch.setattr(identity.os, "read", mutating_read)

    with pytest.raises(identity.IdentityError, match="changed"):
        identity._stable_file_identity(path, require_owner=False)


def test_full_validation_exits_three_without_persisted_passed_short_gate(
    tmp_path: Path,
) -> None:
    """Catch a full-run branch that can bypass durable Real-YOLO evidence."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    _write_flock_stub(bin_dir)
    remote_data = tmp_path / "remote data"
    remote_project = tmp_path / "remote project"
    remote_model = tmp_path / "remote model"
    stdin_log = tmp_path / "remote.sh"
    _write_executable(
        bin_dir / "ssh",
        """#!/usr/bin/env bash
cat > "$STDIN_LOG"
sed \
  -e "s#/home/badminton/data/badminton-highlight-editor#$REMOTE_DATA#g" \
  -e "s#/home/badminton/projects/badminton-highlight-editor-v1#$REMOTE_PROJECT#g" \
  -e "s#/home/badminton/.cache/badminton-highlight-editor/models#$REMOTE_MODEL#g" \
  "$STDIN_LOG" | bash -s -- "${@: -1}"
""",
    )

    completed = _run(
        "validate_remote.sh",
        "full",
        env={
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "REMOTE_DATA": str(remote_data),
            "REMOTE_PROJECT": str(remote_project),
            "REMOTE_MODEL": str(remote_model),
            "STDIN_LOG": str(stdin_log),
        },
    )

    assert completed.returncode == 3
    assert completed.stdout == ""
    assert "short gate" in completed.stderr
    events = [
        json.loads(line)
        for line in (remote_data / "validation" / "full-stages.jsonl")
        .read_text()
        .splitlines()
    ]
    assert events[-1]["stage"] == "short_gate_check"
    assert events[-1]["status"] == "failed"
    assert events[-1]["exit_code"] == 3


def test_short_gate_rejects_a_report_without_the_same_model_digest(
    tmp_path: Path,
) -> None:
    """Catch a gate that trusts result provenance while ignoring its report."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    _write_flock_stub(bin_dir)
    remote_data = tmp_path / "remote-data"
    remote_project = tmp_path / "remote-project"
    remote_model = tmp_path / "remote-model"
    (remote_project / ".venv" / "bin").mkdir(parents=True)
    _install_identity_tool(remote_project)
    (remote_model).mkdir()
    (remote_data / "input").mkdir(parents=True)
    (remote_data / "input" / "source.mp4").write_bytes(b"source")
    (remote_model / "yolo11n.pt").write_bytes(b"model")
    os.symlink(
        os.environ.get("PYTHON", os.sys.executable), remote_project / ".venv/bin/python"
    )
    stdin_log = tmp_path / "remote.sh"
    _write_executable(
        bin_dir / "ssh",
        """#!/usr/bin/env bash
cat > "$STDIN_LOG"
sed \
  -e "s#/home/badminton/data/badminton-highlight-editor#$REMOTE_DATA#g" \
  -e "s#/home/badminton/projects/badminton-highlight-editor-v1#$REMOTE_PROJECT#g" \
  -e "s#/home/badminton/.cache/badminton-highlight-editor/models#$REMOTE_MODEL#g" \
  -e "s#/home/badminton/.local/bin/uv#$FAKE_UV#g" \
  "$STDIN_LOG" | bash -s -- "${@: -1}"
""",
    )
    _write_executable(
        bin_dir / "nice",
        '#!/usr/bin/env bash\nshift 2\nexec "$@"\n',
    )
    _write_executable(
        bin_dir / "taskset",
        '#!/usr/bin/env bash\nshift 2\nexec "$@"\n',
    )
    _write_executable(
        bin_dir / "ffmpeg",
        '#!/usr/bin/env bash\ntouch -- "${@: -1}"\n',
    )
    digest = "sha256:" + "b" * 64
    _write_executable(
        bin_dir / "uv",
        f"""#!{os.sys.executable}
import json
import pathlib
import sys

storage = pathlib.Path(sys.argv[sys.argv.index("--storage-root") + 1])
job_id = "1" * 32
relative_root = pathlib.Path("analysis/revisions/0000000001")
job_root = storage / "jobs" / job_id
artifact_root = job_root / relative_root
artifact_root.mkdir(parents=True)
analysis = {{
    "complete": True,
    "models": {{"person_detector": {{
        "provider": "ultralytics", "model": "yolo11n.pt", "device": "cpu",
        "available": True, "digest": "{digest}",
    }}}},
    "warnings": [],
    "participant_tracks": [{{"observations": [{{"source": "yolo_person"}}]}}],
}}
report = {{"complete": True, "warnings": [], "models": {{"available": {{}}}}}}
(artifact_root / "result.json").write_text(json.dumps(analysis))
(artifact_root / "report.json").write_text(json.dumps(report))
print(json.dumps({{
    "job_id": job_id,
    "artifacts": {{
        "analysis": str(relative_root / "result.json"),
        "report": str(relative_root / "report.json"),
    }},
}}))
""",
    )

    completed = _run(
        "validate_remote.sh",
        "short",
        env={
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "REMOTE_DATA": str(remote_data),
            "REMOTE_PROJECT": str(remote_project),
            "REMOTE_MODEL": str(remote_model),
            "FAKE_UV": str(bin_dir / "uv"),
            "STDIN_LOG": str(stdin_log),
        },
    )

    assert completed.returncode == 4
    gate = json.loads((remote_data / "validation" / "short-gate.json").read_text())
    assert gate["real_yolo_gate"] == "failed"


def test_failed_short_revokes_an_older_pass_before_ffmpeg(tmp_path: Path) -> None:
    """Catch an old pass surviving a failed replacement short run."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    _write_flock_stub(bin_dir)
    remote_data = tmp_path / "remote-data"
    remote_project = tmp_path / "remote-project"
    remote_model = tmp_path / "remote-model"
    (remote_project / ".venv" / "bin").mkdir(parents=True)
    _install_identity_tool(remote_project)
    remote_model.mkdir()
    (remote_data / "input").mkdir(parents=True)
    (remote_data / "validation").mkdir()
    (remote_data / "input" / "source.mp4").write_bytes(b"source")
    (remote_model / "yolo11n.pt").write_bytes(b"model")
    old_gate = {
        "real_yolo_gate": "passed",
        "digest": "sha256:" + "a" * 64,
        "fallback_warning": False,
        "yolo_person_observations": 1,
        "analysis_complete": True,
        "report_complete": True,
        "report_digest_matches": True,
    }
    gate_path = remote_data / "validation" / "short-gate.json"
    gate_path.write_text(json.dumps(old_gate))
    stdin_log = tmp_path / "remote.sh"
    _write_executable(
        bin_dir / "ssh",
        """#!/usr/bin/env bash
cat > "$STDIN_LOG"
sed \
  -e "s#/home/badminton/data/badminton-highlight-editor#$REMOTE_DATA#g" \
  -e "s#/home/badminton/projects/badminton-highlight-editor-v1#$REMOTE_PROJECT#g" \
  -e "s#/home/badminton/.cache/badminton-highlight-editor/models#$REMOTE_MODEL#g" \
  "$STDIN_LOG" | bash -s -- "${@: -1}"
""",
    )
    _write_executable(bin_dir / "nice", '#!/usr/bin/env bash\nshift 2\nexec "$@"\n')
    _write_executable(bin_dir / "taskset", '#!/usr/bin/env bash\nshift 2\nexec "$@"\n')
    _write_executable(bin_dir / "ffmpeg", "#!/usr/bin/env bash\nexit 7\n")

    completed = _run(
        "validate_remote.sh",
        "short",
        env={
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "REMOTE_DATA": str(remote_data),
            "REMOTE_PROJECT": str(remote_project),
            "REMOTE_MODEL": str(remote_model),
            "STDIN_LOG": str(stdin_log),
        },
    )

    assert completed.returncode == 7
    revoked = json.loads(gate_path.read_text())
    assert revoked["real_yolo_gate"] != "passed"
    assert revoked["status"] in {"pending", "failed"}


def test_full_rechecks_current_source_after_lock_and_exits_three(
    tmp_path: Path,
) -> None:
    """Catch full mode trusting a stale gate after its original source changed."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    _write_flock_stub(bin_dir)
    remote_data = tmp_path / "remote-data"
    remote_project = tmp_path / "remote-project"
    remote_model = tmp_path / "remote-model"
    (remote_project / ".venv" / "bin").mkdir(parents=True)
    _install_identity_tool(remote_project)
    os.symlink(sys.executable, remote_project / ".venv/bin/python")
    remote_model.mkdir()
    (remote_data / "input").mkdir(parents=True)
    (remote_data / "validation").mkdir()
    source = remote_data / "input" / "source.mp4"
    source.write_bytes(b"source-before-gate")
    (remote_model / "yolo11n.pt").write_bytes(b"model")
    stale_gate = {
        "real_yolo_gate": "passed",
        "digest": "sha256:" + "a" * 64,
        "fallback_warning": False,
        "yolo_person_observations": 1,
        "analysis_complete": True,
        "report_complete": True,
        "report_digest_matches": True,
        "original_source_sha256": "sha256:" + "b" * 64,
    }
    (remote_data / "validation" / "short-gate.json").write_text(json.dumps(stale_gate))
    source.write_bytes(b"changed-after-gate")
    stdin_log = tmp_path / "remote.sh"
    _write_executable(
        bin_dir / "ssh",
        """#!/usr/bin/env bash
cat > "$STDIN_LOG"
sed \
  -e "s#/home/badminton/data/badminton-highlight-editor#$REMOTE_DATA#g" \
  -e "s#/home/badminton/projects/badminton-highlight-editor-v1#$REMOTE_PROJECT#g" \
  -e "s#/home/badminton/.cache/badminton-highlight-editor/models#$REMOTE_MODEL#g" \
  -e "s#/home/badminton/.local/bin/uv#$FAKE_UV#g" \
  "$STDIN_LOG" | bash -s -- "${@: -1}"
""",
    )
    _write_executable(bin_dir / "nice", '#!/usr/bin/env bash\nshift 2\nexec "$@"\n')
    _write_executable(bin_dir / "taskset", '#!/usr/bin/env bash\nshift 2\nexec "$@"\n')
    _write_executable(bin_dir / "uv", "#!/usr/bin/env bash\nprintf '{}\\n'\n")

    completed = _run(
        "validate_remote.sh",
        "full",
        env={
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "REMOTE_DATA": str(remote_data),
            "REMOTE_PROJECT": str(remote_project),
            "REMOTE_MODEL": str(remote_model),
            "FAKE_UV": str(bin_dir / "uv"),
            "STDIN_LOG": str(stdin_log),
        },
    )

    assert completed.returncode == 3
    assert "gate" in completed.stderr.lower()


def test_nested_remote_symlink_is_rejected_before_validation_write(
    tmp_path: Path,
) -> None:
    """Catch nested approved children redirecting logs or inputs outside the roots."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    remote_data = tmp_path / "remote-data"
    remote_model = tmp_path / "remote-model"
    escaped = tmp_path / "escaped"
    remote_data.mkdir()
    remote_model.mkdir()
    escaped.mkdir()
    os.symlink(escaped, remote_data / "validation")
    stdin_log = tmp_path / "remote.sh"
    _write_executable(
        bin_dir / "ssh",
        """#!/usr/bin/env bash
cat > "$STDIN_LOG"
sed \
  -e "s#/home/badminton/data/badminton-highlight-editor#$REMOTE_DATA#g" \
  -e "s#/home/badminton/.cache/badminton-highlight-editor/models#$REMOTE_MODEL#g" \
  "$STDIN_LOG" | bash -s -- "${@: -1}"
""",
    )

    completed = _run(
        "validate_remote.sh",
        "full",
        env={
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "REMOTE_DATA": str(remote_data),
            "REMOTE_MODEL": str(remote_model),
            "STDIN_LOG": str(stdin_log),
        },
    )

    assert completed.returncode == 2
    assert list(escaped.iterdir()) == []


def test_rejected_lock_owner_cannot_truncate_or_interleave_stage_log(
    tmp_path: Path,
) -> None:
    """Catch evidence mutation before the shared crash-releasing lock is acquired."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    remote_data = tmp_path / "remote-data"
    remote_project = tmp_path / "remote-project"
    remote_model = tmp_path / "remote-model"
    (remote_data / "validation").mkdir(parents=True)
    remote_project.mkdir()
    remote_model.mkdir()
    stage_log = remote_data / "validation" / "full-stages.jsonl"
    stage_log.write_text('{"run":"active"}\n')
    stdin_log = tmp_path / "remote.sh"
    _write_executable(bin_dir / "flock", "#!/usr/bin/env bash\nexit 1\n")
    _write_executable(
        bin_dir / "ssh",
        """#!/usr/bin/env bash
cat > "$STDIN_LOG"
sed \
  -e "s#/home/badminton/data/badminton-highlight-editor#$REMOTE_DATA#g" \
  -e "s#/home/badminton/projects/badminton-highlight-editor-v1#$REMOTE_PROJECT#g" \
  -e "s#/home/badminton/.cache/badminton-highlight-editor/models#$REMOTE_MODEL#g" \
  "$STDIN_LOG" | bash -s -- "${@: -1}"
""",
    )

    completed = _run(
        "validate_remote.sh",
        "full",
        env={
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "REMOTE_DATA": str(remote_data),
            "REMOTE_PROJECT": str(remote_project),
            "REMOTE_MODEL": str(remote_model),
            "STDIN_LOG": str(stdin_log),
        },
    )

    assert completed.returncode == 5
    assert stage_log.read_text() == '{"run":"active"}\n'
    assert list((remote_data / "validation").iterdir()) == [stage_log]


def test_setup_uv_sync_is_resource_wrapped_and_preserves_exit(tmp_path: Path) -> None:
    """Catch dependency installation escaping the CPU envelope or masking failure."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    _write_flock_stub(bin_dir)
    remote_data = tmp_path / "remote-data"
    remote_project = tmp_path / "remote-project"
    remote_model = tmp_path / "remote-model"
    stdin_log = tmp_path / "remote.sh"
    uv_log = tmp_path / "uv.json"
    _write_executable(
        bin_dir / "ssh",
        """#!/usr/bin/env bash
cat > "$STDIN_LOG"
sed \
  -e "s#/home/badminton/data/badminton-highlight-editor#$REMOTE_DATA#g" \
  -e "s#/home/badminton/projects/badminton-highlight-editor-v1#$REMOTE_PROJECT#g" \
  -e "s#/home/badminton/.cache/badminton-highlight-editor/models#$REMOTE_MODEL#g" \
  -e "s#/home/badminton/.local/bin/uv#$FAKE_UV#g" \
  "$STDIN_LOG" | bash -s
""",
    )
    _write_executable(
        bin_dir / "nice",
        '#!/usr/bin/env bash\nshift 2\nexport NICE_WRAPPED=1\nexec "$@"\n',
    )
    _write_executable(
        bin_dir / "taskset",
        '#!/usr/bin/env bash\nshift 2\nexport TASKSET_WRAPPED=0-7\nexec "$@"\n',
    )
    _write_executable(
        bin_dir / "uv",
        f"""#!{sys.executable}
import json, os, sys
open(os.environ["UV_LOG"], "w").write(json.dumps({{"argv": sys.argv[1:], "env": dict(os.environ)}}))
raise SystemExit(23)
""",
    )

    completed = _run(
        "setup_remote.sh",
        env={
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "REMOTE_DATA": str(remote_data),
            "REMOTE_PROJECT": str(remote_project),
            "REMOTE_MODEL": str(remote_model),
            "FAKE_UV": str(bin_dir / "uv"),
            "STDIN_LOG": str(stdin_log),
            "UV_LOG": str(uv_log),
        },
    )

    assert completed.returncode == 23
    call = json.loads(uv_log.read_text())
    assert call["argv"] == ["sync", "--extra", "dev", "--extra", "ml", "--locked"]
    assert call["env"]["NICE_WRAPPED"] == "1"
    assert call["env"]["TASKSET_WRAPPED"] == "0-7"
    assert call["env"]["OMP_NUM_THREADS"] == "8"
    assert call["env"]["MKL_NUM_THREADS"] == "8"
    assert call["env"]["OPENBLAS_NUM_THREADS"] == "8"
    assert call["env"]["UV_PROJECT_ENVIRONMENT"] == str(remote_project / ".venv")
    for directory in (
        remote_project,
        remote_project / ".venv",
        remote_data,
        remote_data / "tmp",
        remote_data / "config",
        remote_data / "config" / "ultralytics",
        remote_data / "config" / "matplotlib",
        remote_model,
        remote_model / "uv",
        remote_model / "xdg",
        remote_model / "torch",
    ):
        assert stat.S_IMODE(directory.stat().st_mode) == 0o700


def test_setup_success_acquires_hashes_and_predicts_controlled_cpu_model(
    tmp_path: Path,
) -> None:
    """Execute setup through acquisition, digest, prediction, and final evidence."""
    env, paths = _setup_model_harness(tmp_path)

    completed = _run("setup_remote.sh", env=env)

    assert completed.returncode == 0, completed.stderr
    assert completed.stderr == ""
    assert len(completed.stdout.splitlines()) == 1
    evidence = json.loads(completed.stdout)
    expected_digest = hashlib.sha256(paths["model_source"].read_bytes()).hexdigest()
    assert evidence == {
        "blank_frame_prediction": "passed",
        "device": "cpu",
        "digest": f"sha256:{expected_digest}",
        "model": "yolo11n.pt",
        "python": sys.version.split()[0],
        "schema": "mingfan-yolo-setup",
        "torch": "stub-torch",
        "ultralytics": "stub-ultralytics",
        "version": 1,
    }
    assert str(tmp_path) not in completed.stdout
    model = paths["model"] / "yolo11n.pt"
    assert model.read_bytes() == paths["model_source"].read_bytes()
    assert stat.S_IMODE(model.stat().st_mode) == 0o600
    uv = json.loads(paths["uv_log"].read_text())
    assert uv["argv"] == ["sync", "--extra", "dev", "--extra", "ml", "--locked"]
    assert uv["env"] == {
        "MKL_NUM_THREADS": "8",
        "NICE_WRAPPED": "1",
        "OMP_NUM_THREADS": "8",
        "OPENBLAS_NUM_THREADS": "8",
        "TASKSET_WRAPPED": "0-7",
        "UV_PROJECT_ENVIRONMENT": str(paths["project"] / ".venv"),
    }
    model_calls = [
        json.loads(line) for line in paths["model_log"].read_text().splitlines()
    ]
    assert [call["stage"] for call in model_calls] == [
        "acquire",
        "acquire",
        "predict",
    ]
    assert model_calls[0] == {
        "cwd": str(paths["model"]),
        "name": "yolo11n.pt",
        "nice": "1",
        "stage": "acquire",
        "taskset": "0-7",
        "threads": ["8", "8", "8"],
    }
    snapshot_load = model_calls[1]
    assert Path(snapshot_load.pop("name")).name == "yolo11n.pt"
    assert snapshot_load == {
        "cwd": str(paths["model"]),
        "nice": "1",
        "stage": "acquire",
        "taskset": "0-7",
        "threads": ["8", "8", "8"],
    }
    assert model_calls[2] == {
        "device": "cpu",
        "loaded_digest": expected_digest,
        "nice": "1",
        "save": False,
        "shape": [64, 64, 3],
        "stage": "predict",
        "taskset": "0-7",
        "verbose": False,
    }


def test_setup_prediction_and_digest_share_one_verified_model_snapshot(
    tmp_path: Path,
) -> None:
    """Catch a pathname replacement binding prediction and digest to different bytes."""
    env, paths = _setup_model_harness(tmp_path, replace_after_acquire=True)

    completed = _run("setup_remote.sh", env=env)

    assert completed.returncode == 0, completed.stderr
    evidence = json.loads(completed.stdout)
    calls = [json.loads(line) for line in paths["model_log"].read_text().splitlines()]
    prediction = next(call for call in calls if call["stage"] == "predict")
    assert evidence["digest"] == f"sha256:{prediction['loaded_digest']}"
    assert evidence["digest"] == "sha256:" + hashlib.sha256(
        paths["replacement_source"].read_bytes()
    ).hexdigest()


@pytest.mark.parametrize(
    ("failure", "expected_exit", "expected_stages"),
    [
        ("acquire", 29, ["acquire"]),
        ("predict", 31, ["acquire", "acquire", "predict"]),
    ],
)
def test_setup_model_failure_preserves_exact_exit_and_redacts_paths(
    tmp_path: Path, failure: str, expected_exit: int, expected_stages: list[str]
) -> None:
    """Catch acquisition or prediction failure being masked after uv succeeds."""
    env, paths = _setup_model_harness(tmp_path, failure=failure)

    completed = _run("setup_remote.sh", env=env)

    assert completed.returncode == expected_exit
    assert completed.stdout == ""
    assert json.loads(completed.stderr) == {
        "stage": "setup",
        "status": "failed",
        "exit_code": expected_exit,
    }
    assert str(tmp_path) not in completed.stderr
    calls = [json.loads(line) for line in paths["model_log"].read_text().splitlines()]
    assert [call["stage"] for call in calls] == expected_stages
    model = paths["model"] / "yolo11n.pt"
    if failure == "acquire":
        assert not model.exists()
    else:
        assert model.read_bytes() == paths["model_source"].read_bytes()
        assert stat.S_IMODE(model.stat().st_mode) == 0o600


def test_setup_rejects_project_venv_symlink_before_uv_write(tmp_path: Path) -> None:
    """Catch uv sync following a pre-existing project .venv outside containment."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    _write_flock_stub(bin_dir)
    remote_data = tmp_path / "remote-data"
    remote_project = tmp_path / "remote-project"
    remote_model = tmp_path / "remote-model"
    escaped = tmp_path / "escaped-venv"
    remote_project.mkdir()
    escaped.mkdir()
    os.symlink(escaped, remote_project / ".venv")
    marker = tmp_path / "uv-called"
    _write_executable(
        bin_dir / "ssh",
        """#!/usr/bin/env bash
payload="$(mktemp)"
cat > "$payload"
sed \
  -e "s#/home/badminton/data/badminton-highlight-editor#$REMOTE_DATA#g" \
  -e "s#/home/badminton/projects/badminton-highlight-editor-v1#$REMOTE_PROJECT#g" \
  -e "s#/home/badminton/.cache/badminton-highlight-editor/models#$REMOTE_MODEL#g" \
  -e "s#/home/badminton/.local/bin/uv#$FAKE_UV#g" \
  "$payload" | bash -s
exit_code=$?
rm -f "$payload"
exit "$exit_code"
""",
    )
    _write_executable(bin_dir / "nice", '#!/usr/bin/env bash\nshift 2\nexec "$@"\n')
    _write_executable(bin_dir / "taskset", '#!/usr/bin/env bash\nshift 2\nexec "$@"\n')
    _write_executable(
        bin_dir / "uv", '#!/usr/bin/env bash\ntouch "$UV_MARKER"\nexit 99\n'
    )

    completed = _run(
        "setup_remote.sh",
        env={
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "REMOTE_DATA": str(remote_data),
            "REMOTE_PROJECT": str(remote_project),
            "REMOTE_MODEL": str(remote_model),
            "FAKE_UV": str(bin_dir / "uv"),
            "UV_MARKER": str(marker),
        },
    )

    assert completed.returncode == 2
    assert not marker.exists()
    assert list(escaped.iterdir()) == []


def test_short_rejects_predictable_destination_symlink_before_ffmpeg(
    tmp_path: Path,
) -> None:
    """Catch FFmpeg following source-short-60s.mp4 before containment checks."""
    env, paths = _validation_harness(tmp_path)
    escaped = tmp_path / "escaped-short.mp4"
    escaped.write_bytes(b"outside-before")
    os.symlink(escaped, paths["data"] / "input" / "source-short-60s.mp4")

    completed = _run("validate_remote.sh", "short", env=env)

    assert completed.returncode == 2
    assert escaped.read_bytes() == b"outside-before"
    assert paths["events"].read_text().splitlines() == ["lock"]


@pytest.mark.parametrize("mode", ["short", "full"])
@pytest.mark.parametrize(
    "unsafe_target",
    [
        "jobs",
        "jobs.sqlite3",
        "jobs.sqlite3-journal",
        "jobs.sqlite3-wal",
        "jobs.sqlite3-shm",
    ],
)
def test_validation_rejects_storage_symlink_before_application_write(
    tmp_path: Path, mode: str, unsafe_target: str
) -> None:
    """Catch analyze following nested job or SQLite paths outside its storage root."""
    env, paths = _validation_harness(tmp_path)
    if mode == "full":
        short = _run("validate_remote.sh", "short", env=env)
        assert short.returncode == 0, short.stderr
    storage = paths["data"] / mode
    storage.mkdir(exist_ok=True)
    escaped = tmp_path / f"escaped-{mode}-{unsafe_target.replace('.', '-')}"
    if unsafe_target == "jobs":
        escaped.mkdir()
    else:
        escaped.write_bytes(b"outside-database")
    target = storage / unsafe_target
    if target.exists():
        target.rmdir() if target.is_dir() else target.unlink()
    os.symlink(escaped, target)
    events_before = (
        paths["events"].read_text().splitlines() if paths["events"].exists() else []
    )

    completed = _run("validate_remote.sh", mode, env=env)

    assert completed.returncode == 2
    events_after = paths["events"].read_text().splitlines()
    assert events_after == [*events_before, "lock"]
    if escaped.is_file():
        assert escaped.read_bytes() == b"outside-database"
    else:
        assert list(escaped.iterdir()) == []


@pytest.mark.parametrize(
    ("track_source", "observation_source"),
    [("motion_component", "yolo_person"), ("yolo_person", "motion_component")],
)
def test_short_gate_rejects_non_yolo_track_or_observation_provenance(
    tmp_path: Path, track_source: str, observation_source: str
) -> None:
    """Catch a mixed fallback track being counted as a passing Real-YOLO gate."""
    env, paths = _validation_harness(tmp_path)
    env.update({"TRACK_SOURCE": track_source, "OBSERVATION_SOURCE": observation_source})

    completed = _run("validate_remote.sh", "short", env=env)

    assert completed.returncode == 4
    gate = json.loads((paths["data"] / "validation" / "short-gate.json").read_text())
    assert gate["status"] == "failed"
    assert gate["real_yolo_gate"] == "failed"


def test_validation_enforces_private_runtime_modes(tmp_path: Path) -> None:
    """Catch controlled runtime directories or evidence reverting to broad modes."""
    env, paths = _validation_harness(tmp_path)

    completed = _run("validate_remote.sh", "short", env=env)

    assert completed.returncode == 0, completed.stderr
    directories = (
        paths["project"],
        paths["project"] / ".venv",
        paths["data"],
        paths["data"] / "input",
        paths["data"] / "validation",
        paths["data"] / "tmp",
        paths["data"] / "config",
        paths["data"] / "config" / "ultralytics",
        paths["data"] / "config" / "matplotlib",
        paths["data"] / "short",
        paths["data"] / "short" / "jobs",
        paths["data"] / "full",
        paths["data"] / "full" / "jobs",
        paths["model"],
        paths["model"] / "uv",
        paths["model"] / "xdg",
        paths["model"] / "torch",
    )
    for directory in directories:
        assert stat.S_IMODE(directory.stat().st_mode) == 0o700
    files = (
        paths["data"] / "input" / "source.mp4",
        paths["data"] / "input" / "source-short-60s.mp4",
        paths["data"] / "validation" / "short-gate.json",
        paths["data"] / "validation" / "short-stages.jsonl",
        paths["model"] / "yolo11n.pt",
    )
    for file in files:
        assert stat.S_IMODE(file.stat().st_mode) == 0o600


def test_validation_pins_database_argv_inside_each_storage_root(tmp_path: Path) -> None:
    """Catch BADMINTON_DATABASE redirecting application writes outside containment."""
    env, paths = _validation_harness(tmp_path)
    env["BADMINTON_DATABASE"] = str(tmp_path / "outside.sqlite3")

    short = _run("validate_remote.sh", "short", env=env)
    full = _run("validate_remote.sh", "full", env=env)

    assert short.returncode == 0, short.stderr
    assert full.returncode == 0, full.stderr
    calls = [
        json.loads(line)["args"] for line in paths["calls"].read_text().splitlines()
    ]
    for args, storage in zip(
        calls,
        (paths["data"] / "short", paths["data"] / "full", paths["data"] / "full"),
        strict=True,
    ):
        index = args.index("--database")
        assert args[index + 1] == str(storage / "jobs.sqlite3")
    assert not (tmp_path / "outside.sqlite3").exists()


def test_positive_short_gate_then_full_render_runs_under_lock(tmp_path: Path) -> None:
    """Catch a correct persisted gate that cannot authorize the intended full path."""
    env, paths = _validation_harness(tmp_path)

    short = _run("validate_remote.sh", "short", env=env)
    assert short.returncode == 0, short.stderr
    gate_path = paths["data"] / "validation" / "short-gate.json"
    gate = json.loads(gate_path.read_text())
    assert gate["status"] == "passed"
    assert gate["real_yolo_gate"] == "passed"
    assert gate["original_source_sha256"].startswith("sha256:")
    assert gate["model_sha256"].startswith("sha256:")
    assert gate["project_revision"].startswith("sha256:")
    assert gate["contract_sha256"].startswith("sha256:")
    assert gate["yolo_person_observations"] == 2

    full = _run("validate_remote.sh", "full", env=env)
    assert full.returncode == 0, full.stderr
    assert json.loads(full.stdout) == {
        "mode": "full",
        "short_gate": "passed",
        "analysis": "passed",
        "render": "passed",
    }
    assert paths["events"].read_text().splitlines() == [
        "lock",
        "ffmpeg",
        "analyze",
        "lock",
        "analyze",
        "render",
    ]
    calls = [json.loads(line) for line in paths["calls"].read_text().splitlines()]
    assert [call["args"][2] for call in calls] == ["analyze", "analyze", "render"]
    for call in calls:
        assert call["env"]["OMP_NUM_THREADS"] == "8"
        assert call["env"]["MKL_NUM_THREADS"] == "8"
        assert call["env"]["OPENBLAS_NUM_THREADS"] == "8"
        assert call["env"]["BADMINTON_MODEL_ROOT"] == str(paths["model"])
        assert call["env"]["UV_PROJECT_ENVIRONMENT"] == str(paths["project"] / ".venv")
    assert (paths["data"] / "validation" / "short-stages.jsonl").is_file()
    assert (paths["data"] / "validation" / "full-stages.jsonl").is_file()


def test_analyze_and_render_failures_preserve_exact_exits(tmp_path: Path) -> None:
    """Catch the wrapper masking heavy command failures after lock acquisition."""
    analyze_env, analyze_paths = _validation_harness(tmp_path / "analyze")
    analyze_env.update({"FAIL_COMMAND": "analyze", "FAIL_EXIT": "31"})
    analyze = _run("validate_remote.sh", "short", env=analyze_env)
    assert analyze.returncode == 31
    pending = json.loads(
        (analyze_paths["data"] / "validation" / "short-gate.json").read_text()
    )
    assert pending["status"] == "pending"

    render_env, _ = _validation_harness(tmp_path / "render")
    short = _run("validate_remote.sh", "short", env=render_env)
    assert short.returncode == 0, short.stderr
    render_env.update({"FAIL_COMMAND": "render", "FAIL_EXIT": "37"})
    render = _run("validate_remote.sh", "full", env=render_env)
    assert render.returncode == 37


@pytest.mark.parametrize(
    "mutation", ["source", "model", "project", "contract", "artifact"]
)
def test_full_rejects_every_changed_short_gate_identity(
    tmp_path: Path, mutation: str
) -> None:
    """Catch full mode rechecking only a subset of its persisted authorization."""
    env, paths = _validation_harness(tmp_path)
    short = _run("validate_remote.sh", "short", env=env)
    assert short.returncode == 0, short.stderr
    gate_path = paths["data"] / "validation" / "short-gate.json"
    gate = json.loads(gate_path.read_text())
    if mutation == "source":
        (paths["data"] / "input" / "source.mp4").write_bytes(b"changed source")
    elif mutation == "model":
        (paths["model"] / "yolo11n.pt").write_bytes(b"changed model")
    elif mutation == "project":
        tool = paths["project"] / "scripts" / "mingfan" / "remote_identity.py"
        tool.write_text(tool.read_text() + "\n# changed revision\n")
    elif mutation == "contract":
        gate["config"]["roi"] = [1, 1, 10, 10]
        gate_path.write_text(json.dumps(gate))
    else:
        report_relative = gate["artifact_paths"]["report"]
        report = paths["data"] / "short" / "jobs" / gate["job_id"] / report_relative
        report.write_text(report.read_text() + "\n")

    full = _run("validate_remote.sh", "full", env=env)

    assert full.returncode == 3
    assert "gate" in full.stderr.lower()
    assert paths["events"].read_text().splitlines()[-1] == "lock"


def test_validate_rejects_unknown_mode_before_ssh(tmp_path: Path) -> None:
    """Catch remote execution for a typo or unapproved validation mode."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    marker = tmp_path / "called"
    _write_executable(
        bin_dir / "ssh",
        f"#!/usr/bin/env bash\ntouch {marker!s}\n",
    )

    completed = _run(
        "validate_remote.sh",
        "everything",
        env={"PATH": f"{bin_dir}:{os.environ['PATH']}"},
    )

    assert completed.returncode == 2
    assert not marker.exists()


def test_scripts_do_not_offer_environment_overrides_for_remote_boundaries() -> None:
    """Catch caller-controlled destination or SSH route injection."""
    common = (SCRIPTS / "common.sh").read_text(encoding="utf-8")
    assert re.search(r"\$\{MINGFAN_[A-Z_]+:-", common) is None
    assert "eval " not in common
    for script in ("sync_remote.sh", "setup_remote.sh", "validate_remote.sh"):
        content = (SCRIPTS / script).read_text(encoding="utf-8")
        assert "source .env" not in content
        assert ". .env" not in content
        assert "eval " not in content
