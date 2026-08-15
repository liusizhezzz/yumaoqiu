#!/usr/bin/env bash
set -Eeuo pipefail

readonly SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
# shellcheck source=common.sh
source "$SCRIPT_DIR/common.sh"

if {
  mingfan_emit_remote_common
  cat <<'REMOTE_SETUP'
#!/usr/bin/env bash
set -Eeuo pipefail

readonly MINGFAN_PROJECT_ROOT="/home/badminton/projects/badminton-highlight-editor-v1"
readonly MINGFAN_DATA_ROOT="/home/badminton/data/badminton-highlight-editor"
readonly MINGFAN_MODEL_ROOT="/home/badminton/.cache/badminton-highlight-editor/models"

setup_failed() {
  local exit_code=$?
  trap - ERR
  printf '{"stage":"setup","status":"failed","exit_code":%d}\n' "$exit_code" >&2
  exit "$exit_code"
}
trap setup_failed ERR

umask 077
remote_safe_directory "$MINGFAN_PROJECT_ROOT" || exit 2
remote_safe_directory "$MINGFAN_DATA_ROOT" || exit 2
remote_safe_directory "$MINGFAN_MODEL_ROOT" || exit 2
if remote_acquire_lock; then
  :
else
  exit_code=$?
  printf '%s\n' '{"stage":"single_job_lock","status":"failed","exit_code":5}' >&2
  if (( exit_code == 75 )); then
    exit 5
  fi
  exit "$exit_code"
fi
remote_prepare_runtime || exit 2
remote_validate_file_destination "$MINGFAN_MODEL_ROOT/yolo11n.pt" \
  "$MINGFAN_MODEL_ROOT" || exit 2

export UV_CACHE_DIR="$MINGFAN_MODEL_ROOT/uv"
export XDG_CACHE_HOME="$MINGFAN_MODEL_ROOT/xdg"
export XDG_CONFIG_HOME="$MINGFAN_DATA_ROOT/config"
export YOLO_CONFIG_DIR="$MINGFAN_DATA_ROOT/config/ultralytics"
export TORCH_HOME="$MINGFAN_MODEL_ROOT/torch"
export MPLCONFIGDIR="$MINGFAN_DATA_ROOT/config/matplotlib"
export TMPDIR="$MINGFAN_DATA_ROOT/tmp"
export UV_PROJECT_ENVIRONMENT="$MINGFAN_PROJECT_ROOT/.venv"
cd -- "$MINGFAN_PROJECT_ROOT"

run_heavy() {
  nice -n 10 taskset -c 0-7 env \
    OMP_NUM_THREADS=8 \
    MKL_NUM_THREADS=8 \
    OPENBLAS_NUM_THREADS=8 \
    BADMINTON_MODEL_ROOT="$MINGFAN_MODEL_ROOT" \
    "$@"
}

run_heavy /home/badminton/.local/bin/uv sync --extra dev --extra ml --locked >/dev/null 2>&1

EVIDENCE="$(
  run_heavy \
    "$MINGFAN_PROJECT_ROOT/.venv/bin/python" - <<'PY' 2>/dev/null
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import platform
import tempfile
from pathlib import Path

from badminton_highlight.model_identity import resolve_person_detector

captured = io.StringIO()
with contextlib.redirect_stdout(captured), contextlib.redirect_stderr(captured):
    import numpy as np
    import torch
    import ultralytics
    from ultralytics import YOLO

    torch.set_num_threads(8)
    model_root = Path(os.environ["BADMINTON_MODEL_ROOT"]).resolve(strict=True)
    os.chdir(model_root)
    logical_model = "yolo11n.pt"
    candidate = model_root / logical_model
    if candidate.exists() and (not candidate.is_file() or candidate.is_symlink()):
        raise RuntimeError("controlled model candidate is not a regular file")
    if not candidate.exists():
        YOLO(logical_model)
    weight = model_root / logical_model
    if not weight.is_file() or weight.is_symlink() or weight.parent.resolve() != model_root:
        raise RuntimeError("controlled model download did not produce a regular file")
    weight.chmod(0o600)
    resolved = resolve_person_detector(
        {
            "person_detector": {
                "provider": "ultralytics",
                "model": logical_model,
                "device": "cpu",
            }
        },
        model_root,
    )
    if resolved is None:
        raise RuntimeError("controlled model resolution was unexpectedly absent")
    try:
        with tempfile.TemporaryDirectory(
            prefix="badminton-yolo-setup-", dir=os.environ["TMPDIR"]
        ) as directory:
            staged_weight = Path(directory) / logical_model
            digest = hashlib.sha256()
            with resolved.weight_source.open() as verified, staged_weight.open("xb") as staged:
                for chunk in iter(lambda: verified.read(1024 * 1024), b""):
                    digest.update(chunk)
                    staged.write(chunk)
                staged.flush()
                os.fsync(staged.fileno())
            if digest.hexdigest() != resolved.weight_digest:
                raise RuntimeError("verified model snapshot digest changed")
            staged_weight.chmod(0o400)
            model = YOLO(str(staged_weight))
            model.predict(
                source=np.zeros((64, 64, 3), dtype=np.uint8),
                device="cpu",
                verbose=False,
                save=False,
            )
    finally:
        resolved.close()

print(
    json.dumps(
        {
            "schema": "mingfan-yolo-setup",
            "version": 1,
            "python": platform.python_version(),
            "ultralytics": ultralytics.__version__,
            "torch": torch.__version__,
            "device": "cpu",
            "model": logical_model,
            "digest": f"sha256:{resolved.weight_digest}",
            "blank_frame_prediction": "passed",
        },
        separators=(",", ":"),
        sort_keys=True,
    )
)
PY
)"
readonly EVIDENCE

printf '%s\n' "$EVIDENCE"
REMOTE_SETUP
} | mingfan_ssh "bash -s" 2>/dev/null; then
  :
else
  exit_code=$?
  printf '{"stage":"setup","status":"failed","exit_code":%d}\n' \
    "$exit_code" >&2
  exit "$exit_code"
fi
