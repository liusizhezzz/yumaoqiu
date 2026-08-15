#!/usr/bin/env bash
set -Eeuo pipefail

readonly SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
# shellcheck source=common.sh
source "$SCRIPT_DIR/common.sh"
if (( $# != 1 )) || [[ "$1" != "short" && "$1" != "full" ]]; then
  printf '%s\n' "usage: validate_remote.sh short|full" >&2
  exit 2
fi
readonly MODE="$1"

if {
  mingfan_emit_remote_common
  cat <<'REMOTE_VALIDATE'
#!/usr/bin/env bash
set -Eeuo pipefail

readonly MODE="$1"
readonly MINGFAN_PROJECT_ROOT="/home/badminton/projects/badminton-highlight-editor-v1"
readonly MINGFAN_DATA_ROOT="/home/badminton/data/badminton-highlight-editor"
readonly MINGFAN_MODEL_ROOT="/home/badminton/.cache/badminton-highlight-editor/models"
readonly MINGFAN_UV="/home/badminton/.local/bin/uv"
readonly IDENTITY_TOOL="$MINGFAN_PROJECT_ROOT/scripts/mingfan/remote_identity.py"
readonly INPUT_ROOT="$MINGFAN_DATA_ROOT/input"
readonly VALIDATION_ROOT="$MINGFAN_DATA_ROOT/validation"
readonly SOURCE_VIDEO="$INPUT_ROOT/source.mp4"
readonly SHORT_VIDEO="$INPUT_ROOT/source-short-60s.mp4"
readonly MODEL_FILE="$MINGFAN_MODEL_ROOT/yolo11n.pt"
readonly SHORT_STORAGE="$MINGFAN_DATA_ROOT/short"
readonly FULL_STORAGE="$MINGFAN_DATA_ROOT/full"
readonly SHORT_GATE="$VALIDATION_ROOT/short-gate.json"
readonly SHORT_HUMAN_REVIEW="$VALIDATION_ROOT/short-human-review.json"
readonly WEIGHTS='{"multishot":0.25,"smash":0.20,"movement":0.15,"shuttle_speed":0.20,"transition":0.15,"placement":0.05}'
readonly CONFIG='{"roi":[0,0,960,544],"person_detector":{"provider":"ultralytics","model":"yolo11n.pt","device":"cpu"}}'

if [[ "$MODE" != "short" && "$MODE" != "full" ]]; then
  printf '%s\n' "invalid remote validation mode" >&2
  exit 2
fi
umask 077
remote_safe_directory "$MINGFAN_PROJECT_ROOT" || exit 2
remote_safe_directory "$MINGFAN_DATA_ROOT" || exit 2
remote_safe_directory "$MINGFAN_MODEL_ROOT" || exit 2
if remote_acquire_lock; then
  :
else
  exit_code=$?
  if (( exit_code == 75 )); then
    printf '%s\n' "another runner owns the validation lock" >&2
    exit 5
  fi
  exit "$exit_code"
fi
remote_prepare_roots || exit 2

readonly RUN_ID="$(/usr/bin/python3 -c 'import secrets; print(secrets.token_hex(12))')"
STAGE_TEMP="$(mktemp "$VALIDATION_ROOT/.${MODE}-stages.XXXXXX")"
readonly STAGE_TEMP
readonly STAGE_FINAL="$VALIDATION_ROOT/${MODE}-stages-$RUN_ID.jsonl"
readonly STAGE_LATEST="$VALIDATION_ROOT/${MODE}-stages.jsonl"
chmod 0600 "$STAGE_TEMP"
RAW_OUTPUT=""
RAW_ERROR=""
SHORT_TEMP=""

stage_event() {
  local stage="$1"
  local status="$2"
  local exit_code="$3"
  local timestamp
  timestamp="$(date -u +'%Y-%m-%dT%H:%M:%SZ')"
  printf '{"schema":"mingfan-validation-stage","version":2,"mode":"%s","run_id":"%s","stage":"%s","status":"%s","exit_code":%d,"timestamp":"%s"}\n' \
    "$MODE" "$RUN_ID" "$stage" "$status" "$exit_code" "$timestamp" >> "$STAGE_TEMP"
}

publish_stage_log() {
  local latest_temp=""
  if [[ -f "$STAGE_TEMP" && ! -L "$STAGE_TEMP" ]]; then
    remote_atomic_publish_file "$STAGE_TEMP" "$STAGE_FINAL" "$VALIDATION_ROOT" || return $?
    latest_temp="$(mktemp "$VALIDATION_ROOT/.${MODE}-latest.XXXXXX")" || return $?
    cp "$STAGE_FINAL" "$latest_temp" || return $?
    chmod 0600 "$latest_temp" || return $?
    remote_atomic_publish_file "$latest_temp" "$STAGE_LATEST" "$VALIDATION_ROOT" || return $?
  fi
}

cleanup() {
  local cleanup_exit=$?
  local publish_exit=0
  trap - EXIT ERR
  [[ -z "$RAW_OUTPUT" ]] || rm -f -- "$RAW_OUTPUT"
  [[ -z "$RAW_ERROR" ]] || rm -f -- "$RAW_ERROR"
  [[ -z "$SHORT_TEMP" ]] || rm -f -- "$SHORT_TEMP"
  publish_stage_log || publish_exit=$?
  if (( cleanup_exit == 0 && publish_exit != 0 )); then
    exit "$publish_exit"
  fi
  exit "$cleanup_exit"
}
trap cleanup EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM

fail_stage() {
  local stage="$1"
  local exit_code="$2"
  local message="$3"
  stage_event "$stage" "failed" "$exit_code"
  printf '%s\n' "$message" >&2
  exit "$exit_code"
}

unexpected_failure() {
  local exit_code=$?
  trap - ERR
  stage_event "unexpected_failure" "failed" "$exit_code" || true
  printf '%s\n' "validation stopped after an unexpected command failure" >&2
  exit "$exit_code"
}
trap unexpected_failure ERR

revoke_short_gate() {
  local temporary
  temporary="$(mktemp "$VALIDATION_ROOT/.short-gate-revoke.XXXXXX")" || return $?
  printf '%s\n' '{"schema":"mingfan-real-yolo-short-gate","version":3,"status":"pending","real_yolo_gate":"failed"}' > "$temporary" || return $?
  chmod 0600 "$temporary" || return $?
  remote_atomic_publish_file "$temporary" "$SHORT_GATE" "$VALIDATION_ROOT"
}

if [[ "$MODE" == "short" ]]; then
  if revoke_short_gate; then
    :
  else
    exit_code=$?
    fail_stage "gate_revoke" "$exit_code" "short gate revocation failed"
  fi
  stage_event "gate_revoke" "passed" 0
fi

if ! remote_assert_regular "$IDENTITY_TOOL" "$MINGFAN_PROJECT_ROOT"; then
  if [[ "$MODE" == "full" ]]; then
    fail_stage "short_gate_check" 3 "short gate does not match the current project"
  fi
  fail_stage "project_check" 2 "contained identity tool is unavailable"
fi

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

if [[ "$MODE" == "full" ]]; then
  if /usr/bin/python3 "$IDENTITY_TOOL" verify-gate \
      --gate "$SHORT_GATE" --storage "$SHORT_STORAGE" \
      --data-root "$MINGFAN_DATA_ROOT" --model-root "$MINGFAN_MODEL_ROOT" \
      --project "$MINGFAN_PROJECT_ROOT" --source "$SOURCE_VIDEO" \
      --short-video "$SHORT_VIDEO" --model "$MODEL_FILE" \
      --human-review "$SHORT_HUMAN_REVIEW" \
      --config "$CONFIG" --weights "$WEIGHTS" >/dev/null 2>&1; then
    stage_event "short_gate_check" "passed" 0
  else
    fail_stage "short_gate_check" 3 "short gate does not match current identities"
  fi
fi

remote_prepare_runtime || fail_stage \
  "runtime_containment" 2 "runtime paths failed containment"
remote_prepare_storage "$SHORT_STORAGE" || fail_stage \
  "storage_containment" 2 "short storage paths failed containment"
remote_prepare_storage "$FULL_STORAGE" || fail_stage \
  "storage_containment" 2 "full storage paths failed containment"

if ! remote_assert_regular "$SOURCE_VIDEO" "$MINGFAN_DATA_ROOT"; then
  fail_stage "input_check" 2 "approved source video is not a contained regular file"
fi
if ! remote_assert_regular "$MODEL_FILE" "$MINGFAN_MODEL_ROOT"; then
  fail_stage "model_check" 2 "controlled model is not a contained regular file"
fi
stage_event "input_check" "passed" 0

analyze() {
  local video="$1"
  local target="$2"
  local storage="$3"
  local output="$4"
  local errors="$5"
  run_heavy "$MINGFAN_UV" run badminton-highlight analyze "$video" \
    --target-seconds "$target" --weights "$WEIGHTS" --config "$CONFIG" \
    --storage-root "$storage" --database "$storage/jobs.sqlite3" \
    >"$output" 2>"$errors"
}

if [[ "$MODE" == "short" ]]; then
  remote_validate_file_destination "$SHORT_VIDEO" "$INPUT_ROOT" || \
    fail_stage "short_video" 2 "short video destination failed containment"
  SHORT_TEMP="$(mktemp "$INPUT_ROOT/.source-short-60s.XXXXXX")"
  remote_assert_regular "$SHORT_TEMP" "$INPUT_ROOT" || \
    fail_stage "short_video" 2 "short video temporary path failed containment"
  stage_event "short_video" "started" 0
  if run_heavy ffmpeg -hide_banner -loglevel error -nostdin -y \
      -ss 0 -t 60 -i "$SOURCE_VIDEO" -map 0 -c copy -threads 8 -f mp4 "$SHORT_TEMP" \
      >/dev/null 2>/dev/null; then
    remote_assert_regular "$SHORT_TEMP" "$INPUT_ROOT" || \
      fail_stage "short_video" 2 "short video escaped containment"
    remote_atomic_publish_file "$SHORT_TEMP" "$SHORT_VIDEO" "$INPUT_ROOT" || \
      fail_stage "short_video" 2 "short video publication failed containment"
    SHORT_TEMP=""
    stage_event "short_video" "passed" 0
  else
    exit_code=$?
    fail_stage "short_video" "$exit_code" "60-second source creation failed"
  fi
  RAW_OUTPUT="$(mktemp "$SHORT_STORAGE/.analyze.XXXXXX")"
  RAW_ERROR="$(mktemp "$SHORT_STORAGE/.analyze-error.XXXXXX")"
  stage_event "analyze" "started" 0
  if analyze "$SHORT_VIDEO" 30 "$SHORT_STORAGE" "$RAW_OUTPUT" "$RAW_ERROR"; then
    stage_event "analyze" "passed" 0
  else
    exit_code=$?
    fail_stage "analyze" "$exit_code" "short analysis failed"
  fi
  stage_event "real_yolo_gate" "started" 0
  if /usr/bin/python3 "$IDENTITY_TOOL" build-gate \
      --raw "$RAW_OUTPUT" --gate "$SHORT_GATE" --storage "$SHORT_STORAGE" \
      --data-root "$MINGFAN_DATA_ROOT" --model-root "$MINGFAN_MODEL_ROOT" \
      --project "$MINGFAN_PROJECT_ROOT" --source "$SOURCE_VIDEO" \
      --short-video "$SHORT_VIDEO" --model "$MODEL_FILE" \
      --human-review "$SHORT_HUMAN_REVIEW" \
      --config "$CONFIG" --weights "$WEIGHTS" >/dev/null 2>&1; then
    stage_event "real_yolo_gate" "passed" 0
    printf '%s\n' '{"mode":"short","real_yolo_gate":"passed"}'
    exit 0
  else
    exit_code=$?
    fail_stage "real_yolo_gate" "$exit_code" "short Real-YOLO gate failed"
  fi
fi

RAW_OUTPUT="$(mktemp "$FULL_STORAGE/.analyze.XXXXXX")"
RAW_ERROR="$(mktemp "$FULL_STORAGE/.analyze-error.XXXXXX")"
stage_event "analyze" "started" 0
if analyze "$SOURCE_VIDEO" 60 "$FULL_STORAGE" "$RAW_OUTPUT" "$RAW_ERROR"; then
  stage_event "analyze" "passed" 0
else
  exit_code=$?
  fail_stage "analyze" "$exit_code" "full analysis failed"
fi
if JOB_ID="$(/usr/bin/python3 - "$RAW_OUTPUT" <<'PY' 2>/dev/null
import json
import re
import sys
from pathlib import Path

value = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")).get("job_id")
if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{32}", value) is None:
    raise SystemExit(2)
print(value)
PY
)"; then
  readonly JOB_ID
else
  exit_code=$?
  fail_stage "result_check" "$exit_code" "full analysis result is incomplete"
fi
: > "$RAW_OUTPUT"
: > "$RAW_ERROR"
stage_event "render" "started" 0
if run_heavy "$MINGFAN_UV" run badminton-highlight render \
    --job-id "$JOB_ID" --storage-root "$FULL_STORAGE" \
    --database "$FULL_STORAGE/jobs.sqlite3" \
    >"$RAW_OUTPUT" 2>"$RAW_ERROR"; then
  stage_event "render" "passed" 0
  printf '%s\n' '{"mode":"full","short_gate":"passed","analysis":"passed","render":"passed"}'
else
  exit_code=$?
  fail_stage "render" "$exit_code" "full render failed"
fi
REMOTE_VALIDATE
} | mingfan_ssh "bash -s --" "$MODE" 2>/dev/null; then
  :
else
  exit_code=$?
  if [[ "$MODE" == "full" && "$exit_code" == "3" ]]; then
    printf '%s\n' \
      '{"stage":"validation","status":"failed","exit_code":3,"mode":"full","reason":"short gate validation failed"}' >&2
  else
    printf '{"stage":"validation","status":"failed","exit_code":%d,"mode":"%s"}\n' \
      "$exit_code" "$MODE" >&2
  fi
  exit "$exit_code"
fi
