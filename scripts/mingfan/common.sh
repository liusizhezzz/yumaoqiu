#!/usr/bin/env bash

readonly MINGFAN_PROXY_JUMP="jump@203.0.113.10"
readonly MINGFAN_SSH_PORT="22022"
readonly MINGFAN_SSH_TARGET="badminton@::1"
readonly MINGFAN_RSYNC_TARGET="badminton@mingfan-rsync-host"
readonly MINGFAN_PROJECT_ROOT="/home/badminton/projects/badminton-highlight-editor-v1"
readonly MINGFAN_DATA_ROOT="/home/badminton/data/badminton-highlight-editor"
readonly MINGFAN_MODEL_ROOT="/home/badminton/.cache/badminton-highlight-editor/models"
readonly MINGFAN_UV="/home/badminton/.local/bin/uv"
readonly MINGFAN_RSYNC_SHELL="ssh -o BatchMode=yes -o ConnectTimeout=15 -o HostName=::1 -J jump@203.0.113.10 -p 22022"
readonly -a MINGFAN_SSH_OPTIONS=(
  -o BatchMode=yes
  -o ConnectTimeout=15
  -J jump@203.0.113.10
  -p 22022
)

export MINGFAN_PROXY_JUMP MINGFAN_SSH_PORT MINGFAN_SSH_TARGET
export MINGFAN_PROJECT_ROOT MINGFAN_DATA_ROOT MINGFAN_MODEL_ROOT MINGFAN_UV

mingfan_ssh() {
  ssh "${MINGFAN_SSH_OPTIONS[@]}" "$MINGFAN_SSH_TARGET" "$@"
}

remote_path_is_approved() {
  local candidate="$1"
  local project_root="/home/badminton/projects/badminton-highlight-editor-v1"
  local data_root="/home/badminton/data/badminton-highlight-editor"
  local model_root="/home/badminton/.cache/badminton-highlight-editor/models"
  [[ "$candidate" == /* && "$candidate" != *'/../'* && "$candidate" != *'/./'* ]] || return 2
  if [[ \
    "$candidate" == "$project_root" || "$candidate" == "$project_root/"* || \
    "$candidate" == "$data_root" || "$candidate" == "$data_root/"* || \
    "$candidate" == "$model_root" || "$candidate" == "$model_root/"* \
  ]]; then
    return 0
  fi
  return 2
}

remote_check_directory() {
  local target="$1"
  local component
  local current=""
  local resolved
  local -a components
  remote_path_is_approved "$target" || return 2
  IFS='/' read -r -a components <<< "$target"
  for component in "${components[@]}"; do
    [[ -n "$component" ]] || continue
    current="$current/$component"
    if [[ -L "$current" ]]; then
      return 2
    fi
    [[ -e "$current" && -d "$current" ]] || return 2
  done
  resolved="$(realpath "$target")" || return $?
  [[ "$resolved" == "$target" ]] || return 2
}

remote_safe_directory() {
  local target="$1"
  local component
  local current=""
  local -a components
  remote_path_is_approved "$target" || return 2
  IFS='/' read -r -a components <<< "$target"
  for component in "${components[@]}"; do
    [[ -n "$component" ]] || continue
    current="$current/$component"
    if [[ -L "$current" ]]; then
      return 2
    fi
    if [[ -e "$current" ]]; then
      [[ -d "$current" ]] || return 2
    else
      mkdir -m 0700 -- "$current" || return $?
    fi
  done
  remote_check_directory "$target" || return $?
  chmod 0700 "$target" || return $?
}

remote_assert_regular() {
  local candidate="$1"
  local approved_root="$2"
  local parent
  local resolved
  remote_path_is_approved "$candidate" || return 2
  remote_check_directory "$approved_root" || return $?
  parent="$(dirname -- "$candidate")" || return $?
  remote_check_directory "$parent" || return $?
  [[ -f "$candidate" && ! -L "$candidate" && -O "$candidate" ]] || return 2
  resolved="$(realpath "$candidate")" || return $?
  [[ "$resolved" == "$approved_root"/* ]] || return 2
  chmod 0600 "$candidate" || return $?
}

remote_validate_file_destination() {
  local candidate="$1"
  local approved_root="$2"
  local parent
  local resolved
  remote_path_is_approved "$candidate" || return 2
  remote_check_directory "$approved_root" || return $?
  parent="$(dirname -- "$candidate")" || return $?
  remote_check_directory "$parent" || return $?
  if [[ -e "$candidate" || -L "$candidate" ]]; then
    [[ -f "$candidate" && ! -L "$candidate" && -O "$candidate" ]] || return 2
    resolved="$(realpath "$candidate")" || return $?
    [[ "$resolved" == "$approved_root"/* ]] || return 2
    chmod 0600 "$candidate" || return $?
  fi
}

remote_prepare_roots() {
  local project_root="/home/badminton/projects/badminton-highlight-editor-v1"
  local data_root="/home/badminton/data/badminton-highlight-editor"
  local model_root="/home/badminton/.cache/badminton-highlight-editor/models"
  local directory
  for directory in \
    "$project_root" \
    "$data_root" \
    "$data_root/input" \
    "$data_root/validation" \
    "$data_root/tmp" \
    "$data_root/config" \
    "$data_root/short" \
    "$data_root/full" \
    "$model_root"; do
    remote_safe_directory "$directory" || return $?
  done
}

remote_prepare_runtime() {
  local project_root="/home/badminton/projects/badminton-highlight-editor-v1"
  local data_root="/home/badminton/data/badminton-highlight-editor"
  local model_root="/home/badminton/.cache/badminton-highlight-editor/models"
  local directory
  remote_prepare_roots || return $?
  for directory in \
    "$project_root/.venv" \
    "$model_root/torch" \
    "$model_root/uv" \
    "$model_root/xdg" \
    "$data_root/config/ultralytics" \
    "$data_root/config/matplotlib"; do
    remote_safe_directory "$directory" || return $?
  done
}

remote_prepare_storage() {
  local storage="$1"
  local database
  local auxiliary
  remote_safe_directory "$storage" || return $?
  remote_safe_directory "$storage/jobs" || return $?
  database="$storage/jobs.sqlite3"
  remote_validate_file_destination "$database" "$storage" || return $?
  for auxiliary in "$database-journal" "$database-wal" "$database-shm"; do
    remote_validate_file_destination "$auxiliary" "$storage" || return $?
  done
}

remote_cleanup_staging() {
  local transfer_id="$1"
  local project_root="/home/badminton/projects/badminton-highlight-editor-v1"
  local data_root="/home/badminton/data/badminton-highlight-editor"
  local incoming
  local target
  local root
  [[ "$transfer_id" =~ ^[0-9a-f]{32}$ ]] || return 2
  for root in "$project_root" "$data_root"; do
    incoming="$root/.incoming"
    if [[ ! -e "$incoming" && ! -L "$incoming" ]]; then
      continue
    fi
    remote_check_directory "$incoming" || return $?
    target="$incoming/$transfer_id"
    if [[ -L "$target" ]]; then
      rm -f -- "$target" || return $?
    elif [[ -e "$target" ]]; then
      [[ -d "$target" && -O "$target" ]] || return 2
      rm -rf -- "$target" || return $?
    fi
  done
}

remote_acquire_lock() {
  local lock_path="/home/badminton/.cache/badminton-highlight-editor/models/.runner.lock"
  remote_safe_directory "/home/badminton/.cache/badminton-highlight-editor/models" || return $?
  if [[ -e "$lock_path" || -L "$lock_path" ]]; then
    [[ -f "$lock_path" && ! -L "$lock_path" && -O "$lock_path" ]] || return 2
  else
    ( set -o noclobber; : > "$lock_path" ) 2>/dev/null || return $?
    chmod 0600 "$lock_path" || return $?
  fi
  exec 9<> "$lock_path" || return $?
  flock -n 9 || return 75
  [[ -f "$lock_path" && ! -L "$lock_path" && -O "$lock_path" ]] || return 2
}

remote_atomic_publish_file() {
  local temporary="$1"
  local destination="$2"
  local approved_root="$3"
  remote_assert_regular "$temporary" "$approved_root" || return $?
  remote_path_is_approved "$destination" || return 2
  remote_check_directory "$(dirname -- "$destination")" || return $?
  if [[ -e "$destination" || -L "$destination" ]]; then
    [[ -f "$destination" && ! -L "$destination" && -O "$destination" ]] || return 2
  fi
  /usr/bin/python3 - "$temporary" "$destination" <<'PY'
import os
import sys

source, destination = sys.argv[1:]
descriptor = os.open(source, os.O_RDONLY | os.O_NOFOLLOW)
try:
    os.fsync(descriptor)
finally:
    os.close(descriptor)
os.replace(source, destination)
directory = os.open(os.path.dirname(destination), os.O_RDONLY | os.O_DIRECTORY)
try:
    os.fsync(directory)
finally:
    os.close(directory)
PY
}

mingfan_emit_remote_common() {
  declare -f \
    remote_path_is_approved \
    remote_check_directory \
    remote_safe_directory \
    remote_assert_regular \
    remote_validate_file_destination \
    remote_prepare_roots \
    remote_prepare_runtime \
    remote_prepare_storage \
    remote_cleanup_staging \
    remote_acquire_lock \
    remote_atomic_publish_file
}
