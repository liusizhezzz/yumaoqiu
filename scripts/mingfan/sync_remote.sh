#!/usr/bin/env bash
set -Eeuo pipefail

readonly SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
readonly LOCAL_PROJECT_ROOT="$(CDPATH= cd -- "$SCRIPT_DIR/../.." && pwd -P)"
# shellcheck source=common.sh
source "$SCRIPT_DIR/common.sh"

if (( $# != 2 )); then
  printf '%s\n' "usage: sync_remote.sh SOURCE_VIDEO REFERENCE_VIDEO" >&2
  exit 2
fi
readonly SOURCE_VIDEO="$1"
readonly REFERENCE_VIDEO="$2"
if [[ ! -f "$SOURCE_VIDEO" || -L "$SOURCE_VIDEO" || ! -r "$SOURCE_VIDEO" ]]; then
  printf '%s\n' "source video must be a readable regular file" >&2
  exit 2
fi
if [[ ! -f "$REFERENCE_VIDEO" || -L "$REFERENCE_VIDEO" || ! -r "$REFERENCE_VIDEO" ]]; then
  printf '%s\n' "reference video must be a readable regular file" >&2
  exit 2
fi
if [[ "$SOURCE_VIDEO" -ef "$REFERENCE_VIDEO" ]]; then
  printf '%s\n' "source and reference videos must be distinct regular files" >&2
  exit 2
fi
if MEDIA_IDENTITIES="$($SCRIPT_DIR/remote_identity.py local-media-identities "$SOURCE_VIDEO" "$REFERENCE_VIDEO" 2>/dev/null)"; then
  readonly MEDIA_IDENTITIES
else
  exit_code=$?
  printf '%s\n' "media identity changed during local preflight" >&2
  exit "$exit_code"
fi
read -r SOURCE_SIZE SOURCE_DIGEST REFERENCE_SIZE REFERENCE_DIGEST <<< "$MEDIA_IDENTITIES"
[[ "$SOURCE_SIZE" =~ ^[0-9]+$ && "$SOURCE_DIGEST" =~ ^sha256:[0-9a-f]{64}$ ]] || exit 2
[[ "$REFERENCE_SIZE" =~ ^[0-9]+$ && "$REFERENCE_DIGEST" =~ ^sha256:[0-9a-f]{64}$ ]] || exit 2
readonly SOURCE_SIZE SOURCE_DIGEST REFERENCE_SIZE REFERENCE_DIGEST

MANIFEST_DIRECTORY="$(mktemp -d "${TMPDIR:-/tmp}/mingfan-project-manifest.XXXXXX")"
readonly MANIFEST_DIRECTORY
MANIFEST="$MANIFEST_DIRECTORY/files-from"
cleanup_local() {
  rm -f -- "$MANIFEST"
  rmdir -- "$MANIFEST_DIRECTORY" 2>/dev/null || true
}
trap cleanup_local EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM
if PROJECT_REVISION="$($SCRIPT_DIR/remote_identity.py project-manifest "$LOCAL_PROJECT_ROOT" "$MANIFEST" 2>/dev/null)"; then
  readonly PROJECT_REVISION
else
  exit_code=$?
  printf '%s\n' "project payload failed the regular-file allow-list" >&2
  exit "$exit_code"
fi
[[ "$PROJECT_REVISION" =~ ^sha256:[0-9a-f]{64}$ ]] || exit 2
readonly TRANSFER_ID="$(/usr/bin/python3 -c 'import secrets; print(secrets.token_hex(16))')"
readonly STAGING_PROJECT="$MINGFAN_PROJECT_ROOT/.incoming/$TRANSFER_ID/project"
readonly STAGING_DATA="$MINGFAN_DATA_ROOT/.incoming/$TRANSFER_ID"
REMOTE_CLEANUP_NEEDED=0

cleanup_remote_staging() {
  {
    printf '%s\n' 'set -Eeuo pipefail'
    mingfan_emit_remote_common
    printf 'remote_cleanup_staging %q\n' "$TRANSFER_ID"
  } | mingfan_ssh "bash -s" >/dev/null 2>&1
}

cleanup_all() {
  local original_exit=$?
  trap - EXIT
  if (( REMOTE_CLEANUP_NEEDED != 0 )); then
    cleanup_remote_staging || true
  fi
  cleanup_local
  exit "$original_exit"
}
trap cleanup_all EXIT

run_redacted() {
  local label="$1"
  local exit_code
  shift
  if "$@" >/dev/null 2>&1; then
    return 0
  else
    exit_code=$?
    printf '%s failed with exit %d\n' "$label" "$exit_code" >&2
    return "$exit_code"
  fi
}

REMOTE_CLEANUP_NEEDED=1
if {
  printf '%s\n' 'set -Eeuo pipefail'
  mingfan_emit_remote_common
  printf 'remote_safe_directory %q\n' "$STAGING_PROJECT"
  printf 'remote_safe_directory %q\n' "$STAGING_DATA"
} | mingfan_ssh "bash -s" >/dev/null 2>&1; then
  :
else
  exit_code=$?
  printf 'remote staging containment failed with exit %d\n' "$exit_code" >&2
  exit "$exit_code"
fi

readonly -a PROJECT_EXCLUDES=(
  --exclude=.git
  --exclude=.env
  '--exclude=.env.*'
  --exclude=storage
  --exclude=results
  --exclude=.superpowers
  --exclude=__pycache__
  --exclude=.pytest_cache
  --exclude=.ruff_cache
  --exclude=.mypy_cache
  --exclude=.venv
  --exclude=node_modules
  --exclude=dist
  --exclude=cache
  --exclude=caches
  --exclude=weights
  --exclude=private
  --exclude=generated
)

run_redacted "project staging" rsync \
  --archive \
  --recursive \
  --from0 \
  --files-from="$MANIFEST" \
  --no-owner \
  --no-group \
  --chmod=Du=rwx,Dgo=,Fu=rw,Fgo=,Fu+X \
  --rsh="$MINGFAN_RSYNC_SHELL" \
  "${PROJECT_EXCLUDES[@]}" \
  "$LOCAL_PROJECT_ROOT/" \
  "$MINGFAN_RSYNC_TARGET:$STAGING_PROJECT/"

REUSE_MEDIA=0
if {
  printf '%s\n' 'set -Eeuo pipefail'
  mingfan_emit_remote_common
  printf 'remote_acquire_lock\n'
  printf 'remote_prepare_roots\n'
  printf 'remote_safe_directory %q\n' "$STAGING_PROJECT"
  printf 'remote_safe_directory %q\n' "$STAGING_DATA"
  printf 'remote_assert_regular %q %q\n' \
    "$STAGING_PROJECT/scripts/mingfan/remote_identity.py" "$STAGING_PROJECT"
  printf '/usr/bin/python3 %q media-match --data %q --source-size %q --source-digest %q --reference-size %q --reference-digest %q\n' \
    "$STAGING_PROJECT/scripts/mingfan/remote_identity.py" "$MINGFAN_DATA_ROOT" \
    "$SOURCE_SIZE" "$SOURCE_DIGEST" "$REFERENCE_SIZE" "$REFERENCE_DIGEST"
} | mingfan_ssh "bash -s" >/dev/null 2>&1; then
  REUSE_MEDIA=1
else
  exit_code=$?
  if (( exit_code != 3 )); then
    printf 'remote media identity check failed with exit %d\n' "$exit_code" >&2
    exit "$exit_code"
  fi
fi
readonly REUSE_MEDIA

if (( REUSE_MEDIA == 0 )); then
  run_redacted "source media staging" rsync \
    --archive --chmod=Fu=rw,Fgo= --rsh="$MINGFAN_RSYNC_SHELL" -- \
    "$SOURCE_VIDEO" "$MINGFAN_RSYNC_TARGET:$STAGING_DATA/source.mp4"
  run_redacted "reference media staging" rsync \
    --archive --chmod=Fu=rw,Fgo= --rsh="$MINGFAN_RSYNC_SHELL" -- \
    "$REFERENCE_VIDEO" "$MINGFAN_RSYNC_TARGET:$STAGING_DATA/reference.mp4"
fi

if {
  printf '%s\n' 'set -Eeuo pipefail'
  mingfan_emit_remote_common
  printf 'remote_safe_directory %q\n' "$MINGFAN_MODEL_ROOT"
  printf 'remote_acquire_lock\n'
  printf 'remote_prepare_roots\n'
  printf 'remote_safe_directory %q\n' "$STAGING_PROJECT"
  printf 'remote_safe_directory %q\n' "$STAGING_DATA"
  printf 'remote_assert_regular %q %q\n' \
    "$STAGING_PROJECT/scripts/mingfan/remote_identity.py" "$STAGING_PROJECT"
  printf '/usr/bin/python3 %q publish-sync --staging-project %q --staging-data %q --project %q --data %q --revision %q --source-size %q --source-digest %q --reference-size %q --reference-digest %q\n' \
    "$STAGING_PROJECT/scripts/mingfan/remote_identity.py" \
    "$STAGING_PROJECT" "$STAGING_DATA" "$MINGFAN_PROJECT_ROOT" \
    "$MINGFAN_DATA_ROOT" "$PROJECT_REVISION" \
    "$SOURCE_SIZE" "$SOURCE_DIGEST" "$REFERENCE_SIZE" "$REFERENCE_DIGEST"
} | mingfan_ssh "bash -s" >/dev/null 2>&1; then
  :
else
  exit_code=$?
  if (( exit_code == 6 )); then
    REMOTE_CLEANUP_NEEDED=0
    printf '{"stage":"publication","status":"failed","exit_code":6,"reason":"rollback_incomplete","recovery_token":"%s","recovery_sources":"retained"}\n' \
      "$TRANSFER_ID" >&2
  else
    printf 'atomic remote publication failed with exit %d\n' "$exit_code" >&2
  fi
  exit "$exit_code"
fi
REMOTE_CLEANUP_NEEDED=0

printf '%s\n' '{"project":"published","media_count":2,"destinations":"redacted"}'
