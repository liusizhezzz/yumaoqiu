#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
api_host="${BADMINTON_API_HOST:-127.0.0.1}"
api_port="${BADMINTON_API_PORT:-8000}"
web_host="${BADMINTON_WEB_HOST:-127.0.0.1}"
web_port="${BADMINTON_WEB_PORT:-5173}"
storage_root="${BADMINTON_STORAGE_ROOT:-${repo_root}/storage}"
api_pid=""
web_pid=""

cleanup() {
  local exit_code=$?
  trap - EXIT INT TERM
  if [[ -n "${web_pid}" ]] && kill -0 "${web_pid}" 2>/dev/null; then
    kill "${web_pid}" 2>/dev/null || true
    wait "${web_pid}" 2>/dev/null || true
  fi
  if [[ -n "${api_pid}" ]] && kill -0 "${api_pid}" 2>/dev/null; then
    kill "${api_pid}" 2>/dev/null || true
    wait "${api_pid}" 2>/dev/null || true
  fi
  exit "${exit_code}"
}
trap cleanup EXIT INT TERM

cd "${repo_root}"
uv run badminton-highlight serve \
  --host "${api_host}" \
  --port "${api_port}" \
  --storage-root "${storage_root}" &
api_pid=$!

health_url="http://${api_host}:${api_port}/api/health"
for _ in $(seq 1 120); do
  if ! kill -0 "${api_pid}" 2>/dev/null; then
    wait "${api_pid}"
  fi
  if curl --fail --silent --show-error "${health_url}" >/dev/null; then
    break
  fi
  sleep 0.25
done
curl --fail --silent --show-error "${health_url}" >/dev/null

cd "${repo_root}/web"
npm run dev -- --host "${web_host}" --port "${web_port}" &
web_pid=$!
printf 'API: http://%s:%s\nUI:  http://%s:%s\n' \
  "${api_host}" "${api_port}" "${web_host}" "${web_port}"
wait "${web_pid}"
