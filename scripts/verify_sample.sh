#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
sample_dir="${BADMINTON_SAMPLE_DIR:-/path/to/private/sample}"
source_video="${sample_dir}/source.mp4"
reference_video="${sample_dir}/reference.mp4"
run_root="${BADMINTON_SAMPLE_RUN_ROOT:-${repo_root}/results/task-8-sample}"
storage_root="${BADMINTON_SAMPLE_STORAGE_ROOT:-${run_root}/storage}"
logs_dir="${run_root}/logs"
summary_jsonl="${run_root}/stages.jsonl"
validation_json="${run_root}/validation.json"
analysis_json="${run_root}/analysis.json"
edl_json="${run_root}/reference-edl.json"
overall_exit=0

mkdir -p "${logs_dir}"
: >"${summary_jsonl}"

run_stage() {
  local stage=$1
  shift
  local started elapsed exit_code status log_file
  log_file="${logs_dir}/${stage}.log"
  started=$(date +%s)
  set +e
  "$@" >"${log_file}" 2>&1
  exit_code=$?
  set -e
  elapsed=$(( $(date +%s) - started ))
  status="passed"
  if [[ ${exit_code} -ne 0 ]]; then
    status="failed"
    overall_exit=1
  fi
  printf '{"stage":"%s","status":"%s","exit_code":%d,"elapsed_s":%d,"log":"%s"}\n' \
    "${stage}" "${status}" "${exit_code}" "${elapsed}" "${log_file}" | tee -a "${summary_jsonl}"
}

if [[ ! -f "${source_video}" || ! -f "${reference_video}" ]]; then
  printf 'sample media missing under %s\n' "${sample_dir}" >&2
  exit 2
fi

cd "${repo_root}"
run_stage probe_source uv run badminton-highlight probe "${source_video}"
run_stage probe_reference uv run badminton-highlight probe "${reference_video}"
run_stage recover_edl uv run badminton-highlight recover-edl \
  --source "${source_video}" --highlight "${reference_video}" --output "${edl_json}"
run_stage analyze uv run badminton-highlight analyze "${source_video}" \
  --target-seconds "${BADMINTON_TARGET_SECONDS:-60}" \
  --weights '{"multishot":0.25,"smash":0.20,"movement":0.15,"shuttle_speed":0.20,"transition":0.15,"placement":0.05}' \
  --config '{"roi":[0,0,960,544]}' \
  --storage-root "${storage_root}"

if [[ -s "${logs_dir}/analyze.log" ]]; then
  cp "${logs_dir}/analyze.log" "${analysis_json}"
fi

job_id=""
selected_count=0
analysis_cache_hits=null
if [[ -s "${analysis_json}" ]]; then
  set +e
  read -r job_id selected_count analysis_cache_hits < <(
    uv run python -c 'import json,sys; p=json.load(open(sys.argv[1])); print(p.get("job_id", ""), len(p.get("selection", {}).get("rally_ids", [])), p.get("cache_hits", "null"))' "${analysis_json}"
  )
  parse_exit=$?
  set -e
  if [[ ${parse_exit} -ne 0 ]]; then
    overall_exit=1
  fi
fi

render_status="failed"
render_reason=""
render_exit=null
artifact=""
if [[ -z "${job_id}" ]]; then
  render_reason="analysis returned no job id"
  overall_exit=1
elif [[ ${selected_count} -le 0 ]]; then
  render_reason="no selected rallies"
  overall_exit=1
else
  run_stage render uv run badminton-highlight render \
    --job-id "${job_id}" --storage-root "${storage_root}"
  render_exit=$(uv run python -c 'import json,sys; rows=[json.loads(x) for x in open(sys.argv[1])]; print(next(x["exit_code"] for x in rows if x["stage"]=="render"))' "${summary_jsonl}")
  if [[ "${render_exit}" == "0" ]]; then
    artifact=$(uv run python -c 'import json,sys; print(json.load(open(sys.argv[1])).get("artifact", ""))' "${logs_dir}/render.log")
    if [[ -n "${artifact}" ]]; then
      run_stage probe_render uv run badminton-highlight probe "${artifact}"
      probe_exit=$(uv run python -c 'import json,sys; rows=[json.loads(x) for x in open(sys.argv[1])]; print(next(x["exit_code"] for x in rows if x["stage"]=="probe_render"))' "${summary_jsonl}")
      if [[ "${probe_exit}" == "0" ]]; then
        render_status="passed"
      else
        render_reason="rendered artifact probe failed"
      fi
    else
      render_reason="render returned no artifact"
      overall_exit=1
    fi
  else
    render_reason="render command failed"
  fi
fi

uv run python - "${summary_jsonl}" "${edl_json}" "${analysis_json}" \
  "${validation_json}" "${job_id}" "${selected_count}" "${analysis_cache_hits}" \
  "${render_status}" "${render_reason}" "${render_exit}" "${artifact}" <<'PY'
import json
import sys
from pathlib import Path

stages_path, edl_path, analysis_path, output_path = map(Path, sys.argv[1:5])
(
    job_id,
    selected_count,
    cache_hits,
    render_status,
    render_reason,
    render_exit,
    artifact,
) = sys.argv[5:]
stages = [json.loads(line) for line in stages_path.read_text().splitlines() if line]
edl = json.loads(edl_path.read_text()) if edl_path.is_file() else None
analysis = json.loads(analysis_path.read_text()) if analysis_path.is_file() else None
payload = {
    "schema": "badminton-highlight-sample-validation",
    "version": 1,
    "stages": stages,
    "reference_edl": {
        "status": "measured" if edl else "failed",
        "coverage": edl.get("coverage") if edl else None,
        "note": "reference EDL coverage is not rally recall",
    },
    "analysis": {
        "status": analysis.get("status") if analysis else "failed",
        "job_id": job_id or None,
        "rally_count": len(analysis.get("rallies", [])) if analysis else None,
        "selected_count": int(selected_count),
        "cache_hits": None if cache_hits == "null" else int(cache_hits),
        "warnings": analysis.get("warnings", []) if analysis else [],
    },
    "render": {
        "status": render_status,
        "reason": render_reason or None,
        "exit_code": None if render_exit == "null" else int(render_exit),
        "artifact": artifact or None,
    },
    "rally_metrics": {
        "status": "not_evaluated",
        "reason": "complete human rally truth was not provided",
        "recall": None,
        "boundary_median_abs_error_s": None,
        "boundary_p90_abs_error_s": None,
    },
    "retained_idle_ratio": {"status": "not_evaluated", "value": None},
    "top_10_acceptance_rate": {"status": "not_evaluated", "value": None},
    "local_browser_gate": "not_evaluated",
    "cloud_gate": "out_of_scope",
}
output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
print(json.dumps(payload, ensure_ascii=False, sort_keys=True))
PY

exit "${overall_exit}"
