from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest


@pytest.fixture
def fake_sample_environment(tmp_path: Path) -> tuple[Path, Path, Path]:
    sample = tmp_path / "sample"
    sample.mkdir()
    (sample / "source.mp4").write_bytes(b"source")
    (sample / "reference.mp4").write_bytes(b"reference")
    binaries = tmp_path / "bin"
    binaries.mkdir()
    fake_uv = binaries / "uv"
    fake_uv.write_text(
        """#!/usr/bin/env bash
set -euo pipefail
[[ "$1" == "run" ]]
shift
if [[ "$1" == "python" ]]; then
  shift
  exec python3 "$@"
fi
[[ "$1" == "badminton-highlight" ]]
shift
command=$1
shift
case "$command" in
  probe)
    if [[ "${FAKE_SAMPLE_MODE:-}" == "probe_fail" && "$1" == *rendered.mp4 ]]; then
      echo 'probe failed' >&2
      exit 2
    fi
    echo '{"duration_s":1.0,"has_audio":true}'
    ;;
  recover-edl)
    while [[ $# -gt 0 ]]; do
      if [[ "$1" == "--output" ]]; then output=$2; shift 2; else shift; fi
    done
    mkdir -p "$(dirname "$output")"
    echo '{"coverage":1.0,"matches":[],"unmatched":[]}' >"$output"
    echo '{"coverage":1.0,"matches":[],"unmatched":[]}'
    ;;
  analyze)
    if [[ "${FAKE_SAMPLE_MODE:-}" == "zero_selection" ]]; then
      echo '{"job_id":"job-1","status":"review_ready","cache_hits":0,"rallies":[],"selection":{"rally_ids":[]},"warnings":[]}'
    else
      echo '{"job_id":"job-1","status":"review_ready","cache_hits":0,"rallies":[{"rally_id":"r1"}],"selection":{"rally_ids":["r1"]},"warnings":[]}'
    fi
    ;;
  render)
    if [[ "${FAKE_SAMPLE_MODE:-}" == "missing_artifact" ]]; then
      echo '{"status":"succeeded","artifact":"","verification":{"ok":true}}'
    else
      artifact="${FAKE_RENDER_ARTIFACT:?}"
      : >"$artifact"
      printf '{"status":"succeeded","artifact":"%s","verification":{"ok":true}}\n' "$artifact"
    fi
    ;;
esac
""",
        encoding="utf-8",
    )
    fake_uv.chmod(0o755)
    return sample, binaries, tmp_path / "rendered.mp4"


@pytest.mark.parametrize(
    ("mode", "expected_reason", "expected_probe_status"),
    [
        ("zero_selection", "no selected rallies", None),
        ("missing_artifact", "render returned no artifact", None),
        ("probe_fail", "rendered artifact probe failed", "failed"),
    ],
)
def test_verify_sample_fails_without_a_probed_rendered_artifact(
    fake_sample_environment: tuple[Path, Path, Path],
    tmp_path: Path,
    mode: str,
    expected_reason: str,
    expected_probe_status: str | None,
) -> None:
    sample, binaries, artifact = fake_sample_environment
    run_root = tmp_path / f"run-{mode}"
    environment = {
        **os.environ,
        "PATH": f"{binaries}:{os.environ['PATH']}",
        "BADMINTON_SAMPLE_DIR": str(sample),
        "BADMINTON_SAMPLE_RUN_ROOT": str(run_root),
        "FAKE_SAMPLE_MODE": mode,
        "FAKE_RENDER_ARTIFACT": str(artifact),
    }

    result = subprocess.run(
        ["bash", "scripts/verify_sample.sh"],
        cwd=Path(__file__).parents[1],
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    payload = json.loads((run_root / "validation.json").read_text(encoding="utf-8"))
    stages = {stage["stage"]: stage for stage in payload["stages"]}

    assert result.returncode != 0
    assert payload["render"]["status"] == "failed"
    assert payload["render"]["reason"] == expected_reason
    if expected_probe_status is None:
        assert "probe_render" not in stages
    else:
        assert stages["probe_render"]["status"] == expected_probe_status
