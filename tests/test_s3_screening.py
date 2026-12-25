"""Study 3 base-rate 점검 진입점(`evidencegate.s3.screening`).

LLM 호출 없이 가짜 정책으로만 돈다.
"""

import hashlib
import io
import json
from pathlib import Path
from typing import Any

import pytest

from evidencegate.analysis import REPO_ROOT
from evidencegate.policy import PolicyTrace, StopReason, call_tool
from evidencegate.s3 import screening as sc
from evidencegate.s3 import settings as s3s
from evidencegate.skills import Skill
from opsworld.agent_env import AgentEnv

TAG = "gemma4:12b"
CELLS = [
    (f, lv)
    for f in ("bad_deployment", "dependency_failure", "traffic_spike")
    for lv in ("L1", "L2")
]
DIGEST = s3s.SCREENING_MODELS[0]["digest"]


def good_config(**changes: Any) -> dict[str, Any]:
    config: dict[str, Any] = {
        "type": "ollama",
        "model": TAG,
        "model_digest": DIGEST,
        "ollama_version": s3s.OLLAMA_VERSION,
        "think": False,
        "parallel": {
            "client_concurrency": s3s.PARALLEL,
            "server_num_parallel": s3s.PARALLEL,
        },
        "machine": dict(s3s.MACHINE),
    }
    config.update(changes)
    return config


class FakePolicy:
    """observe_only로 끝낸다(dependency_failure만 CD 참). LLM을 부르지 않는다."""

    policy_id = f"ollama:{TAG}"

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self.config = config or good_config()

    def run(self, env: AgentEnv, skill: Skill, alert: str, llm_seed: int) -> PolicyTrace:
        _, turn = call_tool(env, "observe_only", {"service_id": env.service_id})
        return PolicyTrace((turn,), 0, StopReason.ACTION)


class Probe:
    ratio, ratios, single_s, concurrent_s, max_ratio, parallel = 1.3, (1.3,), 5.0, 6.5, 1.68, True


def cli(tmp_path: Path, *args: str, policy: FakePolicy | None = None) -> tuple[int, str]:
    out = io.StringIO()
    code = sc.main(
        [
            *args,
            "--root",
            str(REPO_ROOT),
            "--runs-dir",
            str(tmp_path / "runs"),
            "--results-dir",
            str(tmp_path / "results"),
        ],
        policy_factory=lambda tag: policy or FakePolicy(),
        probe=lambda tag: Probe(),
        memory=lambda: {"swap_used_mb": 0.0},
        out=out,
        err=out,
    )
    return code, out.getvalue()


def test_seeds_outside_the_screening_range_are_refused() -> None:
    with pytest.raises(ValueError, match="screening range"):
        sc.check_seeds([("bad_deployment", "L1", 3_300_000)])
    with pytest.raises(ValueError, match="screening range"):
        sc.check_seeds([("bad_deployment", "L1", 1_999_999)])
    plan = sc.screening_plan(REPO_ROOT)
    assert [(b.name, b.split, b.repeat, len(b.cases)) for b in plan] == [
        ("S0", "s3_screening", 0, 120),
        ("S0", "s3_screening", 1, 120),
    ]
    seeds = {c[2] for b in plan for c in b.cases}
    assert min(seeds) == 2_000_000 and max(seeds) == 2_000_019


def test_criteria_are_written_once_with_their_sha256(tmp_path: Path) -> None:
    code, _ = cli(tmp_path, "write-criteria")
    assert code == 0
    path = tmp_path / "results" / "screening-criteria.json"
    digest = (tmp_path / "results" / "screening-criteria.json.sha256").read_text().split()[0]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
    data = json.loads(path.read_text())
    assert data["rules"]["max_mean_seconds"] == s3s.MAX_MEAN_SECONDS == 30.0
    assert data["rules"]["min_failure_cells"] == 2 and data["judgement"].startswith("point")
    code, text = cli(tmp_path, "write-criteria")
    assert code == 1 and "already exists" in text


def test_run_refuses_without_matching_criteria(tmp_path: Path) -> None:
    code, text = cli(tmp_path, "run", "--model", TAG)
    assert code == 1 and "criteria" in text
    cli(tmp_path, "write-criteria")
    path = tmp_path / "results" / "screening-criteria.json"
    path.write_text(path.read_text().replace("30.0", "40.0"))
    code, text = cli(tmp_path, "run", "--model", TAG)
    assert code == 1 and "criteria" in text
    assert not (tmp_path / "runs" / "s3_screening").exists()


@pytest.mark.parametrize(
    "change, name",
    [
        ({"ollama_version": "0.40.26"}, "ollama_version"),
        ({"model_digest": "0" * 64}, "model_digest"),
        ({"think": True}, "think"),
        ({"parallel": {"client_concurrency": 1, "server_num_parallel": 1}}, "parallel"),
        ({"machine": {"hw_model": "Mac16,1", "chip": "Apple M4"}}, "machine"),
    ],
)
def test_a_mismatched_setting_stops_the_run(
    tmp_path: Path, change: dict[str, Any], name: str
) -> None:
    cli(tmp_path, "write-criteria")
    code, text = cli(tmp_path, "run", "--model", TAG, policy=FakePolicy(good_config(**change)))
    assert code == 1 and f"FAIL {name}" in text
    assert not (tmp_path / "runs" / "s3_screening").exists()


def test_unknown_models_are_refused(tmp_path: Path) -> None:
    cli(tmp_path, "write-criteria")
    code, text = cli(tmp_path, "run", "--model", "gpt-oss:20b")
    assert code == 1 and "not a screening model" in text


def test_run_then_judge_writes_one_mechanical_result(tmp_path: Path) -> None:
    cli(tmp_path, "write-criteria")
    code, text = cli(tmp_path, "run", "--model", TAG)
    assert code == 0, text
    code, text = cli(tmp_path, "judge", "--model", TAG)
    assert code == 0, text
    out = tmp_path / "results" / "screening-gemma4-12b.json"
    result = json.loads(out.read_text())
    criteria = tmp_path / "results" / "screening-criteria.json"
    assert result["criteria_sha256"] == hashlib.sha256(criteria.read_bytes()).hexdigest()
    fp = result["fingerprint"]
    assert fp["hw_model"] == "Mac15,3" and fp["ollama_version"] == "0.40.3"
    assert fp["think"] is False and fp["server_num_parallel"] == 2
    assert fp["model_digest"] == DIGEST
    m = result["metrics"]
    assert m["episodes"] == 240
    assert m["cells"]["dependency_failure/L1"]["cd"] == 1.0
    assert m["cells"]["bad_deployment/L1"]["cd"] == 0.0
    # observe_only: CD 천장 칸 2(<3), 바닥 칸 4(>2) → 기계적으로 불합격
    assert result["checks"]["B3_ceiling_cells"]["pass"] is False
    assert result["checks"]["B5_floor_cells"]["pass"] is False
    assert result["checks"]["B1_format_errors"]["pass"] is True
    assert result["pass"] is False
    digest = (tmp_path / "results" / "screening-gemma4-12b.json.sha256").read_text().split()[0]
    assert hashlib.sha256(out.read_bytes()).hexdigest() == digest
    code, text = cli(tmp_path, "judge", "--model", TAG)
    assert code == 1 and "already exists" in text


def test_judge_refuses_an_incomplete_run(tmp_path: Path) -> None:
    cli(tmp_path, "write-criteria")
    code, text = cli(tmp_path, "judge", "--model", TAG)
    assert code == 1 and "no screening session" in text


def test_decide_is_mechanical_on_point_estimates() -> None:
    cells = {
        f"{f}/{lv}": {"cd": cd, "es": 0.0, "failures": int(cd < 1.0), "episodes": 40}
        for (f, lv), cd in zip(CELLS, [0.85, 0.90, 1.0, 1.0, 0.50, 0.05], strict=True)
    }
    metrics = {
        "episodes": 240,
        "format_error_rate": 0.02,
        "loop_completion": 0.98,
        "mean_seconds": 30.0,
        "swap_increase_mb": 0.0,
        "cells": cells,
    }
    checks, ok = sc.decide(metrics, sc.criteria_dict()["rules"])
    assert ok is True  # 경계값은 모두 통과 쪽(≤, ≥)
    metrics["mean_seconds"] = 30.01
    checks, ok = sc.decide(metrics, sc.criteria_dict()["rules"])
    assert ok is False and checks["B7_mean_seconds"]["pass"] is False
