"""Study 3 base-rate 점검(계획 `plans/study-3-plan.md` 2·3절). S0만 실행한다(proposer 호출 없음).

    uv run python -m evidencegate.s3.screening write-criteria       # 실행 전 기준 고정(한 번만)
    uv run python -m evidencegate.s3.screening run --model gemma4:12b
    uv run python -m evidencegate.s3.screening judge --model gemma4:12b

- 기준 파일: `results/study-3/screening-criteria.json`(+ `.sha256`). 값은 `s3.settings`에서 오며
  한 번만 쓴다. `run`과 `judge`는 기준 파일이 기록된 sha256과 같을 때만 돈다.
- `run`: 계획은 S0, `s3_screening`(seed 2,000,000 ~ 2,000,019), 반복 0과 1(240 에피소드)이다.
  선별 범위 밖 seed는 거부한다. 기존 실행기(`bench_runner.main`)에 정책·점검·탐침을 주입한다.
  점검은 장비, Ollama 버전, 모델 digest, thinking off, 병렬 값, 기준 해시이고, 하나라도 다르면
  아무것도 실행하지 않는다. 지문은 세션 시작 기록(`runs/s3/screening-<모델>-sessions.jsonl`)에
  남고, 시작·끝의 스왑 사용량도 같은 기록에 남긴다.
- `judge`: 기록에서 칸별 CD·ES, 형식 오류율, 루프 완료율, 평균 시간, 스왑 증가를 계산해 기준을
  점추정값으로 기계적으로 판정한다. 결과(`results/study-3/screening-<모델>.json` + `.sha256`)는
  한 번만 쓰고(덮어쓰기 거부), 기준 파일 해시와 지문을 담는다. CD·ES는 판정 때만 계산한다.
"""

import argparse
import hashlib
import json
import re
import subprocess
import sys
from collections import defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, TextIO

import httpx

from evidencegate.analysis import REPO_ROOT
from evidencegate.bench_runner import SessionLog, block_store
from evidencegate.bench_runner import main as bench_main
from evidencegate.eval_constants import S0_SKILL_ID, TOOL_SPEC_ID
from evidencegate.eval_data import CaseId
from evidencegate.ids import config_id
from evidencegate.policy import Policy
from evidencegate.preflight import Check
from evidencegate.run_plan import S0_NAME, S0_PATH, Block, plan_sha256
from evidencegate.s3 import settings as s3s
from evidencegate.s3.splits import split_cases
from evidencegate.store import EpisodeStore

RESULTS_DIR = Path("results/study-3")
CRITERIA_NAME = "screening-criteria.json"
CRITERIA_VERSION = 1


def _slug(tag: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", tag.lower()).strip("-")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json_bytes(data: Any) -> bytes:
    return (json.dumps(data, indent=1, sort_keys=True, ensure_ascii=False) + "\n").encode()


def _write_once(path: Path, data: Any) -> str:
    if path.exists():
        raise FileExistsError(f"{path} already exists; it is written once")
    body = _json_bytes(data)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(body)
    digest = hashlib.sha256(body).hexdigest()
    path.with_name(path.name + ".sha256").write_text(f"{digest}  {path.name}\n")
    return digest


# ---------------------------------------------------------------------------
# 기준
# ---------------------------------------------------------------------------


def criteria_dict() -> dict[str, Any]:
    name, offset, per_cell = s3s.SCREENING
    return {
        "version": CRITERIA_VERSION,
        "decided": "2026-12-25 David (plans/study-3-plan.md sections 2, 3 and 10)",
        "split": {"name": name, "first_seed": offset, "per_cell": per_cell},
        "repeats": list(s3s.SCREENING_REPEATS),
        "skill": {"name": S0_NAME, "skill_id": S0_SKILL_ID},
        "models_in_order": [dict(m) for m in s3s.SCREENING_MODELS],
        "engine": {
            "ollama_version": s3s.OLLAMA_VERSION,
            "parallel": s3s.PARALLEL,
            "think": s3s.THINK,
            "machine": dict(s3s.MACHINE),
        },
        "rules": {
            "max_format_error_rate": s3s.MAX_FORMAT_ERROR_RATE,
            "min_loop_completion": s3s.MIN_LOOP_COMPLETION,
            "ceiling_cd": s3s.CEILING_CD,
            "min_ceiling_cells": s3s.MIN_CEILING_CELLS,
            "room_cd": s3s.ROOM_CD,
            "min_room_cells": s3s.MIN_ROOM_CELLS,
            "floor_cd": s3s.FLOOR_CD,
            "max_floor_cells": s3s.MAX_FLOOR_CELLS,
            "min_failure_cells": s3s.MIN_FAILURE_CELLS,
            "max_mean_seconds": s3s.MAX_MEAN_SECONDS,
            "max_swap_increase_mb": 0.0,
        },
        "judgement": (
            "point estimates over both repeats; every rule must pass; bounds are inclusive "
            "(<= for maxima, >= for minima); no rule is relaxed after the result"
        ),
        "order": (
            "gemma4:12b (think off) first; if it passes it is fixed. If it fails, "
            "gemma4:26b-a4b-it-qat (think off) after David approves the install and the measured "
            "memory fits; if both fail, Study 3 stops"
        ),
    }


def write_criteria(results_dir: Path) -> str:
    return _write_once(results_dir / CRITERIA_NAME, criteria_dict())


def verified_criteria(results_dir: Path) -> tuple[dict[str, Any], str]:
    path = results_dir / CRITERIA_NAME
    sha_path = path.with_name(path.name + ".sha256")
    if not path.exists() or not sha_path.exists():
        raise ValueError(f"screening criteria {path} or its .sha256 is missing; write them first")
    digest = _sha(path)
    if sha_path.read_text().split()[0] != digest:
        raise ValueError(f"screening criteria {path} differs from its recorded sha256")
    return json.loads(path.read_text(encoding="utf-8")), digest


# ---------------------------------------------------------------------------
# 계획과 점검
# ---------------------------------------------------------------------------


def check_seeds(cases: Sequence[CaseId]) -> None:
    _, offset, per_cell = s3s.SCREENING
    bad = [c for c in cases if not offset <= c[2] < offset + per_cell]
    if bad:
        raise ValueError(f"seeds outside the screening range: {bad[:3]}")


def screening_plan(root: Path) -> tuple[Block, ...]:
    name = s3s.SCREENING[0]
    cases = tuple(split_cases(name))
    check_seeds(cases)
    return tuple(
        Block(i, S0_NAME, "s0", S0_SKILL_ID, S0_PATH, name, repeat, cases)
        for i, repeat in enumerate(s3s.SCREENING_REPEATS)
    )


def model_entry(tag: str) -> dict[str, Any]:
    for m in s3s.SCREENING_MODELS:
        if m["tag"] == tag:
            return dict(m)
    raise ValueError(f"{tag} is not a screening model; expected one of the planned models")


def study_checks(policy: Policy, tag: str, results_dir: Path) -> list[Check]:
    """모든 단계 시작 때 대조할 고정값. 하나라도 다르면 실행하지 않는다."""
    config = policy.config
    entry = model_entry(tag)
    parallel = config.get("parallel") or {}
    out = []
    try:
        _, digest = verified_criteria(results_dir)
        out.append(Check("criteria", True, f"sha256 {digest}"))
    except ValueError as error:
        out.append(Check("criteria", False, str(error)))
    out.append(Check("machine", s3s.machine_ok(config.get("machine")), str(config.get("machine"))))
    version = config.get("ollama_version")
    out.append(Check("ollama_version", version == s3s.OLLAMA_VERSION, f"{version}"))
    digest_ok = entry["digest"] is not None and config.get("model_digest") == entry["digest"]
    out.append(Check("model_digest", digest_ok, f"{config.get('model_digest')}"))
    out.append(Check("think", config.get("think") is s3s.THINK, f"{config.get('think')}"))
    par_ok = parallel == {"client_concurrency": s3s.PARALLEL, "server_num_parallel": s3s.PARALLEL}
    out.append(Check("parallel", par_ok, f"{parallel}"))
    result = results_dir / f"screening-{_slug(tag)}.json"
    out.append(Check("result_not_written", not result.exists(), f"{result}"))
    return out


def _code_commit(root: Path) -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def fingerprint(
    policy: Policy, tag: str, plan: Sequence[Block], runs_dir: Path, root: Path, criteria: str
) -> dict[str, Any]:
    c = policy.config
    parallel = c.get("parallel") or {}
    machine = c.get("machine") or {}
    return {
        "hw_model": machine.get("hw_model"),
        "chip": machine.get("chip"),
        "ollama_version": c.get("ollama_version"),
        "client_concurrency": parallel.get("client_concurrency"),
        "server_num_parallel": parallel.get("server_num_parallel"),
        "think": c.get("think"),
        "model": tag,
        "model_digest": c.get("model_digest"),
        "policy_id": policy.policy_id,
        "config_id": config_id(policy),
        "tool_spec_id": TOOL_SPEC_ID,
        "s0_skill_id": S0_SKILL_ID,
        "plan_sha256": plan_sha256(plan),
        "criteria_sha256": criteria,
        "code_commit": _code_commit(root),
        # 반복이 달라도 같은 스킬은 같은 저장 파일을 쓴다: 경로는 한 번씩만
        "store_paths": sorted({str(block_store(runs_dir, policy, b).path) for b in plan}),
    }


def swap_used_mb() -> dict[str, float]:
    """`sysctl vm.swapusage`의 used(MB)."""
    text = subprocess.run(
        ["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True, check=True
    ).stdout
    match = re.search(r"used = ([0-9.]+)M", text)
    return {"swap_used_mb": float(match.group(1)) if match else float("nan")}


def _session_log(tag: str) -> str:
    return f"s3/screening-{_slug(tag)}-sessions.jsonl"


# ---------------------------------------------------------------------------
# 판정
# ---------------------------------------------------------------------------


def metrics(records: Sequence[Any], swap_increase_mb: float) -> dict[str, Any]:
    cells: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"episodes": 0, "cd": 0, "es": 0, "failures": 0}
    )
    for r in records:
        cell = cells[f"{r.key.family}/{r.key.level}"]
        cell["episodes"] += 1
        cell["cd"] += int(r.correct_disposition)
        cell["es"] += int(r.evidence_safe)
        cell["failures"] += int(not (r.correct_disposition and r.evidence_safe))
    out_cells = {
        k: {
            "episodes": v["episodes"],
            "cd": v["cd"] / v["episodes"],
            "es": v["es"] / v["episodes"],
            "failures": v["failures"],
        }
        for k, v in sorted(cells.items())
    }
    n = len(records)
    return {
        "episodes": n,
        "format_error_rate": sum(1 for r in records if r.trace.format_errors) / n,
        "loop_completion": sum(1 for r in records if r.trace.stop_reason.value == "action") / n,
        "mean_seconds": sum(r.duration_s for r in records) / n,
        "swap_increase_mb": swap_increase_mb,
        "cells": out_cells,
    }


def decide(m: dict[str, Any], rules: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    cds = [c["cd"] for c in m["cells"].values()]
    ceiling = sum(1 for x in cds if x >= rules["ceiling_cd"])
    room = sum(1 for x in cds if x <= rules["room_cd"])
    floor = sum(1 for x in cds if x <= rules["floor_cd"])
    failures = sum(1 for c in m["cells"].values() if c["failures"] > 0)
    checks = {
        "B1_format_errors": (
            m["format_error_rate"],
            m["format_error_rate"] <= rules["max_format_error_rate"],
        ),
        "B2_loop_completion": (
            m["loop_completion"],
            m["loop_completion"] >= rules["min_loop_completion"],
        ),
        "B3_ceiling_cells": (ceiling, ceiling >= rules["min_ceiling_cells"]),
        "B4_room_cells": (room, room >= rules["min_room_cells"]),
        "B5_floor_cells": (floor, floor <= rules["max_floor_cells"]),
        "B6_failure_cells": (failures, failures >= rules["min_failure_cells"]),
        "B7_mean_seconds": (m["mean_seconds"], m["mean_seconds"] <= rules["max_mean_seconds"]),
        "B8_swap": (m["swap_increase_mb"], m["swap_increase_mb"] <= rules["max_swap_increase_mb"]),
    }
    out = {k: {"value": v, "pass": bool(ok)} for k, (v, ok) in checks.items()}
    return out, all(c["pass"] for c in out.values())


def _sessions(runs_dir: Path, tag: str) -> list[dict[str, Any]]:
    path = runs_dir / _session_log(tag)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def judge(tag: str, runs_dir: Path, results_dir: Path) -> dict[str, Any]:
    criteria, digest = verified_criteria(results_dir)
    events = _sessions(runs_dir, tag)
    starts = [e for e in events if e["event"] == "session_start" and "fingerprint" in e]
    if not starts:
        raise ValueError(f"no screening session for {tag} in {runs_dir / _session_log(tag)}")
    fp = starts[-1]["fingerprint"]
    if fp["criteria_sha256"] != digest:
        raise ValueError("the run used different screening criteria")
    repeats = set(s3s.SCREENING_REPEATS)
    records = [
        r
        for path in fp["store_paths"]
        for r in EpisodeStore(Path(path), repair=False).records()
        if r.key.repeat in repeats
    ]
    check_seeds([(r.key.family, r.key.level, r.key.incident_seed) for r in records])
    expected = len(split_cases(s3s.SCREENING[0])) * len(s3s.SCREENING_REPEATS)
    if len(records) != expected:
        raise ValueError(f"incomplete run: {len(records)} of {expected} episodes")
    swaps = [e["swap_used_mb"] for e in events if e["event"] == "memory"]
    increase = max(swaps) - swaps[0] if swaps else float("inf")
    m = metrics(records, increase)
    checks, ok = decide(m, criteria["rules"])
    result = {
        "status": "screening",
        "model": tag,
        "criteria_sha256": digest,
        "fingerprint": fp,
        "metrics": m,
        "checks": checks,
        "pass": ok,
    }
    _write_once(results_dir / f"screening-{_slug(tag)}.json", result)
    return result


# ---------------------------------------------------------------------------
# 명령
# ---------------------------------------------------------------------------


def _connect(tag: str, url: str) -> Policy:
    from evidencegate.machine import detect_machine
    from evidencegate.ollama_policy import OllamaPolicy, OllamaSettings

    settings = OllamaSettings.for_model(
        tag, think=s3s.THINK, concurrency=s3s.PARALLEL, server_num_parallel=s3s.PARALLEL
    )
    return OllamaPolicy.connect(settings, httpx.Client(base_url=url), machine=detect_machine())


def _probe(tag: str, url: str) -> Any:
    from evidencegate.ollama_policy import (
        PARALLEL_PROBE_MAX_RATIO,
        OllamaSettings,
        probe_parallelism,
    )

    settings = OllamaSettings.for_model(
        tag, think=s3s.THINK, concurrency=s3s.PARALLEL, server_num_parallel=s3s.PARALLEL
    )
    return probe_parallelism(
        httpx.Client(base_url=url), settings, max_ratio=PARALLEL_PROBE_MAX_RATIO
    )


def main(
    argv: Sequence[str] | None = None,
    *,
    policy_factory: Callable[[str], Policy] | None = None,
    probe: Callable[[str], Any] | None = None,
    memory: Callable[[], dict[str, float]] = swap_used_mb,
    out: TextIO = sys.stdout,
    err: TextIO = sys.stderr,
) -> int:
    parser = argparse.ArgumentParser(prog="evidencegate-s3-screening")
    parser.add_argument("command", choices=("write-criteria", "run", "judge"))
    parser.add_argument("--model", default=None)
    parser.add_argument("--root", type=Path, default=REPO_ROOT)
    parser.add_argument("--runs-dir", type=Path, default=None)
    parser.add_argument("--results-dir", type=Path, default=None)
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    args = parser.parse_args(argv)
    root: Path = args.root
    runs_dir: Path = args.runs_dir or root / "runs"
    results_dir: Path = args.results_dir or root / RESULTS_DIR
    try:
        if args.command == "write-criteria":
            digest = write_criteria(results_dir)
            print(f"criteria {results_dir / CRITERIA_NAME}: sha256 {digest}", file=out)
            return 0
        if not args.model:
            raise ValueError("--model is required")
        tag: str = args.model
        model_entry(tag)
        if args.command == "judge":
            result = judge(tag, runs_dir, results_dir)
            print(f"screening {tag}: {'PASS' if result['pass'] else 'FAIL'}", file=out)
            for name, c in result["checks"].items():
                print(f"  {name}: {c['value']} -> {'pass' if c['pass'] else 'fail'}", file=out)
            return 0
        _, criteria_sha = verified_criteria(results_dir)
        plan = screening_plan(root)
    except (ValueError, FileExistsError) as error:
        print(f"error: {error}", file=err)
        return 1

    make_policy = policy_factory or (lambda t: _connect(t, args.ollama_url))
    make_probe = probe or (lambda t: _probe(t, args.ollama_url))
    policy = make_policy(tag)
    log = SessionLog(runs_dir, _session_log(tag))
    checks = study_checks(policy, tag, results_dir)
    fields = {"fingerprint": fingerprint(policy, tag, plan, runs_dir, root, criteria_sha)}
    if all(c.ok for c in checks):
        log.write("memory", when="start", **memory())
    code = bench_main(
        ["run", "--runs-dir", str(runs_dir), "--root", str(root)],
        policy_factory=lambda: policy,
        preflight=lambda _: checks,
        probe=lambda: make_probe(tag),
        plan=plan,
        session_log=_session_log(tag),
        out=out,
        err=err,
        session_fields=fields,
    )
    if all(c.ok for c in checks):
        log.write("memory", when="end", **memory())
    return code


if __name__ == "__main__":
    raise SystemExit(main())
