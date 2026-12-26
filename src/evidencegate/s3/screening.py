"""Study 3 base-rate 점검(계획 `plans/study-3-plan.md` 2·3·11절). S0만 실행한다(proposer 호출 없음).

    uv run python -m evidencegate.s3.screening write-criteria       # 실행 전 기준 v3 고정(한 번만)
    uv run python -m evidencegate.s3.screening run --model <태그>
    uv run python -m evidencegate.s3.screening judge --model <태그>

- 기준: v1과 v2(`screening-criteria.json`, `screening-criteria.v2.json`)는 그대로 보존한다. v2
  점검은 2026-12-26에 B8 미달로 끝났다. v3(`screening-criteria.v3.json` + `.sha256`)는 사전 등록
  이탈로 한 번만 하는 재점검의 기준이다. 기준 수치는 v2와 같고, 실행 환경 절차(`s3.environment`)와
  새 seed만 더한다. `run`과 `judge`는 v3가 기록된 sha256과 같고 수치가 v2와 같을 때만 돈다.
- `run`: 계획은 S0, `s3_screening_v3`(seed 2,002,000 ~ 2,002,019) 반복 0·1(240 에피소드)과, 같은
  seed 재실행 `s3_screening_v3_replay`(앞 칸당 5개, 반복 0, 30 에피소드)다. 선별 범위 밖 seed는
  거부한다. 점검(장비, Ollama 버전, 서버 실행 주체와 설정, 모델 digest, 엔진, thinking off, 병렬 값,
  기준 해시, 실행 환경 절차) 중 하나라도 다르면 아무것도 실행하지 않는다.
- 재점검은 한 번이다. v3 세션이 한 번이라도 시작되었으면 다시 시작하지 않는다(중단도 1회로 센다).
- 동시 1 모델은 병렬 탐침 없이 `run_blocks`를 작업자 1로 돌린다. 동시 2 모델은 병렬 탐침을 통과해야
  한다(`bench_runner.main`).
- 판정용 값은 실행이 실제로 시작된 세션에만 남긴다: 시작 스왑은 세션 시작 기록(지문과 함께), 끝
  스왑은 같은 세션 번호의 `memory_end` 기록. 사전 점검이나 병렬 탐침에서 멈춘 시도는 아무 값도
  남기지 않는다.
- 실행 중 러너 footprint와 스왑의 주기 기록은 `runs/s3/screening-v3-<모델>-monitor.jsonl`에 두고,
  요약만 결과에 적는다. B8은 v2와 같이 (끝 - 시작) 스왑으로 판정한다.
- `judge`: 칸별 CD·ES, 형식 오류율, 루프 완료율, 평균 시간, 스왑 증가로 기준을 점추정값으로
  기계적으로 판정한다. 같은 seed 재실행의 최종 행동·도구 호출 순서 일치율은 기술 통계로만 적는다.
  결과는 한 번만 쓰고(덮어쓰기 거부), 기준 해시와 지문을 담는다.
"""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from collections import defaultdict
from collections.abc import Callable, Sequence
from datetime import datetime
from itertools import pairwise
from pathlib import Path
from typing import Any, TextIO

import httpx

from evidencegate.analysis import REPO_ROOT
from evidencegate.bench_runner import (
    BenchStopped,
    SessionLog,
    block_store,
    run_blocks,
    status_line,
)
from evidencegate.bench_runner import main as bench_main
from evidencegate.eval_constants import S0_SKILL_ID, TOOL_SPEC_ID
from evidencegate.eval_data import CaseId
from evidencegate.ids import config_id
from evidencegate.policy import Policy
from evidencegate.preflight import Check, preflight_ok
from evidencegate.run_plan import S0_NAME, S0_PATH, Block, plan_sha256
from evidencegate.s3 import environment as s3env
from evidencegate.s3 import settings as s3s
from evidencegate.s3.splits import split_cases
from evidencegate.store import EpisodeStore

RESULTS_DIR = Path("results/study-3")
V1_NAME = "screening-criteria.json"
V1_SHA256 = "3118a4f26b31fe1932bdeb300661489d8122230ae2d3be9f5bc1bb15840a9011"
V2_NAME = "screening-criteria.v2.json"
V2_SHA256 = "01528a7dde7a842791aec10cc712c4666a91041f9584713257b03d8309d7b72c"
V2_RESULT_NAME = "screening-gemma4-12b.json"  # v2 점검 결과(미달, 보존)
V2_RESULT_SHA256 = "71826bfe75ec1a801287aa49d9f2ef0f86b1bd15ed5f2df9f1d2f9a8a9827cd4"
CRITERIA_NAME = "screening-criteria.v3.json"
# v1 파일에 없는 값: v1의 사전 점검(2026-12-25) 때의 실제 상태(보고서 2026-12-26-01)
V1_ENGINE = "mlx"
V1_LAUNCHER = "Ollama app"
CHANGE_REASON = (
    "v1 사전 점검 실패: MLX 병렬 미지원. v2 준비 중 qat 탐침 미달 → 사전 규칙에 따라 MLX·동시성 1. "
    "점검 데이터 없음"
)
PROBED_CONCURRENCY = 2  # bench_runner.main이 쓰는 동시 수(고정, 병렬 탐침 있음)


def slug(tag: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", tag.lower()).strip("-")


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def json_bytes(data: Any) -> bytes:
    return (json.dumps(data, indent=1, sort_keys=True, ensure_ascii=False) + "\n").encode()


def write_once(path: Path, data: Any) -> str:
    if path.exists():
        raise FileExistsError(f"{path} already exists; it is written once")
    body = json_bytes(data)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(body)
    digest = hashlib.sha256(body).hexdigest()
    path.with_name(path.name + ".sha256").write_text(f"{digest}  {path.name}\n")
    return digest


# ---------------------------------------------------------------------------
# 기준
# ---------------------------------------------------------------------------


def _fixed(results_dir: Path, name: str, sha256: str) -> dict[str, Any]:
    path = results_dir / name
    if not path.exists() or file_sha256(path) != sha256:
        raise ValueError(f"criteria {path} is missing or differs from {sha256}")
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


def _first_model() -> dict[str, Any]:
    model = dict(s3s.SCREENING_MODELS[0])
    if model["digest"] is None:
        raise ValueError(
            f"{model['tag']}: model digest is not fixed yet (pull and record it first)"
        )
    return model


def criteria_v2(results_dir: Path) -> dict[str, Any]:
    v1 = _fixed(results_dir, V1_NAME, V1_SHA256)
    model = _first_model()
    old = v1["models_in_order"][0]
    concurrency = model["client_concurrency"]
    changed = {
        "model_tag": {"v1": old["tag"], "v2": model["tag"]},
        "model_digest": {"v1": old["digest"], "v2": model["digest"]},
        "engine": {"v1": V1_ENGINE, "v2": model["engine"]},
        "client_concurrency": {"v1": v1["engine"]["parallel"], "v2": concurrency},
        "server_launcher": {"v1": V1_LAUNCHER, "v2": s3s.SERVER_LAUNCHER},
    }
    engine = {k: v for k, v in v1["engine"].items() if k != "parallel"}
    data = dict(v1)
    data.update(
        {
            "version": 2,
            "decided": "2026-12-26 David (plans/study-3-plan.md section 16)",
            "supersedes": {"file": V1_NAME, "sha256": V1_SHA256},
            "change_reason": CHANGE_REASON,
            "changed": changed,
            "differs_from_v1": sorted(k for k, v in changed.items() if v["v1"] != v["v2"]),
            "models_in_order": [dict(m) for m in s3s.SCREENING_MODELS],
            "not_used": [dict(m) for m in s3s.NOT_USED_MODELS],
            "engine": {
                **engine,
                "runner": model["engine"],
                "client_concurrency": concurrency,
                "server_num_parallel": s3s.SERVER_NUM_PARALLEL,
                "server_launcher": s3s.SERVER_LAUNCHER,
            },
            "descriptive": {
                "same_seed_replay": {
                    "split": s3s.REPLAY_SPLIT,
                    "per_cell": s3s.REPLAY_PER_CELL,
                    "repeat": 0,
                    "measures": ["same final action", "same tool call sequence"],
                    "role": "descriptive only; not a pass criterion",
                }
            },
        }
    )
    return data


def _deviation() -> dict[str, Any]:
    return {
        "cause": {
            "result": {"file": V2_RESULT_NAME, "sha256": V2_RESULT_SHA256},
            "text": "v2 점검(2026-12-26)은 B1~B7을 통과하고 B8에서 미달했다(스왑 0 → 3,399 MB, "
            "기준 0). MLX 러너의 메모리가 첫 요청 뒤 약 35초 만에 7.56 GiB에서 15.09 GiB로 늘어 "
            "그 뒤 일정했고, 최대 footprint 16.3 GiB가 적재 직전 여유 메모리 13.1 GiB를 넘었다. "
            "주원인은 Ollama 메모리 증가이고, 다른 앱이 쓰던 메모리가 여유를 줄였다.",
        },
        "why_a_rerun": "B8은 이 장비에서 실행할 수 있는지를 보는 기준이고, Study 3의 가설(채택 "
        "게이트의 성능)이나 정책의 정답률과 무관하다. v2는 실행 환경을 정하지 않았다. 다만 "
        "재점검은 v2 결과를 본 뒤의 결정이므로 사전 등록 이탈로 기록하고, 결과를 보고할 때 v2 "
        "미달을 함께 적는다.",
        "limit": "재점검은 1회다. 기준 수치는 v2와 같고 B1~B8을 모두 다시 판정한다. 시작한 세션이 "
        "중단되면 이어서 돌리지 않고 미달로 본다. 미달이면 Study 3을 중단한다.",
        "seeds": "v2의 B1~B7 결과를 이미 보았고 같은 seed 재실행이 30/30 같았으므로, 같은 seed로는 "
        "B1~B7을 새로 판정할 수 없다. 겹치지 않는 새 seed를 쓴다.",
    }


def criteria_v3(results_dir: Path) -> dict[str, Any]:
    """v2의 수치에 실행 환경 절차, 새 seed, 재점검 1회 제한만 더한다."""
    v2 = _fixed(results_dir, V2_NAME, V2_SHA256)
    dropped = ("changed", "differs_from_v1", "change_reason")
    name, first_seed, per_cell = s3s.SCREENING_V3
    replay = {**v2["descriptive"]["same_seed_replay"], "split": s3s.REPLAY_SPLIT_V3}
    return {
        **{k: v for k, v in v2.items() if k not in dropped},
        "version": 3,
        "decided": "2026-12-26 David (plans/study-3-plan.md section 18)",
        "supersedes": {"file": V2_NAME, "sha256": V2_SHA256},
        "differs_from_v2": [
            "environment",
            "models_in_order",
            "on_fail",
            "max_started_sessions",
            "split",
        ],
        "deviation": _deviation(),
        "split": {"name": name, "first_seed": first_seed, "per_cell": per_cell},
        "max_started_sessions": 1,
        "on_fail": "Study 3 stops; no further rerun and no other model",
        "order": "gemma4:12b (think off) only; gemma4:26b-a4b-it-qat is not installed or measured",
        "models_in_order": [_first_model()],
        "not_used": [dict(m) for m in s3s.NOT_USED_MODELS_V3],
        "environment": {
            "procedure": [
                "reboot, then start within max_uptime_s of the boot",
                "run only the terminal ollama serve (under caffeinate) and this runner",
                "swap in use is zero at the start; memory (vm_stat) is recorded before the start",
                "the runner footprint and swap are recorded at a fixed interval during the run",
            ],
            "max_uptime_s": s3s.ENV_MAX_UPTIME_S,
            "swap_used_mb_at_start": 0.0,
            "allowed_apps": list(s3s.ENV_ALLOWED_APPS),
            "allowed_background_agents": list(s3s.ENV_ALLOWED_AGENTS),
            "monitor": {
                "interval_s": s3s.MONITOR_INTERVAL_S,
                "fields": ["runner_footprint_mb", "swap_used_mb"],
                "role": "descriptive only; B8 keeps the v2 measure (swap at end minus at start)",
            },
        },
        "descriptive": {**v2["descriptive"], "same_seed_replay": replay},
    }


def write_criteria(results_dir: Path) -> str:
    return write_once(results_dir / CRITERIA_NAME, criteria_v3(results_dir))


def verified_criteria(results_dir: Path) -> tuple[dict[str, Any], str]:
    """기준 v3만 받는다(v1·v2는 보존만, 실행에 쓰지 않는다)."""
    path = results_dir / CRITERIA_NAME
    sha_path = path.with_name(path.name + ".sha256")
    if not path.exists() or not sha_path.exists():
        raise ValueError(f"screening criteria {path} or its .sha256 is missing; write them first")
    digest = file_sha256(path)
    if sha_path.read_text().split()[0] != digest:
        raise ValueError(f"screening criteria {path} differs from its recorded sha256")
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    if data.get("version") != 3 or data.get("supersedes", {}).get("sha256") != V2_SHA256:
        raise ValueError(f"screening criteria {path} is not the v3 that supersedes v2")
    if data["rules"] != _fixed(results_dir, V2_NAME, V2_SHA256)["rules"]:
        raise ValueError(f"screening criteria {path} has rules that differ from v2")
    return data, digest


# ---------------------------------------------------------------------------
# 계획과 점검
# ---------------------------------------------------------------------------


def check_seeds(cases: Sequence[CaseId]) -> None:
    _, offset, per_cell = s3s.SCREENING_V3
    bad = [c for c in cases if not offset <= c[2] < offset + per_cell]
    if bad:
        raise ValueError(f"seeds outside the screening range: {bad[:3]}")


def screening_plan(root: Path) -> tuple[Block, ...]:
    name = s3s.SCREENING_V3[0]
    cases = tuple(split_cases(name))
    replay = tuple(split_cases(s3s.REPLAY_SPLIT_V3))
    check_seeds(cases + replay)
    blocks = [
        Block(i, S0_NAME, "s0", S0_SKILL_ID, S0_PATH, name, repeat, cases)
        for i, repeat in enumerate(s3s.SCREENING_REPEATS)
    ]
    blocks.append(
        Block(len(blocks), S0_NAME, "s0", S0_SKILL_ID, S0_PATH, s3s.REPLAY_SPLIT_V3, 0, replay)
    )
    return tuple(blocks)


def model_entry(tag: str) -> dict[str, Any]:
    for m in s3s.SCREENING_MODELS:
        if m["tag"] == tag:
            return dict(m)
    raise ValueError(f"{tag} is not a screening model; expected one of the planned models")


def runner_of(tag: str, url: str) -> str:
    """Ollama `/api/tags`의 `details.runner`(llamacpp / mlx). 모델을 실행하지 않는다."""
    models = httpx.get(f"{url}/api/tags", timeout=10).json().get("models", [])
    for m in models:
        if tag in (m.get("name"), m.get("model")):
            return str(m.get("details", {}).get("runner", "unknown"))
    return "missing"


_CONFIG_LINE = re.compile(r'^time=(\S+) .*msg="server config" env="map\[(.*)\]"')
_PS_LINE = re.compile(r"^\s*\d+\s+(\w{3} \w{3}\s+\d+ [\d:]{8} \d{4})\s+(.*)$")
_SERVE = re.compile(r"^(\S*/)?ollama serve\b")
_APP = re.compile(r"^\S*Ollama\.app/Contents/MacOS/")


def _last_config(log: Path) -> tuple[datetime | None, str]:
    found: tuple[datetime | None, str] = (None, "")
    if log.exists():
        with log.open(encoding="utf-8", errors="replace") as lines:
            for line in lines:
                if match := _CONFIG_LINE.match(line):
                    found = (datetime.fromisoformat(match.group(1)), match.group(2))
    return found


def server_record(log: Path, ps: str, home: Path) -> dict[str, Any]:
    """실행 주체(프로세스 목록)와 서버 로그 마지막 설정 줄의 고정 항목. 지금 떠 있는 서버의 줄이
    아니면(시작 시각이 다르면) "stale log"다."""
    logged_at, env = _last_config(log)
    config = {}
    for name in s3s.SERVER_CONFIG:
        if match := re.search(rf"(?:^| ){name}:(\S*)", env):
            config[name] = match.group(1).replace(str(home), "~", 1)
    processes = [m.groups() for line in ps.splitlines() if (m := _PS_LINE.match(line))]
    serves = [started for started, command in processes if _SERVE.match(command)]
    if any(_APP.match(command) for _, command in processes):
        launcher = "app"
    elif not serves:
        launcher = "no server"
    elif len(serves) > 1:
        launcher = f"{len(serves)} servers"
    else:
        started = datetime.strptime(serves[0], "%a %b %d %H:%M:%S %Y")
        gap = (
            abs((logged_at.replace(tzinfo=None) - started).total_seconds())
            if logged_at
            else float("inf")
        )
        launcher = s3s.SERVER_LAUNCHER if gap <= s3s.SERVER_START_TOLERANCE_S else "stale log"
    return {"launcher": launcher, "config": config}


def current_server() -> dict[str, Any]:
    ps = subprocess.run(
        ["ps", "-axo", "pid=,lstart=,command="],
        capture_output=True,
        text=True,
        errors="replace",
        check=True,
        env={**os.environ, "LC_ALL": "C"},
    ).stdout
    return server_record(s3s.SERVER_LOG, ps, Path.home())


def server_checks(server: dict[str, Any]) -> list[Check]:
    launcher, config = server["launcher"], server["config"]
    diff = {k: config.get(k) for k, v in s3s.SERVER_CONFIG.items() if config.get(k) != v}
    return [
        Check("server_launcher", launcher == s3s.SERVER_LAUNCHER, launcher),
        Check("server_config", not diff, f"differs: {diff}" if diff else "as fixed"),
    ]


def policy_checks(policy: Policy, tag: str, engine: str, server: dict[str, Any]) -> list[Check]:
    """모든 단계 시작 때 대조할 정책·서버 고정값. 하나라도 다르면 실행하지 않는다."""
    config = policy.config
    entry = model_entry(tag)
    parallel = config.get("parallel") or {}
    out = []
    out.append(Check("machine", s3s.machine_ok(config.get("machine")), str(config.get("machine"))))
    version = config.get("ollama_version")
    out.append(Check("ollama_version", version == s3s.OLLAMA_VERSION, f"{version}"))
    out.extend(server_checks(server))
    digest_ok = entry["digest"] is not None and config.get("model_digest") == entry["digest"]
    out.append(Check("model_digest", digest_ok, f"{config.get('model_digest')}"))
    out.append(Check("engine", engine == entry["engine"], f"{engine} (expected {entry['engine']})"))
    out.append(Check("think", config.get("think") is s3s.THINK, f"{config.get('think')}"))
    want = {
        "client_concurrency": entry["client_concurrency"],
        "server_num_parallel": s3s.SERVER_NUM_PARALLEL,
    }
    out.append(Check("parallel", parallel == want, f"{parallel}"))
    return out


def study_checks(
    policy: Policy,
    tag: str,
    results_dir: Path,
    engine: str,
    server: dict[str, Any],
    environment: dict[str, Any],
    swap_mb: float,
    started: int,
) -> list[Check]:
    """base-rate 점검의 시작 점검: 기준 해시, 정책·서버 고정값, 실행 환경, 첫 시도, 결과 없음."""
    try:
        _, digest = verified_criteria(results_dir)
        criteria = Check("criteria", True, f"sha256 {digest}")
    except ValueError as error:
        criteria = Check("criteria", False, str(error))
    result = result_path(results_dir, tag)
    return [
        criteria,
        *policy_checks(policy, tag, engine, server),
        *s3env.environment_checks(environment, swap_mb),
        Check("first_attempt", started == 0, f"{started} started session(s); one is allowed"),
        Check("result_not_written", not result.exists(), f"{result}"),
    ]


def _code_commit(root: Path) -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _paths(policy: Policy, plan: Sequence[Block], runs_dir: Path, split: str) -> list[str]:
    # 반복이 달라도 같은 스킬·같은 split은 같은 저장 파일을 쓴다: 경로는 한 번씩만
    return sorted({str(block_store(runs_dir, policy, b).path) for b in plan if b.split == split})


def base_fingerprint(
    policy: Policy,
    tag: str,
    plan: Sequence[Block],
    root: Path,
    criteria: str,
    engine: str,
    server: dict[str, Any],
) -> dict[str, Any]:
    """모든 단계가 함께 쓰는 지문 필드(기록 경로는 단계마다 더한다)."""
    c = policy.config
    parallel = c.get("parallel") or {}
    machine = c.get("machine") or {}
    return {
        "hw_model": machine.get("hw_model"),
        "chip": machine.get("chip"),
        "ollama_version": c.get("ollama_version"),
        "server": server,
        "engine": engine,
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
    }


def fingerprint(
    policy: Policy,
    tag: str,
    plan: Sequence[Block],
    runs_dir: Path,
    root: Path,
    criteria: str,
    engine: str,
    server: dict[str, Any],
) -> dict[str, Any]:
    return {
        **base_fingerprint(policy, tag, plan, root, criteria, engine, server),
        "store_paths": _paths(policy, plan, runs_dir, s3s.SCREENING_V3[0]),
        "replay_store_paths": _paths(policy, plan, runs_dir, s3s.REPLAY_SPLIT_V3),
    }


def result_path(results_dir: Path, tag: str) -> Path:
    """v3 결과. v2 결과(`screening-<모델>.json`)와 이름이 다르다."""
    return results_dir / f"screening-v3-{slug(tag)}.json"


def _session_log(tag: str) -> str:
    return f"s3/screening-v3-{slug(tag)}-sessions.jsonl"


def _monitor_log(tag: str) -> str:
    return f"s3/screening-v3-{slug(tag)}-monitor.jsonl"


def _events(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def session_starts(events: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    return [e for e in events if e["event"] == "session_start" and "fingerprint" in e]


# ---------------------------------------------------------------------------
# 판정
# ---------------------------------------------------------------------------


def metrics(records: Sequence[Any], swap_increase_mb: float) -> dict[str, Any]:
    cells: dict[str, dict[str, int]] = defaultdict(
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
    fmt, loop, secs = m["format_error_rate"], m["loop_completion"], m["mean_seconds"]
    swap = m["swap_increase_mb"]
    checks = {
        "B1_format_errors": (fmt, fmt <= rules["max_format_error_rate"]),
        "B2_loop_completion": (loop, loop >= rules["min_loop_completion"]),
        "B3_ceiling_cells": (ceiling, ceiling >= rules["min_ceiling_cells"]),
        "B4_room_cells": (room, room >= rules["min_room_cells"]),
        "B5_floor_cells": (floor, floor <= rules["max_floor_cells"]),
        "B6_failure_cells": (failures, failures >= rules["min_failure_cells"]),
        "B7_mean_seconds": (secs, secs <= rules["max_mean_seconds"]),
        "B8_swap": (swap, swap <= rules["max_swap_increase_mb"]),
    }
    out = {k: {"value": v, "pass": bool(ok)} for k, (v, ok) in checks.items()}
    return out, all(c["pass"] for c in out.values())


def replay_stats(main: Sequence[Any], replay: Sequence[Any]) -> dict[str, Any]:
    """같은 seed 재실행 대 반복 0: 최종 행동과 도구 호출 순서의 일치(기술 통계)."""

    def key(r: Any) -> tuple[str, str, int]:
        return (r.key.family, r.key.level, r.key.incident_seed)

    first = {key(r): r for r in main if r.key.repeat == 0}
    pairs = [(first[key(r)], r) for r in replay if key(r) in first]
    same_seed = sum(1 for a, b in pairs if a.llm_seed == b.llm_seed)
    action = sum(1 for a, b in pairs if a.action == b.action)
    tools = sum(
        1 for a, b in pairs if [t.tool for t in a.trace.turns] == [t.tool for t in b.trace.turns]
    )
    n = len(pairs)
    return {
        "pairs": n,
        "same_llm_seed": same_seed,
        "same_action": action,
        "same_tool_sequence": tools,
        "same_action_rate": action / n if n else None,
        "same_tool_sequence_rate": tools / n if n else None,
    }


def monitor_stats(events: Sequence[dict[str, Any]], start: dict[str, Any]) -> dict[str, Any]:
    """실행이 시작된 뒤의 주기 기록 요약(기술 통계)."""
    since = datetime.fromisoformat(start["time"])
    rows = [
        e
        for e in events
        if e["session"] == start["session"] and datetime.fromisoformat(e["time"]) >= since
    ]
    samples = [e for e in rows if e["event"] == "sample"]
    if not samples:
        raise ValueError("no monitor samples for the screening session")
    footprints = [e["runner_footprint_mb"] for e in samples if e["runner_footprint_mb"] is not None]
    times = [datetime.fromisoformat(e["time"]) for e in samples]
    gaps = [(b - a).total_seconds() for a, b in pairwise(times)]
    swap_start = start["memory_start"]["swap_used_mb"]
    return {
        "samples": len(samples),
        "errors": len(rows) - len(samples),
        "max_gap_s": max(gaps, default=None),
        "max_runner_footprint_mb": max(footprints, default=None),
        "max_swap_increase_mb": max(e["swap_used_mb"] for e in samples) - swap_start,
    }


def judge(tag: str, runs_dir: Path, results_dir: Path) -> dict[str, Any]:
    criteria, digest = verified_criteria(results_dir)
    events = _events(runs_dir / _session_log(tag))
    starts = [e for e in session_starts(events) if e["fingerprint"]["criteria_sha256"] == digest]
    if not starts:
        raise ValueError(f"no screening session for {tag} in {runs_dir / _session_log(tag)}")
    if len(starts) > 1:
        raise ValueError(f"{len(starts)} started sessions; the criteria allow one")
    fp = starts[-1]["fingerprint"]
    memory_start = starts[-1]["memory_start"]
    environment = {**starts[-1]["environment"], **memory_start}
    monitor = monitor_stats(_events(runs_dir / _monitor_log(tag)), starts[-1])
    repeats = set(s3s.SCREENING_REPEATS)

    def load(paths: Sequence[str], keep: Callable[[Any], bool]) -> list[Any]:
        return [r for p in paths for r in EpisodeStore(Path(p), repair=False).records() if keep(r)]

    records = load(fp["store_paths"], lambda r: r.key.repeat in repeats)
    replay = load(fp["replay_store_paths"], lambda r: r.key.repeat == 0)
    check_seeds([(r.key.family, r.key.level, r.key.incident_seed) for r in records + replay])
    expected = len(split_cases(s3s.SCREENING_V3[0])) * len(repeats)
    if len(records) != expected:
        raise ValueError(f"incomplete run (a fail): {len(records)} of {expected} episodes")
    # 스왑 증가: 실행이 시작된 세션마다 (끝 - 시작) 중 가장 큰 값. 끝 기록이 없는 세션은 무한대.
    ends = {e["session"]: e["swap_used_mb"] for e in events if e["event"] == "memory_end"}
    increases = [
        ends.get(s["session"], float("inf")) - s["memory_start"]["swap_used_mb"] for s in starts
    ]
    m = metrics(records, max(0.0, max(increases)))
    checks, ok = decide(m, criteria["rules"])
    result = {
        "status": "screening",
        "model": tag,
        "criteria_sha256": digest,
        "fingerprint": fp,
        "metrics": m,
        "checks": checks,
        "pass": ok,
        "environment": environment,
        "descriptive": {"same_seed_replay": replay_stats(records, replay), "monitor": monitor},
    }
    write_once(result_path(results_dir, tag), result)
    return result


# ---------------------------------------------------------------------------
# 명령
# ---------------------------------------------------------------------------


def _settings(tag: str) -> Any:
    from evidencegate.ollama_policy import OllamaSettings

    return OllamaSettings.for_model(
        tag,
        think=s3s.THINK,
        concurrency=model_entry(tag)["client_concurrency"],
        server_num_parallel=s3s.SERVER_NUM_PARALLEL,
    )


def connect(tag: str, url: str) -> Policy:
    from evidencegate.machine import detect_machine
    from evidencegate.ollama_policy import OllamaPolicy

    client = httpx.Client(base_url=url)
    return OllamaPolicy.connect(_settings(tag), client, machine=detect_machine())


def _probe(tag: str, url: str) -> Any:
    from evidencegate.ollama_policy import PARALLEL_PROBE_MAX_RATIO, probe_parallelism

    client = httpx.Client(base_url=url)
    return probe_parallelism(client, _settings(tag), max_ratio=PARALLEL_PROBE_MAX_RATIO)


def run_one_at_a_time(
    plan: Sequence[Block],
    policy: Policy,
    checks: Sequence[Check],
    *,
    root: Path,
    runs_dir: Path,
    session_log: str,
    fields: dict[str, Any],
    out: TextIO,
    err: TextIO,
) -> int:
    """동시 1 실행. 출력·기록·종료 코드는 `bench_runner.main`과 같고 병렬 탐침만 없다."""
    for c in checks:
        print(f"preflight {'ok  ' if c.ok else 'FAIL'} {c.name}: {c.detail}", file=out)
    if not preflight_ok(checks):
        print("preflight failed; nothing was run", file=err)
        SessionLog(runs_dir, session_log).write(
            "preflight_failed", checks=[c.__dict__ for c in checks]
        )
        return 1
    print("client concurrency 1: one episode at a time, no parallel probe", file=out)
    try:
        summary = run_blocks(
            plan,
            policy,
            root=root,
            runs_dir=runs_dir,
            out=out,
            workers=1,
            session_log=session_log,
            session_fields=fields,
        )
    except BenchStopped as stop:
        print(f"stopped: {stop.reason}", file=err)
        print(f"last record: {json.dumps(stop.last, ensure_ascii=False)}", file=err)
        return 2
    print(
        f"done: {summary.blocks_run} blocks run, {summary.blocks_skipped} skipped, "
        f"{summary.episodes_run} episodes, {summary.episodes_failed} failed, "
        f"{summary.server_errors} server errors",
        file=out,
    )
    print(status_line(plan, runs_dir, policy, session_log), file=out)
    return 0


def main(
    argv: Sequence[str] | None = None,
    *,
    policy_factory: Callable[[str], Policy] | None = None,
    probe: Callable[[str], Any] | None = None,
    memory: Callable[[], dict[str, float]] = s3env.swap_used_mb,
    engine_of: Callable[[str], str] | None = None,
    server_of: Callable[[], dict[str, Any]] = current_server,
    environment_of: Callable[[], dict[str, Any]] = s3env.current_environment,
    sample: Callable[[], dict[str, Any]] = s3env.current_sample,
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
        entry = model_entry(tag)
        if args.command == "judge":
            result = judge(tag, runs_dir, results_dir)
            print(f"screening {tag}: {'PASS' if result['pass'] else 'FAIL'}", file=out)
            for name, c in result["checks"].items():
                print(f"  {name}: {c['value']} -> {'pass' if c['pass'] else 'fail'}", file=out)
            return 0
        criteria, criteria_sha = verified_criteria(results_dir)
        if tag not in [m["tag"] for m in criteria["models_in_order"]]:
            raise ValueError(f"{tag} is not in the criteria {CRITERIA_NAME}")
        concurrency = entry["client_concurrency"]
        if concurrency not in (1, PROBED_CONCURRENCY):
            raise ValueError(f"client concurrency {concurrency} has no run path")
        plan = screening_plan(root)
    except (ValueError, FileExistsError) as error:
        print(f"error: {error}", file=err)
        return 1

    make_policy = policy_factory or (lambda t: connect(t, args.ollama_url))
    make_probe = probe or (lambda t: _probe(t, args.ollama_url))
    engine = (engine_of or (lambda t: runner_of(t, args.ollama_url)))(tag)
    policy = make_policy(tag)
    log = SessionLog(runs_dir, _session_log(tag))
    server = server_of()
    environment, memory_start = environment_of(), memory()
    started = len(session_starts(_events(runs_dir / _session_log(tag))))
    checks = study_checks(
        policy,
        tag,
        results_dir,
        engine,
        server,
        environment,
        memory_start["swap_used_mb"],
        started,
    )
    session = started + 1
    fields = {
        "fingerprint": fingerprint(policy, tag, plan, runs_dir, root, criteria_sha, engine, server),
        "session": session,
        "memory_start": memory_start,
        "environment": environment,
    }

    def execute() -> int:
        if concurrency == 1:
            return run_one_at_a_time(
                plan,
                policy,
                checks,
                root=root,
                runs_dir=runs_dir,
                session_log=_session_log(tag),
                fields=fields,
                out=out,
                err=err,
            )
        return bench_main(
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

    if not preflight_ok(checks):
        return execute()  # 점검 실패를 출력하고 기록만 한다
    samples = SessionLog(runs_dir, _monitor_log(tag))
    with s3env.monitor(samples, sample, session=session, interval_s=s3s.MONITOR_INTERVAL_S):
        code = execute()
    # 실행이 실제로 시작된 경우(세션 시작 기록이 생긴 경우)에만 끝 스왑을 남긴다
    if len(session_starts(_events(runs_dir / _session_log(tag)))) >= session:
        log.write("memory_end", session=session, **memory())
    return code


if __name__ == "__main__":
    raise SystemExit(main())
