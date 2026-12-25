"""Study 3 분석: 009b 동결 분석 코드에 설정만 주입한다(009b·014 동결 코드는 고치지 않는다).

- `private_analysis(config)`: `evidencegate/t009b/analysis.py` 원본을 sha256으로 확인한 뒤 별도 모듈
  사본으로 불러오고, 그 사본의 전역 이름(정책·split·경로)만 설정 값으로 바꾼다. 계산 코드는 원본과
  같은 바이트다. 이미 불러온 `evidencegate.t009b.analysis`는 건드리지 않는다.
- `load_inputs`: 원본의 입력 읽기와 같다. 원본 안에 글자로 박힌 사전 등록 경로와 009b 전용 점검만
  설정에서 받는다.
- `T009B` 설정을 넣으면 009b 결과가 바이트 단위로 재현된다(`tests/test_s3.py`).
"""

import hashlib
import importlib.util
import itertools
import json
from collections.abc import Callable
from fractions import Fraction
from pathlib import Path
from types import ModuleType
from typing import Any

from evidencegate.s3 import splits
from evidencegate.s3.settings import StudyConfig

# 009b 본 실행 전 동결 커밋(94fa123)의 `src/evidencegate/t009b/analysis.py`
FROZEN_ANALYSIS_SHA256 = "fdeac5d8fcb3c2a9d331aa1a3e2674bb638a872a1ba73bcfeebfb24ee2316ee9"
_COUNTER = itertools.count()


def _source() -> Path:
    spec = importlib.util.find_spec("evidencegate.t009b.analysis")
    assert spec is not None and spec.origin is not None
    return Path(spec.origin)


def private_analysis(config: StudyConfig) -> ModuleType:
    """009b 분석 코드의 사본(설정 주입)."""
    source = _source()
    if hashlib.sha256(source.read_bytes()).hexdigest() != FROZEN_ANALYSIS_SHA256:
        raise ValueError(f"{source} differs from the frozen 009b analysis code")
    name = f"evidencegate.s3._frozen_t009b_analysis_{next(_COUNTER)}"
    spec = importlib.util.spec_from_file_location(name, source)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for attr, value in (
        ("POLICY_ID", config.policy_id),
        ("CONFIG_ID", config.config_id),
        ("TOOL_SPEC_ID", config.tool_spec_id),
        ("DEV_B_SPLIT", config.dev_b_split),
        ("ORACLE_SPLIT", config.oracle_split),
        ("N_FULL", config.n_full),
        ("OUT_PATH", config.out_path),
        ("THRESHOLDS_PATH", config.thresholds_path),
        ("POOL_PATH", config.pool_path),
        ("POOL_GROUPS_PATH", config.pool_groups_path),
        ("PLAN_PATH", config.plan_path),
        ("NULL_LABEL_RATE_PLAN", dict(config.null_label_rate_plan)),
        ("split_cases", splits.split_cases),
    ):
        if not hasattr(module, attr):
            raise AttributeError(f"frozen analysis has no global {attr}")
        setattr(module, attr, value)
    return module


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def t009b_checks(root: Path) -> list[str]:
    """009b 원본 `load_inputs`의 점검과 같은 순서·같은 문구."""
    from evidencegate.t009b.pool_freeze import groups_ready
    from evidencegate.t009b.preflight import check_preregistration_009b, check_thresholds
    from evidencegate.t009b.run_plan import PLAN_PATH, check_plan_009b
    from evidencegate.t009b.settings import POOL_PATH

    problems = [
        c.detail for c in (check_preregistration_009b(root), check_thresholds(root)) if not c.ok
    ]
    pool_path = root / POOL_PATH
    pool_sha = pool_path.with_name(pool_path.name + ".sha256")
    if (
        not pool_path.exists()
        or not pool_sha.exists()
        or pool_sha.read_text().split()[0] != _sha(pool_path)
    ):
        problems.append(f"{pool_path} is missing or differs from its .sha256")
    problems += groups_ready(root)
    plan = check_plan_009b(root / PLAN_PATH, root)
    if not plan.ok:
        problems.append(plan.detail)
    return problems


CHECKS: dict[str, Callable[[Path], list[str]]] = {"t009b": t009b_checks}


def load_inputs(config: StudyConfig, root: Path, runs_dir: Path) -> Any:
    """원본 `load_inputs`와 같은 입력(설정의 경로와 점검으로)."""
    module = private_analysis(config)
    problems = CHECKS[config.name](root)
    if problems:
        raise ValueError("; ".join(problems))
    pool_path = root / config.pool_path
    pool_data = json.loads(pool_path.read_text(encoding="utf-8"))
    pool = tuple(
        module.Entry(c["name"], c["group"], c["skill_id"], c.get("call_index"))
        for c in pool_data["candidates"]
    )
    groups_data = json.loads((root / config.pool_groups_path).read_text(encoding="utf-8"))
    v1_pool = json.loads((root / module.V1_POOL).read_text(encoding="utf-8"))
    v1 = json.loads((root / module.V1_ANALYSIS).read_text(encoding="utf-8"))["candidates"]
    cd = module.CD
    return module.Inputs(
        records=module.load_records(runs_dir, pool),
        pool=pool,
        groups={g: v["calls"] for g, v in groups_data["groups"].items()},
        thresholds=module.load_thresholds(root),
        control_priors={c["name"]: c["subset"] for c in v1_pool["controls"]},
        marks={
            c["name"]: {
                "v1_duplicates": c["v1_duplicates"],
                "t009_duplicates": c["t009_duplicates"],
            }
            for c in pool_data["candidates"]
            if c["group"] == "proposer"
        },
        response_models=pool_data["response_models"],
        v1_oracle={
            k: Fraction(v["oracle"][cd]["delta"]["exact"]) for k, v in v1.items() if "oracle" in v
        },
        input_hashes={
            "pool": _sha(pool_path),
            "groups": _sha(root / config.pool_groups_path),
            "plan": _sha(root / config.plan_path),
            "thresholds": _sha(root / config.thresholds_path),
            "preregistration": _sha(root / config.preregistration_path),
        },
    )


def analyze(config: StudyConfig, inputs: Any, n_resample: int | None = None) -> dict[str, Any]:
    module = private_analysis(config)
    result: dict[str, Any] = (
        module.analyze(inputs) if n_resample is None else module.analyze(inputs, n_resample)
    )
    return result


def analysis_bytes(result: dict[str, Any]) -> bytes:
    from evidencegate.t009b.analysis import analysis_bytes as frozen_bytes

    return frozen_bytes(result)
