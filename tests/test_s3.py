"""Study 3(복제 연구) 얇은 모듈: 설정만 다르고 분석 코드는 009b 동결본과 같다.

- 기록 없이 도는 테스트: 설정, seed 범위(기존 사용 범위·선별 범위와 겹치지 않음), 동결 원본 해시,
  장비.
- 기록(`runs/`)이 있으면: 009b 설정을 주입한 얇은 모듈이 009b 모듈과 같은 바이트를 낸다(재표집
  20회).
- 전체 바이트 재현(기록된 `results/ticket-009b/analysis.json`과 같음, 약 5분)은
  `EVIDENCEGATE_FULL_REGRESSION=1`일 때만 돈다.
"""

import hashlib
import itertools
import os

import pytest

from evidencegate.analysis import REPO_ROOT
from evidencegate.s3 import analysis as s3a
from evidencegate.s3 import settings as s3s
from evidencegate.s3 import splits as s3sp

RUNS = REPO_ROOT / "runs"
needs_runs = pytest.mark.skipif(not (RUNS / "t009_oracle").exists(), reason="needs runs/")

# 지금까지 기록에 쓰인 incident seed 범위(2026-12-25 `runs/` 전체에서 집계, 계획서 2절)
USED_RANGES = [
    (100_000, 100_009),
    (200_000, 200_034),
    (300_000, 300_049),
    (400_000, 400_099),
    (410_000, 410_009),
    (500_000, 500_009),
    (600_000, 600_069),
    (700_000, 700_049),
    (900_000, 900_069),
    (1_100_000, 1_100_009),
    (1_200_000, 1_200_149),
    (1_300_000, 1_300_149),
    (1_400_000, 1_400_099),
]


def _span(name: str) -> tuple[int, int]:
    seeds = [c[2] for c in s3sp.split_cases(name)]
    return min(seeds), max(seeds)


def test_study3_splits_do_not_overlap_used_or_screening_seeds() -> None:
    screening = _span(s3s.SCREENING[0])
    assert screening == (2_000_000, 2_000_019)
    response = _span(s3s.SKILL_RESPONSE[0])
    screening_v3 = _span(s3s.SCREENING_V3[0])
    assert screening_v3 == (2_002_000, 2_002_019)
    main = [_span(name) for name, _, _ in s3s.MAIN_SPLITS]
    checks = [screening, response, screening_v3]
    for lo, hi in [*main, *checks]:
        assert all(hi < a or lo > b for a, b in USED_RANGES), (lo, hi)
    spans = sorted([*main, *checks])
    assert all(a[1] < b[0] for a, b in itertools.pairwise(spans))
    assert all(lo > screening_v3[1] for lo, _ in main)


def test_study3_split_sizes_follow_009b() -> None:
    sizes = {name: len(s3sp.split_cases(name)) for name, _, _ in s3s.MAIN_SPLITS}
    assert sizes == {"s3_dev_a": 60, "s3_calibration": 420, "s3_dev_b": 420, "s3_oracle": 300}
    assert len(s3sp.split_cases(s3s.SCREENING[0])) == 120
    assert s3sp.split_cases("s3_dev_b") == sorted(s3sp.split_cases("s3_dev_b"))


def test_t009b_config_carries_the_frozen_009b_values() -> None:
    from evidencegate.eval_constants import CONFIG_ID, POLICY_ID, TOOL_SPEC_ID
    from evidencegate.t009b import analysis as frozen
    from evidencegate.t009b import settings as t9s

    c = s3s.T009B
    assert (c.policy_id, c.config_id, c.tool_spec_id) == (POLICY_ID, CONFIG_ID, TOOL_SPEC_ID)
    assert (c.dev_b_split, c.oracle_split) == (frozen.DEV_B_SPLIT, frozen.ORACLE_SPLIT)
    assert c.thresholds_path == t9s.THRESHOLDS_PATH and c.pool_path == t9s.POOL_PATH
    assert c.n_full == frozen.N_FULL and c.null_label_rate_plan == frozen.NULL_LABEL_RATE_PLAN


def test_the_analysis_source_is_the_frozen_009b_file() -> None:
    src = REPO_ROOT / "src/evidencegate/t009b/analysis.py"
    assert hashlib.sha256(src.read_bytes()).hexdigest() == s3a.FROZEN_ANALYSIS_SHA256
    module = s3a.private_analysis(s3s.T009B)
    assert module.DEV_B_SPLIT == "t009_dev_b" and module.__name__ != "evidencegate.t009b.analysis"


def test_private_copy_takes_the_study_settings_without_touching_the_frozen_module() -> None:
    from evidencegate.t009b import analysis as frozen

    config = s3s.T009B.replace(dev_b_split="s3_dev_b", oracle_split="s3_oracle", config_id="x")
    module = s3a.private_analysis(config)
    got = (module.DEV_B_SPLIT, module.ORACLE_SPLIT, module.CONFIG_ID)
    assert got == ("s3_dev_b", "s3_oracle", "x")
    assert module.split_cases("s3_oracle") == s3sp.split_cases("s3_oracle")
    assert (frozen.DEV_B_SPLIT, frozen.ORACLE_SPLIT) == ("t009_dev_b", "t009_oracle")


def test_the_study_machine_is_fixed() -> None:
    assert s3s.MACHINE == {"hw_model": "Mac15,3", "chip": "Apple M3"}
    assert s3s.machine_ok({"hw_model": "Mac15,3", "chip": "Apple M3"})
    assert not s3s.machine_ok({"hw_model": "Mac16,1", "chip": "Apple M4"})


@needs_runs
def test_injected_009b_settings_match_the_frozen_module_byte_for_byte() -> None:
    from evidencegate.t009b import analysis as frozen

    inputs = s3a.load_inputs(s3s.T009B, REPO_ROOT, RUNS)
    ours = s3a.analysis_bytes(s3a.analyze(s3s.T009B, inputs, n_resample=20))
    theirs_inputs = frozen.load_inputs(REPO_ROOT, RUNS)
    theirs = frozen.analysis_bytes(frozen.analyze(theirs_inputs, n_resample=20))
    assert ours == theirs


@needs_runs
@pytest.mark.skipif(
    os.environ.get("EVIDENCEGATE_FULL_REGRESSION") != "1",
    reason="full 009b byte regression takes about 5 minutes; set EVIDENCEGATE_FULL_REGRESSION=1",
)
def test_injected_009b_settings_reproduce_the_recorded_analysis() -> None:
    inputs = s3a.load_inputs(s3s.T009B, REPO_ROOT, RUNS)
    ours = s3a.analysis_bytes(s3a.analyze(s3s.T009B, inputs))
    assert ours == (REPO_ROOT / "results/ticket-009b/analysis.json").read_bytes()
