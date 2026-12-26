"""Study 3 분할(계획 `plans/study-3-plan.md` 2·3.1절). 기존 분할 모듈은 고치지 않는다.

| split | 크기 | 칸당 | 시드(칸마다 같은 범위) |
| s3_screening | 120 | 20 | 2,000,000 ~ 2,000,019 (base-rate 점검 전용) |
| s3_screening_replay | 30 | 5 | 2,000,000 ~ 2,000,004 (같은 seed 재실행, 기술 통계) |
| s3_skill_response(_rerun1, _rerun2) | 60 | 10 | 2,001,000 ~ 2,001,009 (스킬 반응 확인) |
| s3_screening_v3 | 120 | 20 | 2,002,000 ~ 2,002,019 (base-rate 재점검 v3) |
| s3_screening_v3_replay | 30 | 5 | 2,002,000 ~ 2,002,004 (같은 seed 재실행, 기술 통계) |
| s3_dev_a | 60 | 10 | 3,100,000 ~ 3,100,009 |
| s3_calibration | 420 | 70 | 3,200,000 ~ 3,200,069 |
| s3_dev_b | 420 | 70 | 3,300,000 ~ 3,300,069 |
| s3_oracle | 300 | 50 | 3,400,000 ~ 3,400,049 |

- 지금까지 기록에 쓰인 incident seed는 100,000 ~ 1,400,099 안에 있고(2026-12-25 집계), 위 범위는
  그것과도, 선별 범위와도 겹치지 않는다(`tests/test_s3.py`).
- 이름이 `s3_`로 시작해 기록 폴더(`runs/<split>/…`)가 기존 기록과 섞이지 않는다.
- `split_cases`는 Study 3 이름이 아니면 Ticket 009 분할로 넘긴다(009b 설정을 주입한 회귀 검사용).
"""

from evidencegate.eval_data import CaseId
from evidencegate.s3.settings import (
    MAIN_SPLITS,
    REPLAY_PER_CELL,
    REPLAY_SPLIT,
    REPLAY_SPLIT_V3,
    SCREENING,
    SCREENING_V3,
    SKILL_RESPONSE,
    SKILL_RESPONSE_RERUNS,
)
from evidencegate.suites import calibration
from evidencegate.t009 import splits as t009_splits
from opsworld.state import Level

LEVELS = (Level.L1, Level.L2)
SPLITS: dict[str, tuple[int, int]] = {
    name: (offset, per_cell) for name, offset, per_cell in (SCREENING, SCREENING_V3, *MAIN_SPLITS)
}
# 같은 seed 재실행: 선별 split의 앞 칸당 5개(같은 incident seed, 반복 0이면 같은 LLM seed)
SPLITS[REPLAY_SPLIT] = (SCREENING[1], REPLAY_PER_CELL)
SPLITS[REPLAY_SPLIT_V3] = (SCREENING_V3[1], REPLAY_PER_CELL)
# 스킬 반응 확인: S0의 같은 seed 재실행은 split 이름만 다르다(저장 키가 겹치지 않게)
for _name in (SKILL_RESPONSE[0], *SKILL_RESPONSE_RERUNS):
    SPLITS[_name] = (SKILL_RESPONSE[1], SKILL_RESPONSE[2])


def _cases(offset: int, per_cell: int) -> list[CaseId]:
    return sorted(
        (c.family.value, c.level.value, c.incident_seed)
        for c in calibration(per_cell, seed_offset=offset, levels=LEVELS)
    )


def split_cases(name: str) -> list[CaseId]:
    if name in SPLITS:
        return _cases(*SPLITS[name])
    return t009_splits.split_cases(name)
