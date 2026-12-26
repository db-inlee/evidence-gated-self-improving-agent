"""Study 3 고정 값(계획 `plans/study-3-plan.md`, 2026-12-25 David 결정). 한곳에 모은다.

- 설정만 009b와 다르다. 분석은 009b 동결 코드(`evidencegate.t009b.analysis`)를 그대로 쓴다
  (`evidencegate.s3.analysis`).
- `T009B`는 009b의 설정을 그대로 담은 값이다. 이것을 주입하면 009b 결과가 바이트 단위로 재현되어야
  한다(`tests/test_s3.py`).
- Study 3의 설정은 base-rate 점검과 사전 등록에서 정해지는 값(모델 설정 ID, 임계값 파일, 풀 경로)이
  생긴 뒤 같은 모양으로 더한다.
"""

import dataclasses
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from evidencegate.eval_constants import CONFIG_ID, POLICY_ID, TOOL_SPEC_ID

# 실행 장비(David 결정): 연구 전체를 이 장비로 고정하고 지문에 남긴다.
MACHINE: dict[str, str] = {"hw_model": "Mac15,3", "chip": "Apple M3"}
# 실행 엔진(David 결정 2026-12-25): 연구 종료까지 업그레이드하지 않는다. 009b·014 기록과 같다.
OLLAMA_VERSION = "0.40.3"
# 서버 실행 주체(David 결정 2026-12-26): 터미널 `ollama serve`. 잠자기 방지로 `caffeinate -is`
# 아래에서 실행한다(서버 설정이 아니라 대조하지 않는다). 앱을 띄우지 않으므로 앱
# 업데이터가 돌지 않는다.
SERVER_LAUNCHER = "terminal ollama serve (app not running)"
SERVER_LOG = Path.home() / ".ollama" / "logs" / "serve-s3.log"
# 서버 로그 "server config" 줄의 고정 항목. 009b·014 기간의 앱 서버(2026-10-14 시작) 값과 같다. 홈
# 경로는 `~`로 적는다. FLASH_ATTENTION은 설정하지 않아도 false로 찍힌다(gpt-oss의 실제 적재는
# --flash-attn auto).
SERVER_CONFIG: dict[str, str] = {
    "OLLAMA_CONTEXT_LENGTH": "0",
    "OLLAMA_FLASH_ATTENTION": "false",
    "OLLAMA_HOST": "http://127.0.0.1:11434",
    "OLLAMA_KEEP_ALIVE": "5m0s",
    "OLLAMA_KV_CACHE_TYPE": "",
    "OLLAMA_LOAD_TIMEOUT": "5m0s",
    "OLLAMA_MAX_LOADED_MODELS": "0",
    "OLLAMA_MAX_QUEUE": "512",
    "OLLAMA_MODELS": "~/.ollama/models",
    "OLLAMA_NUM_PARALLEL": "2",
}
SERVER_START_TOLERANCE_S = 10.0  # 프로세스 시작과 설정 줄 시각의 허용 차이(넘으면 옛 로그)
# 동시 수는 모델 항목마다 둔다(`SCREENING_MODELS`의 "client_concurrency"). 009b·014는 동시 2였다.
# 서버의 OLLAMA_NUM_PARALLEL은 모델과 관계없이 위 고정값(2)이다.
SERVER_NUM_PARALLEL = int(SERVER_CONFIG["OLLAMA_NUM_PARALLEL"])
THINK = False  # thinking off(David 결정 2026-12-25)

# 분할: (이름, 첫 incident seed, 칸당 수). 기존 기록 범위(100,000 ~ 1,400,099)와 겹치지 않는다.
SCREENING = ("s3_screening", 2_000_000, 20)  # 점검 v2(2026-12-26 실행, B8 미달)
SCREENING_V3 = ("s3_screening_v3", 2_002_000, 20)  # 재점검 v3(사전 등록 이탈, 계획 18절)
MAIN_SPLITS: tuple[tuple[str, int, int], ...] = (
    ("s3_dev_a", 3_100_000, 10),
    ("s3_calibration", 3_200_000, 70),
    ("s3_dev_b", 3_300_000, 70),
    ("s3_oracle", 3_400_000, 50),
)

# base-rate 점검(계획 2절, David 결정 2026-12-25)
SCREENING_REPEATS = (0, 1)
SCREENING_MODELS: tuple[dict[str, Any], ...] = (
    # 순서대로 점검한다. 앞 모델이 통과하면 확정, 실패하면 다음(설치는 그때 David 승인).
    # 12B는 MLX 엔진이 요청을 하나씩 처리하므로 동시 1로 고정한다(David 결정 2026-12-26, 계획 16절).
    {
        "tag": "gemma4:12b",
        "digest": "c7597fc90b86aff6965317f37dd5465402284e26382d9b4bf2dfe3ef1491f4b6",
        "think": False,
        "engine": "mlx",
        "client_concurrency": 1,
    },
    {
        "tag": "gemma4:26b-a4b-it-qat",
        "digest": None,
        "think": False,
        "engine": "llamacpp",
        "client_concurrency": 2,
    },
)
# 내려받았지만 연구에 쓰지 않는 모델(지우지 않는다)
NOT_USED_MODELS: tuple[dict[str, Any], ...] = (
    {
        "tag": "gemma4:12b-it-qat",
        "digest": "38044be4f923e5a55264ed7df4eaac2676651a905f735197c504045140c02bd3",
        "reason": "병렬 탐침 미달(2026-12-26, ratio 1.710 > 1.68). 점검 에피소드 없음",
    },
)
# 26b는 설치·실측하지 않는다(David 결정 2026-12-26, 계획 18절). `SCREENING_MODELS`와
# `NOT_USED_MODELS`는 기준 v2의 내용이라 그대로 두고, v3에서만 뺀다.
NOT_USED_MODELS_V3: tuple[dict[str, Any], ...] = (
    *NOT_USED_MODELS,
    {
        "tag": "gemma4:26b-a4b-it-qat",
        "digest": None,
        "reason": "설치·실측하지 않음(2026-12-26 David). 가중치 14.56 GiB 대 한도 16.0 GiB, "
        "gemma4:12b 러너가 실행 중 약 2배로 증가. 조기 중단은 결과에 유리한 방향이 아님",
    },
)
# 실행 환경 절차(기준 v3, 계획 18절)
ENV_MAX_UPTIME_S = 1800.0  # "재부팅 직후"의 상한
ENV_ALLOWED_APPS = ("iTerm", "Terminal", "Ollama", "Xcode")  # 터미널, ollama 실행 파일, git
ENV_ALLOWED_AGENTS = ("Epson Data Collection Agent",)  # launchd가 띄우는 상주 에이전트
MONITOR_INTERVAL_S = 10.0  # v2에서 러너가 약 35초 만에 다 늘었다
# 같은 seed 재현성(기술 통계, 통과 기준 아님): 선별 seed 앞 칸당 5개를 반복 0과 같은 seed로 한 번 더
REPLAY_SPLIT = "s3_screening_replay"
REPLAY_SPLIT_V3 = "s3_screening_v3_replay"
REPLAY_PER_CELL = 5
# 스킬 반응 확인(계획 17절): 선별·본 연구와 겹치지 않는 새 하위 범위. S0는 같은 seed로 두 번 더
# 돌린다.
SKILL_RESPONSE = ("s3_skill_response", 2_001_000, 10)
SKILL_RESPONSE_RERUNS = ("s3_skill_response_rerun1", "s3_skill_response_rerun2")
RESPONSE_PER_SIDE = 3  # 손실 쪽·이득 쪽 변형 수
RESPONSE_MIN_MOVED = 3  # 움직인 변형의 최소 수(Ticket 010·012의 m과 같음)
RESPONSE_MIN_MOVED_PER_SIDE = 1
# 통과 기준(모든 칸 기준은 점추정으로 판정)
MAX_FORMAT_ERROR_RATE = 0.02
MIN_LOOP_COMPLETION = 0.98
CEILING_CD, MIN_CEILING_CELLS = 0.85, 3
ROOM_CD, MIN_ROOM_CELLS = 0.50, 1
FLOOR_CD, MAX_FLOOR_CELLS = 0.05, 2
MIN_FAILURE_CELLS = 2  # 선별 split에서 S0 실패(CD 또는 ES 거짓)가 있는 칸
MAX_MEAN_SECONDS = 30.0


def machine_ok(machine: Mapping[str, Any] | None) -> bool:
    return dict(machine or {}) == MACHINE


@dataclass(frozen=True)
class StudyConfig:
    """009b 분석 코드에 주입하는 설정(그 모듈의 전역 이름과 입력 경로)."""

    name: str
    policy_id: str
    config_id: str
    tool_spec_id: str
    dev_b_split: str
    oracle_split: str
    n_full: int
    thresholds_path: Path
    pool_path: Path
    pool_groups_path: Path
    plan_path: Path
    preregistration_path: Path
    out_path: Path
    null_label_rate_plan: Mapping[str, str] = field(default_factory=dict)

    def replace(self, **changes: Any) -> "StudyConfig":
        return dataclasses.replace(self, **changes)


def _t009b() -> StudyConfig:
    from evidencegate.t009b import analysis as frozen
    from evidencegate.t009b import run_plan
    from evidencegate.t009b import settings as t9s

    return StudyConfig(
        name="t009b",
        policy_id=POLICY_ID,
        config_id=CONFIG_ID,
        tool_spec_id=TOOL_SPEC_ID,
        dev_b_split=frozen.DEV_B_SPLIT,
        oracle_split=frozen.ORACLE_SPLIT,
        n_full=frozen.N_FULL,
        thresholds_path=t9s.THRESHOLDS_PATH,
        pool_path=t9s.POOL_PATH,
        pool_groups_path=t9s.POOL_GROUPS_PATH,
        plan_path=run_plan.PLAN_PATH,
        preregistration_path=t9s.PREREG_FILE,
        out_path=frozen.OUT_PATH,
        null_label_rate_plan=dict(frozen.NULL_LABEL_RATE_PLAN),
    )


T009B = _t009b()
