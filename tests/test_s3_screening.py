"""Study 3 base-rate 점검 진입점(`evidencegate.s3.screening`).

LLM 호출 없이 가짜 정책으로만 돈다. 모델 항목은 시험용으로 주입한다(실제 모델 고정은
`s3.settings.SCREENING_MODELS`).
"""

import hashlib
import io
import json
import shutil
import threading
import time
from collections.abc import Callable, Iterator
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
DIGEST = "a" * 64
MODEL = {
    "tag": TAG,
    "digest": DIGEST,
    "think": False,
    "engine": "mlx",
    "client_concurrency": 1,
}
# 동시 2 경로(26b 항목이 쓰는 길): 병렬 탐침을 한다
PAIRED = {**MODEL, "engine": "llamacpp", "client_concurrency": 2}
CELLS = [
    (f, lv)
    for f in ("bad_deployment", "dependency_failure", "traffic_spike")
    for lv in ("L1", "L2")
]


@pytest.fixture(autouse=True)
def _model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(s3s, "SCREENING_MODELS", (dict(MODEL),))


@pytest.fixture
def paired(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """동시 2 모델 항목. `cli`에 그대로 넘긴다."""
    monkeypatch.setattr(s3s, "SCREENING_MODELS", (dict(PAIRED),))
    config = good_config(parallel={"client_concurrency": 2, "server_num_parallel": 2})
    return {"policy": FakePolicy(config), "engine": "llamacpp"}


def good_config(**changes: Any) -> dict[str, Any]:
    config: dict[str, Any] = {
        "type": "ollama",
        "model": TAG,
        "model_digest": DIGEST,
        "ollama_version": s3s.OLLAMA_VERSION,
        "think": False,
        "parallel": {"client_concurrency": 1, "server_num_parallel": 2},
        "machine": dict(s3s.MACHINE),
    }
    config.update(changes)
    return config


class FakePolicy:
    """observe_only로 끝낸다(dependency_failure만 CD 참). LLM을 부르지 않는다."""

    policy_id = f"ollama:{TAG}"

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self.config = config or good_config()

        self.running = self.max_running = 0
        self.lock = threading.Lock()

    def run(self, env: AgentEnv, skill: Skill, alert: str, llm_seed: int) -> PolicyTrace:
        with self.lock:
            self.running += 1
            self.max_running = max(self.max_running, self.running)
        time.sleep(0.001)
        _, turn = call_tool(env, "observe_only", {"service_id": env.service_id})
        with self.lock:
            self.running -= 1
        return PolicyTrace((turn,), 0, StopReason.ACTION)


def good_server(**changes: Any) -> dict[str, Any]:
    server: dict[str, Any] = {
        "launcher": s3s.SERVER_LAUNCHER,
        "config": dict(s3s.SERVER_CONFIG),
    }
    server.update(changes)
    return server


class Probe:
    ratio, ratios, single_s, concurrent_s, max_ratio = 1.3, (1.3,), 5.0, 6.5, 1.68

    def __init__(self, parallel: bool = True) -> None:
        self.parallel = parallel


def good_environment(**changes: Any) -> dict[str, Any]:
    env: dict[str, Any] = {
        "boot_time": "2026-12-27T09:00:00+09:00",
        "uptime_s": 600.0,
        "memory_mb": {"free": 12000.0, "inactive": 4000.0},
        "other_apps": [],
        "caffeinate": True,
    }
    env.update(changes)
    return env


class Memory:
    """호출마다 정해진 스왑 사용량을 돌려준다."""

    def __init__(self, values: list[float]) -> None:
        self.values = list(values)

    def __call__(self) -> dict[str, float]:
        return {"swap_used_mb": self.values.pop(0) if self.values else 0.0}


@pytest.fixture
def results(tmp_path: Path) -> Iterator[Path]:
    """v1·v2 기준(저장소에 고정된 원본)을 복사해 둔 결과 폴더."""
    out = tmp_path / "results"
    out.mkdir()
    for name in ("screening-criteria.json", "screening-criteria.v2.json"):
        shutil.copy(REPO_ROOT / "results" / "study-3" / name, out / name)
        shutil.copy(REPO_ROOT / "results" / "study-3" / f"{name}.sha256", out / f"{name}.sha256")
    yield out


def cli(
    tmp_path: Path,
    *args: str,
    policy: FakePolicy | None = None,
    probe_ok: bool = True,
    memory: Memory | None = None,
    probes: list[str] | None = None,
    engine: str = "mlx",
    server: dict[str, Any] | None = None,
    environment: dict[str, Any] | None = None,
    sample: Callable[[], dict[str, Any]] | None = None,
) -> tuple[int, str]:
    out = io.StringIO()

    def probe(tag: str) -> Probe:
        if probes is not None:
            probes.append(tag)
        return Probe(probe_ok)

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
        probe=probe,
        memory=memory or Memory([0.0, 0.0]),
        engine_of=lambda tag: engine,
        server_of=lambda: server or good_server(),
        environment_of=lambda: environment or good_environment(),
        sample=sample or (lambda: {"runner_footprint_mb": 15000.0, "swap_used_mb": 0.0}),
        out=out,
        err=out,
    )
    return code, out.getvalue()


def _events(tmp_path: Path) -> list[dict[str, Any]]:
    path = tmp_path / "runs" / "s3" / f"screening-v3-{sc.slug(TAG)}-sessions.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def test_seeds_outside_the_screening_range_are_refused() -> None:
    with pytest.raises(ValueError, match="screening range"):
        sc.check_seeds([("bad_deployment", "L1", 3_300_000)])
    with pytest.raises(ValueError, match="screening range"):
        sc.check_seeds([("bad_deployment", "L1", 2_000_000)])  # v2에서 이미 쓴 seed
    with pytest.raises(ValueError, match="screening range"):
        sc.check_seeds([("bad_deployment", "L1", 2_001_999)])
    plan = sc.screening_plan(REPO_ROOT)
    assert [(b.name, b.split, b.repeat, len(b.cases)) for b in plan] == [
        ("S0", "s3_screening_v3", 0, 120),
        ("S0", "s3_screening_v3", 1, 120),
        ("S0", "s3_screening_v3_replay", 0, 30),
    ]
    seeds = {c[2] for b in plan for c in b.cases}
    assert min(seeds) == 2_002_000 and max(seeds) == 2_002_019
    assert {c[2] for c in plan[2].cases} == set(range(2_002_000, 2_002_005))


def test_v3_criteria_keep_the_v2_rules_and_add_only_the_procedure(
    tmp_path: Path, results: Path
) -> None:
    code, text = cli(tmp_path, "write-criteria")
    assert code == 0, text
    v2 = json.loads((results / "screening-criteria.v2.json").read_text())
    path = results / "screening-criteria.v3.json"
    v3 = json.loads(path.read_text())
    digest = (results / "screening-criteria.v3.json.sha256").read_text().split()[0]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
    assert v3["version"] == 3
    assert v3["supersedes"] == {"file": "screening-criteria.v2.json", "sha256": sc.V2_SHA256}
    same = ("rules", "repeats", "skill", "judgement", "engine")
    assert {k: v3[k] for k in same} == {k: v2[k] for k in same}
    assert v3["split"] == {"name": "s3_screening_v3", "first_seed": 2_002_000, "per_cell": 20}
    assert v3["max_started_sessions"] == 1 and "Study 3 stops" in v3["on_fail"]
    assert v3["environment"]["swap_used_mb_at_start"] == 0.0
    assert set(v3["deviation"]) == {"cause", "why_a_rerun", "limit", "seeds"}
    assert v3["deviation"]["cause"]["result"]["sha256"] == sc.V2_RESULT_SHA256
    assert [m["tag"] for m in v3["models_in_order"]] == [TAG]
    assert "gemma4:26b-a4b-it-qat" in [m["tag"] for m in v3["not_used"]]
    code, text = cli(tmp_path, "write-criteria")
    assert code == 1 and "already exists" in text


def test_v3_needs_an_intact_v2_and_a_fixed_digest(
    tmp_path: Path, results: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (results / "screening-criteria.v2.json").write_text("{}\n")
    code, text = cli(tmp_path, "write-criteria")
    assert code == 1 and "v2" in text
    shutil.copy(REPO_ROOT / "results/study-3/screening-criteria.v2.json", results)
    monkeypatch.setattr(s3s, "SCREENING_MODELS", ({**MODEL, "digest": None},))
    code, text = cli(tmp_path, "write-criteria")
    assert code == 1 and "digest" in text


def test_run_accepts_only_the_v3_criteria(tmp_path: Path, results: Path) -> None:
    code, text = cli(tmp_path, "run", "--model", TAG)  # v2만 있다
    assert code == 1 and "criteria" in text
    cli(tmp_path, "write-criteria")
    path = results / "screening-criteria.v3.json"
    path.write_text(path.read_text().replace("30.0", "40.0"))
    code, text = cli(tmp_path, "run", "--model", TAG)
    assert code == 1 and "criteria" in text
    # 해시 파일까지 맞춰도 v2와 수치가 다르면 받지 않는다
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    path.with_name(path.name + ".sha256").write_text(f"{digest}  {path.name}\n")
    code, text = cli(tmp_path, "run", "--model", TAG)
    assert code == 1 and "rules" in text
    assert not (tmp_path / "runs" / "s3_screening_v3").exists()


@pytest.mark.parametrize(
    "change, name",
    [
        ({"uptime_s": 1801.0}, "recent_boot"),
        ({"uptime_s": None}, "recent_boot"),
        ({"other_apps": ["Google Chrome"]}, "no_other_apps"),
        ({"memory_mb": {}}, "memory_recorded"),
    ],
)
def test_a_different_environment_stops_the_run(
    tmp_path: Path, results: Path, change: dict[str, Any], name: str
) -> None:
    cli(tmp_path, "write-criteria")
    code, text = cli(tmp_path, "run", "--model", TAG, environment=good_environment(**change))
    assert code == 1 and f"FAIL {name}" in text
    assert not (tmp_path / "runs" / "s3_screening_v3").exists()


@pytest.mark.parametrize("swap", [0.25, float("nan")])
def test_swap_must_be_zero_at_start(tmp_path: Path, results: Path, swap: float) -> None:
    cli(tmp_path, "write-criteria")
    code, text = cli(tmp_path, "run", "--model", TAG, memory=Memory([swap]))
    assert code == 1 and "FAIL swap_zero" in text


def test_only_one_started_session_is_allowed(tmp_path: Path, results: Path) -> None:
    """시작 전에 거부된 시도는 세지 않는다. 시작한 실행은 중단되어도 다시 돌리지 않는다."""

    class Broken(FakePolicy):
        def run(self, env: AgentEnv, skill: Skill, alert: str, llm_seed: int) -> PolicyTrace:
            raise KeyboardInterrupt

    cli(tmp_path, "write-criteria")
    assert cli(tmp_path, "run", "--model", TAG, memory=Memory([5.0]))[0] == 1
    with pytest.raises(KeyboardInterrupt):
        cli(tmp_path, "run", "--model", TAG, policy=Broken())
    code, text = cli(tmp_path, "run", "--model", TAG)
    assert code == 1 and "FAIL first_attempt" in text


def test_the_run_records_the_environment_and_samples(tmp_path: Path, results: Path) -> None:
    footprints = iter([None, 7500.0])

    def sample() -> dict[str, Any]:
        return {"runner_footprint_mb": next(footprints, 16000.0), "swap_used_mb": 0.0}

    cli(tmp_path, "write-criteria")
    code, text = cli(tmp_path, "run", "--model", TAG, sample=sample)
    assert code == 0, text
    start = next(e for e in _events(tmp_path) if e["event"] == "session_start")
    assert start["environment"] == good_environment()
    code, text = cli(tmp_path, "judge", "--model", TAG)
    assert code == 0, text
    result = json.loads((results / f"screening-v3-{sc.slug(TAG)}.json").read_text())
    assert result["environment"] == {**good_environment(), "swap_used_mb": 0.0}
    monitor = result["descriptive"]["monitor"]
    assert monitor["samples"] >= 2 and monitor["max_runner_footprint_mb"] == 7500.0
    assert monitor["max_swap_increase_mb"] == 0.0 and monitor["errors"] == 0


def test_judge_needs_the_monitor_record(tmp_path: Path, results: Path) -> None:
    cli(tmp_path, "write-criteria")
    assert cli(tmp_path, "run", "--model", TAG)[0] == 0
    (tmp_path / "runs" / "s3" / f"screening-v3-{sc.slug(TAG)}-monitor.jsonl").unlink()
    code, text = cli(tmp_path, "judge", "--model", TAG)
    assert code == 1 and "monitor" in text


def test_a_model_outside_the_criteria_is_refused(
    tmp_path: Path, results: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cli(tmp_path, "write-criteria")
    second = "gemma4:26b-a4b-it-qat"
    monkeypatch.setattr(s3s, "SCREENING_MODELS", (dict(MODEL), {**MODEL, "tag": second}))
    code, text = cli(tmp_path, "run", "--model", second)
    assert code == 1 and "not in the criteria" in text


@pytest.mark.parametrize(
    "change, name",
    [
        ({"ollama_version": "0.40.26"}, "ollama_version"),
        ({"model_digest": "0" * 64}, "model_digest"),
        ({"think": True}, "think"),
        ({"parallel": {"client_concurrency": 2, "server_num_parallel": 2}}, "parallel"),
        ({"parallel": None}, "parallel"),
        ({"machine": {"hw_model": "Mac16,1", "chip": "Apple M4"}}, "machine"),
    ],
)
def test_a_mismatched_setting_stops_the_run(
    tmp_path: Path, results: Path, change: dict[str, Any], name: str
) -> None:
    cli(tmp_path, "write-criteria")
    code, text = cli(tmp_path, "run", "--model", TAG, policy=FakePolicy(good_config(**change)))
    assert code == 1 and f"FAIL {name}" in text
    assert not (tmp_path / "runs" / "s3_screening_v3").exists()


def test_a_different_engine_stops_the_run(tmp_path: Path, results: Path) -> None:
    cli(tmp_path, "write-criteria")
    code, text = cli(tmp_path, "run", "--model", TAG, engine="llamacpp")
    assert code == 1 and "FAIL engine" in text


@pytest.mark.parametrize(
    "server, name",
    [
        (good_server(launcher="app"), "server_launcher"),
        (good_server(launcher="stale log"), "server_launcher"),
        (
            good_server(config={**s3s.SERVER_CONFIG, "OLLAMA_NUM_PARALLEL": "1"}),
            "server_config",
        ),
        (good_server(config={}), "server_config"),
    ],
)
def test_a_different_server_stops_the_run(
    tmp_path: Path, results: Path, server: dict[str, Any], name: str
) -> None:
    cli(tmp_path, "write-criteria")
    code, text = cli(tmp_path, "run", "--model", TAG, server=server)
    assert code == 1 and f"FAIL {name}" in text
    assert not (tmp_path / "runs" / "s3_screening_v3").exists()


def _config_line(time: str, parallel: int, home: str = "/Users/x") -> str:
    return (
        f'time={time} level=INFO source=routes.go:2373 msg="server config" env="map[HTTPS_PROXY: '
        "OLLAMA_CONTEXT_LENGTH:0 OLLAMA_FLASH_ATTENTION:false OLLAMA_HOST:http://127.0.0.1:11434 "
        "OLLAMA_KEEP_ALIVE:5m0s OLLAMA_KV_CACHE_TYPE: OLLAMA_LOAD_TIMEOUT:5m0s "
        f"OLLAMA_MAX_LOADED_MODELS:0 OLLAMA_MAX_QUEUE:512 OLLAMA_MODELS:{home}/.ollama/models "
        f"OLLAMA_NUM_PARALLEL:{parallel} OLLAMA_ORIGINS:[http://localhost https://localhost] "
        'OLLAMA_SCHED_SPREAD:false no_proxy:]"\n'
    )


SERVE = "  7657 Sat Dec 26 16:56:51 2026     ollama serve\n"
CAFFEINATE = "  7659 Sat Dec 26 16:56:51 2026     caffeinate -is env A=1 ollama serve\n"
APP = "   900 Sat Dec 26 16:00:00 2026     /Applications/Ollama.app/Contents/MacOS/Ollama\n"


def test_server_record_reads_the_last_config_line(tmp_path: Path) -> None:
    log = tmp_path / "serve.log"
    log.write_text(
        _config_line("2026-12-26T16:42:41.043+09:00", 1)
        + _config_line("2026-12-26T16:56:51.455+09:00", 2)
        + "Listening\n"
    )
    record = sc.server_record(log, SERVE + CAFFEINATE, Path("/Users/x"))
    assert record == good_server()
    assert "/Users/" not in json.dumps(record)  # 결과 파일에 들어가므로 홈 경로를 남기지 않는다


@pytest.mark.parametrize(
    "ps, launcher",
    [
        ("", "no server"),
        (CAFFEINATE, "no server"),
        (SERVE + APP, "app"),
        (SERVE + SERVE.replace("7657", "8000"), "2 servers"),
        (SERVE.replace("16:56:51", "17:30:00"), "stale log"),
    ],
)
def test_server_record_names_an_unexpected_launcher(tmp_path: Path, ps: str, launcher: str) -> None:
    log = tmp_path / "serve.log"
    log.write_text(_config_line("2026-12-26T16:56:51.455+09:00", 2))
    assert sc.server_record(log, ps, Path("/Users/x"))["launcher"] == launcher


def test_a_command_that_only_mentions_the_app_is_not_the_app(tmp_path: Path) -> None:
    log = tmp_path / "serve.log"
    log.write_text(_config_line("2026-12-26T16:56:51.455+09:00", 2))
    grep = APP.replace("/Applications", "grep /Applications")
    assert sc.server_record(log, SERVE + grep, Path("/Users/x"))["launcher"] == s3s.SERVER_LAUNCHER


def test_server_record_without_a_log_never_matches(tmp_path: Path) -> None:
    record = sc.server_record(tmp_path / "none.log", SERVE, Path("/Users/x"))
    assert record == {"launcher": "stale log", "config": {}}


def test_unknown_models_are_refused(tmp_path: Path, results: Path) -> None:
    cli(tmp_path, "write-criteria")
    code, text = cli(tmp_path, "run", "--model", "gpt-oss:20b")
    assert code == 1 and "not a screening model" in text


def test_failed_preflight_leaves_no_values_for_judging(tmp_path: Path, results: Path) -> None:
    cli(tmp_path, "write-criteria")
    cli(tmp_path, "run", "--model", TAG, policy=FakePolicy(good_config(think=True)))
    assert not [
        e for e in _events(tmp_path) if e["event"] in ("memory", "memory_end", "session_start")
    ]


def test_concurrency_1_runs_one_episode_at_a_time_without_a_probe(
    tmp_path: Path, results: Path
) -> None:
    cli(tmp_path, "write-criteria")
    policy = FakePolicy()
    probes: list[str] = []
    code, text = cli(tmp_path, "run", "--model", TAG, policy=policy, probes=probes, probe_ok=False)
    assert code == 0, text
    assert probes == [] and policy.max_running == 1
    assert "client concurrency 1" in text
    start = next(e for e in _events(tmp_path) if e["event"] == "session_start")
    assert start["workers"] == 1
    assert not [e for e in _events(tmp_path) if e["event"] == "probe"]


def test_concurrency_2_still_needs_the_probe(
    tmp_path: Path, results: Path, paired: dict[str, Any]
) -> None:
    cli(tmp_path, "write-criteria")
    probes: list[str] = []
    code, text = cli(tmp_path, "run", "--model", TAG, probes=probes, **paired)
    assert code == 0, text
    assert probes == [TAG]


def test_other_concurrency_values_have_no_run_path(
    tmp_path: Path, results: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(s3s, "SCREENING_MODELS", ({**MODEL, "client_concurrency": 3},))
    cli(tmp_path, "write-criteria")
    code, text = cli(tmp_path, "run", "--model", TAG)
    assert code == 1 and "no run path" in text


def test_the_recorded_criteria_match_the_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    """저장소의 v2·v3 파일이 실제 설정에서 만든 내용과 바이트 단위로 같다."""
    monkeypatch.undo()
    first = s3s.SCREENING_MODELS[0]
    assert (first["tag"], first["engine"], first["client_concurrency"]) == ("gemma4:12b", "mlx", 1)
    results = REPO_ROOT / "results" / "study-3"
    assert (results / sc.V2_NAME).read_bytes() == sc.json_bytes(sc.criteria_v2(results))
    assert (results / sc.CRITERIA_NAME).read_bytes() == sc.json_bytes(sc.criteria_v3(results))
    sc.verified_criteria(results)
    settings = sc._settings("gemma4:12b")
    assert settings.parallel == {"client_concurrency": 1, "server_num_parallel": 2}


def test_the_failed_v2_result_is_kept() -> None:
    path = REPO_ROOT / "results" / "study-3" / "screening-gemma4-12b.json"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == sc.V2_RESULT_SHA256
    assert json.loads(path.read_text())["pass"] is False


def test_failed_probe_leaves_no_values_for_judging(
    tmp_path: Path, results: Path, paired: dict[str, Any]
) -> None:
    cli(tmp_path, "write-criteria")
    code, _ = cli(tmp_path, "run", "--model", TAG, probe_ok=False, **paired)
    assert code == 1
    assert not [
        e for e in _events(tmp_path) if e["event"] in ("memory", "memory_end", "session_start")
    ]


def test_a_failed_attempt_does_not_leak_into_the_next_judgement(
    tmp_path: Path, results: Path, paired: dict[str, Any]
) -> None:
    cli(tmp_path, "write-criteria")
    bad = Memory([3920.0, 7898.0])
    cli(tmp_path, "run", "--model", TAG, probe_ok=False, memory=bad, **paired)
    code, text = cli(tmp_path, "run", "--model", TAG, memory=Memory([0.0, 0.0]), **paired)
    assert code == 0, text
    code, text = cli(tmp_path, "judge", "--model", TAG)
    assert code == 0, text
    result = json.loads((results / f"screening-v3-{sc.slug(TAG)}.json").read_text())
    assert result["checks"]["B8_swap"] == {"value": 0.0, "pass": True}


def test_run_then_judge_writes_one_mechanical_result(tmp_path: Path, results: Path) -> None:
    cli(tmp_path, "write-criteria")
    code, text = cli(tmp_path, "run", "--model", TAG)
    assert code == 0, text
    code, text = cli(tmp_path, "judge", "--model", TAG)
    assert code == 0, text
    out = results / f"screening-v3-{sc.slug(TAG)}.json"
    result = json.loads(out.read_text())
    v3 = results / "screening-criteria.v3.json"
    assert result["criteria_sha256"] == hashlib.sha256(v3.read_bytes()).hexdigest()
    fp = result["fingerprint"]
    assert fp["hw_model"] == "Mac15,3" and fp["ollama_version"] == "0.40.3"
    assert fp["think"] is False and fp["server_num_parallel"] == 2
    assert fp["model_digest"] == DIGEST and fp["engine"] == "mlx"
    assert fp["client_concurrency"] == 1
    assert fp["server"] == good_server()
    m = result["metrics"]
    assert m["episodes"] == 240
    assert m["cells"]["dependency_failure/L1"]["cd"] == 1.0
    assert m["cells"]["bad_deployment/L1"]["cd"] == 0.0
    # observe_only: CD 천장 칸 2(<3), 바닥 칸 4(>2) → 기계적으로 불합격
    assert result["checks"]["B3_ceiling_cells"]["pass"] is False
    assert result["checks"]["B5_floor_cells"]["pass"] is False
    assert result["checks"]["B1_format_errors"]["pass"] is True
    assert result["pass"] is False
    replay = result["descriptive"]["same_seed_replay"]
    assert replay["pairs"] == 30 and replay["same_action"] == 30
    assert replay["same_tool_sequence"] == 30 and "same_action" not in result["checks"]
    digest = (results / f"screening-v3-{sc.slug(TAG)}.json.sha256").read_text().split()[0]
    assert hashlib.sha256(out.read_bytes()).hexdigest() == digest
    code, text = cli(tmp_path, "judge", "--model", TAG)
    assert code == 1 and "already exists" in text


def test_judge_refuses_when_nothing_ran(tmp_path: Path, results: Path) -> None:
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
    rules = json.loads((REPO_ROOT / "results/study-3/screening-criteria.json").read_text())["rules"]
    checks, ok = sc.decide(metrics, rules)
    assert ok is True  # 경계값은 모두 통과 쪽(≤, ≥)
    metrics["mean_seconds"] = 30.01
    checks, ok = sc.decide(metrics, rules)
    assert ok is False and checks["B7_mean_seconds"]["pass"] is False
