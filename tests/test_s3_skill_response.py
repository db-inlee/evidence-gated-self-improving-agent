"""Study 3 스킬 반응 확인 진입점(`evidencegate.s3.skill_response`). 가짜 정책으로만 돈다."""

import hashlib
import io
import json
import shutil
from collections.abc import Callable
from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest

from evidencegate.analysis import REPO_ROOT
from evidencegate.ids import config_id
from evidencegate.policy import PolicyTrace, StopReason, call_tool
from evidencegate.s3 import screening as sc
from evidencegate.s3 import settings as s3s
from evidencegate.s3 import skill_response as sr
from evidencegate.s3 import splits as s3sp
from evidencegate.skills import Skill, load_skill
from opsworld.agent_env import AgentEnv

TAG = str(s3s.SCREENING_MODELS[0]["tag"])
RESULTS = REPO_ROOT / "results" / "study-3"
S0_ID = "bf65e569ae37"


def good_config(**changes: Any) -> dict[str, Any]:
    config: dict[str, Any] = {
        "type": "ollama",
        "model": TAG,
        "model_digest": s3s.SCREENING_MODELS[0]["digest"],
        "ollama_version": s3s.OLLAMA_VERSION,
        "think": False,
        "parallel": {"client_concurrency": 1, "server_num_parallel": 2},
        "machine": dict(s3s.MACHINE),
    }
    config.update(changes)
    return config


class FakePolicy:
    """S0에서는 observe_only, `moved` 스킬에서는 rollback. `noise`는 S0 호출 순번별 흔들림."""

    policy_id = f"ollama:{TAG}"

    def __init__(
        self,
        moved: frozenset[str] = frozenset(),
        noise: Callable[[int], bool] = lambda n: False,
        config: dict[str, Any] | None = None,
    ) -> None:
        self.config = config or good_config()
        self.moved, self.noise, self.s0_calls = moved, noise, 0

    def run(self, env: AgentEnv, skill: Skill, alert: str, llm_seed: int) -> PolicyTrace:
        move = skill.skill_id in self.moved
        if skill.skill_id == S0_ID:
            move = self.noise(self.s0_calls)
            self.s0_calls += 1
        tool = "rollback_deployment" if move else "observe_only"
        _, turn = call_tool(env, tool, {"service_id": env.service_id})
        return PolicyTrace((turn,), 0, StopReason.ACTION)


@pytest.fixture
def results(tmp_path: Path) -> Path:
    """기준 파일들과, 통과한 base-rate 점검 결과(가짜)를 둔 결과 폴더."""
    out = tmp_path / "results"
    out.mkdir()
    for name in ("screening-criteria.json", sc.CRITERIA_NAME, sr.CRITERIA_NAME):
        shutil.copy(RESULTS / name, out / name)
        shutil.copy(RESULTS / f"{name}.sha256", out / f"{name}.sha256")
    write_screening(out)
    return out


def write_screening(out: Path, **changes: Any) -> None:
    _, digest = sc.verified_criteria(out)
    result = {
        "model": TAG,
        "criteria_sha256": digest,
        "pass": True,
        "fingerprint": {"config_id": config_id(FakePolicy())},
        **changes,
    }
    (out / f"screening-{sc.slug(TAG)}.json").write_text(json.dumps(result))


def cli(
    tmp_path: Path, command: str, policy: FakePolicy | None = None, **over: Any
) -> tuple[int, str]:
    out = io.StringIO()
    server = {"launcher": s3s.SERVER_LAUNCHER, "config": dict(s3s.SERVER_CONFIG)}
    code = sr.main(
        [
            command,
            "--model",
            TAG,
            "--root",
            str(REPO_ROOT),
            "--runs-dir",
            str(tmp_path / "runs"),
            "--results-dir",
            str(tmp_path / "results"),
        ],
        policy_factory=lambda tag: policy or FakePolicy(),
        engine_of=lambda tag: over.get("engine", "mlx"),
        server_of=lambda: over.get("server", server),
        out=out,
        err=out,
    )
    return code, out.getvalue()


def variants(side: str | None = None) -> list[dict[str, Any]]:
    data = json.loads((RESULTS / sr.CRITERIA_NAME).read_text())
    return [v for v in data["variants"] if side in (None, v["side"])]


def ids(*vs: dict[str, Any]) -> frozenset[str]:
    return frozenset(v["skill_id"] for v in vs)


def judged(tmp_path: Path, policy: FakePolicy) -> dict[str, Any]:
    code, text = cli(tmp_path, "run", policy)
    assert code == 0, text
    code, text = cli(tmp_path, "judge")
    assert code == 0, text
    path = tmp_path / "results" / f"skill-response-{sc.slug(TAG)}.json"
    digest = path.with_name(path.name + ".sha256").read_text().split()[0]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
    result: dict[str, Any] = json.loads(path.read_text())
    return result


# --- 기준과 선정 -------------------------------------------------------------


def test_the_recorded_criteria_come_from_the_fixed_rule() -> None:
    data, _ = sr.verified_criteria(RESULTS)
    assert (RESULTS / sr.CRITERIA_NAME).read_bytes() == sc.json_bytes(sr.criteria(REPO_ROOT))
    assert data["pass_rule"] == {"min_moved": 3, "min_moved_per_side": 1, "variants": 6}
    assert data["screening_criteria_sha256"] == sc.verified_criteria(RESULTS)[1]


def test_variants_are_three_per_side_from_distinct_idea_groups_with_pinned_files() -> None:
    vs = variants()
    assert [v["side"] for v in vs].count("loss") == 3 and len(vs) == 6
    assert len({v["idea_group"] for v in vs}) == 6 and len({v["name"] for v in vs}) == 6
    for v in vs:
        path = REPO_ROOT / v["skill_path"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == v["file_sha256"]
        assert load_skill(path).skill_id == v["skill_id"]


def test_selection_follows_the_cell_extremes_and_skips_used_groups() -> None:
    def row(name: str, group: str, *cells: int) -> sr.Row:
        return sr.Row(name, group, tuple(Fraction(c, 70) for c in cells))

    rows = [
        row("a", "G1", -50, 10),
        row("b", "G1", -40, 0),  # G1은 이미 쓰였다
        row("c", "G2", -30, 60),  # 손실 쪽에 쓰여 이득 쪽에는 못 간다
        row("d", "G3", 0, 20),
        row("e", "G4", 0, 20),  # 동률이면 이름 순
        row("f", "G5", 0, 0),
    ]
    loss, gain = sr.select(rows, per_side=2)
    assert [r.name for r in loss] == ["a", "c"] and [r.name for r in gain] == ["d", "e"]
    with pytest.raises(ValueError, match="only 2 loss"):
        sr.select(rows, per_side=3)


def test_plan_uses_new_seeds_and_one_policy_for_all_blocks() -> None:
    data, _ = sr.verified_criteria(RESULTS)
    plan = sr.response_plan(data)
    assert len(plan) == 9 and sum(len(b.cases) for b in plan) == 540
    seeds = {c[2] for b in plan for c in b.cases}
    assert seeds == set(range(2_001_000, 2_001_010))
    others = [n for n in s3sp.SPLITS if not n.startswith("s3_skill_response")]
    assert all(seeds.isdisjoint(c[2] for c in s3sp.split_cases(n)) for n in others)
    s0 = [b for b in plan if b.skill_id == S0_ID]
    assert len({b.split for b in s0}) == 3 and all(b.cases == plan[0].cases for b in plan)


# --- 판정 --------------------------------------------------------------------


def test_a_model_that_ignores_the_skill_fails(tmp_path: Path, results: Path) -> None:
    result = judged(tmp_path, FakePolicy())
    assert result["pass"] is False and result["moved"] == []
    assert result["threshold"]["k"] == 8  # 불일치 0/120이면 아래 한계 25/600이 정한다
    code, text = cli(tmp_path, "judge")
    assert code == 1 and "already exists" in text


def test_three_moved_variants_on_both_sides_pass(tmp_path: Path, results: Path) -> None:
    moved = [*variants("loss")[:2], variants("gain")[0]]
    result = judged(tmp_path, FakePolicy(ids(*moved)))
    assert result["pass"] is True
    assert sorted(result["moved"]) == sorted(v["name"] for v in moved)
    assert result["variants"][moved[0]["name"]]["different_disposition"] == 60
    assert result["fingerprint"]["server"]["launcher"] == s3s.SERVER_LAUNCHER
    assert result["fingerprint"]["client_concurrency"] == 1


def test_three_moved_variants_on_one_side_fail(tmp_path: Path, results: Path) -> None:
    result = judged(tmp_path, FakePolicy(ids(*variants("loss"))))
    assert len(result["moved"]) == 3 and result["pass"] is False


def test_two_moved_variants_fail(tmp_path: Path, results: Path) -> None:
    moved = ids(variants("loss")[0], variants("gain")[0])
    assert judged(tmp_path, FakePolicy(moved))["pass"] is False


def test_repeat_noise_raises_the_threshold(tmp_path: Path, results: Path) -> None:
    # S0 재실행 두 번(60~179번째 호출) 가운데 16개가 다르다 → k = 21(Ticket 012 표)
    result = judged(tmp_path, FakePolicy(noise=lambda n: 60 <= n < 76))
    assert result["threshold"]["differing"] == 16 and result["threshold"]["k"] == 21


def test_too_much_noise_fails_even_when_all_variants_move(tmp_path: Path, results: Path) -> None:
    policy = FakePolicy(ids(*variants()), noise=lambda n: 60 <= n < 100)
    result = judged(tmp_path, policy)
    assert result["threshold"]["over_cap"] is True and result["pass"] is False


# --- 실행 거부 ---------------------------------------------------------------


def refused(tmp_path: Path, needle: str, policy: FakePolicy | None = None, **over: Any) -> None:
    code, text = cli(tmp_path, "run", policy, **over)
    assert code == 1 and needle in text, text
    assert not (tmp_path / "runs" / "s3_skill_response").exists()


def test_run_needs_a_passed_screening_of_the_same_policy(tmp_path: Path, results: Path) -> None:
    write_screening(results, **{"pass": False})
    refused(tmp_path, "FAIL screening_passed")
    write_screening(results, fingerprint={"config_id": "other"})
    refused(tmp_path, "FAIL screening_passed")
    write_screening(results, criteria_sha256="0" * 64)
    refused(tmp_path, "FAIL screening_passed")
    (results / f"screening-{sc.slug(TAG)}.json").unlink()
    refused(tmp_path, "FAIL screening_passed")


def test_run_needs_intact_criteria(tmp_path: Path, results: Path) -> None:
    path = results / sr.CRITERIA_NAME
    path.write_text(path.read_text().replace('"min_moved": 3', '"min_moved": 1'))
    refused(tmp_path, "criteria")


def test_run_refuses_a_different_policy_engine_or_server(tmp_path: Path, results: Path) -> None:
    refused(tmp_path, "FAIL think", FakePolicy(config=good_config(think=True)))
    refused(tmp_path, "FAIL engine", engine="llamacpp")
    refused(tmp_path, "FAIL server_launcher", server={"launcher": "app", "config": {}})


def test_run_refuses_a_changed_skill_file(
    tmp_path: Path, results: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = results / sr.CRITERIA_NAME
    data = json.loads(path.read_text())
    data["variants"][0]["file_sha256"] = "0" * 64
    path.write_bytes(sc.json_bytes(data))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    path.with_name(path.name + ".sha256").write_text(f"{digest}  {path.name}\n")
    refused(tmp_path, "FAIL skill_files")


def test_judge_refuses_an_incomplete_run(tmp_path: Path, results: Path) -> None:
    code, text = cli(tmp_path, "judge")
    assert code == 1 and "no skill response session" in text


def test_criteria_are_written_once(tmp_path: Path, results: Path) -> None:
    code, text = cli(tmp_path, "write-criteria")
    assert code == 1 and "already exists" in text
