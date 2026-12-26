"""Study 3 스킬 반응 확인(계획 `plans/study-3-plan.md` 17절).

    uv run python -m evidencegate.s3.skill_response write-criteria     # 실행 전 기준 고정(한 번만)
    uv run python -m evidencegate.s3.skill_response run --model <태그>
    uv run python -m evidencegate.s3.skill_response judge --model <태그>

- 기존 스킬 파일만 쓴다(proposer 호출 없음).
- 질문: 이 정책이 스킬 수정에 반응하는가. 반응하지 않으면 후보와 S0의 차이가 생기지 않아 Study 3의
  질문을 검증할 수 없다(Ticket 002의 gemma4:12b 탈락 이유).
- 틀은 논문 부록 C의 탐침(Ticket 010·012)과 같다: 같은 사례·같은 llm_seed에서 처분이 S0와 다른
  에피소드 수를 세고, k 이상이면 "움직였다"고 한다. 바뀌는 것은 하네스가 아니라 스킬이다.
- k는 S0의 같은 seed 재실행 두 번(120쌍)의 불일치에서 Ticket 012의 산식(`t012.stage0.k_rule`)으로
  정한다. k가 상한을 넘으면 잡음이 너무 큰 것이고 불합격이다.
- 변형 선정(`select`): 009b proposer 후보 40개의 gpt-oss Dev-B 칸별 CD 차이로만 고른다. 손실 쪽은
  칸 최솟값이 작은 순, 이득 쪽은 칸 최댓값이 큰 순, 같은 아이디어 묶음은 한 번만 쓴다.
- 실행 전제: 같은 정책이 base-rate 점검을 통과했어야 한다. 이 기준 파일은 점검 기준 v2를 가리키고,
  v2를 대신하는 v3(수치 같음)의 결과를 받는다.
- 결과는 한 번만 쓰고, 기준 해시와 지문을 담는다. CD 차이는 기술용이고 판정에 쓰지 않는다.
"""

import argparse
import json
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, TextIO

from evidencegate.analysis import REPO_ROOT
from evidencegate.bench_runner import block_store
from evidencegate.eval_constants import S0_SKILL_ID
from evidencegate.ids import config_id
from evidencegate.policy import Policy
from evidencegate.preflight import Check
from evidencegate.run_plan import S0_NAME, S0_PATH, Block
from evidencegate.runner import EpisodeRecord
from evidencegate.s3 import screening as sc
from evidencegate.s3 import settings as s3s
from evidencegate.s3.splits import split_cases
from evidencegate.skills import load_skill
from evidencegate.t010.probe import Variant, pair, pair_key, read_records, summarize
from evidencegate.t012.stage0 import CRITERIA_PATH as T012_CRITERIA
from evidencegate.t012.stage0 import describe_run, k_rule, load_criteria

CRITERIA_NAME = "skill-response-criteria.json"
ANALYSIS_009B = Path("results/ticket-009b/analysis.json")
SIDES = ("loss", "gain")


# ---------------------------------------------------------------------------
# 변형 선정과 기준
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Row:
    name: str
    group: str  # 아이디어 묶음
    cells: tuple[Fraction, ...]  # gpt-oss Dev-B 칸별 CD 차이(후보 - S0)


def select(rows: Sequence[Row], per_side: int) -> tuple[list[Row], list[Row]]:
    """손실 쪽을 먼저, 그다음 이득 쪽을 고른다. 이미 쓴 묶음은 건너뛰고 동률은 이름 순이다."""
    used: set[str] = set()

    def take(ordered: Sequence[Row], side: str) -> list[Row]:
        out: list[Row] = []
        for r in ordered:
            if len(out) < per_side and r.group not in used:
                out.append(r)
                used.add(r.group)
        if len(out) < per_side:
            raise ValueError(f"only {len(out)} {side} variants, need {per_side}")
        return out

    losses = sorted((r for r in rows if min(r.cells) < 0), key=lambda r: (min(r.cells), r.name))
    gains = sorted((r for r in rows if max(r.cells) > 0), key=lambda r: (-max(r.cells), r.name))
    loss = take(losses, "loss")
    return loss, take(gains, "gain")


def _load(path: Path) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


def _variants(root: Path) -> list[dict[str, Any]]:
    pool = {c["name"]: c for c in _load(root / s3s.T009B.pool_path)["candidates"]}
    groups = _load(root / s3s.T009B.pool_groups_path)["groups"]
    group_of = {call: name for name, g in groups.items() for call in g["calls"]}
    rows = [
        Row(
            name,
            group_of[pool[name]["call_index"]],
            tuple(
                Fraction(v["exact"])
                for _, v in sorted(c["correct_disposition"]["dev_b_cells"].items())
            ),
        )
        for name, c in _load(root / ANALYSIS_009B)["candidates"].items()
    ]
    out = []
    for side, chosen in zip(SIDES, select(rows, s3s.RESPONSE_PER_SIDE), strict=True):
        for r in chosen:
            path = pool[r.name]["skill_path"]
            extreme = min(r.cells) if side == "loss" else max(r.cells)
            out.append(
                {
                    "name": r.name,
                    "side": side,
                    "skill_id": pool[r.name]["skill_id"],
                    "skill_path": path,
                    "file_sha256": sc.file_sha256(root / path),
                    "idea_group": r.group,
                    "idea": groups[r.group]["label"],
                    "gpt_oss_dev_b_extreme_cell_cd": str(extreme),
                }
            )
    return out


def criteria(root: Path) -> dict[str, Any]:
    split, first_seed, per_cell = s3s.SKILL_RESPONSE
    inputs = (ANALYSIS_009B, s3s.T009B.pool_path, s3s.T009B.pool_groups_path)
    return {
        "version": 1,
        "decided": "2026-12-26 (plans/study-3-plan.md section 17); no skill response data existed",
        "question": "does the policy change its disposition when the skill is edited",
        "screening_criteria_sha256": sc.V2_SHA256,
        "requires": "the same policy passed the base-rate screening under those criteria",
        "split": {"name": split, "first_seed": first_seed, "per_cell": per_cell},
        "s0": {
            "skill_id": S0_SKILL_ID,
            "skill_path": S0_PATH,
            "file_sha256": sc.file_sha256(root / S0_PATH),
            "same_seed_reruns": list(s3s.SKILL_RESPONSE_RERUNS),
        },
        "selection": {
            "source": "the 40 proposer candidates of Ticket 009b, gpt-oss:20b Dev-B only",
            "rule": "loss: smallest minimum cell CD difference; gain: largest maximum cell CD "
            "difference; loss side first; one per idea group; ties by name",
            "per_side": s3s.RESPONSE_PER_SIDE,
            "inputs_sha256": {str(p): sc.file_sha256(root / p) for p in inputs},
        },
        "variants": _variants(root),
        "threshold": {
            "measure": "episodes whose disposition differs from S0 (same case, same llm_seed)",
            "noise": "S0 against its two same-seed reruns, same measure",
            "source": {"file": str(T012_CRITERIA), "sha256": sc.file_sha256(root / T012_CRITERIA)},
            "k_rule": load_criteria(root)["k_rule"],
        },
        "pass_rule": {
            "variants": 2 * s3s.RESPONSE_PER_SIDE,
            "min_moved": s3s.RESPONSE_MIN_MOVED,
            "min_moved_per_side": s3s.RESPONSE_MIN_MOVED_PER_SIDE,
        },
        "judgement": "moved = at least k episodes differ; pass = min_moved and min_moved_per_side "
        "both hold and k does not exceed k_max; no rule is relaxed after the result",
        "on_fail": "the model is rejected as in a failed screening: go to the next model in the "
        "screening order (gemma4:26b-a4b-it-qat after David approves the install), which has to "
        "pass both checks; if none passes, Study 3 stops",
        "descriptive_only": ["cell CD and ES differences", "tool sets", "tool sequences"],
    }


def write_criteria(root: Path, results_dir: Path) -> str:
    return sc.write_once(results_dir / CRITERIA_NAME, criteria(root))


def verified_criteria(results_dir: Path) -> tuple[dict[str, Any], str]:
    path = results_dir / CRITERIA_NAME
    sidecar = path.with_name(path.name + ".sha256")
    if not path.exists() or not sidecar.exists():
        raise ValueError(f"skill response criteria {path} or its .sha256 is missing")
    digest = sc.file_sha256(path)
    if sidecar.read_text().split()[0] != digest:
        raise ValueError(f"skill response criteria {path} differs from its recorded sha256")
    return _load(path), digest


# ---------------------------------------------------------------------------
# 계획과 점검
# ---------------------------------------------------------------------------


def response_plan(data: Mapping[str, Any]) -> tuple[Block, ...]:
    """S0, 변형 셋, S0 재실행 1, 변형 셋, S0 재실행 2(시간에 따른 변화가 한쪽에 몰리지 않게)."""
    split = data["split"]["name"]
    cases = tuple(split_cases(split))
    s0 = data["s0"]
    rerun1, rerun2 = s0["same_seed_reruns"]
    loss = [v for v in data["variants"] if v["side"] == "loss"]
    gain = [v for v in data["variants"] if v["side"] == "gain"]
    mixed = [v for both in zip(loss, gain, strict=True) for v in both]
    half = len(mixed) // 2

    def s0_row(name: str) -> tuple[str, str, str, str, str]:
        return (S0_NAME, "s0", s0["skill_id"], s0["skill_path"], name)

    def row(v: Mapping[str, Any]) -> tuple[str, str, str, str, str]:
        return (v["name"], v["side"], v["skill_id"], v["skill_path"], split)

    rows = [
        s0_row(split),
        *map(row, mixed[:half]),
        s0_row(rerun1),
        *map(row, mixed[half:]),
        s0_row(rerun2),
    ]
    return tuple(Block(i, *r, 0, cases) for i, r in enumerate(rows))


def check_skill_files(root: Path, data: Mapping[str, Any]) -> Check:
    for v in (data["s0"], *data["variants"]):
        path = root / v["skill_path"]
        if not path.exists() or sc.file_sha256(path) != v["file_sha256"]:
            return Check("skill_files", False, f"{v['skill_path']} differs from the criteria")
        if load_skill(path).skill_id != v["skill_id"]:
            return Check("skill_files", False, f"{v['skill_path']} has another skill_id")
    return Check("skill_files", True, f"{len(data['variants'])} variants and S0 as fixed")


def check_screening(results_dir: Path, tag: str, policy: Policy, data: Mapping[str, Any]) -> Check:
    path = sc.result_path(results_dir, tag)
    try:
        _, screening = sc.verified_criteria(results_dir)
    except ValueError as error:
        return Check("screening_passed", False, str(error))
    if not path.exists():
        return Check("screening_passed", False, f"{path} is missing")
    result = _load(path)
    # `verified_criteria`가 v3가 v2를 대신하고 수치가 같음을 확인한다
    same = (
        data["screening_criteria_sha256"] == sc.V2_SHA256
        and result["criteria_sha256"] == screening
        and result["fingerprint"]["config_id"] == config_id(policy)
    )
    detail = f"sha256 {sc.file_sha256(path)}, pass {result['pass']}, same policy and rules {same}"
    return Check("screening_passed", bool(result["pass"]) and same, detail)


def _result_path(results_dir: Path, tag: str) -> Path:
    return results_dir / f"skill-response-{sc.slug(tag)}.json"


def _session_log(tag: str) -> str:
    return f"s3/skill-response-{sc.slug(tag)}-sessions.jsonl"


# ---------------------------------------------------------------------------
# 판정
# ---------------------------------------------------------------------------


def decide(
    different: Mapping[str, int], sides: Mapping[str, str], k: Mapping[str, Any], rule: Any
) -> tuple[list[str], bool]:
    moved = sorted(name for name, n in different.items() if n >= k["k"])
    per_side = [sum(sides[name] == side for name in moved) for side in SIDES]
    ok = (
        not k["over_cap"]
        and len(moved) >= rule["min_moved"]
        and min(per_side) >= rule["min_moved_per_side"]
    )
    return moved, ok


def judge(tag: str, runs_dir: Path, results_dir: Path) -> dict[str, Any]:
    data, digest = verified_criteria(results_dir)
    log = runs_dir / _session_log(tag)
    lines = log.read_text(encoding="utf-8").splitlines() if log.exists() else []
    starts = [
        e
        for e in map(json.loads, filter(None, lines))
        if e["event"] == "session_start" and e["fingerprint"]["criteria_sha256"] == digest
    ]
    if not starts:
        raise ValueError(f"no skill response session for {tag} in {log}")
    fp = starts[-1]["fingerprint"]

    def records(name: str, split: str) -> list[EpisodeRecord]:
        return read_records(Path(fp["store_paths"][f"{split}/{name}"]))

    split = data["split"]["name"]
    expected = {(*c, 0) for c in split_cases(split)}
    s0 = {pair_key(r): r for r in records(S0_NAME, split)}
    if set(s0) != expected:
        raise ValueError(f"incomplete run: {len(s0)} of {len(expected)} S0 episodes")
    reruns = [pair(s0, records(S0_NAME, name)) for name in data["s0"]["same_seed_reruns"]]
    counts = {
        "pairs": sum(len(p) for p in reruns),
        "differing": sum(a.action != b.action for p in reruns for a, b in p),
    }
    threshold = {**counts, **k_rule(counts, data["threshold"])}
    summaries = {}
    for v in data["variants"]:
        variant = Variant(v["name"], v["side"], None, judged=True)
        summaries[v["name"]] = summarize(variant, pair(s0, records(v["name"], split)))
    moved, ok = decide(
        {name: s.different_disposition for name, s in summaries.items()},
        {v["name"]: v["side"] for v in data["variants"]},
        threshold,
        data["pass_rule"],
    )
    result = {
        "status": "skill response check",
        "model": tag,
        "criteria_sha256": digest,
        "fingerprint": fp,
        "threshold": threshold,
        "variants": {name: asdict(s) for name, s in summaries.items()},
        "moved": moved,
        "pass": ok,
        "descriptive": {"s0": describe_run(list(s0.values()))},
    }
    sc.write_once(_result_path(results_dir, tag), result)
    return result


# ---------------------------------------------------------------------------
# 명령
# ---------------------------------------------------------------------------


def main(
    argv: Sequence[str] | None = None,
    *,
    policy_factory: Callable[[str], Policy] | None = None,
    engine_of: Callable[[str], str] | None = None,
    server_of: Callable[[], dict[str, Any]] = sc.current_server,
    out: TextIO = sys.stdout,
    err: TextIO = sys.stderr,
) -> int:
    parser = argparse.ArgumentParser(prog="evidencegate-s3-skill-response")
    parser.add_argument("command", choices=("write-criteria", "run", "judge"))
    parser.add_argument("--model", default=None)
    parser.add_argument("--root", type=Path, default=REPO_ROOT)
    parser.add_argument("--runs-dir", type=Path, default=None)
    parser.add_argument("--results-dir", type=Path, default=None)
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    args = parser.parse_args(argv)
    root: Path = args.root
    runs_dir: Path = args.runs_dir or root / "runs"
    results_dir: Path = args.results_dir or root / sc.RESULTS_DIR
    try:
        if args.command == "write-criteria":
            digest = write_criteria(root, results_dir)
            print(f"criteria {results_dir / CRITERIA_NAME}: sha256 {digest}", file=out)
            return 0
        if not args.model:
            raise ValueError("--model is required")
        tag: str = args.model
        if args.command == "judge":
            result = judge(tag, runs_dir, results_dir)
            print(f"skill response {tag}: {'PASS' if result['pass'] else 'FAIL'}", file=out)
            episodes = len(split_cases(s3s.SKILL_RESPONSE[0]))
            print(f"  k = {result['threshold']['k']} of {episodes}", file=out)
            for name, v in result["variants"].items():
                state = "moved" if name in result["moved"] else "not moved"
                line = f"  {name} ({v['field']}): {v['different_disposition']} -> {state}"
                print(line, file=out)
            return 0
        if sc.model_entry(tag)["client_concurrency"] != 1:
            raise ValueError("only client concurrency 1 has a run path")
        data, criteria_sha = verified_criteria(results_dir)
        plan = response_plan(data)
    except (ValueError, FileExistsError) as error:
        print(f"error: {error}", file=err)
        return 1

    policy = (policy_factory or (lambda t: sc.connect(t, args.ollama_url)))(tag)
    engine = (engine_of or (lambda t: sc.runner_of(t, args.ollama_url)))(tag)
    server = server_of()
    written = _result_path(results_dir, tag)
    screening = check_screening(results_dir, tag, policy, data)
    checks = [
        Check("criteria", True, f"sha256 {criteria_sha}"),
        *sc.policy_checks(policy, tag, engine, server),
        check_skill_files(root, data),
        screening,
        Check("result_not_written", not written.exists(), f"{written}"),
    ]
    fp = {
        **sc.base_fingerprint(policy, tag, plan, root, criteria_sha, engine, server),
        "screening_result": screening.detail,
        "store_paths": {
            f"{b.split}/{b.name}": str(block_store(runs_dir, policy, b).path) for b in plan
        },
    }
    return sc.run_one_at_a_time(
        plan,
        policy,
        checks,
        root=root,
        runs_dir=runs_dir,
        session_log=_session_log(tag),
        fields={"fingerprint": fp},
        out=out,
        err=err,
    )


if __name__ == "__main__":
    raise SystemExit(main())
