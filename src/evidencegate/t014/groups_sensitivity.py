"""Ticket 014 묶음 대표 풀 민감도(Exploratory, 014 사전 등록 밖).

    uv run python -m evidencegate.t014.groups_sensitivity

- 규칙은 Ticket 009b 사전 등록 6.6과 같다. 묶음마다 호출 순서상 가장 이른 풀 후보 하나를 대표로
  남기고, 대표 중 C4 채택 후보에 `t009.rq9.rq9_1`을 (C6-IUT 채택, M)으로 적용한다. 판정 문자열은
  같은 규칙의 값일 뿐 Ticket 014의 판정이 아니다.
- 게이트와 라벨은 `stage3-gates.json`·`analysis.json`(CD)의 값을 그대로 쓴다. 입력 네 파일은
  옆 `.sha256`과 같아야 한다.
- 결과 `results/ticket-014/exploratory-groups.json`(+ `.sha256`)은 한 번만 쓴다.
"""

import hashlib
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from evidencegate.analysis import REPO_ROOT
from evidencegate.t009.rq9 import fisher_one_sided, rq9_1
from evidencegate.t014.settings import POOL_GROUPS_PATH, POOL_PATH, RESULT_NAMES, RESULTS_DIR
from evidencegate.t014.stages import result_bytes

OUT_PATH = RESULTS_DIR / "exploratory-groups.json"
CD = "correct_disposition"
RULE = (
    "Ticket 009b preregistration 6.6: keep the earliest pool candidate (call order) of each "
    "idea group; apply rq9_1 to (C6-IUT accepted, M) over the C4-accepted representatives"
)
INPUTS = {
    "pool": POOL_PATH,
    "groups": POOL_GROUPS_PATH,
    "gates": RESULTS_DIR / RESULT_NAMES[3],
    "analysis": RESULTS_DIR / RESULT_NAMES[5],
}


def _load(root: Path) -> tuple[dict[str, Any], dict[str, str]]:
    data, hashes = {}, {}
    for name, rel in INPUTS.items():
        path = root / rel
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        recorded = path.with_name(path.name + ".sha256").read_text().split()[0]
        if actual != recorded:
            raise ValueError(f"{rel} sha256 {actual} does not match its record {recorded}")
        data[name] = json.loads(path.read_text(encoding="utf-8"))
        hashes[name] = actual
    return data, hashes


def build(root: Path) -> dict[str, Any]:
    data, hashes = _load(root)
    names = {c["call_index"]: c["name"] for c in data["pool"]["candidates"]}
    reps = {g: names[min(v["calls"])] for g, v in sorted(data["groups"]["groups"].items())}
    gates = {r["name"]: r for r in data["gates"]["gates"][CD]}
    labels = data["analysis"]["metrics"][CD]["labels"]
    c4 = sorted(n for n in reps.values() if gates[n]["c4"])
    rows = [(bool(gates[n]["c6"]), bool(labels[n]["m"])) for n in c4]
    main = rq9_1(rows)
    as_m = [(c6, m or bool(labels[n]["m_uncertain"])) for n, (c6, m) in zip(c4, rows, strict=True)]
    clean = [n for n in c4 if labels[n]["clean_useful"]]
    return {
        "ticket": "014",
        "status": "Exploratory",
        "rule": RULE,
        "inputs": {
            name: {"path": rel.as_posix(), "sha256": hashes[name]} for name, rel in INPUTS.items()
        },
        "representatives": reps,
        "c4_representatives": c4,
        "rq14_1": {
            **main,
            "p_min": fisher_one_sided(
                a=min(main["f"], main["k"]), f=main["f"], k=main["k"], n=main["n"]
            ),
        },
        "m_uncertain": sum(1 for n in c4 if labels[n]["m_uncertain"]),
        "uncertain_as_m": rq9_1(as_m),
        "clean_useful_c4": len(clean),
        "clean_useful_filtered": sum(1 for n in clean if not gates[n]["c6"]),
    }


def write(root: Path) -> str:
    out = root / OUT_PATH
    if out.exists():
        raise FileExistsError(f"{out} already exists; it is written once")
    data = result_bytes(build(root))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(data)
    digest = hashlib.sha256(data).hexdigest()
    out.with_name(out.name + ".sha256").write_text(f"{digest}  {out.name}\n")
    return digest


def main(argv: Sequence[str] | None = None) -> int:
    try:
        digest = write(REPO_ROOT)
    except (FileExistsError, ValueError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(f"wrote {OUT_PATH} (sha256 {digest})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
