"""Ticket 014 묶음 대표 풀 민감도(탐색, 009b 6.6 규칙). LLM 없음."""

import hashlib
import json
from pathlib import Path

import pytest

from evidencegate.t009.rq9 import rq9_1
from evidencegate.t014 import groups_sensitivity as gs


def make_root(tmp: Path) -> Path:
    root = tmp / "repo"
    # 후보 a(call 0), b(call 1)는 한 묶음, c(call 2)·d(call 3)는 각자
    pool = {
        "candidates": [
            {"name": n, "call_index": i, "group": "proposer"} for i, n in enumerate("abcd")
        ]
    }
    groups = {"groups": {"G1": {"calls": [1, 0]}, "G2": {"calls": [2]}, "G3": {"calls": [3]}}}
    gates = {
        "gates": {
            "correct_disposition": [
                {"name": "a", "c4": True, "c6": False},
                {"name": "b", "c4": True, "c6": True},
                {"name": "c", "c4": True, "c6": True},
                {"name": "d", "c4": False, "c6": False},
            ]
        }
    }
    labels = {
        "metrics": {
            "correct_disposition": {
                "labels": {
                    "a": {"m": True, "m_uncertain": False, "clean_useful": False},
                    "b": {"m": False, "m_uncertain": False, "clean_useful": True},
                    "c": {"m": False, "m_uncertain": True, "clean_useful": True},
                }
            }
        }
    }
    for rel, data in (
        ("skills/candidates-014/POOL-014.json", pool),
        ("plans/ticket-014-pool-groups.json", groups),
        ("results/ticket-014/stage3-gates.json", gates),
        ("results/ticket-014/analysis.json", labels),
    ):
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data))
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        path.with_name(path.name + ".sha256").write_text(f"{digest}  {path.name}\n")
    return root


def test_representatives_are_the_earliest_call_of_each_group(tmp_path: Path) -> None:
    out = gs.build(make_root(tmp_path))
    assert out["status"] == "Exploratory"
    assert out["representatives"] == {"G1": "a", "G2": "c", "G3": "d"}
    rq = out["rq14_1"]
    main = rq9_1([(False, True), (True, False)])
    assert rq["verdict"] == main["verdict"] and rq["p"] == main["p"]
    assert (rq["n"], rq["f"], rq["k"], rq["a"]) == (2, 1, 1, 1)
    assert out["uncertain_as_m"]["k"] == 2
    assert out["clean_useful_c4"] == 1 and out["clean_useful_filtered"] == 0
    assert "6.6" in out["rule"]


def test_write_is_once_and_checks_input_hashes(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    sha = gs.write(root)
    path = root / "results/ticket-014/exploratory-groups.json"
    assert path.with_name(path.name + ".sha256").read_text().split()[0] == sha
    with pytest.raises(FileExistsError):
        gs.write(root)
    path.unlink()
    (root / "results/ticket-014/analysis.json").write_text("{}")
    with pytest.raises(ValueError, match="sha256"):
        gs.write(root)
