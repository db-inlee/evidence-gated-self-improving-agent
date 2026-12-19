"""문서 값 확장(Ticket 014 종료): 확증 연구 D 결과(`t014.`)와 문서. LLM 없음."""

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from evidencegate import writeup as w
from evidencegate import writeup_artifacts as wa
from evidencegate import writeup_render as wr

REPO_ROOT = Path(__file__).resolve().parents[1]
VALUES = REPO_ROOT / "writeup" / "generated" / "values.json"


@pytest.fixture(scope="module")
def values() -> dict[str, dict[str, str]]:
    data: dict[str, dict[str, str]] = json.loads(VALUES.read_text(encoding="utf-8"))
    return data


def test_the_014_inputs_are_pinned_and_match_their_sidecars() -> None:
    for name in w.T014_RESULTS:
        path, digest = w.FOLLOW_UP_INPUTS[name]
        assert hashlib.sha256((REPO_ROOT / path).read_bytes()).hexdigest() == digest
        sidecar = REPO_ROOT / path.with_name(path.name + ".sha256")
        assert sidecar.read_text().split()[0] == digest
    prereg = (REPO_ROOT / w.PREREG_014_PATH).read_bytes()
    assert hashlib.sha256(prereg).hexdigest() == w.PREREG_014_SHA256


def test_verdict_and_counts_come_from_the_analysis(values: dict[str, Any]) -> None:
    analysis = json.loads((REPO_ROOT / "results/ticket-014/analysis.json").read_text())
    assert values["t014.rq1.verdict"]["display"] == analysis["rq14_1"]["verdict"]
    assert values["t014.rq1.verdict"]["kind"] == "result"
    shown = {
        "t014.rq1.n": "25",
        "t014.rq1.f": "21",
        "t014.rq1.p_exact": "91/1150",
        "t014.rq1.p_min": "0.0791",
        "t014.rq1.table.kept_m": "0",
        "t014.rq2.loss": "5/8",
        "t014.rq2.contains": "yes",
        "t014.rq3.C5.m": "0",
        "t014.labels.cd.m_uncertain_rate": "0.56",
    }
    for key, display in shown.items():
        assert values[key]["display"] == display, key


def test_sensitivity_and_simulation_values_are_exploratory(values: dict[str, Any]) -> None:
    keys = [k for k in values if k.startswith(("t014.groups.", "t014.sim."))]
    assert keys and {values[k]["kind"] for k in keys} == {"exploratory"}
    assert values["t014.groups.rq1.p_exact"]["display"] == "7/40"


def test_014_names_are_allowed() -> None:
    assert not wa.ALLOWED_NAME.sub("", "Ticket 014 RQ14-1 RQ14-3").strip()
    assert wa.ALLOWED_NAME.sub("", "RQ14-4").strip()


def test_the_study_page_is_rendered() -> None:
    docs = {d.template.name: d for d in wr.DOCUMENTS}
    doc = docs["study-3-confirmatory-cell-margin.template"]
    assert doc.output == Path("docs/study-3-confirmatory-cell-margin.md")
    text = (REPO_ROOT / doc.output).read_text(encoding="utf-8")
    assert "Verdict: direction_only" in text
