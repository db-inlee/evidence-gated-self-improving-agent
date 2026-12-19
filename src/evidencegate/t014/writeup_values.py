"""Ticket 014 결과를 문서 값(`t014.`)으로 바꾼다. `evidencegate.writeup`이 부른다.

- 입력: `results/ticket-014/`의 단계 결과(0~4), `analysis.json`, 묶음 민감도
  (`exploratory-groups.json`), 계획 모의(`plans/ticket-014-oracle-scale.json`). sha256 확인은
  `writeup.load_follow_up`이 한다.
- kind: 사전 등록 판정과 그 근거·라벨·게이트·단계 수치는 `result`, 묶음 민감도와 계획 모의 범위는
  `exploratory`, 사전 등록 설계 값은 `design`이다.
- 비율은 소수 3자리(p는 4자리) half-up으로 보이고, 정확한 값(분수 문자열)을 함께 둔다.
"""

from collections.abc import Mapping
from decimal import ROUND_HALF_UP, Decimal
from fractions import Fraction
from typing import Any

from evidencegate.t014 import settings as s

Value = dict[str, str]
CD, ES = "correct_disposition", "evidence_safe"
GATES = ("C4", "C5", "C6_IUT", "SAGE_l1")
ROW_GATES = {"C4": "c4", "C5": "c5", "C6_IUT": "c6", "SAGE_l1": "sage"}
SIM_CONDITIONS = ("n100_r3_mean_same_seed", "n100_r3_mean_independent")


def _dec(x: Fraction | float, digits: int) -> str:
    d = (
        Decimal(x.numerator) / Decimal(x.denominator)
        if isinstance(x, Fraction)
        else Decimal(repr(x))
    )
    return f"{d.quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP):.{digits}f}"


def _frac(x: Fraction, kind: str, digits: int = 3) -> Value:
    return {"exact": str(x), "display": _dec(x, digits), "kind": kind}


def _ratio(k: int, n: int, kind: str) -> Value:
    return {"exact": f"{k}/{n}", "display": f"{k}/{n}", "kind": kind}


def _int(x: int, kind: str) -> Value:
    return {"exact": str(x), "display": str(x), "kind": kind}


def _text(x: str, kind: str) -> Value:
    return {"exact": x, "display": x, "kind": kind}


def _float(x: float, kind: str, digits: int = 3) -> Value:
    return {"exact": repr(x), "display": _dec(x, digits), "kind": kind}


def _fr(node: Mapping[str, Any]) -> Fraction:
    return Fraction(node["exact"])


def _rq1(rq: Mapping[str, Any], prefix: str, kind: str) -> dict[str, Value]:
    out = {
        f"{prefix}.verdict": _text(rq["verdict"], kind),
        **{f"{prefix}.{k}": _int(rq[k], kind) for k in ("n", "f", "k", "a")},
        f"{prefix}.p": _frac(_fr(rq["p"]), kind, 4),
        f"{prefix}.p_exact": _text(rq["p"]["exact"], kind),
        f"{prefix}.p_min": _frac(_fr(rq["p_min"]), kind, 4),
    }
    return out


def _gate_counts(rows: list[Mapping[str, Any]], metric: str) -> dict[str, Value]:
    return {
        f"t014.gates.{metric}.{g}": _int(sum(1 for r in rows if r[field]), "result")
        for g, field in ROW_GATES.items()
    }


def t014_values(
    stage0: Mapping[str, Any],
    stage1: Mapping[str, Any],
    stage2: Mapping[str, Any],
    stage3: Mapping[str, Any],
    stage4: Mapping[str, Any],
    analysis: Mapping[str, Any],
    groups: Mapping[str, Any],
    oracle_scale: Mapping[str, Any],
) -> dict[str, Value]:
    r = "result"
    out: dict[str, Value] = {}
    # 설계(사전 등록)
    design = {
        "n_c": s.N_C,
        "n_dev_b": s.N_DEV_B,
        "n_o": s.ORACLE[2],
        "oracle_repeats": len(s.ORACLE_REPEATS),
        "calibration_repeats": len(s.CALIBRATION_REPEATS),
        "n_go": s.N_GO,
        "pool_target": s.POOL_TARGET,
        "max_calls": s.MAX_CALLS,
        "cells": 6,
    }
    out |= {f"t014.design.{k}": _int(v, "design") for k, v in design.items()}
    out |= {
        "t014.design.margin": _frac(s.MARGIN, "design", 2),
        "t014.design.alpha": _frac(s.C6_ALPHA, "design", 2),
        "t014.design.eps": _frac(s.USEFUL_EPS, "design", 2),
        "t014.design.budget_usd": _text(f"{s.BUDGET_USD:.2f}", "design"),
        "t014.design.predicted_loss": _frac(s.PREDICTED_LOSS, "design", 4),
    }
    # 단계 0
    out |= {
        "t014.stage0.go": _text("Go" if stage0["go"] else "No-Go", r),
        "t014.stage0.calls": _int(stage0["calls"], r),
        "t014.stage0.pool": _int(stage0["pool_size"], r),
        "t014.stage0.excluded_009b": _int(len(stage0["excluded_009b"]), r),
        "t014.stage0.proposer_duplicates": _int(stage0["proposer_duplicates"], r),
        "t014.stage0.invalid": _int(stage0["invalid"], r),
        "t014.stage0.cost_usd": _text(f"{stage0['cost_usd']:.2f}", r),
        "t014.stage0.quota_lines": _int(stage0["ledger_lines"].get("quota", 0), r),
        "t014.stage0.dev_a_episodes": _int(stage0["dev_a"]["episodes"], r),
    }
    # 단계 1
    for metric, short in ((CD, "cd"), (ES, "es")):
        row = stage1["thresholds"][metric]
        out |= {
            f"t014.stage1.{short}.h": _frac(_fr(row["h"]), r, 3),
            f"t014.stage1.{short}.delta": _frac(_fr(row["delta"]), r, 3),
            f"t014.stage1.{short}.achieved": _frac(_fr(row["achieved"]), r, 4),
        }
    out["t014.stage1.episodes"] = _int(stage1["episodes"], r)
    # 단계 3
    for metric, short in ((CD, "cd"), (ES, "es")):
        out |= {
            k.replace(f".{metric}.", f".{short}."): v
            for k, v in _gate_counts(stage3["gates"][metric], metric).items()
        }
    targets = stage3["oracle_targets"]["proposer"]
    out["t014.targets.count"] = _int(len(targets), r)
    out["t014.targets.no_label"] = _int(len(stage3["gates"][CD]) - len(targets), r)
    out["t014.stage2.episodes"] = _int(stage2["episodes"], r)
    out["t014.stage4.episodes"] = _int(stage4["episodes"], r)
    # 단계 5(CD 판정)
    rq1 = analysis["rq14_1"]
    out |= _rq1(rq1, "t014.rq1", r)
    out |= {f"t014.rq1.table.{k}": _int(v, r) for k, v in rq1["table"].items()}
    out |= {
        "t014.rq1.m_uncertain": _int(rq1["m_uncertain"], r),
        "t014.rq1.m_point": _int(rq1["m_point"], r),
        "t014.rq1.sens.as_m": _text(rq1["sensitivity"]["uncertain_as_m"]["verdict"], r),
        "t014.rq1.sens.as_not_m": _text(rq1["sensitivity"]["uncertain_as_not_m"]["verdict"], r),
        "t014.rq1.f_over_n": _ratio(rq1["f"], rq1["n"], r),
    }
    rq2 = analysis["rq14_2"]
    lo, hi = rq2["interval"]
    out |= {
        "t014.rq2.u_4": _int(rq2["u_4"], r),
        "t014.rq2.u": _int(rq2["u"], r),
        "t014.rq2.loss": _ratio(rq2["u"], rq2["u_4"], r),
        "t014.rq2.loss_dec": _frac(_fr(rq2["loss"]), r, 3),
        "t014.rq2.ci": {
            "exact": f"[{lo!r}, {hi!r}]",
            "display": f"[{_dec(lo, 3)}, {_dec(hi, 3)}]",
            "kind": r,
        },
        "t014.rq2.contains": _text("yes" if rq2["contains_prediction"] is True else "no", r),
    }
    for g in GATES:
        row = analysis["rq14_3"][g]
        out |= {f"t014.rq3.{g}.{k}": _int(row[k], r) for k in ("accepted", "m", "m_point",
                                                               "clean_useful")}  # fmt: skip
    for metric, short in ((CD, "cd"), (ES, "es")):
        counts = analysis["metrics"][metric]["counts"]
        out |= {f"t014.labels.{short}.{k}": _int(v, r) for k, v in counts.items()}
    counts = analysis["metrics"][CD]["counts"]
    n_t = len(targets)
    out["t014.labels.cd.m_uncertain_rate"] = _frac(Fraction(counts["m_uncertain"], n_t), r, 2)
    out["t014.labels.cd.useful_uncertain_rate"] = _frac(
        Fraction(counts["useful_uncertain"], n_t), r, 2
    )
    # 탐색: 계획 모의 범위(경험 분포 시나리오, n_o 100, R 3, mean)
    rows = {row["condition"]: row for row in oracle_scale["rows"]}
    for cond, short in zip(SIM_CONDITIONS, ("same_seed", "independent"), strict=True):
        scen = rows[cond]["scenarios"]["empirical|-"]
        out[f"t014.sim.m_uncertain.{short}"] = _float(
            scen["severe_uncertain"]["estimate"], "exploratory"
        )
        out[f"t014.sim.useful_uncertain.{short}"] = _float(
            scen["useful_uncertain"]["estimate"], "exploratory"
        )
    # 탐색: 묶음 대표 풀 민감도
    e = "exploratory"
    out |= _rq1(groups["rq14_1"], "t014.groups.rq1", e)
    out |= {
        "t014.groups.count": _int(len(groups["representatives"]), e),
        "t014.groups.c4": _int(len(groups["c4_representatives"]), e),
        "t014.groups.m_uncertain": _int(groups["m_uncertain"], e),
        "t014.groups.as_m": _text(groups["uncertain_as_m"]["verdict"], e),
        "t014.groups.clean_useful_c4": _int(groups["clean_useful_c4"], e),
        "t014.groups.clean_useful_filtered": _int(groups["clean_useful_filtered"], e),
    }
    return out
