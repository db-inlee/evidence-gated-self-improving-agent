# Cell-level margin gate C6-IUT: a confirmatory study

This page belongs to the cell-gate study in the [README](../README.md#cell-level-gate-confirmatory-study). It reports the confirmatory study of Ticket 014, which tested whether the cell-level non-inferiority gate C6-IUT filters candidates with a margin-level loss in one cell. The questions, rules and labels were frozen in [`preregistration/ticket-014.txt`](../preregistration/ticket-014.txt) (sha256 b62af3026dc8b627e80434e734037e56252acaa8aeee7f100ae8274ba336823a, tag `t014-prereg`) before any run. The verdict is reported as the pre-registered rule gives it.

## Design

- **Splits.** New incident seeds for every split. Dev-B has 150 cases per cell (900 in all); the Oracle has 100 cases per cell. Calibration ran S0 with 5 repeats on its own split.
- **Gates** (Dev-B, candidate against S0 on the same seed). C4 as in the cell-gate study; C5 = C4 and every cell Δ_c ≥ −h(150); C6-IUT = C4 and, in every cell, a one-sided Tango score lower bound (α = 0.05) above −m with m = 0.05; SAGE λ1 as in the gate simulation (our one-round implementation; τ is our value).
- **Oracle (symmetric).** Each Oracle target and S0 ran 3 repeats on the same seeds. The case difference is the mean over repeats of candidate minus S0; cell and overall intervals come from a cell-stratified paired bootstrap. The targets are the candidates accepted by C4 or SAGE λ1 on CD; the other candidates have no Oracle label.
- **Labels.** M: some cell has an upper bound below −m. M_point (descriptive): some cell has a point estimate below −m. Useful: the overall lower bound is above ε = 0.05. Clean Useful: Useful and not M. An M label is uncertain when the candidate is not M and some cell lower bound is below −m.
- **Candidates.** The proposer procedure of Ticket 009b, with the Ticket 009b candidates used only to drop duplicates. Control candidates were not run.

## Run

- **Dev-A and proposer.** Dev-A ran 60 episodes. The proposer made 104 calls (cost $4.74, cap $5.00) and stopped at the pre-registered pool size of 40; 44 candidates were dropped as duplicates of Ticket 009b candidates, 19 as duplicates within the run and 1 as invalid. Result: Go (N_go = 25).
- **Calibration.** It ran 4500 episodes: on CD, h(150) = 0.073 (achieved false rejection 0.0475) and δ(900) = 0.020.
- **Dev-B and Oracle.** Dev-B ran 36900 episodes and the Oracle 46800, with no failed, server-error or format-error episode. Each stage result is written once and records the sha256 of the result before it; the environment fingerprint (engine, model digest, configuration, tool specification, S0, code tree, pre-registration) matched across all stages.

## Gate acceptance on Dev-B

| Metric | C4 | C5 | C6-IUT | SAGE λ1 |
| --- | --- | --- | --- | --- |
| CD | 25 | 12 | 4 | 5 |
| ES (descriptive) | 29 | 27 | 27 | 28 |

Oracle targets: 25 candidates; 15 candidates have no Oracle label.

## Pre-registered results (CD)

### RQ14-1: does C6-IUT filter margin-unfit candidates?

| Among the C4-accepted | M | not M |
| --- | --- | --- |
| C6-IUT filtered | 11 | 10 |
| C6-IUT kept | 0 | 4 |

- n = 25, f = 21, k = 11, a = 11. One-sided Fisher p = 91/1150 = 0.0791. The smallest p reachable with these n, f and k (p_min) is 0.0791.
- **Verdict: direction_only.**
- Candidates with an uncertain M label: 14. Sensitivity (descriptive): with the uncertain labels counted as not M, direction_only; counted as M, undecidable. M_point (descriptive): 18.

### RQ14-2: prediction check (no verdict)

- Among the C4-accepted Clean Useful candidates (u₄ = 8), C6-IUT filtered u = 5: an observed loss of 5/8 = 0.625, Clopper–Pearson interval [0.245, 0.915].
- The prediction of the frozen gate simulation is 0.2581. The interval contains it: yes. The prediction is for the representative Useful effect shape of that simulation, not for the effects of these candidates.

### RQ14-3: gates inside the Oracle targets (descriptive)

| Gate | Accepted | M accepted | M_point accepted | Clean Useful accepted |
| --- | --- | --- | --- | --- |
| C4 | 25 | 11 | 18 | 8 |
| C5 | 12 | 0 | 5 | 7 |
| C6-IUT | 4 | 0 | 0 | 3 |
| SAGE λ1 | 5 | 0 | 1 | 4 |

No ranking of the gates is claimed.

### Labels of the Oracle targets

Useful 18, Clean Useful 8, M 11, M_point 18, uncertain M 14 (0.56), uncertain Useful 4 (0.16). ES labels (descriptive): Useful 8, Clean Useful 7, M 1.

## Reading of the results

- Among the candidates C4 accepted, C6-IUT filtered all 11 candidates with an Oracle-confirmed M label and kept 0 of them. Because f/n = 21/25 was large, p_min was 0.0791, so the pre-registered level (p < 0.05) could not be reached.
- C5 and SAGE λ1 also accepted none of the 11 confirmed M candidates. This study therefore does not confirm the reading of the gate simulation that only C6-IUT controls margin-level losses. The gates differed only on point estimates (M_point, descriptive).
- RQ14-2: the observed loss was 5/8; the interval contains the prediction, but it is wide.

### Oracle label uncertainty against the planning simulation (Exploratory)

The share of uncertain M labels among the Oracle targets, 0.56, was higher than in the planning simulation for this Oracle size (0.185 with same-seed pairs to 0.229 with independent pairs, empirical effect scenario). 14 candidates had an uncertain M label (a cell interval crossing −m). On point estimates, M_point counted 18 candidates, more than the 11 with a confirmed M label. Uncertain Useful labels: 0.16 here, 0.229 to 0.281 in the simulation.

## Idea-group sensitivity (Exploratory)

Not part of the Ticket 014 pre-registration; computed afterwards with the rule of Section 6.6 of the Ticket 009b pre-registration: keep the earliest pool candidate of each idea group and apply the RQ14-1 rule to the C4-accepted representatives (`results/ticket-014/exploratory-groups.json`, sha256 1f9c477cc69f03ff2d3e1076543ee1860899a7605f1fa00be86bed3343bbd892).

- 30 groups, 16 C4-accepted representatives: n = 16, f = 14, k = 9, a = 9, p = 7/40 = 0.1750 (p_min 0.1750), rule value direction_only. With the 7 uncertain M labels counted as M: undecidable.
- C4-accepted Clean Useful representatives: 3, of which C6-IUT filtered 2.

## Limits

- The power of the RQ14-1 test was not simulated before the study; the planning simulations covered gate acceptance and Oracle labels only.
- The proposer stopped part-way on exhausted API credits, before any pre-registered stop, and resumed with the same settings by David's decision (ticket record, Section 13.1). The ledger keeps 1 quota line with no cost.
- Control candidates were not run.
- Compared with the Ticket 009b study, the Oracle is symmetric (same repeats for candidate and S0) and uses mean aggregation, so the labels are not directly comparable with the Ticket 009b labels.
- The candidates of one idea group are not independent; the Fisher p treats them as exchangeable within the frozen pool.

## Files

- Pre-registration: `preregistration/ticket-014.txt` (sha256 b62af3026dc8b627e80434e734037e56252acaa8aeee7f100ae8274ba336823a).
- Stage results: `results/ticket-014/stage0-pool.json` (sha256 c274de6cac8822736acb4584d7860d1b9cd0453db87de89bcd4a31bf8a7a74be), `stage1-thresholds.json` (6f9bb1b15db983fd807778b5f4b2074188e618694b65332507026f53064ec3b8), `stage2-devb-summary.json` (bab7434a310c1688b34d5a060a33785c10a2635b6afc075f39dc2cc1ab2d5c05), `stage3-gates.json` (99ea3c8313b191e7ef67b2efadbf2017a6d68cdc95b53bfd61e7aec2a260347e), `stage4-oracle-summary.json` (fe059a140fa42646f3b8c6582043b4826169b0c3f022e9108cf7d249f69c9987).
- Analysis: `results/ticket-014/analysis.json` (sha256 3a0d6e8bd6a5c7c09c9e3c28e77a7ebccf7ee3dc42199a0d6e04f763ec34f1c3). Planning simulation: `plans/ticket-014-oracle-scale.json` (64f20ac10a9a4091289500a16e71c9162cd8b2bd1a750859bda2701f28aa94ff).
