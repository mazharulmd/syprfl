# Reviewer comments → code changes

Manuscript **JISAS-D-26-03650**, major revision (decision of 9 Aug 2026).
This file maps each reviewer comment to the code that now addresses it, and
says plainly which comments the code cannot settle because they are about
the text.

Everything below runs from this repository. The automated suite is offline
(synthetic backend, no dataset download):

```bash
pytest tests -q                    # 115 tests
```

---

## Reviewer 1

| # | Comment | Status | Where |
|---|---------|--------|-------|
| 1 | Reframe abstract sentences; add headline quantitative results | **Manuscript** — but the numbers to quote are now generated: `scripts/make_tables.py` writes the accuracy/F1 matrices and `results/tables/claims.txt` | `scripts/make_tables.py` |
| 2 | Table 6 does not support the "second-best accuracy and F1" claim | **Fixed in code** — the ranking is now computed, not asserted. `claims.txt` prints, per dataset and attack, the top-3 methods and SyPrFL's exact rank for both accuracy and macro-F1. Check every superlative in the text against that file before resubmitting. | `scripts/make_tables.py::claims_report` |
| 3 | Add a limitations discussion to the conclusion | **Manuscript.** The measurable limitations the code exposes are listed in [Findings](#findings-the-code-forces-into-the-text) below — the calibration-window vulnerability, the DP-granularity question, the κ floor, and the two overhead denominators. | — |
| 4 | Uniform citation style | **Manuscript** (`casrefs.bib`). | — |

---

## Reviewer 2 — Novelty

| # | Comment | Status | Where |
|---|---------|--------|-------|
| 1 | Justify DP-PCC as more than projection + HDBSCAN + mean distance | **Partly code.** The ablation that makes the argument empirically is now implemented: `foolsgold_dp_proj` runs FoolsGold's cosine-similarity weighting on the *same* DP projections SyPrFL sees. If cohesion were interchangeable with cosine similarity, that baseline would match SyPrFL. | `syprfl/defenses/foolsgold_dp.py` |
| 2 | Formal justification that the two-channel design is non-obvious | **Partly code.** `scripts/worked_example_secagg.py` shows the naive server-side weighting of masked submissions producing a corrupted sum, and the residual subtraction repairing it — i.e. why the bridge between channels needs the construction of Section 6.3 rather than a multiplication. | `scripts/worked_example_secagg.py` |
| 3 | **Add FoolsGold+DP as a baseline** | **Done.** Two variants, because there are two ways to add DP and they fail differently: `foolsgold_dp` (plaintext detection, DP noise on the aggregate — keeps robustness, does *not* hide updates) and `foolsgold_dp_proj` (detection on the private channel — hides updates, and tests whether DP-PCC is needed). Both are in `configs/full.yaml`. | `syprfl/defenses/foolsgold_dp.py`, `tests/test_foolsgold_dp.py` |
| 4 | Support the "first protocol" claim | **Partly code.** The capability matrix is now a data structure with one row per defense and is rendered into `capabilities.tex`; `claims.txt` reports which defenses occupy the three-way intersection and which of those are prior work. The claim survives as *"no prior protocol"* — state it that way. | `syprfl/defenses/registry.py::DEFENSE_CAPABILITIES` |

## Reviewer 2 — Experimental

| # | Comment | Status | Where |
|---|---------|--------|-------|
| 5 | **n ≥ 50 clients** | **Done.** `configs/full.yaml` and `configs/headline.yaml` run at `n_clients: 50`; `configs/scaling.yaml` sweeps `[10, 20, 50, 100]`, covering the claimed cross-silo range. `scripts/make_figures.py` plots accuracy and detection F1 against `n`. | `configs/*.yaml` |
| 6 | **A second architecture** | **Done.** Two added: a 1-D CNN and a bidirectional GRU, through a registry, with `arch` plumbed from config to loop to results CSV. Their parameter counts differ from the MLP's by 2–4x, so `d` genuinely changes. | `syprfl/models/` |
| 7 | **Reconcile T=30 with T=200** | **Done.** `rounds` accepts a list; `configs/scaling.yaml` runs `[30, 200]`. `eval_every` records per-round metrics so the convergence claim is checked rather than argued. | `scripts/run_experiments.py` |
| 8 | **Ablate the projection dimension k** | **Done.** `python scripts/run_ablation.py --sweep k` over `k ∈ {8,…,256}`, reporting accuracy *and* detection F1 (the bounds are about detection, so accuracy alone would not answer it). | `configs/ablation.yaml` |
| 9 | **More seeds** | **Done.** 5 seeds (42, 1, 7, 13, 21) everywhere. | `configs/*.yaml` |
| 10 | **Report ρ_H empirically on all three datasets** | **Done.** ρ_H and ρ_S are measured every round from the projections the detector actually saw, written to the results CSV, and tabulated per dataset by `scripts/estimate_bounds.py` — which also evaluates the Theorem 2 bounds at the measured values. A monitor projection gives ρ_H for non-projection defenses too, so the floor is comparable across the grid. | `syprfl/analysis/bounds.py`, `scripts/estimate_bounds.py` |

## Reviewer 2 — Security

| # | Comment | Status | Where |
|---|---------|--------|-------|
| 11 | **Analyse the calibration phase as an attack window** | **Done, and it is a real vulnerability.** `T_cal` is now implemented (it was described in Section 6.4 but absent from the code); attack `A7_calibration` coordinates *during* the window to drag τ down, then poisons against the lowered threshold. Measured on the synthetic fixture, mean post-calibration detection F1 falls 0.94 → 0.67 under the population statistic and 0.44 → 0.11 under the published cluster-median rule; the trimmed statistic holds at 0.88. Sweep it with `--sweep t_cal` and `--sweep tau_mode`. | `syprfl/defenses/dppcc.py`, `syprfl/attacks/attacks.py::A7_CalibrationPoison` |
| 12 | **Define and bound κ(ρ_S, ρ_H)** | **Done.** `kappa()` implements the constant from the theorem's own proof decomposition, documented term by term; `kappa_floor()` returns what survives perfect detection; `empirical_bias_ratio()` measures the *left-hand side* of Eq. (20) each round so the inequality is checked. See [Findings](#findings-the-code-forces-into-the-text) — κ does not vanish as ρ_S/ρ_H → 0. | `syprfl/analysis/bounds.py` |
| 13 | Justify the non-collusion assumption between Sybil adversary and server | **Manuscript.** Nothing in the code establishes it; the threat model has to argue it (consortium operator, contractual/audit separation) or the claim has to be weakened. | — |
| 14 | Complete proof for Theorem 4 | **Manuscript.** The code supports it: `configs/scaling.yaml` runs T=200 with per-round metrics, which is the empirical convergence evidence the proof sketch currently substitutes for. | — |

## Reviewer 2 — Writing

| # | Comment | Status | Where |
|---|---------|--------|-------|
| 15 | Support the abstract's "no prior protocol" claim | See comment 4. | |
| 16 | **Worked numerical example for weighted SecAgg** | **Done.** `python scripts/worked_example_secagg.py` prints a four-client, three-dimensional round with a flagged Sybil group: plaintext updates, pairwise seeds, masked submissions in 𝔽_q, the corrupted naive weighted sum, `Unmask({w_i})`, and exact recovery — plus a LaTeX table for Section 6.3. | `scripts/worked_example_secagg.py` |
| 17 | **Formally define `Unmask`** | **Done.** `unmask(weights, seeds, d)` implements `Σ_{i<j}(w_i − w_j)s_{i,j}` for real, in three backends (finite-field, float, and an `ideal` shortcut for the grid). Tests pin exact recovery, mask cancellation, the zero residual under equal weights, and the corruption without the residual. The previous implementation added masks and multiplied them by zero — the algebra was never exercised. | `syprfl/defenses/secagg.py`, `tests/test_secagg_construction.py` |
| 18 | **Rationale for C=50 vs C=15** | **Done two ways.** The reasoning is documented where the two bounds are applied — the projection bound sets detection sensitivity and trades against privacy; the aggregation bound limits how far one client can move the model and trades against utility. And the aggregation-channel clipping is now actually *applied* (it was documented in Section 8.2 but missing from the code). `--sweep clip` measures the pair. | `syprfl/defenses/syprfl_agg.py` |
| 19 | Rewrite Section 9.6 as analysis, not marketing | **Manuscript.** The measured quantities that can replace the rhetoric: `results/overhead/overhead.txt`, `results/bounds/bounds.txt`, `claims.txt`. | — |
| 20 | Clarify the scope of ChatGPT involvement | **Manuscript** (the declaration section). | — |

---

## Reviewer 3

| Comment | Status | Where |
|---------|--------|-------|
| Avoid long sentences | **Manuscript.** | — |
| "first federated aggregation protocol" needs support | See Reviewer 2, comment 4. | `registry.py`, `claims.txt` |
| Fig. 1 steps need correction | **Manuscript** (figure source). The protocol the figure should depict is Algorithms 1–2 as implemented in `syprfl_agg.py`, including the calibration window and both clipping bounds. | — |
| **DP budget scale, and its reflection in the results** | **Done.** `syprfl/privacy/accountant.py` computes the RDP budget; `scripts/privacy_budget_report.py` tabulates ε for each (σ, C, T, granularity); `--sweep epsilon` / `--sweep sigma` measure what each budget costs in accuracy and detection. Every DP run writes its ε to the results CSV. | `syprfl/privacy/accountant.py` |
| **Multiple non-IID settings** | **Done.** `alpha` accepts a list; `configs/scaling.yaml` runs IID, 1.0, 0.5, 0.1. | `configs/scaling.yaml` |
| Fig. 8 presentation | **Done.** Redrawn: grouped precision/recall/F1 with error bars, value labels, hatching, ≥11pt fonts, restricted to post-calibration rounds (mixing in the window understated recall). | `scripts/make_figures.py::fig_detection` |
| **Table 7 details and correctness** | **Done.** Now measured, not quoted: `scripts/measure_overhead.py` times each aggregator and models communication explicitly. See [Findings](#findings-the-code-forces-into-the-text). | `scripts/measure_overhead.py`, `syprfl/analysis/overhead.py` |
| Figure text visibility | **Done.** One shared style, minimum 11pt, vector output, greyscale-safe markers/hatching. | `scripts/make_figures.py` |
| Table 2 typing errors | **Manuscript** (notation table). | — |
| Conclusion must follow from the results | **Manuscript.** `claims.txt` is the check. | — |
| Table 6 correctness | See Reviewer 1, comment 2. | |

---

## Findings the code forces into the text

These came out of making the claims computable. They are not optional
polish: three of them contradict statements currently in the manuscript.

1. **The DP granularity has to be stated.** At σ=0.5, C=50, k=64 the
   cumulative budget over T=200 rounds is **ε ≈ 5.0** under record-level
   accounting (a client's local update treated as an average over ~4000
   records, the DP-SGD convention) and **ε > 10⁵** under client-level
   accounting, where the projection of a whole update is as sensitive as
   the update. The paper's quoted ≈7.8 is consistent with the record-level
   reading, but Section 4.3 bounds sensitivity by ‖Π‖_op·C, which is the
   client-level one. Pick one, say which, and quote the number the
   accountant gives.
   Also worth stating: ‖Π‖_op ≈ 1+√(d/k) ≈ 34 at these settings, so the
   operator-norm bound is ~35x looser than the Johnson–Lindenstrauss route.
   `sensitivity(mode=...)` exposes all three conventions.

2. **κ does not vanish.** Theorem 3 says κ(ρ_S,ρ_H) → 0 as ρ_S/ρ_H → 0.
   Under Eq. (11) a *perfectly detected* group of size |g| keeps total
   weight |g|·(1/|g|) = 1 — the "a whole Sybil group counts as one honest
   client" property the paper is proud of. So the residual bias floors at
   G/W·(2C_agg/σ_H) rather than at zero. State the floor
   (`kappa_floor()`); the separation controls Pr[FN], not κ's floor.

3. **Table 7 depends on a denominator that was never given.** With masks
   materialized, SyPrFL's *aggregation step* costs ~80x FedAvg's at n=10
   (SecAgg alone ~70x): masking is O(n²d), a weighted mean is O(nd). Per
   *end-to-end round*, with local training included, it is **1.17x** —
   which matches the paper's 1.18x. Communication measures **1.003x**, not
   1.03x. Both are defensible; the caption has to say which cost it is
   normalizing. One claim does not survive either reading: SyPrFL is not
   "1.12x faster than FoolsGold" — FoolsGold's aggregation is ~40x
   *cheaper*, because it skips the masking SyPrFL exists to provide. Drop
   that sentence or reframe it as the price of privacy.

4. **The calibration window is exploitable** (comment 11 above). It needs
   either the robust statistic as the default and a sentence saying why, or
   an explicit acknowledgement in the threat model.

5. **Two paper/code divergences are now resolved in the code's favour**,
   and the text should match:
   - The aggregation channel is now clipped at C=15 as Section 8.2 says.
     It previously was not clipped at all, which means the robustness
     numbers change and must be regenerated.
   - Trust weights follow Eq. (11)'s 1/|g|. The old code used 1/|g|², with
     a comment that 1/|g| is too weak against backdoors. If the A6 numbers
     regress, that is a real result: either publish the generalized rule
     1/|g|^p with the `--sweep trust_power` ablation, or keep p=1 and
     report the backdoor ASR honestly.

6. **The baseline statistic of Eq. (14) has a blind spot.** A median over
   per-cluster cohesions is undefined-in-practice when honest clients are
   dispersed enough that HDBSCAN returns them all as noise — then the only
   cluster is the Sybil group, the median *is* its cohesion, and it can
   never be flagged. The default is now the population median pairwise
   distance, which is also what Definition 5's ρ_H actually refers to.
   `tests/test_dppcc_calibration.py::test_population_statistic_survives_a_sybil_only_cluster`
   pins the difference. Eq. (14) should be restated accordingly.

---

## Regenerating everything

```bash
# main grid (large: check the size first)
python scripts/run_experiments.py --config configs/full.yaml --dry-run
python scripts/run_experiments.py --config configs/headline.yaml

# scaling: clients, architectures, horizon, heterogeneity
python scripts/run_experiments.py --config configs/scaling.yaml --limit 200

# ablations
python scripts/run_ablation.py --sweep k
python scripts/run_ablation.py --sweep epsilon
python scripts/run_ablation.py --sweep clip
python scripts/run_ablation.py --sweep t_cal
python scripts/run_ablation.py --sweep tau_mode

# analysis artefacts for the paper
python scripts/estimate_bounds.py                  # rho_H, rho_S, kappa, bounds
python scripts/privacy_budget_report.py            # epsilon table
python scripts/measure_overhead.py --n-clients 50  # Table 7
python scripts/worked_example_secagg.py            # Section 6.3 example

# tables (incl. claims.txt) and figures
python scripts/make_tables.py --csv results/experiments.csv
python scripts/make_figures.py --csv results/experiments.csv \
    --ablation-csv results/ablations.csv
```
