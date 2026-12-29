# Evaluation and statistical protocol

Codar-DNA-Bench separates **frozen primary scoring** from **audited sensitivity views** so that readout miscalibration, coordinate shortcuts, sequence non-identifiability, and API output truncation are never conflated into a single opaque leaderboard number.

## 1. Track metrics and composite aggregation

Across the `555` main items (`119` unique human genomic loci; `182` `(track, locus_id)` clusters), `18` atomic metrics in `[0, 1]` are grouped by track (`L1`..`L6` corresponding to `T1`..`T5`):

| Track | Items | Atomic metrics (equal weight within track) | Rubric |
| --- | ---: | --- | --- |
| **T1** (`L1`) | 160 | `t1a_gini`, `t1a_brier_skill`, `t1b_group_f1`, `t1b_ari` | [evaluation/T1/rubric.md](../evaluation/T1/rubric.md) |
| **T2** (`L2`) | 100 | `count_macro_exact`, `boundary_edge_graded` ($\tau=80\text{ bp}$), `psv_f1` ($\pm 2\text{ bp}$) | [evaluation/T2/rubric.md](../evaluation/T2/rubric.md) |
| **T3** (`L3`) | 120 | `event_macro_f1`, `event_and_donor_acc`, `ebi_hit_rate` (`n=100` pos.), `winkler_compactness` | [evaluation/T3/rubric.md](../evaluation/T3/rubric.md) |
| **T4** (`L5`) | 100 | `mode_and_parents_exact`, `switch_bp_strict`, `haplotype_brier_skill` | [evaluation/T4/rubric.md](../evaluation/T4/rubric.md) |
| **T5** (`L6`) | 75 | `canonical_motif_acc`, `composition_acc`, `boundary_1motif_acc`, `count_dual_track` | [evaluation/T5/rubric.md](../evaluation/T5/rubric.md) |

- **Equal-Mean All-5 (primary composite):** unweighted arithmetic mean of the 5 track scores on a `0–100` scale: $S_{\text{All-5}} = \frac{1}{5}\sum_{k=1}^{5} S_{\text{T}k}$.
- **Gated-Geometric All-5 (diagnostic composite):** arithmetic mean across tracks of the per-track floor-clipped ($\varepsilon = 10^{-4}$) geometric mean (`figure_data/tableS3_composite_weighting_sensitivity.csv`).

## 2. Strict abstain-zero vs. legacy v1.0 scoring

- **`scripts/scoring/score_v1_strict.py` (`--protocol strict`, default for new evaluations):**
  - Maps missing, truncated, or malformed Track T3 predictions to `"__abstain__"` rather than `"none"`, eliminating the `9.76`-point T3 / `1.95`-point All-5 default credit on negative controls (`All-Abstain = 0.00`).
  - Reports per-track valid delivery counts (`coverage_by_track`) alongside full-555 scores so truncation-induced abstentions (such as reasoning LLMs hitting output token caps) are explicitly separated from wrong scientific calls.
- **`scripts/scoring/score_v1_hard.py` (`--protocol original`):**
  - Preserves the frozen v1.0 evaluator verbatim for bit-exact reproduction of archived score files (`results/scores/*.json`). Note that for all models with complete valid T3 predictions (all 6 pretrained DNA language models, the Evo 2 7B PEFT LoRA model, task-specific algorithms, and `GPT-6.3-Astra`), `strict` and `original` produce identical scores.

## 3. Required sensitivity views

Always report the applicable sensitivity views alongside `Original All-5` rather than pooling incompatible regimes:

1. **Exact-boundary T2 (`0-bp` tolerance):** replaces `boundary_edge_graded` ($\tau = 80\text{ bp}$) with `0-bp` all-copy window recovery (`0 / 100` across all six pretrained DNA LMs vs. `81 / 100` for sequence alignment and `16 / 100` for `GPT-6.3-Astra`).
2. **Sequence-compatible T4 (`T4 compatible`):** scores against the complete noiseless sequence equivalence class (`38 / 100` items admit multiple histories yielding the exact same sequence before noise).
3. **Revised All-5 (`All-5 rescored T2/T4`):** substitutes `T2 exact` and `T4 compatible` into the 5-track mean (`Task-specific algorithms: 86.45` vs. `GPT-6.3-Astra: 81.97`, $\Delta = -4.49$, stratified $p = 0.0002$).
4. **Variable-flank T5 (`T5-VF`, `n = 75`):** evaluated on `data/challenge/t5_varflank/` to test robustness when fixed `1,500-bp` flanks are replaced with randomized `450–2,200 bp` flanks.
5. **Regime separation:** keep **fixed-decoder**, **11-parameter training-calibrated decoder**, **PEFT LoRA weight-adapted**, and **mixed-budget general-LLM** evaluations in distinct comparison strata (`figure_data/table6_*.csv`, `table7_*.csv`, `table8_*.csv`).

## 4. Cluster bootstrap inference

`scripts/scoring/stats_and_bootstrap_v3_audit.py` runs `B = 10,000` paired nonparametric cluster bootstrap replicates at two clustering granularities:
- **Stratified cluster bootstrap:** resamples the `182` `(track, locus_id)` clusters within tracks.
- **Unified global-locus cluster bootstrap:** resamples the `119` unique `locus_id`s across all five tracks simultaneously (accounting for shared paralogous loci across T1–T3).

Two-sided $p$-values use the Hall–Wilson pivot shift with finite-sample `+1` correction ($p \in [1/(B+1),\, 1]$), adjusted across multiplicity families via Benjamini–Hochberg FDR (`q_bh`).
