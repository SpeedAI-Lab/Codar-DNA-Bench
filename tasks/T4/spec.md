# Track T4 — Phased Haplotype Recombination Attribution

- **Track ID:** `T4` (`N = 100` items across `8` polymorphic `4-kb` 1000 Genomes windows)
- **Historical payload key:** `t5`; internal scorer group `L5`
- **Atomic metrics (3):** `mode_and_parents_exact`, `switch_bp_strict`, `haplotype_brier_skill`; plus audited noiseless sequence-compatibility rescoring (`T4 compatible`)

## Scientific objective

Track T4 evaluates mosaic haplotype attribution and crossover switch-interval localization: given one `4,000-bp` noisy `child` sequence and `8` candidate phased parental haplotypes (`0..7`), identify whether the child arose from `0`, `1`, or `2` crossovers, rank the primary parental candidate (`parent1 = rank[0]`) and secondary donor (`parent2`), and localize crossover intervals.

## Cohort design, identifiability, and audited controls

- Built from expanded 1000 Genomes Project `30x` phased haplotypes (`4-kb` windows, `1.0%–1.5%` child substitution noise):
  - `no_xover` (`n = 20`): single parental haplotype (`parent2` is `null`).
  - `xover` (`n = 50`): single crossover (`14%–86%` span; ordered `parent1 -> parent2`).
  - `double_xover` (`n = 30`): internal double crossover (`parent1 -> parent2 -> parent1`).
- **Intrinsic non-identifiability audit (`T4 compatible`):** enumerating all generator-permitted `(mode, parent1, parent2)` histories before noise addition shows that `38 / 100` items admit multiple noiseless histories yielding the identical `4,000-bp` sequence. `T4 compatible` grants credit for any sequence-equivalent history while `Original` scores against the simulator log.
- **Disclosed sparse-SNP fallback:** in `25 / 50` single-crossover windows lacking pairs with $\ge 8$ SNPs, the v1.0 generator fell back to `(0, 1)`; see `DATASHEET.md` and `results/diagnostics/t4_xover_01_fallback_audit.json`.

## Blind solver input contract

Note that Track T4 uses historical payload key `"t5"` (`level: 5`):

```json
{"item_id": "CDB-0012", "level": 5, "payload": {"t5": {"child": [0, 4000], "candidates": [[5000, 9000], [10000, 14000], [15000, 19000], [20000, 24000], [25000, 29000], [30000, 34000], [35000, 39000], [40000, 44000]]}}, "seq_id": "Q-CDB-0012", "tasks": ["t5"]}
```

## Required prediction schema

Submit under key `"t5"`:
- `mode`: `"no_xover"`, `"xover"`, or `"double_xover"`.
- `rank`: non-empty list of candidate haplotype indices in `0..7`, ordered from best primary parent (`parent1 = rank[0]`).
- `parent2`: integer candidate index in `0..7` for `xover` and `double_xover` (`null` when `mode == "no_xover"`).
- `switch_bp`: `[start, end]` interval (`0 <= start <= end <= 4000`) for the first crossover (`null` for `no_xover`).
- `switch_bp_2`: `[start, end]` interval for the second crossover when `mode == "double_xover"` (`null` otherwise).
- `confidence`: finite float in `[0.0, 1.0]` calibrating the probability of exact mode + ordered parental attribution.

```json
{"item_id": "CDB-0012", "t5": {"mode": "double_xover", "rank": [2, 0, 4, 1, 3, 5, 6, 7], "parent2": 0, "switch_bp": [180, 340], "switch_bp_2": [2680, 2840], "confidence": 0.78}}
```
