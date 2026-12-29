# Track T3 — Homology-Mediated Structural Rearrangements

- **Track ID:** `T3` (`N = 120` items across `43` unique GRCh38 locus IDs)
- **Historical payload key:** `t3`; internal scorer group `L3`
- **Atomic metrics (4):** `event_macro_f1`, `event_and_donor_acc`, `ebi_hit_rate` (`n = 100` positive rearrangements), `winkler_compactness`

## Scientific objective

Track T3 tests 5-class classification and equivalent breakpoint interval (EBI) localization for homology-mediated structural rearrangements between two paralogous donor templates (`copy_A`, `copy_B`) and an `observed` rearranged or control sequence.

## Cohort design and negative controls

Each item packs `{copy_A, copy_B, observed}` with `180–260 bp` flanks and `1,000-bp` inter-block spacers:
- `gc` (`n = 35`): micro-gene conversion transferring `3–9` informative PSVs without copy-number change (two breakpoints: `left_ebi` and `right_ebi`).
- `del` (`n = 25`): non-allelic homologous recombination (NAHR) deletion (`A -> B` transition).
- `dup` (`n = 25`): reciprocal NAHR duplication (`B -> A` transition).
- `inv` (`n = 15`): non-collinear inversion across homologous tracts.
- `none` (`n = 20`): clustered sequencing-error burst negative controls with no structural rearrangement.

Because paralogous copies share identical sequence tracts around breakpoints, true rearrangement junctions lie within an **equivalent breakpoint interval (EBI)** rather than a single unique coordinate.

## Blind solver input contract

```json
{"item_id": "CDB-0002", "level": 3, "payload": {"t3": {"copy_A": [0, 1780], "copy_B": [2780, 4560], "observed": [5560, 7340]}}, "seq_id": "Q-CDB-0002", "tasks": ["t3"]}
```

## Required prediction schema

- `event`: one of `"gc"`, `"del"`, `"dup"`, `"inv"`, or `"none"`. Missing/empty predictions are mapped to `"__abstain__"` under `score_v1_strict.py` (receiving `0.00` rather than default `"none"` credit).
- `donor`: `"A"`, `"B"`, or `"none"` (indicating the converted tract donor or primary orientation class).
- `left_bp`: `[start, end]` interval (`0 <= start <= end`) in `observed`-relative coordinates (`0` corresponds to `observed[0]`).
- `right_bp`: `[start, end]` interval in `observed`-relative coordinates (required for dual-breakpoint `gc` events; optional or `null` for single-breakpoint events).

```json
{"item_id": "CDB-0002", "t3": {"event": "gc", "donor": "A", "left_bp": [720, 745], "right_bp": [1180, 1215]}}
```
