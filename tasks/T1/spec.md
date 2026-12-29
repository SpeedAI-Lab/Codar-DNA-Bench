# Track T1 — Paralog Discrimination and Multi-Family Clustering

- **Track ID:** `T1` (`N = 160` items across `74` unique GRCh38 paralogous locus IDs)
- **Historical payload keys:** `t1a` (`n = 100`) and `t1b` (`n = 60`); internal scorer group `L1`
- **Atomic metrics (4):** `t1a_gini`, `t1a_brier_skill`, `t1b_group_f1` ($\mathrm{IoU} \ge 0.85$), `t1b_ari`

## Scientific objective

Track T1 tests whether a model can separate genuine human paralogous sequence pairs from compositional and partial-alignment decoys (`T1a`) and partition multi-segment windows into paralogous gene families without merging unrelated distractors (`T1b`).

## Cohort design and negative controls

1. **T1a — Adversarial paralog discrimination (`n = 100`):**
   - `50` positive collinear GRCh38 paralog pairs at `80.0%–95.5%` nucleotide identity.
   - `25` partial-chimera negative controls (`43%–48%` aligned coverage, flanked by non-homologous sequence).
   - `25` `24-bp` block-shuffled negative controls preserving local GC and $k$-mer composition without global homology.
2. **T1b — Multi-family segment clustering (`n = 60`):**
   - Each sequence packs `8` segments (`3` paralogous families plus `2` unrelated singletons) separated by `1,000-bp` spacers.
   - Sensitivity audit: because the `60` items draw from `88` family clusters forming a connected component across items, v1.1 additionally reports a strictly family-disjoint `MIS21` subset sensitivity check.

## Blind solver input contract

During blind evaluation (`data/test/items_blind.jsonl` + `data/test/seqs_blind.fa`), each T1 item exposes only its opaque `item_id` (`CDB-####`), `seq_id` (`Q-CDB-####`), `level: 1`, `tasks`, and coordinates into the corresponding FASTA sequence (`0`-based half-open `[start, end)`):

```json
{"item_id": "CDB-0003", "level": 1, "payload": {"t1a": {"a": [0, 1395], "b": [2395, 3790]}}, "seq_id": "Q-CDB-0003", "tasks": ["t1a"]}
```

```json
{"item_id": "CDB-0019", "level": 1, "payload": {"t1b": {"segments": [[0, 1162], [2162, 3324], [4324, 5419], [6419, 7315], [8315, 9211], [10211, 11306], [12306, 13401], [14401, 15327]]}}, "seq_id": "Q-CDB-0019", "tasks": ["t1b"]}
```

## Required prediction schema

Submit one JSON object per line matching `item_id`:

- **`t1a` items:** probability `p` $\in [0.0, 1.0]$ (finite float) that segments `a` and `b` are full-length collinear paralogs.
  ```json
  {"item_id": "CDB-0003", "t1a": {"p": 0.91}}
  ```
- **`t1b` items:** non-empty list of clusters `groups`, where each cluster is a list of `[start, end]` intervals partitioning the 8 provided segments (`0 <= start < end <= len(seq)`).
  ```json
  {"item_id": "CDB-0019", "t1b": {"groups": [[[0, 1162], [2162, 3324]], [[4324, 5419], [12306, 13401]], [[6419, 7315], [8315, 9211]], [[10211, 11306]], [[14401, 15327]]]}}
  ```
