# Track T2 — Paralogous Copy Localization and PSV Calling

- **Track ID:** `T2` (`N = 100` items across `32` unique GRCh38 locus IDs; `450` total true copies)
- **Historical payload key:** `t2`; internal scorer group `L2`
- **Atomic metrics (3):** `count_macro_exact`, `boundary_edge_graded` ($\tau = 80\text{ bp}$), `psv_f1` ($\pm 2\text{ bp}$); plus audited `0-bp` exact-boundary recovery

## Scientific objective

Track T2 evaluates whether recognizing paralogous homology translates into exact copy counting, nucleotide-level copy start/end coordinates, and paralogous sequence variant (PSV) calling across multi-copy genomic windows.

## Cohort design and negative controls

- Balanced copy numbers $\mathrm{CN} \in \{3, 4, 5, 6\}$ (`25` items each; `450` total copies) with mixed forward and reverse-complement orientations.
- `0.5%` background substitution noise on non-query copies.
- `1–2` truncated partial-copy decoys (`46%–56%` of query length) inserted in `75%` of windows; truncated fragments must **not** be counted as full copies.
- Single-base PSV catalog capped at `40` informative sites in query coordinates (`0 <= pos < query_end - query_start`).

## Blind solver input contract

`query` specifies the `[start, end)` span of the reference query copy inside the window sequence (`window: [0, L]`):

```json
{"item_id": "CDB-0008", "level": 2, "payload": {"t2": {"query": [5889, 6939], "window": [0, 13430]}}, "seq_id": "Q-CDB-0008", "tasks": ["t2"]}
```

## Required prediction schema

- `count`: non-negative integer count of full-length paralogous copies in `window` (including the query copy).
- `copies`: list of `[start, end]` intervals (`0 <= start < end <= L`) for each full-length copy.
- `psvs`: list of objects `{"pos": <int>, "alleles": [<base>, ...]}` in `0`-based query-relative coordinates, where `alleles` is a non-empty list of observed nucleotide alleles across the full-length copies (normalized to the query strand). Empty `alleles: []` entries are rejected by the strict validator.

```json
{"item_id": "CDB-0008", "t2": {"count": 4, "copies": [[720, 1770], [2410, 3460], [5889, 6939], [7605, 8655]], "psvs": [{"pos": 14, "alleles": ["A", "G"]}, {"pos": 203, "alleles": ["C", "T"]}]}}
```
