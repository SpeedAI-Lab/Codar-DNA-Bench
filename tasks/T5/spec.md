# Track T5 — Pathogenic-Locus Tandem-Repeat Parsing

- **Track ID:** `T5` (`N = 75` main items across `25` locked STRchive disease-associated human loci)
- **Historical payload key:** `t6`; internal scorer group `L6`
- **Atomic metrics (4):** `canonical_motif_acc`, `composition_acc`, `boundary_1motif_acc`, `count_dual_track`

## Scientific objective

Track T5 evaluates repeat motif identification (up to cyclic rotation and reverse complement), repeat tract structure classification (`pure`, `interrupted`, `compound`), primary repeat array boundary localization in the presence of a nearby flanking distractor repeat, and repeat unit copy counting under realistic substitution and indel noise.

## Cohort design and shortcut controls

- `25` test STRchive disease-associated loci (`3` items per locus: `15` `pure`, `30` `interrupted`, `30` `compound`), including `7` held-out canonical motifs (`21` items) with zero occurrences in the training corpus.
- Parameterized by canonicalized GRCh38 reference repeat motifs (`data/audit/strchive_59loci_audit.csv`), with `1.5%` substitution noise, `0.4%–0.5%` indel noise, and a `9–15`-copy flanking distractor array.
- **Fixed-flank length-shortcut disclosure:** in the frozen v1.0 main test set (`N = 75`), fixed `1,500-bp` flanks allow a zero-sequence `[1500, L - 1500]` rule to reach `81.33%` on `boundary_1motif_acc`. Always pair Track T5 analysis with the `T5-VF` variable-flank control (`tasks/T5-VF/spec.md`), where the shortcut drops to `0.00%`.

## Blind solver input contract

Note that Track T5 uses historical payload key `"t6"` (`level: 6`):

```json
{"item_id": "CDB-0001", "level": 6, "payload": {"t6": {"candidate_motifs": ["CGCGGGGCGGGG", "CTCGGGGCGGGG", "CGCGGGGTGGGG", "CGCGCGGCGGGG"], "window": [0, 3469]}}, "seq_id": "Q-CDB-0001", "tasks": ["t6"]}
```

## Required prediction schema

Submit under key `"t6"`:
- `motif_idx`: integer index in `{0, 1, 2, 3}` selecting the primary repeat motif from `candidate_motifs`.
- `canonical_motif` (optional): explicit nucleotide repeat motif string; canonicalized via minimum cyclic rotation over forward and reverse-complement strands (`motif_idx` is used if `canonical_motif` is omitted).
- `composition`: `"pure"`, `"interrupted"`, or `"compound"`.
- `n_interruptions` (optional): non-negative integer interruption count when `composition == "interrupted"` (unlocks the second half of `composition_acc` credit).
- `array_span`: `[start, end]` (`0 <= start < end <= L`) bounding the primary target tandem-repeat tract (excluding flanking distractor repeats).
- `copy_number`: non-negative integer or finite float estimating primary motif repeat units.

```json
{"item_id": "CDB-0001", "t6": {"motif_idx": 0, "canonical_motif": "CCCCGCCCCGCG", "composition": "interrupted", "n_interruptions": 2, "array_span": [1500, 1969], "copy_number": 39}}
```
