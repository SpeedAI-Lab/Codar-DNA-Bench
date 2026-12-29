# Control Suite T5-VF — Variable-Flank STRchive Tandem Repeats

- **Suite ID:** `T5-VF` (`n = 75` paired control items across the **same `25` test STRchive loci** as Track T5)
- **Dataset location:** `data/challenge/t5_varflank/` (`items.jsonl`, `seqs.fa`, evaluator-only `answers.jsonl`)
- **Historical payload key:** `t6` (`item_id` prefix `L6VF-0001`..`L6VF-0075`)
- **Role:** Same-locus shortcut-ablation control (reported alongside Track T5; **not** pooled into the 555-item `Original All-5` denominator and not claimed as an independent patient cohort)

## Why T5-VF exists

In the frozen v1.0 Track T5 (`N = 75`), fixed `1,500-bp` left and right flanks let a sequence-blind rule (`[1500, L - 1500]`) achieve `81.33%` on `boundary_1motif_acc`. `T5-VF` regenerates all `75` items at the exact same `25` STRchive loci with:
- Independently randomized left flanks (`461–2,134 bp`) and right flanks (`469–2,145 bp`);
- Randomized flanking distractor repeat offsets.

Under `T5-VF`, the zero-sequence length rule drops from `81.33%` to `0.00%` boundary accuracy (`T5` score `37.65 -> 16.82`), whereas task-specific repeat alignment remains stable (`77.68 -> 76.33`) and fixed-decoder pretrained DNA language models remain bounded (`18.53–26.93`).

## Input and prediction contract

`T5-VF` uses the exact same `"t6"` input payload and prediction schema as Track T5 (`tasks/T5/spec.md`), keyed by `item_id` values `L6VF-0001` through `L6VF-0075`:

```json
{"item_id": "L6VF-0001", "t6": {"motif_idx": 0, "canonical_motif": "CCG", "composition": "interrupted", "n_interruptions": 2, "array_span": [842, 1005], "copy_number": 54}}
```
