# Data guide

**No benchmark sequences or ground-truth answer files are stored in Git.** Each directory under `data/` contains only a zero-byte `.gitkeep` placeholder so the repository remains lightweight and solver workspaces stay cleanly separated from evaluator keys. Download the frozen v1.1 dataset snapshot from [Hugging Face](https://huggingface.co/datasets/SpeedAI-Lab/Codar-DNA-Bench) or [ModelScope](https://www.modelscope.cn/datasets/SpeedAI-Lab/Codar-DNA-Bench), verify file integrity offline with `python3 verify.py`, and pass `--data-root /path/to/Codar-DNA-Bench-dataset` when scoring.

## Strict solver vs. evaluator boundary

When evaluating any DNA language model, sequence baseline, or general-purpose LLM on the 555-item main benchmark, **expose only the two blind input files during inference**:

| Partition | File | Visibility | Contents |
| --- | --- | --- | --- |
| Main blind input | `data/test/items_blind.jsonl` | **Solver-visible** | 555 items with shuffled opaque IDs (`CDB-0001`..`CDB-0555`), `Q-CDB-####` FASTA keys, and `subtask` / `locus_id` stripped |
| Main blind FASTA | `data/test/seqs_blind.fa` | **Solver-visible** | 555 nucleotide windows keyed by `Q-CDB-0001`..`Q-CDB-0555` (SHA-256 `c55c055bb0969db4...`) |
| Evaluator reference | `data/test/items.jsonl`, `data/test/seqs.fa`, `data/test/answers.jsonl` | **Evaluator-only** | Unblinded locus IDs, subtasks, and ground-truth structural targets (555 items, 119 unique human loci) |
| Blind ID mapping | `data/audit/blind_id_mapping.json` | **Evaluator-only** | Reversible bijection between `CDB-0001`..`CDB-0555` and `L1A-0001`..`L6-0075` |
| Variable-flank control | `data/challenge/t5_varflank/` | Paired control (`n = 75`) | Same 25 STRchive test loci with randomized `450–2,200 bp` flanks (`items.jsonl`, `seqs.fa`, evaluator-only `answers.jsonl`) |
| Synthetic PEFT training | `data/train/reconstructed/` | Post-training (`14,141` records) | Deterministic synthetic training corpus (`train_synthetic_recovery.jsonl.gz`), manifest, and `< 0.05` dual-strand test 20-mer overlap audit |
| Provenance & audits | `data/audit/` | Audit manifests | Three-part double-strand homology audits, 59-locus STRchive primary-source audit, and 4,995-call general-LLM protocol log |

Never pass `items.jsonl`, `answers.jsonl`, `blind_id_mapping.json`, or `results/` into a model prompt, retrieval index, decoder calibration fit, or checkpoint selector.

## Upstream genomic sources and scope

| Track | Items | Unique loci | Upstream genomic source | Key design & negative controls |
| --- | ---: | ---: | --- | --- |
| [T1](../tasks/T1/spec.md) | 160 | 74 | GRCh38 `minimap2` paralogous blocks (`80–95.5%` identity) | `100` `t1a` pairs (`50` paralogs, `25` partial chimeras, `25` `24-bp` block-shuffled decoys) + `60` `t1b` 8-segment windows |
| [T2](../tasks/T2/spec.md) | 100 | 32 | GRCh38 paralog templates (`CN ∈ {3,4,5,6}`, `450` copies) | Mixed strands, `0.5%` background noise, `1–2` truncated partial-copy decoys (`46–56%` query length) in `75%` of windows, `≤ 40` PSVs |
| [T3](../tasks/T3/spec.md) | 120 | 43 | GRCh38 paralogous donor pairs (`180–260 bp` flanks) | `35` micro-gene conversions, `25` NAHR deletions, `25` NAHR duplications, `15` inversions, `20` clustered-error negative controls |
| [T4](../tasks/T4/spec.md) | 100 | 8 | Expanded 1000 Genomes `30x` phased haplotypes (`4-kb` windows) | `8` candidate parents per item, `1.0–1.5%` child noise (`20` `no_xover`, `50` `xover`, `30` `double_xover`); `38/100` admit multiple noiseless histories |
| [T5](../tasks/T5/spec.md) | 75 | 25 | STRchive v1 disease-associated human tandem-repeat catalog | `15` pure, `30` interrupted, `30` compound (`7` withheld motifs); `1.5%` substitution + `0.4–0.5%` indel noise + `9–15`-copy distractor |
| [T5-VF](../tasks/T5-VF/spec.md) | 75 | 25 | Same 25 STRchive test loci (`450–2,200 bp` randomized flanks) | Paired same-locus shortcut-ablation control eliminating the fixed `1,500-bp` flank coordinate shortcut (`81.33% -> 0.00%`) |

## Checksums and split-isolation disclosures

- `items_blind.jsonl` SHA-256: `0f2cd6a8bab789907d3f00da1eff89a5d05429bacad84a77167665f106bfaf72`
- `seqs_blind.fa` SHA-256: `c55c055bb0969db44e9e88b63bbb0db7ddec287799a661a592f07262b080b2a2`
- `train_synthetic_recovery.jsonl.gz` SHA-256: `23f845dd4e97fab2a2d416b7ab63af9128040bcd0f45559a549aeb31364108a8` (`17,210,374` bytes; generator seed `20261221`; maximum dual-strand test 20-mer containment `0.04761905 < 0.05`).

See `DATASHEET.md` and `MODEL_PROVENANCE_AND_AUDIT.md` in the dataset repository for the full Gebru et al. datasheet, the 7-gate split-isolation audit, and STRchive 59-locus primary-source verification.
