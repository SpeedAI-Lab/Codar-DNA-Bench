# <img src="assets/speedai.png" width="24" alt="SpeedAI"> Codar-DNA-Bench

**Systematic Evaluation of DNA Language Models on Homologous and Repetitive Regions of the Human Genome**

<div align="center">

[![Project Page](https://img.shields.io/badge/Project-Page-0f766e?style=for-the-badge)](https://speedai.com/research/codar-dna-bench)
[![ModelScope](https://img.shields.io/badge/ModelScope-Dataset-6d28d9?style=for-the-badge)](https://www.modelscope.cn/datasets/SpeedAI-Lab/Codar-DNA-Bench)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Dataset-f59e0b?style=for-the-badge)](https://huggingface.co/datasets/SpeedAI-Lab/Codar-DNA-Bench)
[![GitHub](https://img.shields.io/badge/GitHub-Code-181717?style=for-the-badge&logo=github)](https://github.com/SpeedAI-Lab/Codar-DNA-Bench)
[![arXiv](https://img.shields.io/badge/arXiv-2612.44391-b31b1b?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2612.44391)

</div>

SpeedAI Research Team

[Quick start](#quick-start) · [Task catalog](#task-catalog) · [Data guide](docs/data.md) · [Run & evaluate](docs/running.md) · [Evaluation](docs/evaluation.md) · [中文指南](docs/zh.md)

Codar-DNA-Bench tests whether recognizing related human DNA sequences translates into accurate copy boundaries, copy-specific nucleotide variants, and valid structural calls. Across 555 controlled items in five tracks—paired with 75 same-locus variable-flank controls—it separates sequence recognition from coordinate-level localization, eliminates fixed-flank and metadata shortcuts, and flags recombination histories that the sequence itself cannot uniquely determine.

## Table of Contents

- [Why Codar-DNA-Bench](#why-codar-dna-bench)
- [Core findings](#core-findings)
- [Quick start](#quick-start)
- [Evaluate a submission](#evaluate-a-submission)
- [Task catalog](#task-catalog)
- [Evaluation protocol](#evaluation-protocol)
- [Repository layout](#repository-layout)
- [Citation](#citation)
- [License](#license)

## Why Codar-DNA-Bench

- **Five diagnostic genomic tracks.** 555 main items across 119 unique human genomic loci (`182` track–locus clusters) derived from GRCh38 paralogous duplications, expanded 1000 Genomes `30x` phased haplotypes, and STRchive pathogenic-locus tandem repeats—covering paralog discrimination (`T1`), multi-copy localization and PSV calling (`T2`), homology-mediated rearrangements (`T3`), phased haplotype recombination (`T4`), and noisy tandem-repeat parsing (`T5`).
- **Shortcut, calibration, and identifiability audits.** We pair `T5` with 75 randomized-flank controls (`T5-VF`, `450–2,200 bp`), rescore `T2` at `0-bp` exact all-copy boundaries, enumerate noiseless `T4` sequence equivalence classes, enforce strict abstain-zero scoring (`All-Abstain = 0.00`), and separate fixed-decoder inference from 11-parameter training-split calibration and PEFT LoRA adaptation.
- **Broad multi-paradigm empirical coverage.** Under one frozen blind protocol, we compare task-specific alignment and graph algorithms, six pretrained DNA language models (fixed and calibrated decoders), one standard `Evo 2 7B` PEFT LoRA adapter trained on a 14,141-record synthetic corpus, and nine general-purpose reasoning LLMs audited across 4,995 API execution records.

## Core findings

- Six pretrained DNA language models with fixed decoders score **9.41–42.42 out of 100** on `Original All-5`, compared with **82.52** for task-specific algorithms (**86.45** under `Revised All-5`).
- Recognizing homology does not ensure exact localization or copy-specific variant calling: `GENERator-3B` separates paralogs from adversarial decoys (**AUROC 0.853**), whereas `Evo 2` 7B and 40B detect few inter-copy PSVs (**mean recall 0.129 and 0.102**), and **none of the six pretrained DNA models recovers all copy boundaries at 0-bp tolerance in any of 100 `T2` windows** (`0/100` vs. `81/100` for sequence alignment).
- After 11-parameter training-split decoder calibration, `Evo 2 40B` scores **4.18 points below `Evo 2 7B`** (`36.56` vs. `40.74`; stratified 95% CI **[-6.49, -1.82]**).
- Standard PEFT LoRA on a strictly screened 14,141-record synthetic corpus (`rank 16`, `alpha 32`, `70` steps across `133` linear layers; dual-strand test 20-mer containment `< 0.05`) lifts fixed-decoder `Evo 2 7B` `Original All-5` from **41.49 to 46.88** (`+5.39` overall; `T1` `32.07 -> 52.78`).
- Fixed `1,500-bp` flanks allow a zero-sequence length rule to locate `T5` repeats at **81.33%** boundary accuracy; varying flank lengths in `T5-VF` collapses that shortcut to **0.00%** while repeat alignment remains stable (**77.68 -> 76.33**) and fixed-decoder DNA language models score **18.53–26.93**.
- In **38 of 100** simulated `T4` offspring, multiple parental histories yield the identical `4,000-bp` sequence before noise is added; across 4,995 general-LLM calls under mixed output budgets, parse-valid delivery spans **0.4% to 100.0%**, and rescoring exact `T2` boundaries plus sequence-compatible `T4` histories shifts `GPT-6.3-Astra` vs. task-specific algorithms from `+0.25` ($p = 0.828$) to **-4.49** (`81.97` vs. `86.45`, stratified 95% CI **[-6.92, -2.14]**, $p = 0.0002$).

| Benchmark release | Main items | Variable-flank controls | Unique human loci | Atomic metrics | Blind contract |
| --- | ---: | ---: | ---: | ---: | --- |
| `v1.1` | 555 | 75 | 119 | 18 | `CDB-0001..0555` (`items_blind.jsonl` + `seqs_blind.fa`) |

**What is included:** task specifications, scoring rubrics, portable preflight and unblinding CLI, benchmark generators, alignment baselines, DNA-LM / general-LLM / PEFT LoRA evaluation harnesses, 10,000-replicate cluster bootstrap scripts, and all 33 figure/table source CSVs (`figure_data/`). **The `data/` directories are intentionally empty in Git.** The frozen v1.1 dataset snapshot, audit manifests, archived predictions, and `Evo 2 7B` PEFT LoRA adapter are available on [Hugging Face](https://huggingface.co/datasets/SpeedAI-Lab/Codar-DNA-Bench) and [ModelScope](https://www.modelscope.cn/datasets/SpeedAI-Lab/Codar-DNA-Bench).

## Quick start

Use Python 3.10+ on Linux or macOS. Run these commands from the repository root. No dataset download, GPU, third-party packages, or API keys are needed for the offline specification check and CLI test suite:

```bash
python3 bench.py list
python3 bench.py show T2
python3 bench.py verify
python3 -m unittest discover -s tests -v
```

`verify` checks all track specification and rubric SHA-256 digests, metric inventories, and the 33 manuscript/supplement source tables. Install `pip install -r requirements.txt` to enable full scoring, 10,000-replicate cluster bootstrap tests, and vector figure regeneration.

## Evaluate a submission

1. Read the [data boundaries](docs/data.md) and download the frozen dataset snapshot from Hugging Face or ModelScope to an external directory `DATA_ROOT` (verify integrity offline via `python3 "$DATA_ROOT/verify.py"`).
2. Run inference **exclusively** on the blind solver inputs (`$DATA_ROOT/data/test/items_blind.jsonl` and `$DATA_ROOT/data/test/seqs_blind.fa`), writing one JSON prediction per line (`CDB-0001`..`CDB-0555`), and freeze your output before unblinding.
3. Preflight-check and score the submission (see [Run & evaluate](docs/running.md) for DNA-LM, baseline, general-LLM, and PEFT LoRA scripts):

```bash
python3 bench.py check --submission runs/my_model_blind.jsonl --data-root "$DATA_ROOT"
python3 bench.py score --submission runs/my_model_blind.jsonl --data-root "$DATA_ROOT" --protocol strict --out runs/my_model_score.json
```

A passing `check` confirms ID coverage, JSON schema validity, finite probabilities, non-empty PSV alleles, and sequence coordinate bounds—not biological accuracy. `score --protocol strict` unblinds `CDB-####` IDs via `$DATA_ROOT/data/audit/blind_id_mapping.json` on the evaluator side and applies strict abstain-zero scoring.

## Task catalog

Select an ID to open its payload contract and prediction schema. The [machine-readable index](tasks/index.json) records payload keys, locus counts, atomic metrics, and specification SHA-256 checksums.

| ID | Genomic capability & negative controls | Items | Loci | Payload key | Metrics | Evaluation |
| --- | --- | ---: | ---: | --- | ---: | --- |
| [T1](tasks/T1/spec.md) | Paralog pair discrimination (`T1a`, `n=100` w/ chimeras & 24-bp shuffles) & 8-segment clustering (`T1b`, `n=60`) | 160 | 74 | `t1a`, `t1b` | 4 | [Rubric](evaluation/T1/rubric.md) |
| [T2](tasks/T2/spec.md) | Multi-copy localization (`CN ∈ {3..6}`, `450` copies w/ partial-copy decoys) & single-base PSV calling (`±2 bp`) | 100 | 32 | `t2` | 3 | [Rubric](evaluation/T2/rubric.md) |
| [T3](tasks/T3/spec.md) | 5-class homology-mediated rearrangements (`gc`, `del`, `dup`, `inv`, error-burst `none`) & EBI localization | 120 | 43 | `t3` | 4 | [Rubric](evaluation/T3/rubric.md) |
| [T4](tasks/T4/spec.md) | 8-haplotype phased 1000G recombination attribution (`no_xover`, `xover`, `double_xover`) & switch intervals | 100 | 8 | `t5` | 3 | [Rubric](evaluation/T4/rubric.md) |
| [T5](tasks/T5/spec.md) | STRchive pathogenic-locus tandem-repeat motif, structure, array span & copy parsing w/ flanking distractors | 75 | 25 | `t6` | 4 | [Rubric](evaluation/T5/rubric.md) |
| [T5-VF](tasks/T5-VF/spec.md) | Same-locus randomized-flank (`450–2,200 bp`) STRchive control ablating fixed-flank coordinate shortcuts | 75 | 25 | `t6` | 4 | [Rubric](evaluation/T5/rubric.md) |

## Evaluation protocol

- **Five-track composite (`0–100`):** 18 atomic metrics in `[0, 1]` are averaged within each track (`T1`–`T5`), then averaged equally across the five tracks (`Equal-Mean All-5`). Gated geometric and leave-one-track-out weightings are reported in `figure_data/tableS3_composite_weighting_sensitivity.csv`.
- **Strict abstain-zero (`score_v1_strict.py`):** missing, truncated, or malformed `T3` outputs map to `"__abstain__"` rather than `"none"`, ensuring `All-Abstain = 0.00` and recording per-track valid delivery coverage separately from score penalties.
- **Audited sensitivity views:** keep `Original All-5` distinct from `Revised All-5` (`0-bp` exact all-copy `T2` + noiseless sequence-compatible `T4`) and from randomized-flank `T5-VF` (`n = 75`).
- **Separated model regimes:** report fixed-decoder pretrained DNA models, 11-parameter training-calibrated decoders, synthetic-corpus PEFT LoRA adapters, and mixed-output-budget general reasoning LLMs in separate strata (`docs/evaluation.md`).
- **Dual cluster bootstrap:** `scripts/scoring/stats_and_bootstrap_v3_audit.py` computes `10,000` paired cluster bootstrap replicates at both the `182` `(track, locus_id)` and `119` unified `locus_id` levels with Hall–Wilson $p$-values and Benjamini–Hochberg FDR adjustment.

For research benchmarking only; Codar-DNA-Bench is derived from public reference assemblies and simulations and is **not** a clinical diagnostic validation cohort.

## Repository layout

```text
.
├── bench.py                 # Zero-dependency CLI: list, show, verify, check, unblind, score
├── CITATION.bib             # BibTeX citation record
├── LICENSE                  # MIT license for software; dataset terms note
├── requirements.txt         # Core scoring, bootstrap statistics, alignment & plotting packages
├── tasks/                   # Track specifications (T1–T5, T5-VF) and machine-readable index.json
├── evaluation/              # Portable validator/unblinder (protocol.py) and per-track rubrics
├── docs/                    # Data boundaries, runner guide, scoring protocol, and 中文指南
├── data/                    # Empty .gitkeep placeholders (download snapshot from HF / ModelScope)
├── figure_data/             # All 33 manuscript & supplement figure/table source CSVs
├── scripts/                 # Generators, baselines, DNA-LM/LLM/PEFT harnesses, scorers & audits
└── tests/                   # Offline CLI tests + scorer, bootstrap, and optional PEFT unit tests
```

## Citation

If you use Codar-DNA-Bench in your research, please cite:

```bibtex
@article{yang2026codardnabench,
  title={Codar-DNA-Bench: systematic evaluation of DNA language models on homologous and repetitive regions of the human genome},
  author={Yang, Zhuoxiao and Fu, Yifan and Zeng, Yuen and Fang, Wenhao and Li, Peilin and Zhang, Junye and Feng, Zhangchi and Luo, Yangyifei and Yan, Yuanlong and Zhang, Richong and Li, Jianxin},
  journal={arXiv preprint arXiv:2612.44391},
  eprint={2612.44391},
  archivePrefix={arXiv},
  primaryClass={q-bio.GN},
  year={2026},
  url={https://arxiv.org/abs/2612.44391}
}
```

The BibTeX entry is also available in [CITATION.bib](CITATION.bib). Cite the benchmark release (`v1.1`), scoring view (`Original` vs. `Revised` / `T5-VF`), and Git revision alongside reported results.

## Links

- **Paper (arXiv):** https://arxiv.org/abs/2612.44391 (q-bio.GN; cs.AI)
- **Project page:** https://speedai.com/research/codar-dna-bench
- **Code, task specs, and evaluation CLI:** https://github.com/SpeedAI-Lab/Codar-DNA-Bench
- **Hugging Face dataset & PEFT adapter:** https://huggingface.co/datasets/SpeedAI-Lab/Codar-DNA-Bench
- **ModelScope dataset & PEFT adapter:** https://www.modelscope.cn/datasets/SpeedAI-Lab/Codar-DNA-Bench

## License

The [MIT License](LICENSE) covers all code, evaluation harnesses, and documentation in this repository. Benchmark datasets, audit manifests, and archived predictions in the companion dataset repositories are released under **CC BY 4.0**, preserving upstream attributions to GRCh38, the 1000 Genomes Project, and STRchive; pretrained foundation model weights remain subject to their respective upstream terms.
