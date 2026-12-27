# Codar-DNA-Bench

Evaluation code and reproducibility guide

[GitHub](https://github.com/SpeedAI-Lab/Codar-DNA-Bench) · [Hugging Face](https://huggingface.co/datasets/SpeedAI-Lab/Codar-DNA-Bench) · [ModelScope](https://www.modelscope.cn/datasets/SpeedAI-Lab/Codar-DNA-Bench)

> Codar-DNA-Bench: systematic evaluation of DNA language models on homologous and repetitive regions of the human genome

Table of Contents · [Overview](#overview) / [At a glance](#at-a-glance) / [Why Codar-DNA-Bench](#why-codar-dna-bench) / [Core findings](#core-findings) / [Task suite](#task-suite) / [Repository layout](#repository-layout) / [Quick start](#quick-start) / [Evaluation and reproducibility](#evaluation-and-reproducibility) / [Data sources and license](#data-sources-and-license) / [Citation](#citation) / [Links](#links)

## Overview

Test whether recognizing related human DNA sequences translates into accurate boundaries and copy-specific calls. For research evaluation, not diagnosis.

## At a glance

555 main items plus 75 same-locus variable-flank controls. The controls are not an independent test cohort.

## Why Codar-DNA-Bench

A length-only rule can locate repeats with fixed flanks. Varying flank lengths tests whether the shortcut survives.

## Core findings

We developed Codar-DNA-Bench with 555 controlled items spanning paralog discrimination, copy localization, rearrangements, haplotype recombination and tandem repeats in human DNA. Six DNA language models with fixed decoders scored 9.41–42.42 out of 100 overall, compared with 82.52 for task-specific algorithms. The best-performing pretrained DNA model, GENERator-3B, distinguished paralogous sequences from controls (AUROC 0.853), whereas the Evo 2 models detected few of the nucleotide differences between copies (mean recall 0.129 and 0.102). None of the models recovered all copy boundaries exactly in any of 100 windows. Alignment did so in 81. After decoder calibration, Evo 2 40B scored 4.18 points below Evo 2 7B (95% confidence interval for 40B minus 7B [−6.49, −1.82]). PEFT LoRA increased Original All-5 from 41.49 to 46.88 for Evo 2 7B. In exploratory comparisons under mixed output budgets, some general-purpose models scored highly on individual tasks. Fixed flanks allowed a length-only rule to locate repeats. For 38 of 100 simulated offspring, multiple histories yielded the same sequence before noise was added. Recognizing related sequences did not ensure accurate localization or variant calling. Codar-DNA-Bench measures these capabilities separately and identifies cases in which the sequence cannot uniquely determine the answer.

## Task suite

| Track | Task | N |
|---|---|---:|
| T1 | Paralog discrimination | 160 |
| T2 | Copy localization | 100 |
| T3 | Rearrangements | 120 |
| T4 | Haplotype recombination | 100 |
| T5 | Tandem repeats | 75 |

## Repository layout

Blind inputs only: `data/test/items_blind.jsonl` + `data/test/seqs_blind.fa`.

`data/test/answers.jsonl` — evaluator only.

`data/challenge/t5_varflank/` — paired design control.

`data/audit/` · `DATASHEET.md` · `MODEL_PROVENANCE_AND_AUDIT.md`

`scripts/` → `tests/` · `results/submissions/` → `results/scores/`

## Quick start

From the complete benchmark_release root, in an isolated environment:

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests
```

Check input integrity independently:

```python
import json
from pathlib import Path
root = Path('data/test')
items = [json.loads(s) for s in (root/'items_blind.jsonl').read_text().splitlines()]
ids = {s[1:].split()[0] for s in (root/'seqs_blind.fa').read_text().splitlines() if s.startswith('>')}
assert len(items) == len({x['item_id'] for x in items}) == 555
assert all(x['seq_id'] in ids for x in items)
print(len(items), sorted(items[0]))
```

## Evaluation and reproducibility

Freeze predictions before unblinding. Historical subtask prefixes are not paper track numbers. Keep Original All-5 separate from Revised All-5, exact endpoints, compatible histories and variable flanks. Report decoder calibration and adapter use separately. Compare `scripts/score_v1_hard.py` with `scripts/score_v1_strict.py`; inspect `results/diagnostics/peft_evo2_7b_results.json` for the adapter contrast.

## Data sources and license

Human reference sequences, STRchive loci and simulations. See DATASHEET.md and LICENSE. CC BY 4.0 covers benchmark data and audit manifests; MIT covers code. Check separate terms for upstream resources, weights and adapters.

## Citation

```bibtex
@unpublished{CodarDNABench,
  title = {{Codar-DNA-Bench: systematic evaluation of DNA language models on homologous and repetitive regions of the human genome}},
  author = {Zhuoxiao Yang and Yifan Fu and Yuen Zeng and Wenhao Fang and Peilin Li and Junye Zhang and Zhangchi Feng and Yangyifei Luo and Yuanlong Yan and Richong Zhang and Jianxin Li},
  note = {Manuscript}
}
```

## Links

[SpeedAI](https://speedai.com/) · [GitHub](https://github.com/SpeedAI-Lab/Codar-DNA-Bench) · [Hugging Face](https://huggingface.co/datasets/SpeedAI-Lab/Codar-DNA-Bench) · [ModelScope](https://www.modelscope.cn/datasets/SpeedAI-Lab/Codar-DNA-Bench)

Manuscript destinations; access may require authorization before release.
