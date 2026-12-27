# Codar-DNA-Bench — arXiv revision

This tree contains the arXiv manuscript, supplementary information, vector figures and auditable benchmark release for *Codar-DNA-Bench: systematic evaluation of DNA language models on homologous and repetitive regions of the human genome*.

The article evaluates six pretrained DNA language models and one standard PEFT LoRA evaluation of Evo 2 7B. The test benchmark has 555 items across five tracks, plus 75 variable-flank T5 controls. The PEFT adapter uses rank 16, alpha 32 and 70 steps on a frozen 14,141-record synthetic training archive. Retained result values are read from frozen score files, not re-estimated for this revision.

## Repositories

- **Code & reproduction suite (GitHub):** https://github.com/SpeedAI-Lab/Codar-DNA-Bench
- **Dataset, audit records & Evo 2 7B PEFT LoRA adapter (Hugging Face):** https://huggingface.co/datasets/SpeedAI-Lab/Codar-DNA-Bench
- **Dataset, audit records & Evo 2 7B PEFT LoRA adapter (ModelScope):** https://www.modelscope.cn/datasets/SpeedAI-Lab/Codar-DNA-Bench

## Layout

- `manuscript/arxiv_main.tex`, `manuscript/supplement.tex`: article and Additional file 1.
- `figures/`: vector figures; `scripts/Figure1.tex`: editable study-design schematic.
- `figure_data/` and `scripts/`: figure-source tables and document/export/validation tools.
- `benchmark_release/`: immutable test inputs/labels, synthetic PEFT training archive, audits, scores, retained per-item predictions, adapter provenance and model/decoder evaluation tools.
- `benchmark_release/DATASHEET.md`, `HF_DATASET_CARD.md`, `LICENSE`, and `MODEL_PROVENANCE_AND_AUDIT.md`: provenance and data-use terms.

## Reproduce documents and checks

From this directory with Python 3.12 and `requirements.txt`:

```sh
python -B scripts/export_tables.py
python -B scripts/sync_delivery_metadata.py
python -B scripts/check_sources.py
python -B scripts/validate_arxiv_revision.py
PREVIEW=1 python -B scripts/plot_all_figures.py
sh scripts/build_with_tectonic.sh
sh scripts/build_with_tectonic.sh
python scripts/build_arxiv_submission.py
```

Run Tectonic twice so the revised TikZ schematic is embedded rather than taken from the previous compile cache. `CODAR_FIG_OUTDIR` and `PREVIEW=1` can produce local PNG previews. `CODAR_RELEASE_REPLACE=1` is required only when intentionally replacing previously validated final archives.

The delivery writer produces standalone article and supplement PDFs, a combined reading PDF, an arXiv LaTeX source archive and a data/code archive with the selected Evo 2 7B adapter, under `../Codar-DNA-Bench-arxiv-submission/`.

CPU checks excluding optional GPU dependencies:

```sh
python -m unittest benchmark_release.tests.test_delivery_metadata benchmark_release.tests.test_manuscript_sync benchmark_release.tests.test_scorer_and_stats -v
```

GPU training/evaluation was not rerun for this editorial revision. Results, training completion status, prediction IDs and adapter/prediction/score hashes are checked against the original frozen records. See the final verification report for exact counts and limitations.
