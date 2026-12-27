# Codar-DNA-Bench (v1.1 Frozen Benchmark & Methodological Audit Suite)

Official code, frozen human-reference-derived evaluation benchmark (`N = 555` test items across tracks T1–T5 plus `n = 75` variable-flank T5 controls), archived per-item predictions across 16 evaluation systems, including the retained base models and one Evo 2 7B PEFT adapter, the complete 14,141-record synthetic PEFT training archive, and end-to-end statistical & figure reproduction scripts for:

> **Codar-DNA-Bench: systematic evaluation of DNA language models on homologous and repetitive regions of the human genome**
> Zhuoxiao Yang, Yifan Fu*, Yuen Zeng, Wenhao Fang, Peilin Li, Junye Zhang, Zhangchi Feng, Yangyifei Luo*, Yuanlong Yan, Richong Zhang, and Jianxin Li*.

- **GitHub Repository:** https://github.com/SpeedAI-Lab/Codar-DNA-Bench
- **Hugging Face Dataset & PEFT Adapter:** https://huggingface.co/datasets/SpeedAI-Lab/Codar-DNA-Bench
- **ModelScope Dataset & PEFT Adapter:** https://www.modelscope.cn/datasets/SpeedAI-Lab/Codar-DNA-Bench

## 1. Repository Layout

- `data/test/items_blind.jsonl` & `data/test/seqs_blind.fa`: **Blind evaluation inputs** for benchmarking new models (scrambled identifiers and stripped metadata).
- `data/test/items.jsonl`, `data/test/answers.jsonl`, `data/test/seqs.fa`: Evaluator reference files and ground-truth structural targets.
- `data/challenge/t5_varflank/`: Variable-flank (450–2,200 bp) STRchive disease tandem repeat control suite (`n = 75`).
- `data/audit/`: Three-tier cross-split homology screens, STRchive 59-locus coordinate/motif audit, blind ID mapping, and `llm_4995_protocol_audit.jsonl.gz` (all 4,995 general-LLM API execution records).
- `data/train/reconstructed/`: complete deterministic synthetic training archive for the added PEFT comparison, its manifest and test-overlap audit (14,141 records; five objective types; generator seed 20261221). `TRAIN_SPLIT_MANIFEST.json` records the frozen historical v1.1 input designation and is not a substitute for archive bytes.
- `results/submissions/` & `results/scores/`: Frozen per-item `.jsonl` outputs and score summaries across task-specific sequence algorithms, six pretrained DNA language models (fixed and training-calibrated decoders), nine general reasoning LLMs, and the selected Evo 2 7B PEFT model. `results/diagnostics/peft_evo2_7b_results.json` records its base-to-PEFT comparison with explicit T1–T5 changes.
- `scripts/` & `tests/`: Frozen v1.1 generators (`build_bench_v1_hard.py`), primary and strict scorers (`score_v1_hard.py`, `score_v1_strict.py`), dual paired cluster bootstrap (`stats_and_bootstrap_v3_audit.py`), model evaluation harnesses, and unit tests.
- `DATASHEET.md` & `MODEL_PROVENANCE_AND_AUDIT.md`: Dataset provenance, licensing, SHA-256 protocol hashes, and exact API model strings.

## 2. Quick End-to-End Verification

```bash
pip install -r requirements.txt
python -m unittest discover -s tests -p 'test*.py' -v
```

Manuscript-facing tables and figures are rebuilt using the project-level `scripts/sync_delivery_metadata.py`, `scripts/restructure_manuscript.py`, `scripts/export_peft_evidence.py`, `scripts/export_tables.py` and `scripts/plot_all_figures.py`, followed by `scripts/check_sources.py` and `scripts/audit_results.py`. Original All-5 is kept separate from Revised All-5, while exact-boundary T2, compatible-history T4 and variable-flank T5 appear only in the appropriate sensitivity views. All figure values are generated from the raw `.jsonl` records and frozen diagnostics rather than maintained as independent numbers. GPU-dependent training tests use the optional environment described in `scripts/training/PEFT_EXPERIMENT.md`; the other unit tests run on CPU with the standard `unittest` runner.

## 3. New PEFT LoRA experiment

The manuscript includes one standard Evo 2 7B PEFT adapter with rank 16, alpha 32 and 70 steps on physical H20 GPU 0. See `scripts/training/PEFT_EXPERIMENT.md` for the environment, verified inputs, commands and output contracts; `results/diagnostics/peft_evo2_7b_results.json` and the manuscript Table 7 report the resulting score and all five task tracks. Deterministic runtime settings are stored in the run configuration.

### Post hoc completion of fixed-decoder variable-flank T5

The original archive contained variable-flank T5 results only for selected models. The revision adds fixed-decoder evaluations of GENERator-3B, Genos-1.2B and Genos-10B on the unchanged 75-item challenge. Per-item predictions, summaries and run logs are under `results/varflank_completion/`; the aggregate provenance and fixed-T5 regression records are in `results/diagnostics/t5_varflank_completion.json`. The evaluator is `scripts/forensics/eval_remaining_t5_varflank.py`. No original 555-item submission or frozen score file was replaced.

## 4. License

Code is released under the MIT License; benchmark data derived from public human genomic resources (GRCh38, 1000 Genomes Project, and STRchive) are distributed under open-source terms documented in `DATASHEET.md` and `LICENSE`.
