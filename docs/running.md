# Running and evaluating models

## 1. Inspect task contracts offline

From the repository root (Python 3.10+ standard library; no dataset download, GPU, or API credentials required):

```bash
python3 bench.py list
python3 bench.py show T2
python3 bench.py verify
```

Read each track's payload and prediction JSON contract (`tasks/T1/spec.md` through `tasks/T5/spec.md`, plus `tasks/T5-VF/spec.md`). Note the historical payload keys preserved from the frozen v1.0 schema: Track `T4` uses payload key `"t5"` (`level: 5`), and Track `T5` / `T5-VF` uses payload key `"t6"` (`level: 6`).

## 2. Blind inference workflow for a new model

1. Download the dataset snapshot from Hugging Face or ModelScope to an external directory `DATA_ROOT` (do **not** copy `answers.jsonl` or `blind_id_mapping.json` into your solver environment) and run `python3 "$DATA_ROOT/verify.py"`.
2. Run your model exclusively on:
   - `$DATA_ROOT/data/test/items_blind.jsonl` (`555` blind items, `CDB-0001`..`CDB-0555`)
   - `$DATA_ROOT/data/test/seqs_blind.fa` (`555` sequences, `Q-CDB-0001`..`Q-CDB-0555`)
3. Write one JSON prediction per line to `runs/my_model_blind.jsonl` and freeze the file before unblinding.
4. Preflight-validate the blind submission (checks IDs, JSON types, probability/index bounds, non-empty PSV alleles, and sequence coordinates):

```bash
python3 bench.py check --submission runs/my_model_blind.jsonl --data-root "$DATA_ROOT"
```

5. Unblind and score on the evaluator machine ( requires `pip install -r requirements.txt`):

```bash
python3 bench.py unblind \
    --submission runs/my_model_blind.jsonl \
    --mapping "$DATA_ROOT/data/audit/blind_id_mapping.json" \
    --out runs/my_model_unblinded.jsonl

python3 bench.py score \
    --submission runs/my_model_unblinded.jsonl \
    --data-root "$DATA_ROOT" \
    --protocol strict \
    --out runs/my_model_score.json
```

(`bench.py score` also accepts `runs/my_model_blind.jsonl` directly when `$DATA_ROOT/data/audit/blind_id_mapping.json` is present on the evaluator host.)

## 3. Reproducing baseline, DNA-LM, general-LLM, and PEFT LoRA harnesses

The repository includes the complete evaluation and audit scripts under `scripts/`:

- **Task-specific alignment & heuristic baselines (`scripts/baselines/`):**
  - `classical_bioinfo_v1.py`: `edlib` / Smith–Waterman / Sankoff parsimony / Viterbi HMM / repeat-graph task-specific algorithms (`82.52` Original All-5; `86.45` Revised All-5).
  - `baselines_v1_hard.py` & `no_seq_shortcut.py`: random, GC/length, 6-mer cosine, and zero-sequence metadata/coordinate shortcut probes.
- **Pretrained DNA language models (`scripts/dna_models/` & `scripts/forensics/`):**
  - `eval_evo2_v1_hard.py`, `eval_evo2_40b_v1_hard.py`, `eval_caduceus_v1_hard.py`, and `eval_remaining_t5_varflank.py` evaluate fixed likelihood/embedding decoders on the 555 main items and 75 variable-flank controls.
  - `train_calib_base_v1.py` fits the 11 scalar decoding thresholds exclusively on training-split subsets.
- **General-purpose reasoning LLMs (`scripts/general_llms/`):**
  - `eval_general_llms_v2_strict.py` runs single-shot blind prompts with hard spend circuit breakers and records per-call token and truncation provenance.
- **Evo 2 7B PEFT LoRA post-training (`scripts/training/`):**
  - See `scripts/training/PEFT_EXPERIMENT.md` for the exact single-H20 configuration (`arcinstitute/evo2_7b`, rank `16`, alpha `32`, `70` steps across `133` linear layers on `data/train/reconstructed/train_synthetic_recovery.jsonl.gz`, elevating fixed-decoder Original All-5 from `41.49` to `46.88`).
- **Full repository audit & figure regeneration (`scripts/audit/` & `scripts/figures/`):**
  - `python3 scripts/audit/verify_repo.py --data-root "$DATA_ROOT"` re-scores all 25 archived submissions against `results/scores/*.json` to `<= 1e-6` tolerance.
  - `python3 scripts/figures/plot_all_figures.py` regenerates the manuscript vector figures directly from `figure_data/*.csv`.
