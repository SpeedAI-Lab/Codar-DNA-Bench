# Evo 2 7B PEFT LoRA protocol

## Scope

The manuscript and public release use one standard PEFT adapter for Evo 2 7B (`arcinstitute/evo2_7b`, commit `bda0089f92582d5baabf0f22d9fc85f3588f6b58`). The other model backbones evaluated in the benchmark are not part of this adapter experiment. Raw base checkpoints and unrelated local research runs are not included in the public packages.

## Verified configuration

- Hardware: one physical NVIDIA H20, enforced with `CUDA_VISIBLE_DEVICES=0`.
- Environment: PyTorch 2.9.0+cu128, Transformers 5.9.0, Flash-Attention 2.8.3, `evo2==0.6.0`, `vtx==1.1.0`, `biopython==1.88`, and PEFT 0.22.0.
- Adapter: rank 16, alpha 32, 70 AdamW steps, peak learning rate `8e-5`, weight decay 0.02, and gradient checkpointing across 32 blocks.
- Targets: 133 linear projections (`projections`, `Wqkv`, `out_proj`, `l1`, `l2`, `l3`), giving 32,636,928 trainable parameters.
- Task batches: 24, 6, 8, 2 and 24 for T1–T5, respectively, for 475,136 model tokens per step.
- Evaluation: the same fixed decoder and Original scoring used for the base model.

Compatibility preparation exposes the official dictionary configuration through `to_dict()`, converts targeted no-Transformer-Engine `TELinear` modules into weight-identical `torch.nn.Linear` modules for PEFT injection, and uses `task_type=None`. Unit tests cover BF16 output equality, non-target isolation and adapter save/reload. Deterministic sampling settings and exact environment information are preserved in `run_config.json` and `train_summary.json`.

## Training archive

The missing historical archive is not represented as recovered. `scripts/build/build_synthetic_recovery_train.py` produced a versioned synthetic split that is separate from the 555-item test set:

- archive: `data/train/reconstructed/train_synthetic_recovery.jsonl.gz`;
- bytes: 17,210,374; SHA-256: `23f845dd4e97fab2a2d416b7ab63af9128040bcd0f45559a549aeb31364108a8`;
- 14,141 unique records: T1 3,835, T2 3,196, T3 2,796, T4 2,397 and T5 1,917;
- all observed test repeat motifs are excluded;
- maximum dual-strand sampled test-20-mer containment is 0.04761905, below the 0.05 rejection threshold;
- `RECONSTRUCTED_TRAIN_MANIFEST.json` and `RECONSTRUCTED_TRAIN_AUDIT.json` record the generation and overlap checks.

This is a synthetic counterpart corpus, not a recovered human-locus training archive. Decoder-calibration provenance is reported separately.

## Command on H20

```sh
cd "$HOME/research/Codar-DNA-Bench"
export PYTHON="$HOME/miniconda3/envs/py312/bin/python"
export CODAR_PEFT_PYTHON="$PWD/.runtime/python"
export STEPS=70 N_CKPT=32
bash benchmark_release/scripts/training/run_evo2_peft_gpu0.sh \
  benchmark_release/data/train/reconstructed/train_synthetic_recovery.jsonl.gz
```

The launcher refuses to overwrite a nonempty run directory. `set -euo pipefail` prevents a failed training command from falling through to evaluation. Training logs are atomically rewritten after every step because the research filesystem does not support append/seek reliably.

## Selected outputs

- Run directory: `results/training/evo2_peft_lora_synthetic_seed1_r16_s70/`.
- Standard adapter: `adapter_final/adapter_config.json` and `adapter_final/adapter_model.safetensors`.
- Fixed-decoder predictions: `results/submissions/evo2_7b_peft_lora_synthetic_seed1_r16_s70.jsonl`, reconciled to 555 unique test IDs.
- Frozen scorer output: `results/scores/evo2_7b_peft_lora_synthetic_seed1_r16_s70.json`.
- Manuscript-facing evidence: `results/diagnostics/peft_evo2_7b_results.json`.

`scripts/restructure_manuscript.py` rebuilds the manuscript display tables using this score file. Figure 7 shows only the Evo 2 7B base-to-PEFT result plus the separate repeat/flank NLL analysis. Other local experiment directories are not released as article evidence.
