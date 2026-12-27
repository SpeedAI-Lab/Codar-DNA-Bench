# Model Provenance and Execution Audit

## Checksum references
- Protocol: Codar-DNA-Bench v1.1 B1-Core Strict Single-Shot.
- Blind input `items_blind.jsonl` SHA-256: `0f2cd6a8bab789907d3f00da1eff89a5d05429bacad84a77167665f106bfaf72`.
- Blind FASTA `seqs_blind.fa` SHA-256: `c55c055bb0969db44e9e88b63bbb0db7ddec287799a661a592f07262b080b2a2`.
- Detailed caller behavior is recomputed from `data/audit/llm_4995_protocol_audit.jsonl.gz`; no system is asserted to have complete parse delivery when its own log contradicts that claim.

## General-model identifiers and measured delivery

| Submission slug | `api_model` in log | Items | Parse-valid | Raw length flags | Recovered after length | Unresolved length | Reasoning k/item | Total k/item |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `llm_claude_opus_5_5` | `claude-opus-5-5` | 555 | 496 | 59 | 0 | 59 | 2.93 | 14.72 |
| `llm_deepseek_v4_1_flash` | `deepseek-v4.1-flash` | 555 | 116 | 440 | 1 | 439 | 4.89 | 10.48 |
| `llm_deepseek_v4_1_flash_1214` | `deepseek-v4.1-flash-1214` | 555 | 139 | 416 | 0 | 416 | 3.79 | 9.33 |
| `llm_glm_5_4` | `glm-5.4` | 555 | 314 | 245 | 4 | 241 | 3.70 | 10.02 |
| `llm_gpt_6_3_astra` | `gpt-6.3-astra` | 555 | 555 | 0 | 0 | 0 | 1.21 | 7.47 |
| `llm_hy4` | `hy4` | 555 | 2 | 555 | 2 | 553 | 6.13 | 11.21 |
| `llm_kimi_k3_1_pro` | `kimi-k3.1-pro` | 555 | 430 | 126 | 1 | 125 | 3.30 | 9.49 |
| `llm_minimax_m4` | `MiniMax-M4` | 555 | 168 | 387 | 0 | 387 | 6.08 | 11.74 |
| `llm_qwen4_max` | `qwen4-max` | 555 | 276 | 279 | 0 | 279 | 5.48 | 12.16 |

The table reports means from actual per-call records. `total_tok_m` elsewhere is prompt+completion tokens, not the provider's declared request maximum; in mixed-output-budget runs, uniform-budget claims are not made.

## PEFT backbone and adapter provenance

- Evo 2 7B: `arcinstitute/evo2_7b`; commit `bda0089f92582d5baabf0f22d9fc85f3588f6b58`; `evo2_7b.pt` is 13,766,621,200 bytes with SHA-256 `c66645929dc1b9c631f5be656da8726f38946315dc9167000a615dd626fcecf4`.
- Evo 2 7B: one standard PEFT LoRA adapter (rank 16, alpha 32, 70 steps), with its configuration, adapter identity and 555-item fixed-decoder prediction. The deterministic sampling configuration is provided in the run files.

## Weight and output release policy

Only the standard PEFT Evo 2 7B adapter is part of the manuscript release, using `adapter_config.json` and `adapter_model.safetensors`. Raw foundation checkpoints, runtime dependency caches and other adapter experiments are excluded from the publication package.
