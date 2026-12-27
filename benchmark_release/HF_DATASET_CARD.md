---
license: cc-by-4.0
task_categories:
  - text-generation
  - feature-extraction
tags:
  - genomics
  - dna-language-models
  - benchmark
  - human-genome
  - paralogous-genes
  - tandem-repeats
  - haplotype-recombination
  - parameter-efficient-fine-tuning
pretty_name: Codar-DNA-Bench v1.1 with Evo 2 7B PEFT LoRA
size_categories:
  - 10K<n<100K
---

# Codar-DNA-Bench: dataset and evaluation package

Codar-DNA-Bench evaluates whether DNA language models can distinguish, locate and compare closely related nucleotide sequences rather than rely on sequence length, metadata or ambiguous answers. The package contains 555 blind test items, 75 variable-flank tandem-repeat controls, archived predictions, scoring and audits, and a documented 14,141-record synthetic training archive for Evo 2 7B PEFT LoRA.

- **Paper:** *Codar-DNA-Bench: systematic evaluation of DNA language models on homologous and repetitive regions of the human genome* (Zhuoxiao Yang, Yifan Fu\*, Yuen Zeng, Wenhao Fang, Peilin Li, Junye Zhang, Zhangchi Feng, Yangyifei Luo\*, Yuanlong Yan, Richong Zhang, and Jianxin Li\*)
- **GitHub Repository:** https://github.com/SpeedAI-Lab/Codar-DNA-Bench
- **Hugging Face Dataset Repository:** https://huggingface.co/datasets/SpeedAI-Lab/Codar-DNA-Bench
- **ModelScope Dataset Repository:** https://www.modelscope.cn/datasets/SpeedAI-Lab/Codar-DNA-Bench

## Evaluation input, labels and partitions

- `data/test/items_blind.jsonl` and `data/test/seqs_blind.fa`: blind evaluation inputs. Test systems must receive only these files during inference.
- `data/test/items.jsonl`, `data/test/answers.jsonl`, `data/test/seqs.fa`, and `data/audit/blind_id_mapping.json`: evaluator-side inputs, answer keys, original IDs and full FASTA. These must not be used for training or checkpoint selection.
- `data/challenge/t5_varflank/`: 75 controls at the same 25 STRchive loci, with randomized 450–2,200-bp flanks and random distractor locations.
- `data/train/reconstructed/`: the deterministic synthetic PEFT training corpus and its manifest/audit. It is not a recovered copy of the missing human-derived historical archive and is not described as one.

The manuscript includes one rank-16/alpha-32 PEFT LoRA adapter for Evo 2 7B, targeting 133 linear layers over 70 gradient steps. Evaluation uses the frozen fixed decoder and Original scoring. The deterministic runtime configuration accompanies the adapter.

Training uses `scripts/build/build_synthetic_recovery_train.py`, generator seed 20261221 and the five task schemas L1/L2/L3/L5/L6: 3,835, 3,196, 2,796, 2,397 and 1,917 records. All record IDs are unique. Every observed test repeat motif is excluded from training arrays. Dual-strand test-20-mer containment at 20-bp stride is capped below 0.05; the measured maximum is 0.04761905. This addresses direct sequence overlap but does not establish distributional equivalence between synthetic and human genomic sequences.

The generated archive `train_synthetic_recovery.jsonl.gz` is 17,210,374 bytes with SHA-256 `23f845dd4e97fab2a2d416b7ab63af9128040bcd0f45559a549aeb31364108a8`. The `RECONSTRUCTED_TRAIN_*.json` records provide counts, the detailed test provenance and the accepted screening maximum.

## Benchmark measurements and result provenance

- Original and Revised scores are kept distinct; `---` denotes an uncomputed or inapplicable combination rather than zero.
- Standard PEFT adapter directory: each final run uses `adapter_config.json` and `adapter_model.safetensors`. Do not mistake the raw base-model checkpoint for an adapter weight file.
- Detailed per-item submissions and the 4,995-call execution log provide delivery evidence. Read `results/diagnostics/llm_delivery_recomputed.json` and the provenance file rather than assuming every LLM answered every item.
- `results/diagnostics/peft_evo2_7b_results.json` is the authoritative manuscript-facing source for the selected PEFT run. It records the composite and five-track base→PEFT differences on the same 555 items, trainable parameters and H20 utilization summaries.

## Ethical scope and distribution shift

This is not a clinical diagnostic validation or independent patient-cohort study. No individual-level clinical or new human-participant sequencing was generated. Public human genomic resources and computational simulations underlie the benchmark. The PEFT training archive is a fully synthetic counterpart corpus; generalization to other fine-tuning corpora and to human-derived distributions must not be inferred merely from these test results.

## Licensing

Code and evaluation scripts are released under the MIT License. Benchmark data, audit manifests and precomputed submissions are released under CC-BY-4.0. Preserve the GRCh38, expanded 1000 Genomes Project and STRchive upstream attributions. Full terms are in `LICENSE`; scripts retain their own source license notices when applicable.

## Reproduction

See `README.md`, `scripts/training/PEFT_EXPERIMENT.md`, and `SHA256SUMS.txt`. The archive is intended both for local analysis/review and for dataset-repository hosting. Runtime environments, base-model checkpoints and non-selected adapter experiments are excluded from the publication package.
