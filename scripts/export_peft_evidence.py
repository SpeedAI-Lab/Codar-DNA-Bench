#!/usr/bin/env python3
"""Export manuscript-facing evidence for the selected Evo 2 7B PEFT run."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RELEASE = ROOT / "benchmark_release"
RUN = RELEASE / "results/training/evo2_peft_lora_synthetic_seed1_r16_s70"
SCORE = RELEASE / "results/scores/evo2_7b_peft_lora_synthetic_seed1_r16_s70.json"
PREDICTION = RELEASE / "results/submissions/evo2_7b_peft_lora_synthetic_seed1_r16_s70.jsonl"
BASE = RELEASE / "results/scores/evo2_7b_base.json"
ADAPTER = RUN / "adapter_final/adapter_model.safetensors"
OUT = RELEASE / "results/diagnostics/peft_evo2_7b_results.json"
TRACKS = [("T1", "L1"), ("T2", "L2"), ("T3", "L3"), ("T4", "L5"), ("T5", "L6")]


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(4 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def main() -> None:
    base = load(BASE)["aggregation_schemes_percent"]["equal_mean"]
    peft = load(SCORE)
    adapted = peft["aggregation_schemes_percent"]["equal_mean"]
    training = load(RUN / "train_summary.json")
    ids = [json.loads(line)["item_id"] for line in PREDICTION.open() if line.strip()]
    status = (RUN / "eval_job.status").read_text().strip()
    valid = (
        len(ids) == len(set(ids)) == 555
        and peft["n_items"] == 555
        and training["status"] == "TRAIN_COMPLETE"
        and training["steps_completed"] == training["steps_requested"] == 70
        and status == "0"
        and ADAPTER.is_file()
    )
    if not valid:
        raise RuntimeError("The selected Evo 2 7B PEFT evidence chain is incomplete")
    payload = {
        "protocol": "standard_PEFT_Evo2_7B",
        "models": {
            "evo2": {
                "base": base,
                "peft": adapted,
                "delta": {track: adapted[level] - base[level] for track, level in TRACKS},
                "composite_delta": adapted["main_total"] - base["main_total"],
                "trainable_parameters": training["trainable_parameters"],
                "model_tokens_per_step": sum(training["logs"][0]["task_metrics"][task]["tokens"] for task in ["L1", "L2", "L3", "L5", "L6"]),
            }
        },
        "evaluation": {
            "status": "EVAL_COMPLETE",
            "exit_code": int(status),
            "test_items": len(ids),
            "unique_item_ids": len(set(ids)),
            "scorer_sha256": peft["scorer_sha256"],
        },
        "provenance": {
            "run": "results/training/evo2_peft_lora_synthetic_seed1_r16_s70",
            "adapter": "results/training/evo2_peft_lora_synthetic_seed1_r16_s70/adapter_final/adapter_model.safetensors",
            "adapter_sha256": sha(ADAPTER),
            "prediction": "results/submissions/evo2_7b_peft_lora_synthetic_seed1_r16_s70.jsonl",
            "prediction_sha256": sha(PREDICTION),
            "score": "results/scores/evo2_7b_peft_lora_synthetic_seed1_r16_s70.json",
            "score_sha256": sha(SCORE),
            "training_archive_sha256": training["training_data"]["sha256"],
        },
    }
    OUT.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(payload["models"]["evo2"], indent=2))


if __name__ == "__main__":
    main()
