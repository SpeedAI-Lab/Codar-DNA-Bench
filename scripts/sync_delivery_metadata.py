#!/usr/bin/env python3
"""Refresh LLM delivery/provenance and license metadata from the raw protocol log."""
from __future__ import annotations

import gzip
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RELEASE = ROOT / "benchmark_release"
LABELS = {
    "GPT-6.3-Astra": "llm_gpt_6_3_astra",
    "Claude-Opus-5.5": "llm_claude_opus_5_5",
    "Kimi-K3.1-Pro": "llm_kimi_k3_1_pro",
    "Qwen4-Max": "llm_qwen4_max",
    "GLM-5.4": "llm_glm_5_4",
    "MiniMax-M4": "llm_minimax_m4",
    "DS Flash-1214": "llm_deepseek_v4_1_flash_1214",
    "DS Flash": "llm_deepseek_v4_1_flash",
    "HY4": "llm_hy4",
}


def audit_records():
    with gzip.open(RELEASE / "data/audit/llm_4995_protocol_audit.jsonl.gz", "rt") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main():
    rows = audit_records()
    model_slugs = sorted({row["model_slug"] for row in rows})
    if len(rows) != 4995 or len(rows) * len({(row["model_slug"], row["item_id"]) for row in rows}) != len(rows) ** 2:
        raise ValueError("Protocol log count or model–item uniqueness does not reconcile")
    for slug in model_slugs:
        if sum(row["model_slug"] == slug for row in rows) != 555:
            raise ValueError(f"Unexpected protocol log distribution for {slug}")
    metrics = {}
    for slug in model_slugs:
        row_group = [row for row in rows if row["model_slug"] == slug]
        valid = sum(int(row["parse_ok"]) for row in row_group)
        raw_length = sum(row["finish_reason"] == "length" for row in row_group)
        recovered = sum(bool(row["recovered_from_reasoning_on_length"]) for row in row_group)
        metrics[slug] = {
            "valid": valid,
            "valid_pct": round(100 * valid / 555, 1),
            "raw_length": raw_length,
            "recovered": recovered,
            "unresolved": raw_length - recovered,
            "reasoning_k": round(sum(row["reasoning_tokens"] for row in row_group) / 555 / 1000, 2),
            "total_k": round(sum(row["prompt_tokens"] + row["completion_tokens"] for row in row_group) / 555 / 1000, 2),
            "api_model": row_group[0]["api_model"],
        }
    label_by_slug = {slug: label for label, slug in LABELS.items()}
    for filename in ["arxiv_main.tex"]:
        path = ROOT / "manuscript" / filename
        text = path.read_text()
        for label, slug in LABELS.items():
            stats = metrics[slug]
            expected_prefix = label + " & "
            matches = [row for row in text.splitlines(keepends=True) if row.startswith(expected_prefix)]
            if len(matches) != 1:
                raise ValueError(f"Expected one Table 6 row for {label} in {filename}, found {len(matches)}")
            line = matches[0]
            parts = [part.strip() for part in line.strip().removesuffix(r"\\").split("&")]
            if len(parts) != 8:
                raise ValueError(f"Unexpected Table 6 column count for {label}: {len(parts)}")
            # Preserve the complete score columns; refresh only parse-valid delivery counts.
            parts[1] = rf"{stats['valid']} ({stats['valid_pct']:.1f}\%)"
            updated = label + " & " + " & ".join(parts[1:]) + " " + (chr(92) * 2) + "\n"
            text = text.replace(line, updated)
        path.write_text(text)
    output = RELEASE / "results/diagnostics/llm_delivery_recomputed.json"
    output.write_text(json.dumps({"n_protocol_rows": len(rows), "models": metrics}, indent=2, sort_keys=True) + "\n")
    lines = [
        "# Model Provenance and Execution Audit",
        "",
        "## Checksum references",
        "- Protocol: Codar-DNA-Bench v1.1 B1-Core Strict Single-Shot.",
        "- Blind input `items_blind.jsonl` SHA-256: `0f2cd6a8bab789907d3f00da1eff89a5d05429bacad84a77167665f106bfaf72`.",
        "- Blind FASTA `seqs_blind.fa` SHA-256: `c55c055bb0969db44e9e88b63bbb0db7ddec287799a661a592f07262b080b2a2`.",
        "- Detailed caller behavior is recomputed from `data/audit/llm_4995_protocol_audit.jsonl.gz`; no system is asserted to have complete parse delivery when its own log contradicts that claim.",
        "",
        "## General-model identifiers and measured delivery",
        "",
        "| Submission slug | `api_model` in log | Items | Parse-valid | Raw length flags | Recovered after length | Unresolved length | Reasoning k/item | Total k/item |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for slug in model_slugs:
        stats = metrics[slug]
        label = LABELS[label_by_slug[slug]]
        lines.append(f"| `{slug}` | `{stats['api_model']}` | 555 | {stats['valid']} | {stats['raw_length']} | {stats['recovered']} | {stats['unresolved']} | {stats['reasoning_k']:.2f} | {stats['total_k']:.2f} |")
    lines += [
        "",
        "The table reports means from actual per-call records. `total_tok_m` elsewhere is prompt+completion tokens, not the provider's declared request maximum; in mixed-output-budget runs, uniform-budget claims are not made.",
        "",
        "## PEFT backbone and adapter provenance",
        "",
        "- Evo 2 7B: `arcinstitute/evo2_7b`; commit `bda0089f92582d5baabf0f22d9fc85f3588f6b58`; `evo2_7b.pt` is 13,766,621,200 bytes with SHA-256 `c66645929dc1b9c631f5be656da8726f38946315dc9167000a615dd626fcecf4`.",
        "- Evo 2 7B: one standard PEFT LoRA adapter (rank 16, alpha 32, 70 steps), with its configuration, adapter identity and 555-item fixed-decoder prediction. The deterministic sampling configuration is provided in the run files.",
        "",
        "## Weight and output release policy",
        "",
        "Only the standard PEFT Evo 2 7B adapter is part of the manuscript release, using `adapter_config.json` and `adapter_model.safetensors`. Raw foundation checkpoints, runtime dependency caches and other adapter experiments are excluded from the publication package.",
    ]
    (RELEASE / "MODEL_PROVENANCE_AND_AUDIT.md").write_text("\n".join(lines) + "\n")
    readme_path = RELEASE / "README.md"
    readme = readme_path.read_text().replace("Code is released under the Apache-2.0 License", "Code is released under the MIT License")
    readme_path.write_text(readme)
    print(json.dumps(metrics, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
