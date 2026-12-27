#!/usr/bin/env python3
import gzip
import json
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parent
LABELS = {
    "GLM-5.4": ("llm_glm_5_4", 314, 241, "3.70k/10.02k"),
    "MiniMax-M4": ("llm_minimax_m4", 168, 387, "6.08k/11.74k"),
    "DS Flash-1214": ("llm_deepseek_v4_1_flash_1214", 139, 416, "3.79k/9.33k"),
    "DS Flash": ("llm_deepseek_v4_1_flash", 116, 439, "4.89k/10.48k"),
    "HY4": ("llm_hy4", 2, 553, "6.13k/11.21k"),
}


class TestDeliveryMetadata(unittest.TestCase):
    def test_recomputed_json_matches_raw_log(self):
        audit = json.loads((ROOT / "results/diagnostics/llm_delivery_recomputed.json").read_text())
        self.assertEqual(audit["n_protocol_rows"], 4995)
        grouped = {}
        with gzip.open(ROOT / "data/audit/llm_4995_protocol_audit.jsonl.gz", "rt") as handle:
            for line in handle:
                row = json.loads(line)
                grouped.setdefault(row["model_slug"], []).append(row)
        self.assertEqual(sum(map(len, grouped.values())), 4995)
        for slug, count, unresolved, tokens in LABELS.values():
            group = grouped[slug]
            expected_unresolved = sum(row["finish_reason"] == "length" for row in group) - sum(bool(row["recovered_from_reasoning_on_length"]) for row in group)
            expected_tokens = f"{sum(row['reasoning_tokens'] for row in group) / 100000:.2f}k/{sum(row['prompt_tokens'] + row['completion_tokens'] for row in group) / 100000:.2f}k"
            self.assertEqual(audit["models"][slug]["valid"], count)
            self.assertEqual(audit["models"][slug]["unresolved"], expected_unresolved)
            self.assertEqual(f"{audit['models'][slug]['reasoning_k']:.2f}k/{audit['models'][slug]['total_k']:.2f}k", tokens)

    def test_tex_rows_preserve_escaped_percent_and_columns(self):
        for filename in ["arxiv_main.tex"]:
            text = (PROJECT / "manuscript" / filename).read_text()
            for label, (slug, count, unresolved, tokens) in LABELS.items():
                matches = [line for line in text.splitlines() if line.startswith(label + " & ")]
                self.assertEqual(len(matches), 1, (filename, label))
                line = matches[0]
                cells = [part.strip() for part in line.removesuffix("\\").split("&")]
                self.assertEqual(len(cells), 8, (filename, label, line))
                self.assertIn(r"\%", cells[1])
                # Main Table 6 now has validity and complete Original/Revised
                # scores. Unresolved lengths and token means remain in the
                # supplementary delivery matrix and provenance audit.
                self.assertRegex(cells[2], r"^\d+\.\d{2}$")
                self.assertRegex(cells[3], r"^\d+\.\d{2}$")

    def test_provenance_no_universal_delivery_claim(self):
        text = (ROOT / "MODEL_PROVENANCE_AND_AUDIT.md").read_text()
        self.assertIn("Evo 2 7B: one standard PEFT LoRA adapter", text)
        self.assertNotIn("shared seed", text)
        self.assertIn("Reasoning k/item", text)
        self.assertIn("Parse-valid", text)
        self.assertIn("`llm_hy4` | `hy4` | 555 | 2 | 555 | 2 | 553 | 6.13 | 11.21", text)


if __name__ == "__main__":
    unittest.main()
