#!/usr/bin/env python3
from pathlib import Path
import json
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from validate_arxiv_revision import validate  # noqa: E402


class TestArxivRevision(unittest.TestCase):
    def test_exact_frozen_results_and_publication_scope(self):
        result = validate()
        self.assertEqual(result["test_items"], 555)
        self.assertEqual(result["peft_original_all5"], 46.88)
        self.assertEqual(result["peft_tracks"]["T5"], 30.49)
        self.assertEqual(result["systems_in_figure6"], 16)

    def test_report_is_from_current_validated_files(self):
        report = json.loads((ROOT / "validation-report.json").read_text())
        self.assertEqual(report["status"], "PASS")


if __name__ == "__main__":
    unittest.main()
