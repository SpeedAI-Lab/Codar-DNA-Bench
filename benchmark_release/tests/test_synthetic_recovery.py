#!/usr/bin/env python3
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/build"))
sys.path.insert(0, str(ROOT / "scripts/training"))
from build_synthetic_recovery_train import build_dataset, task_counts  # noqa: E402
from peft_modeling import ByteTokenizer  # noqa: E402
from train_evo2_v1_targeted_ddp import build_buckets, collate_task  # noqa: E402


class TestSyntheticRecovery(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows, cls.audit = build_dataset(ROOT / "data/test", 50, 20261221)

    def test_counts_ids_motifs_and_test_exclusion(self):
        self.assertEqual(len(self.rows), 50)
        self.assertEqual(sum(self.audit["task_counts"].values()), 50)
        self.assertTrue(all(value > 0 for value in self.audit["task_counts"].values()))
        self.assertEqual(len({row["id"] for row in self.rows}), 50)
        self.assertLess(self.audit["max_dual_strand_20mer_containment_stride20"], 0.05)
        self.assertFalse(set(self.audit["training_motifs"]) & set(self.audit["excluded_withheld_motifs"]))
        self.assertIn("NOT the missing original", self.audit["dataset"])

    def test_determinism(self):
        other, _ = build_dataset(ROOT / "data/test", 50, 20261221)
        self.assertEqual(other, self.rows)

    def test_frozen_objectives_accept_every_track(self):
        buckets = build_buckets(self.rows, ByteTokenizer())
        self.assertEqual(set(buckets), {"L1", "L2", "L3", "L5", "L6"})
        for task, bucket in buckets.items():
            self.assertTrue(bucket, task)
            batch = collate_task(task, bucket[:1], torch.device("cpu"))
            expected = 2 if task == "L3" else 8 if task == "L5" else 1
            self.assertEqual(batch["x_ids"].shape[0], expected)
            self.assertTrue(torch.isfinite(batch["x_ids"].float()).all())

    def test_too_small_input_fails(self):
        with self.assertRaises(ValueError):
            task_counts(4)


if __name__ == "__main__":
    unittest.main()
