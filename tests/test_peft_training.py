#!/usr/bin/env python3
"""Optional PyTorch + PEFT unit tests for Evo 2 LoRA injection and archive verification."""
from __future__ import annotations

import copy
import gzip
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

try:
    import torch
    from peft import PeftModel
    HAS_TORCH_PEFT = True
except ImportError:
    HAS_TORCH_PEFT = False

ROOT = Path(__file__).resolve().parents[1]
if HAS_TORCH_PEFT:
    sys.path.insert(0, str(ROOT / "scripts/training"))
    from peft_modeling import (  # noqa: E402
        attach_peft_lora,
        read_verified_training_archive,
        save_peft_adapter,
    )

    class ToyBackbone(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.projections = torch.nn.Linear(8, 24, bias=False)
            self.out_filter_dense = torch.nn.Linear(8, 8, bias=False)
            self.Wqkv = torch.nn.Linear(8, 24, bias=False)
            self.out_proj = torch.nn.Linear(8, 8, bias=False)
            self.l1 = torch.nn.Linear(8, 16, bias=False)
            self.l2 = torch.nn.Linear(8, 16, bias=False)
            self.l3 = torch.nn.Linear(16, 8, bias=False)
            self.unadapted = torch.nn.Linear(8, 8, bias=False)

        def forward(self, x):
            hidden = self.projections(x)[:, :, :8] + self.out_filter_dense(x)
            hidden = hidden + self.Wqkv(x)[:, :, :8] + self.out_proj(x)
            return self.unadapted(self.l3(torch.relu(self.l1(hidden) * self.l2(hidden))) + hidden)

    class ToyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.block = ToyBackbone()

        def forward(self, x):
            return self.block(x)

        def prepare_inputs_for_generation(self, input_ids, **kwargs):
            return {"input_ids": input_ids}


@unittest.skipUnless(HAS_TORCH_PEFT, "Optional torch/peft packages not installed")
class TestPeftInjectionAndArchive(unittest.TestCase):
    def test_peft_targets_freezing_initial_output_and_roundtrip(self):
        torch.manual_seed(7)
        base = ToyModel().eval()
        unadapted = copy.deepcopy(base)
        peft_model = attach_peft_lora(base, "evo2", rank=4, alpha=8)
        self.assertEqual(
            sum(".lora_A." in name or ".lora_B." in name for name, _ in peft_model.named_parameters()),
            12,
        )
        self.assertFalse(peft_model.get_base_model().block.unadapted.weight.requires_grad)
        x = torch.randn(2, 3, 8)
        with torch.no_grad():
            expected = unadapted(x)
            initial = peft_model.get_base_model()(x)
        torch.testing.assert_close(initial, expected, rtol=0, atol=0)
        with tempfile.TemporaryDirectory() as tmp:
            adapter = Path(tmp) / "adapter"
            save_peft_adapter(peft_model, adapter)
            restored = PeftModel.from_pretrained(copy.deepcopy(unadapted), str(adapter), is_trainable=True)
            with torch.no_grad():
                actual = restored.get_base_model()(x)
            torch.testing.assert_close(actual, initial, rtol=0, atol=0)

    def test_verified_training_archive_reader(self):
        rows = [{"id": f"row-{task}", "task": task} for task in ["L1", "L2", "L3", "L5", "L6"]]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root / "train.jsonl.gz"
            manifest_path = root / "manifest.json"
            with gzip.open(archive, "wt", encoding="utf-8") as handle:
                handle.write("".join(json.dumps(r) + "\n" for r in rows))
            digest = hashlib.sha256(archive.read_bytes()).hexdigest()
            manifest_path.write_text(
                json.dumps({"filename": archive.name, "size_bytes": archive.stat().st_size, "sha256": digest, "records": 5}),
                encoding="utf-8",
            )
            loaded, audit = read_verified_training_archive(archive, manifest_path)
            self.assertEqual(loaded, rows)
            self.assertEqual(audit["sha256"], digest)


if __name__ == "__main__":
    unittest.main()
