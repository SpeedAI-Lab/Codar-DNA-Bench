#!/usr/bin/env python3
from __future__ import annotations

import copy
import gzip
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from peft import PeftModel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/training"))
from peft_modeling import (  # noqa: E402
    attach_peft_lora,
    ensure_model_config_for_peft,
    normalize_peft_target_modules,
    prepare_model_for_peft,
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


class TestPeftInjection(unittest.TestCase):
    def test_peft_targets_freezing_initial_output_and_roundtrip(self):
        torch.manual_seed(7)
        base = ToyModel().eval()
        unadapted = copy.deepcopy(base)
        peft_model = attach_peft_lora(base, "evo2", rank=4, alpha=8)
        self.assertEqual(
            sum(".lora_A." in name or ".lora_B." in name for name, _ in peft_model.named_parameters()),
            12,
        )
        self.assertTrue(all(
            "lora_" in name or not parameter.requires_grad
            for name, parameter in peft_model.named_parameters()
        ))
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
            config = json.loads((adapter / "adapter_config.json").read_text())
            self.assertEqual(config["r"], 4)
            self.assertEqual(config["lora_alpha"], 8)
            self.assertEqual(config["peft_type"], "LORA")
            with self.assertRaises(FileExistsError):
                save_peft_adapter(peft_model, adapter)

    def test_jsonl_rewrite_preserves_order_without_append(self):
        from peft_train_loop import write_jsonl_atomic
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "metrics.jsonl"
            write_jsonl_atomic(path, [{"step": 1}])
            write_jsonl_atomic(path, [{"step": 1}, {"step": 2}])
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual(rows, [{"step": 1}, {"step": 2}])

    def test_invalid_rank_and_missing_targets_fail(self):
        with self.assertRaises(ValueError):
            attach_peft_lora(ToyModel(), "evo2", rank=0, alpha=8)
        with self.assertRaises(RuntimeError):
            attach_peft_lora(torch.nn.Linear(2, 2), "evo2", rank=2, alpha=4)


class TestTrainingArchiveValidation(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.archive = self.root / "train_v1_targeted.jsonl.gz"
        self.manifest_path = self.root / "manifest.json"
        self.rows = [
            {"id": f"row-{task}", "task": task}
            for task in ["L1", "L2", "L3", "L5", "L6"]
        ]

    def tearDown(self):
        self.tmp.cleanup()

    def write_archive(self, text=None):
        if text is None:
            text = "".join(json.dumps(row) + "\n" for row in self.rows)
        with gzip.open(self.archive, "wt", encoding="utf-8") as handle:
            handle.write(text)
        digest = hashlib.sha256(self.archive.read_bytes()).hexdigest()
        manifest = {
            "filename": self.archive.name,
            "size_bytes": self.archive.stat().st_size,
            "sha256": digest,
            "records": len(self.rows),
        }
        self.manifest_path.write_text(json.dumps(manifest))
        return manifest

    def test_valid_one_per_task_boundary(self):
        manifest = self.write_archive()
        rows, audit = read_verified_training_archive(self.archive, self.manifest_path)
        self.assertEqual(rows, self.rows)
        self.assertEqual(audit["records"], 5)
        self.assertEqual(audit["unique_record_ids"], 5)
        self.assertEqual(audit["sha256"], manifest["sha256"])
        self.assertEqual(set(audit["task_counts"].values()), {1})

    def test_empty_input_fails(self):
        self.write_archive("")
        with self.assertRaisesRegex(ValueError, "Training records"):
            read_verified_training_archive(self.archive, self.manifest_path)

    def test_malformed_json_fails_with_line(self):
        self.write_archive('{"id":"ok","task":"L1"}\nnot-json\n')
        with self.assertRaisesRegex(ValueError, "line 2"):
            read_verified_training_archive(self.archive, self.manifest_path)

    def test_duplicate_id_fails(self):
        duplicate = self.rows + [dict(self.rows[0])]
        self.write_archive("".join(json.dumps(row) + "\n" for row in duplicate))
        with self.assertRaisesRegex(ValueError, "Duplicate training id"):
            read_verified_training_archive(self.archive, self.manifest_path)

    def test_wrong_archive_name_size_and_checksum_fail(self):
        manifest = self.write_archive()
        other = self.root / "other.jsonl.gz"
        other.write_bytes(self.archive.read_bytes())
        with self.assertRaisesRegex(ValueError, "Required original archive"):
            read_verified_training_archive(other, self.manifest_path)
        manifest["size_bytes"] -= 1
        self.manifest_path.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "size"):
            read_verified_training_archive(self.archive, self.manifest_path)
        manifest["size_bytes"] += 1
        manifest["sha256"] = "0" * 64
        self.manifest_path.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            read_verified_training_archive(self.archive, self.manifest_path)


class TestEvo2ConfigCompatibility(unittest.TestCase):
    def test_dotdict_missing_to_dict_resolves_to_none_but_wrapper_is_callable(self):
        class DotDict(dict):
            __getattr__ = dict.get
            __setattr__ = dict.__setitem__

        class ToyEvo2(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.config = DotDict(hidden_size=32, tie_word_embeddings=False)

        model = ToyEvo2()
        self.assertIsNone(getattr(model.config, "to_dict"))
        original_values = dict(model.config)
        ensure_model_config_for_peft(model)
        self.assertEqual(model.config.to_dict(), original_values)
        self.assertEqual(model.config.hidden_size, 32)
        self.assertFalse(model.config.get("tie_word_embeddings"))
        self.assertIsInstance(model.config.to_dict(), dict)

    def test_explicit_none_config_becomes_safe_empty_mapping(self):
        class NullConfigModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.config = None

        model = NullConfigModel()
        ensure_model_config_for_peft(model)
        self.assertEqual(model.config.to_dict(), {})

    def test_te_linear_target_preserves_bf16_output_and_parameters(self):
        from vortex.model.layers import TELinear

        class Block(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.projections = TELinear(8, 6, bias=True)

        class ToyBackbone(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.blocks = torch.nn.ModuleList([Block()])

        model = ToyBackbone()
        old = model.blocks[0].projections
        x = torch.randn(2, 8, dtype=torch.bfloat16)
        with torch.no_grad():
            before = old(x)[0]
            weight = old.weight.detach().clone()
            bias = old.bias.detach().clone()
        before_type = type(old)
        prepare_model_for_peft(model, "evo2")
        new = model.blocks[0].projections
        self.assertNotIsInstance(new, TELinear)
        self.assertIsInstance(new, torch.nn.Linear)
        self.assertEqual(new.weight.dtype, torch.bfloat16)
        with torch.no_grad():
            after = new(x)
        self.assertTrue(torch.equal(after, before))
        self.assertTrue(torch.equal(new.weight, weight))
        self.assertTrue(torch.equal(new.bias, bias))
        self.assertNotEqual(type(new), before_type)

    def test_te_linear_non_target_is_untouched(self):
        from vortex.model.layers import TELinear

        class ToyBackbone(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.out_filter_dense = TELinear(8, 6, bias=False)

        model = ToyBackbone()
        old = model.out_filter_dense
        self.assertEqual(normalize_peft_target_modules(model, "evo2"), 0)
        self.assertIs(model.out_filter_dense, old)

    def test_raw_evo2_style_model_uses_generic_peft_and_roundtrips_adapter(self):
        class Block(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.projections = torch.nn.Linear(4, 4)

        class RawBackbone(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.config = None
                self.blocks = torch.nn.ModuleList([Block()])

            def forward(self, x):
                return self.blocks[0].projections(x)

        model = RawBackbone()
        base_state = copy.deepcopy(model.state_dict())
        self.assertFalse(hasattr(model, "prepare_inputs_for_generation"))
        wrapped = attach_peft_lora(model, "evo2", 2, 4)
        self.assertIs(type(wrapped), PeftModel)
        self.assertIsNone(wrapped.peft_config["default"].task_type)
        self.assertEqual(sum(p.numel() for p in wrapped.parameters() if p.requires_grad), 2 * (4 + 4))
        x = torch.randn(2, 4)
        with torch.no_grad():
            expected = wrapped.get_base_model()(x)
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "adapter"
            save_peft_adapter(wrapped, output)
            config = json.loads((output / "adapter_config.json").read_text())
            self.assertIsNone(config["task_type"])
            restored_model = RawBackbone()
            restored_model.load_state_dict(base_state)
            restored = attach_peft_lora(restored_model, "evo2", 2, 4, adapter_path=output)
            self.assertIs(type(restored), PeftModel)
            with torch.no_grad():
                actual = restored.get_base_model()(x)
            self.assertTrue(torch.equal(actual, expected))


if __name__ == "__main__":
    unittest.main()
