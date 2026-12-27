"""PEFT-only LoRA loading and verified Codar-DNA-Bench training-data I/O."""
from __future__ import annotations

import gzip
import hashlib
import importlib
import inspect
import json
import sys
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model

TARGET_MODULES = {"evo2": ["projections", "Wqkv", "out_proj", "l1", "l2", "l3"]}


def ensure_flash_attention_fp32_position_compatibility() -> None:
    """Restore the pre-2.8 attribute; Flash-Attention 2.8+ always uses FP32 positions."""
    from flash_attn.layers.rotary import RotaryEmbedding

    if "pos_idx_in_fp32" in inspect.signature(RotaryEmbedding.__init__).parameters:
        return
    if getattr(RotaryEmbedding.__init__, "_codar_fp32_position_compat", False):
        return
    original_init = RotaryEmbedding.__init__

    def compatible_init(self, *args, pos_idx_in_fp32=True, **kwargs):
        if not pos_idx_in_fp32:
            raise ValueError("Flash-Attention 2.8+ always uses FP32 position indices")
        original_init(self, *args, **kwargs)
        self.pos_idx_in_fp32 = True

    compatible_init._codar_fp32_position_compat = True
    RotaryEmbedding.__init__ = compatible_init


def release_inference_tensors(model: torch.nn.Module) -> None:
    """Materialize tensors created under inference_mode before Evo 2 training."""
    with torch.no_grad():
        for parameter in model.parameters():
            if parameter.is_inference():
                parameter.data = parameter.data.clone()
        for module in model.modules():
            if hasattr(module, "inference_mode"):
                module.inference_mode = False
            for key, value in list(module._buffers.items()):
                if value is not None and value.is_inference():
                    module._buffers[key] = value.clone()


def targeted_module_names(model: torch.nn.Module, family: str) -> list[str]:
    suffixes = tuple("." + name for name in TARGET_MODULES[family])
    return [
        name for name, module in model.named_modules()
        if name.endswith(suffixes)
        and isinstance(module, torch.nn.Linear)
        and module.weight.ndim == 2
    ]


def attach_peft_lora(
    model: torch.nn.Module,
    family: str,
    rank: int,
    alpha: int,
    adapter_path: str | Path | None = None,
) -> PeftModel:
    """Attach or restore PEFT LoRA without any hand-written LoRA layers."""
    if family not in TARGET_MODULES:
        raise ValueError(f"Unknown model family: {family}")
    if rank <= 0 or alpha <= 0:
        raise ValueError("LoRA rank and alpha must be positive")
    prepare_model_for_peft(model, family)
    selected = targeted_module_names(model, family)
    if not selected:
        raise RuntimeError(f"No PEFT target Linear modules found for {family}")
    if adapter_path:
        peft_model = PeftModel.from_pretrained(
            model, str(adapter_path), is_trainable=True
        )
    else:
        config = LoraConfig(
            r=rank,
            lora_alpha=alpha,
            lora_dropout=0.0,
            bias="none",
            # Evo 2's raw StripedHyena backbone is not a Transformers generation model.
            # A task-specific PeftModel would demand prepare_inputs_for_generation,
            # which this direct forward/loss experiment never calls. PEFT's documented
            # generic PeftModel path works for any nn.Module when task_type is None.
            task_type=None,
            target_modules=TARGET_MODULES[family],
            inference_mode=False,
        )
        peft_model = get_peft_model(model, config)
    trainable = [p for p in peft_model.parameters() if p.requires_grad]
    if not trainable:
        raise RuntimeError("PEFT attached but no trainable adapter parameters exist")
    expected = 2 * len(selected)
    actual = sum(
        ".lora_A." in name or ".lora_B." in name
        for name, _ in peft_model.named_parameters()
    )
    if actual != expected:
        raise RuntimeError(
            f"PEFT target mismatch for {family}: {actual} adapters, expected {expected}"
        )
    frozen_violations = [
        name for name, p in peft_model.named_parameters()
        if "lora_" not in name and p.requires_grad
    ]
    if frozen_violations:
        raise RuntimeError(f"Backbone is not frozen: {frozen_violations[:5]}")
    return peft_model


class PEFTModelConfig(dict):
    """Dict-compatible config whose to_dict is callable for PEFT inspection.

    Evo 2's dotdict implements __getattr__ as dict.get, so an absent "to_dict"
    attribute resolves to None rather than raising AttributeError. PEFT then
    calls that None while inserting adapters. This shallow copy preserves all
    backbone configuration values while providing the normal mapping protocol.
    """

    __getattr__ = dict.get
    __setattr__ = dict.__setitem__

    def to_dict(self):
        return dict(self)


def ensure_model_config_for_peft(model: torch.nn.Module) -> None:
    """Preserve Evo 2 configuration semantics while exposing a safe to_dict."""
    config = getattr(model, "config", None)
    if config is None:
        model.config = PEFTModelConfig()
    elif isinstance(config, dict) and not callable(getattr(config, "to_dict", None)):
        model.config = PEFTModelConfig(config)


def normalize_peft_target_modules(model: torch.nn.Module, family: str) -> int:
    """Use standard Linear layers for Evo 2 TELinear PEFT targets without changing math.

    Vortex's no-Transformer-Engine fallback stores plain BF16 weight and bias and
    computes F.linear. Its forward returns (tensor, None), which the block already
    accepts as well as a tensor. Keep all parameter values and replace only target
    modules that PEFT 0.22 otherwise rejects as an unsupported custom class.
    """
    if family != "evo2":
        return 0
    try:
        from vortex.model.layers import TELinear
    except ImportError:
        return 0
    suffixes = tuple("." + name for name in TARGET_MODULES[family])
    replacements = []
    for name, module in list(model.named_modules()):
        if not isinstance(module, TELinear) or not name.endswith(suffixes):
            continue
        weight = module.weight
        if getattr(module, "use_fp8_input_projections", False):
            raise RuntimeError(f"FP8 TELinear is outside this BF16 PEFT protocol: {name}")
        parent_name, _, child_name = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        linear = torch.nn.Linear(
            module.in_features,
            module.out_features,
            bias=getattr(module, "bias", None) is not None,
            dtype=weight.dtype,
            device=weight.device,
        )
        with torch.no_grad():
            linear.weight.copy_(weight)
            if linear.bias is not None:
                linear.bias.copy_(module.bias)
        replacements.append((parent, child_name, name, linear))
    for parent, child_name, name, linear in replacements:
        setattr(parent, child_name, linear)
    return len(replacements)


def prepare_model_for_peft(model: torch.nn.Module, family: str) -> None:
    ensure_model_config_for_peft(model)
    normalize_peft_target_modules(model, family)


def load_model_and_tokenizer(
    family: str,
    ckpt_path: str | Path,
    rank: int,
    alpha: int,
    adapter_path: str | Path | None = None,
) -> tuple[PeftModel, object]:
    """Return PEFT-wrapped base model and the exact family tokenizer."""
    if family == "evo2":
        if not Path(ckpt_path).is_file():
            raise FileNotFoundError(f"Evo 2 checkpoint not found: {ckpt_path}")
        from evo2 import Evo2

        evo = Evo2("evo2_7b", local_path=str(ckpt_path), use_kernels=False)
        model = evo.model
        tokenizer = evo.tokenizer
        ensure_model_config_for_peft(model)
        release_inference_tensors(model)
    else:
        raise ValueError(f"Unknown model family: {family}")
    peft_model = attach_peft_lora(model, family, rank, alpha, adapter_path)
    return peft_model, tokenizer


def read_verified_training_archive(
    archive: str | Path,
    manifest_path: str | Path,
) -> tuple[list[dict], dict]:
    """Validate compressed bytes, record count, IDs, and task coverage before use."""
    archive = Path(archive)
    manifest_path = Path(manifest_path)
    manifest = json.loads(manifest_path.read_text())
    if archive.suffix != ".gz" or archive.name != manifest["filename"]:
        raise ValueError(
            f"Required original archive {manifest['filename']}, got {archive.name}"
        )
    size = archive.stat().st_size
    if size != manifest["size_bytes"]:
        raise ValueError(f"Training archive size {size} != {manifest['size_bytes']}")
    digest = hashlib.sha256()
    with archive.open("rb") as handle:
        while block := handle.read(8 * 1024 * 1024):
            digest.update(block)
    if digest.hexdigest() != manifest["sha256"]:
        raise ValueError("Training archive SHA-256 does not match the frozen manifest")
    rows = []
    ids = set()
    with gzip.open(archive, "rt", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Malformed JSON on training line {line_number}") from exc
            if not isinstance(row, dict) or not isinstance(row.get("id"), str):
                raise ValueError(f"Missing string id on training line {line_number}")
            if row["id"] in ids:
                raise ValueError(f"Duplicate training id: {row['id']}")
            if row.get("task") not in {"L1", "L2", "L3", "L5", "L6"}:
                raise ValueError(f"Unknown task on training line {line_number}")
            ids.add(row["id"])
            rows.append(row)
    if len(rows) != manifest["records"]:
        raise ValueError(f"Training records {len(rows)} != {manifest['records']}")
    counts = {task: sum(row["task"] == task for row in rows) for task in ["L1", "L2", "L3", "L5", "L6"]}
    if not all(counts.values()):
        raise ValueError(f"Training archive has empty task buckets: {counts}")
    audit = {
        "filename": archive.name,
        "bytes": size,
        "sha256": digest.hexdigest(),
        "records": len(rows),
        "unique_record_ids": len(ids),
        "task_counts": counts,
        "manifest": str(manifest_path.resolve()),
    }
    return rows, audit


def save_peft_adapter(model: PeftModel, output_dir: str | Path) -> None:
    """Write only standard PEFT config and adapter weights."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    model.save_pretrained(output_dir, safe_serialization=True)
    for required in ["adapter_config.json", "adapter_model.safetensors"]:
        if not (output_dir / required).is_file():
            raise RuntimeError(f"PEFT save did not produce {output_dir / required}")
    config = json.loads((output_dir / "adapter_config.json").read_text())
    if config.get("peft_type") != "LORA":
        raise ValueError(f"Unexpected PEFT config in {output_dir}")
