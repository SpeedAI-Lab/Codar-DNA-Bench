"""Single-H20 PEFT LoRA training loop for the frozen five-track objectives."""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import threading
import time
from pathlib import Path

import numpy as np
import torch

import train_evo2_v1_targeted_ddp as objective
from peft_modeling import (
    TARGET_MODULES,
    load_model_and_tokenizer,
    read_verified_training_archive,
    save_peft_adapter,
)
import peft

RELEASE = Path(__file__).resolve().parents[2]
MANIFEST = RELEASE / "data/train/TRAIN_SPLIT_MANIFEST.json"
TASKS = ["L1", "L2", "L3", "L5", "L6"]


def atomic_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def write_jsonl_atomic(path: Path, records: list[dict]) -> None:
    """Avoid append/seek operations unsupported by the H20 research filesystem."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def gpu_utilization() -> int | None:
    try:
        return int(torch.cuda.utilization(0))
    except (AttributeError, RuntimeError):
        return None


class GPUUtilizationMonitor:
    """Sample utilization during kernels instead of after optimizer completion."""

    def __init__(self):
        self.samples = []
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        while not self.stop_event.is_set():
            value = gpu_utilization()
            if value is not None:
                with self.lock:
                    self.samples.append((time.time(), value))
            self.stop_event.wait(1.0)

    def mean_since(self, started):
        with self.lock:
            values = [value for timestamp, value in self.samples if timestamp >= started]
        return round(sum(values) / len(values), 2) if values else None

    def close(self):
        self.stop_event.set()
        self.thread.join(timeout=3)


def parse_batch_override(text: str) -> dict[str, int]:
    value = dict(objective.MICRO_B)
    if text:
        override = json.loads(text)
        if not isinstance(override, dict) or set(override) - set(TASKS):
            raise ValueError(f"Batch override must be a JSON object over {TASKS}")
        for task, batch in override.items():
            if not isinstance(batch, int) or batch <= 0:
                raise ValueError(f"Invalid batch for {task}: {batch}")
            value[task] = batch
    return value


def save_checkpoint(
    out_dir: Path,
    peft_model,
    optimizer,
    step: int,
    args,
    rng,
    orders,
    pointers,
    logs,
) -> Path:
    destination = out_dir / f"checkpoint-step-{step:04d}"
    temporary = out_dir / f".checkpoint-step-{step:04d}.tmp"
    if destination.exists() or temporary.exists():
        raise FileExistsError(f"Checkpoint already exists: {destination}")
    save_peft_adapter(peft_model, temporary)
    state = {
        "step": step,
        "optimizer": optimizer.state_dict(),
        "python_rng": rng.getstate(),
        "numpy_rng": np.random.get_state(),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state(0),
        "orders": orders,
        "pointers": pointers,
        "logs": logs,
        "args": vars(args),
    }
    torch.save(state, temporary / "training_state.pt")
    temporary.rename(destination)
    return destination


def restore_checkpoint(path: Path, optimizer, rng, orders, pointers):
    state = torch.load(path / "training_state.pt", map_location="cpu", weights_only=False)
    optimizer.load_state_dict(state["optimizer"])
    rng.setstate(state["python_rng"])
    np.random.set_state(state["numpy_rng"])
    torch.set_rng_state(state["torch_rng"])
    torch.cuda.set_rng_state(state["cuda_rng"], 0)
    orders.clear()
    orders.update(state["orders"])
    pointers.clear()
    pointers.update(state["pointers"])
    return int(state["step"]), list(state["logs"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["evo2"], default="evo2")
    parser.add_argument("--train-jsonl", required=True, help="Training JSONL.GZ paired with its verified manifest")
    parser.add_argument("--data-manifest", default="", help="Manifest paired with the supplied training archive")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--ckpt-path", default="")
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--alpha", type=int, default=32)
    parser.add_argument("--lr", type=float, default=8e-5)
    parser.add_argument("--wd", type=float, default=0.02)
    parser.add_argument("--steps", type=int, default=70)
    parser.add_argument("--n-ckpt", type=int, default=32)
    parser.add_argument("--seed", type=int, default=20261241)
    parser.add_argument("--micro-batch-json", default="")
    parser.add_argument("--save-every", type=int, default=10)
    parser.add_argument("--resume-from", default="")
    parser.add_argument("--profile-only", action="store_true")
    parser.add_argument("--tasks", default=",".join(TASKS), help="Profile subset only")
    args = parser.parse_args()
    if args.steps <= 0:
        raise ValueError("steps must be positive")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        raise RuntimeError("This experiment requires CUDA_VISIBLE_DEVICES=0 (physical H20 GPU 0)")
    selected_tasks = args.tasks.split(",")
    if not args.profile_only and selected_tasks != TASKS:
        raise ValueError("Formal training must use all five tasks in the original order")
    if any(task not in TASKS for task in selected_tasks):
        raise ValueError(f"Unknown tasks: {selected_tasks}")

    out_dir = Path(args.out_dir).resolve()
    console_logs = {"train_console.log", "profile_console.log", "console.log"}
    if (
        out_dir.exists()
        and any(path.name not in console_logs for path in out_dir.iterdir())
        and not args.resume_from
    ):
        raise FileExistsError(f"Refusing to overwrite a non-empty run directory: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_defaults = {
        "evo2": Path(os.environ.get("CODAR_CKPT_DIR", "./checkpoints")) / "evo2_7b.pt",
    }
    ckpt_path = Path(args.ckpt_path).resolve() if args.ckpt_path else ckpt_defaults[args.model].resolve()
    data_manifest = Path(args.data_manifest).resolve() if args.data_manifest else MANIFEST
    if args.resume_from and not args.profile_only:
        resume_path = Path(args.resume_from).resolve()
    else:
        resume_path = None
    run_config = vars(args) | {
        "resolved_checkpoint": str(ckpt_path),
        "resolved_resume": str(resume_path) if resume_path else None,
        "peft_version": peft.__version__,
        "torch_version": torch.__version__,
        "target_modules": TARGET_MODULES[args.model],
        "physical_gpu": 0,
        "data_manifest": str(data_manifest),
    }
    if not resume_path:
        atomic_json(out_dir / "run_config.json", run_config)

    rows, data_audit = read_verified_training_archive(args.train_jsonl, data_manifest)
    print("[DATA] " + json.dumps(data_audit, sort_keys=True), flush=True)
    atomic_json(out_dir / "verified_training_data.json", data_audit)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda:0")
    started = time.time()
    peft_model, tokenizer = load_model_and_tokenizer(
        args.model, ckpt_path, args.rank, args.alpha, resume_path
    )
    base_model = peft_model.get_base_model()
    backbone = base_model
    wrapper_cls = objective.Evo2TargetedWrapper
    wrapper = wrapper_cls(backbone, n_ckpt_blocks=args.n_ckpt).to(device).train()
    trainable = [p for p in wrapper.parameters() if p.requires_grad]
    trainable_count = sum(p.numel() for p in trainable)
    if not trainable_count:
        raise RuntimeError("No trainable PEFT parameters in objective wrapper")
    print(
        f"[PEFT] model={args.model} revision=1.1_fix "
        f"rank={args.rank} alpha={args.alpha} trainable={trainable_count / 1e6:.3f}M "
        f"load_sec={time.time() - started:.1f}",
        flush=True,
    )

    buckets = objective.build_buckets(rows, tokenizer)
    bucket_counts = {task: len(bucket) for task, bucket in buckets.items()}
    if any(not buckets[task] for task in selected_tasks):
        raise ValueError(f"Empty processed buckets: {bucket_counts}")
    print(f"[DATA] processed_buckets={bucket_counts}", flush=True)

    micro_batch = parse_batch_override(args.micro_batch_json)
    atomic_json(out_dir / "micro_batch.json", micro_batch)
    optimizer = torch.optim.AdamW(
        trainable, lr=args.lr, betas=(0.9, 0.95), weight_decay=args.wd, fused=True
    )
    rng = random.Random(args.seed)
    pointers = {task: 0 for task in TASKS}
    orders = {task: list(range(len(buckets[task]))) for task in TASKS}
    for task in TASKS:
        rng.shuffle(orders[task])
    start_step = 0
    logs = []
    if resume_path:
        start_step, logs = restore_checkpoint(resume_path, optimizer, rng, orders, pointers)
        if start_step >= args.steps:
            raise ValueError(f"Resume step {start_step} >= requested final step {args.steps}")
        print(f"[RESUME] {resume_path} at step {start_step}", flush=True)

    weights_sum = sum(objective.TASK_W[task] for task in selected_tasks)
    warmup = max(6, args.steps // 8)
    train_started = time.time()
    torch.cuda.reset_peak_memory_stats(0)
    utilization_monitor = GPUUtilizationMonitor()
    log_path = out_dir / ("profile_log.jsonl" if args.profile_only else "train_log.jsonl")
    for step in range(start_step + 1, args.steps + 1):
        step_started = time.time()
        if step <= warmup:
            lr_multiplier = step / warmup
        else:
            progress = (step - warmup) / max(1, args.steps - warmup)
            lr_multiplier = 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * progress))
        for group in optimizer.param_groups:
            group["lr"] = args.lr * lr_multiplier
        optimizer.zero_grad(set_to_none=True)
        step_losses = {}
        step_tokens = 0
        task_metrics = {}
        for task in selected_tasks:
            task_started = time.time()
            batch_size = micro_batch[task]
            pool = buckets[task]
            if pointers[task] + batch_size > len(orders[task]):
                rng.shuffle(orders[task])
                pointers[task] = 0
            indices = orders[task][pointers[task]:pointers[task] + batch_size]
            pointers[task] += batch_size
            batch = objective.collate_task(task, [pool[i] for i in indices], device)
            tokens = int(batch["x_ids"].numel())
            step_tokens += tokens
            loss, _ = wrapper(task, batch)
            (loss * (objective.TASK_W[task] / weights_sum)).backward()
            elapsed = time.time() - task_started
            step_losses[task] = round(float(loss.detach().item()), 6)
            task_metrics[task] = {
                "micro_batch": batch_size,
                "tokens": tokens,
                "seconds": round(elapsed, 3),
                "ktokens_per_second": round(tokens / elapsed / 1000, 3),
            }
        gradient_norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        if not torch.isfinite(gradient_norm):
            raise FloatingPointError(f"Non-finite gradient norm at step {step}: {gradient_norm}")
        optimizer.step()
        elapsed = time.time() - step_started
        record = {
            "step": step,
            "mean_loss": round(sum(step_losses.values()) / len(step_losses), 6),
            "by_task": step_losses,
            "task_metrics": task_metrics,
            "lr": args.lr * lr_multiplier,
            "gradient_norm": float(gradient_norm),
            "seconds": round(elapsed, 3),
            "model_tokens": step_tokens,
            "ktokens_per_second": round(step_tokens / elapsed / 1000, 3),
            "gpu_utilization_percent": utilization_monitor.mean_since(step_started),
            "peak_allocated_gb": round(torch.cuda.max_memory_allocated(0) / 1e9, 3),
            "peak_reserved_gb": round(torch.cuda.max_memory_reserved(0) / 1e9, 3),
        }
        logs.append(record)
        write_jsonl_atomic(log_path, logs)
        print("[STEP] " + json.dumps(record, sort_keys=True), flush=True)
        if not args.profile_only and (
            step % args.save_every == 0 or step in {30, 50, 60, 70}
        ) and step < args.steps:
            path = save_checkpoint(
                out_dir, peft_model, optimizer, step, args, rng, orders, pointers, logs
            )
            print(f"[CHECKPOINT] {path}", flush=True)

    utilization_monitor.close()
    summary = {
        "status": "PROFILE_COMPLETE" if args.profile_only else "TRAIN_COMPLETE",
        "model": args.model,
        "implementation": "PEFT",
        "peft_version": peft.__version__,
        "torch_version": torch.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "physical_gpu": 0,
        "rank": args.rank,
        "alpha": args.alpha,
        "trainable_parameters": trainable_count,
        "trainable_parameters_millions": round(trainable_count / 1e6, 6),
        "target_modules": TARGET_MODULES[args.model],
        "steps_requested": args.steps,
        "steps_completed": len(logs),
        "resume_step": start_step,
        "gradient_checkpoint_blocks": args.n_ckpt,
        "micro_batch_by_task": micro_batch,
        "task_weights": {task: objective.TASK_W[task] for task in selected_tasks},
        "training_data": data_audit,
        "elapsed_seconds": round(time.time() - train_started, 3),
        "peak_allocated_gb": round(torch.cuda.max_memory_allocated(0) / 1e9, 3),
        "peak_reserved_gb": round(torch.cuda.max_memory_reserved(0) / 1e9, 3),
        "final_train_mean_loss": logs[-1]["mean_loss"],
        "final_train_by_task": logs[-1]["by_task"],
        "mean_ktokens_per_second": round(
            sum(r["ktokens_per_second"] for r in logs) / len(logs), 3
        ),
        "mean_gpu_utilization_percent": round(
            sum(r["gpu_utilization_percent"] for r in logs if r["gpu_utilization_percent"] is not None)
            / max(1, sum(r["gpu_utilization_percent"] is not None for r in logs)), 2
        ),
        "logs": logs,
    }
    if not args.profile_only:
        save_peft_adapter(peft_model, out_dir / "adapter_final")
        summary["adapter_final"] = str((out_dir / "adapter_final").resolve())
    atomic_json(out_dir / ("profile_summary.json" if args.profile_only else "train_summary.json"), summary)
    print("[SUMMARY] " + json.dumps({k: v for k, v in summary.items() if k != "logs"}, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
