#!/usr/bin/env python3
"""Evaluate the three remaining fixed-decoder DNA models on frozen T5 varflank items."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

MODELS = {
    "genos_1_2b": {"repo": "BGI-HangzhouAI/Genos-1.2B", "kmer": 1, "max_ctx": 1048576},
    "generator_euk_3b": {"repo": "GenerTeam/GENERator-eukaryote-3b-base", "kmer": 6, "max_ctx": 16384},
    "genos_10b": {"repo": "BGI-HangzhouAI/Genos-10B", "kmer": 1, "max_ctx": 8192},
}
FIXED = {"l6_sm_thr": 0.65, "l6_snap_thr": 0.72}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_fa(path: Path) -> dict[str, str]:
    out, key, buf = {}, None, []
    for line in path.read_text().splitlines():
        if line.startswith(">"):
            if key:
                out[key] = "".join(buf)
            key, buf = line[1:].strip(), []
        else:
            buf.append(line.strip())
    if key:
        out[key] = "".join(buf)
    return out


def decode_t5(items, win_lps, motif_scores, C, canon):
    """Exact T5 fixed-decoder logic from the archived unified DNA-model evaluator."""
    spans, meta = [], []
    for idx, (it, seq, lp) in enumerate(zip(items, win_lps["seqs"], win_lps["lps"])):
        assert len(lp) == len(seq) - 1
        nll = -lp
        sm = np.convolve(nll, np.ones(21) / 21.0, mode="same")
        low = sm < float(C["l6_sm_thr"])
        best_run, i = (0, 1500, 1650), 0
        while i < len(low):
            if low[i]:
                st = i
                while i < len(low):
                    if low[i]:
                        i += 1
                    else:
                        j = i
                        while j < len(low) and not low[j] and j - i <= 24:
                            j += 1
                        if j < len(low) and low[j]:
                            i = j
                        else:
                            break
                if i - st > best_run[0]:
                    best_run = (i - st, st, i)
            else:
                i += 1
        _, st, en = best_run
        sm5 = np.convolve(nll, np.ones(5) / 5.0, mode="same")
        lo_s, hi_s = max(0, st - 25), min(len(nll), st + 25)
        bs = np.where(sm5[lo_s:hi_s] < float(C["l6_snap_thr"]))[0]
        if len(bs):
            st = lo_s + int(bs[0])
        lo_e, hi_e = max(0, en - 25), min(len(nll), en + 25)
        be = np.where(sm5[lo_e:hi_e] < float(C["l6_snap_thr"]))[0]
        if len(be):
            en = lo_e + int(be[-1]) + 1
        spans.append((st, en, nll))
        arr_slice = seq[st:min(en, st + 240)]
        if len(arr_slice) < 120:
            base_rep = seq[st:en] if en > st else seq[1500:1620]
            arr_slice = (base_rep * (120 // max(1, len(base_rep)) + 1))[:120]
        arr_slice = arr_slice[:120]
        for ci, motif in enumerate(it["payload"]["t6"]["candidate_motifs"]):
            pref = (motif * (120 // len(motif) + 1))[:120]
            meta.append((idx, ci, pref, arr_slice))
    assert len(meta) == len(motif_scores)
    by_item = defaultdict(list)
    for (idx, ci, _, alen), score in zip(meta, motif_scores):
        by_item[idx].append((float(score), ci))
    output = []
    for idx, (it, seq, lp) in enumerate(zip(items, win_lps["seqs"], win_lps["lps"])):
        st, en, nll = spans[idx]
        cands = it["payload"]["t6"]["candidate_motifs"]
        best_ci = max(by_item[idx], key=lambda x: x[0])[1]
        motif = cands[best_ci]
        inner = nll[st + 10:max(st + 11, en - 10)]
        if len(inner) > 20:
            sp_idx = np.where(inner > 1.7)[0]
            n_sp, last_p = 0, -999
            for sp in sp_idx:
                if int(sp) - last_p >= max(4, len(motif)):
                    n_sp += 1
                    last_p = int(sp)
            if n_sp <= 1:
                comp, n_int = "pure", 0
            elif n_sp <= 7:
                comp, n_int = "interrupted", n_sp
            else:
                comp, n_int = "compound", 1
        else:
            comp, n_int = "pure", 0
        count = max(1, int(round((en - st) / len(motif))))
        output.append({
            "item_id": it["item_id"],
            "t6": {
                "motif_idx": best_ci, "canonical_motif": canon(motif),
                "composition": comp, "n_interruptions": n_int,
                "array_span": [int(st), int(en)], "copy_number": count,
            },
        })
    return output


class Scorer:
    def __init__(self, slug: str, model_dir: Path):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.slug = slug
        self.kmer = MODELS[slug]["kmer"]
        self.max_ctx = MODELS[slug]["max_ctx"]
        print(f"[load] {slug} from {model_dir}", flush=True)
        try:
            self.model = AutoModelForCausalLM.from_pretrained(
                str(model_dir), torch_dtype=torch.bfloat16, attn_implementation="flash_attention_2",
            ).to("cuda:0").eval()
            print(f"[load] {slug}: flash_attention_2", flush=True)
        except Exception as exc:
            print(f"[load] {slug}: flash_attention_2 unavailable ({exc}); using sdpa", flush=True)
            self.model = AutoModelForCausalLM.from_pretrained(
                str(model_dir), torch_dtype=torch.bfloat16, attn_implementation="sdpa",
            ).to("cuda:0").eval()
        if hasattr(self.model, "config"):
            self.model.config.use_cache = False
        if self.kmer == 6:
            vocab = {line.strip(): i for i, line in enumerate((model_dir / "vocab.txt").read_text().splitlines()) if line.strip()}
            assert len(vocab) == 4128 and vocab["<s>"] == 1 and vocab["AAAAAA"] == 32
            self.vocab, self.bos, self.unk = vocab, 1, 0
        else:
            self.tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
            ids = self.tok.encode("ACGTACGT", add_special_tokens=False)
            assert len(ids) == 8, ids
            self.lut = np.full(256, self.tok.encode("N", add_special_tokens=False)[0], dtype=np.int64)
            for ch in "ACGTNacgtn":
                tid = self.tok.encode(ch, add_special_tokens=False)
                if len(tid) == 1:
                    self.lut[ord(ch)] = tid[0]
        print(f"[load] ready {slug}; cuda_allocated_gb={torch.cuda.memory_allocated()/1e9:.2f}", flush=True)

    @property
    def torch_mod(self):
        return self.torch

    def _encode(self, seqs):
        if self.kmer == 1:
            arr = np.stack([self.lut[np.frombuffer(s.upper().encode("ascii"), dtype=np.uint8)] for s in seqs])
            return self.torch.from_numpy(arr).to("cuda:0", dtype=self.torch.long)
        rows = []
        for s in seqs:
            s = s.upper()
            if len(s) % 6:
                s += "A" * (6 - len(s) % 6)
            rows.append([self.bos] + [self.vocab.get(s[i:i + 6], self.unk) for i in range(0, len(s), 6)])
        return self.torch.tensor(rows, dtype=self.torch.long, device="cuda:0")

    def batch_logprobs(self, seqs):
        torch = self.torch
        L = len(seqs[0])
        assert L <= self.max_ctx, (L, self.max_ctx)
        max_b = max(1, min(32, 65536 // max(1, L if self.kmer == 1 else 1 + (L + 5) // 6)))
        results = []
        with torch.inference_mode():
            for start in range(0, len(seqs), max_b):
                chunk = seqs[start:start + max_b]
                x = self._encode(chunk)
                logits = self.model(input_ids=x, use_cache=False).logits
                lp = torch.log_softmax(logits[:, :-1, :].float(), dim=-1)
                got = lp.gather(-1, x[:, 1:].unsqueeze(-1)).squeeze(-1).cpu().numpy().astype(np.float32)
                for row, seq in zip(got, chunk):
                    if self.kmer == 1:
                        results.append(row[:len(seq) - 1])
                    else:
                        results.append(np.repeat(row / 6.0, 6)[1:len(seq)].astype(np.float32))
                del x, logits, lp, got
        return results

    def bucketed(self, seqs, step=256):
        if self.kmer == 6:
            step = 252
        buckets = defaultdict(list)
        for i, seq in enumerate(seqs):
            L = len(seq)
            pL = ((L + step - 1) // step) * step
            assert pL <= self.max_ctx, (pL, self.max_ctx)
            buckets[pL].append((i, seq, L))
        out = [None] * len(seqs)
        for pL, group in sorted(buckets.items()):
            padded = [s + "A" * (pL - L) for _, s, L in group]
            lps = self.batch_logprobs(padded)
            for (i, _, L), lp in zip(group, lps):
                out[i] = lp[:L - 1]
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=MODELS)
    ap.add_argument("--model-dir", required=True, type=Path)
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--smoke", type=int, default=0, help="Only a smoke run; never publish its scores")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    import torch
    from transformers import AutoConfig
    import transformers
    input_dir = args.input
    sys.path.insert(0, str(input_dir))
    import score_v1_hard as S
    items = S.load_jsonl(input_dir / "items.jsonl")
    answers = {r["item_id"]: r for r in S.load_jsonl(input_dir / "answers.jsonl")}
    seq_map = load_fa(input_dir / "seqs.fa")
    if args.smoke:
        items = items[:args.smoke]
    assert len(items) == (args.smoke or 75)
    seqs = [seq_map[it["seq_id"]] for it in items]
    t0 = time.time()
    sc = Scorer(args.model, args.model_dir)
    lps = sc.bucketed(seqs)
    print(f"[score] windows {len(items)} in {time.time()-t0:.1f}s", flush=True)
    motifs, motif_meta = [], []
    for it, seq, lp in zip(items, seqs, lps):
        nll = -lp
        sm = np.convolve(nll, np.ones(21) / 21.0, mode="same")
        low = sm < FIXED["l6_sm_thr"]
        # Re-run span detection only to form the same motif-scoring windows.
        dummy = decode_t5([it], {"seqs": [seq], "lps": [lp]}, [0.0] * len(it["payload"]["t6"]["candidate_motifs"]), FIXED, S.canon_motif)[0]["t6"]
        st, en = dummy["array_span"]
        arr = seq[st:min(en, st + 240)]
        if len(arr) < 120:
            base = seq[st:en] if en > st else seq[1500:1620]
            arr = (base * (120 // max(1, len(base)) + 1))[:120]
        arr = arr[:120]
        for motif in it["payload"]["t6"]["candidate_motifs"]:
            pref = (motif * (120 // len(motif) + 1))[:120]
            motifs.append(pref + arr)
            motif_meta.append(len(arr))
    motif_lps = sc.bucketed(motifs)
    motif_scores = [float(lp[119:119 + alen].mean()) for lp, alen in zip(motif_lps, motif_meta)]
    preds = decode_t5(items, {"seqs": seqs, "lps": lps}, motif_scores, FIXED, S.canon_motif)
    details = []
    for it, pred in zip(items, preds):
        truth = answers[it["item_id"]]["truth"]["t6"]
        details.append(S.score_l6_item(truth, pred["t6"], it["payload"]["t6"]["candidate_motifs"], bool(answers[it["item_id"]].get("meta", {}).get("is_held_out_motif"))))
    if args.smoke:
        (args.out / "smoke.json").write_text(json.dumps({"n": len(items), "predictions": preds, "details": details}, indent=2) + "\n")
        print("SMOKE_ONLY", flush=True)
        return
    with (args.out / "predictions.jsonl").open("w") as f:
        for row in preds:
            f.write(json.dumps(row, sort_keys=True) + "\n")
    atomic = {
        "canonical_motif_acc": round(float(np.mean([d["motif_ok"] for d in details])), 6),
        "composition_acc": round(float(np.mean([d["comp_score"] for d in details])), 6),
        "boundary_1motif_acc": round(float(np.mean([d["boundary_1m"] for d in details])), 6),
        "boundary_iou_f1": round(float(np.mean([d["boundary_iou"] for d in details])), 6),
        "count_dual_track": round(float(np.mean([d["count_dual"] for d in details])), 6),
    }
    t5 = round(25.0 * sum(atomic[k] for k in ["canonical_motif_acc", "composition_acc", "boundary_1motif_acc", "count_dual_track"]), 2)
    base = json.loads((input_dir / f"{args.model}_base_score.json").read_text())["aggregation_schemes_percent"]["equal_mean"]
    other4 = sum(base[k] for k in ["L1", "L2", "L3", "L5"])
    result = {
        "model": args.model, "n": 75, "decoder": "fixed", "T5_variable_flank": t5,
        "All5_variable_flank": round((other4 + t5) / 5, 2),
        "fixed_base_tracks": {k: base[k] for k in ["L1", "L2", "L3", "L5", "L6", "main_total"]},
        "atomic": atomic, "decoder_parameters": FIXED, "elapsed_sec": round(time.time() - t0, 1),
        "provenance": {
            "repo": MODELS[args.model]["repo"], "model_dir": str(args.model_dir),
            "input_items_sha256": sha(input_dir / "items.jsonl"),
            "input_seqs_sha256": sha(input_dir / "seqs.fa"),
            "predictions_sha256": sha(args.out / "predictions.jsonl"),
            "torch": torch.__version__, "transformers": transformers.__version__, "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0), "peak_allocated_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3),
        },
    }
    (args.out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
