#!/usr/bin/env python3
"""
Phase 4-6 B2 Single-GPU Remediation & Diagnostic Suite (GPU 2 ONLY).
Writes strictly to Codar-DNA-Bench-v1-public/results/audit_b2/ — NEVER modifies frozen v1.0 files!
Stages:
  1. Evo 2 7B Base: exact 75-item v1.0 T5 flank NLL + threshold sweep + T5 Random-Flank Challenge Set (Base & Calib).
  2. LoRA Seed 2 (r=16, alpha=32): 11-param train-only calibration + full 555-item calibrated evaluation.
  3. LoRA Seed 3 (r=16, alpha=32): 11-param train-only calibration + full 555-item calibrated evaluation.
  4. LoRA Seed 1 Train-Calib: T5 Random-Flank Challenge Set evaluation.
  5. Evo 2 40B Base (single-GPU FP8): 11-param train-only calibration + full 555-item calibrated evaluation + T5 Random-Flank eval.
"""
from __future__ import annotations

import gc
import io
import json
import math
import os
import pkgutil
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from sklearn.linear_model import LogisticRegression

ROOT = Path('/cloud/cloud-s3fs/research/yangzx/dna_llm')
REPO = Path('/cloud/cloud-s3fs/research/yangzx/Codar-DNA-Bench-v1-public')
EXP = ROOT / 'experiments/codar-dna-bench-v1-hard'
BENCH = ROOT / 'benchmarks/Codar-DNA-Bench-v1-hard'
OUT = REPO / 'results/audit_b2'
OUT.mkdir(parents=True, exist_ok=True)

os.environ.setdefault('TMPDIR', str(ROOT / 'runtime/tmp'))
os.environ.setdefault('TORCH_EXTENSIONS_DIR', str(ROOT / 'runtime/cache/cuda'))
os.environ.setdefault('TRITON_CACHE_DIR', str(ROOT / 'runtime/cache/triton'))
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

sys.path.insert(0, str(EXP / 'harness'))
sys.path.insert(0, str(ROOT / 'experiments/codar-dna-bench-v2/build'))
sys.path.insert(0, str(BENCH))
import eval_evo2_v1_hard as E
import train_calib_base_v1 as TC
import score_v1_hard as S
import v2lib as V

CKPT_40B = str(ROOT / 'runtime/checkpoints/evo2_40b/d529aa57c30771814217ad89baaeaf6e2315c7d7/evo2_40b.pt')
TRAIN_JSONL = EXP / 'train/train_v1_targeted.jsonl'
VF_DIR = REPO / 'data/challenge/t5_varflank'


def load_fa(p: Path) -> dict[str, str]:
    out, cur, buf = {}, None, []
    for line in p.read_text().splitlines():
        if line.startswith('>'):
            if cur: out[cur] = ''.join(buf).upper()
            cur, buf = line[1:].strip().split()[0], []
        elif line.strip():
            buf.append(line.strip())
    if cur: out[cur] = ''.join(buf).upper()
    return out


def eval_t5_nll_and_varflank(sc, items, ans_map, seqs, sm_thr: float, snap_thr: float, fallback_mode: str = 'orig1500') -> dict:
    """Evaluate a BatchedEvo2-compatible scorer on 75 T5 items (either v1.0 or var-flank challenge)."""
    win_seqs = [seqs[it['seq_id']] for it in items]
    win_lps = sc.batch_logprobs_bucketed(win_seqs, step=256)
    spans_l6, motif_fwd, motif_meta = [], [], []
    n_fallback_triggered = 0
    for idx_m, (it, wseq, lp) in enumerate(zip(items, win_seqs, win_lps)):
        nll = -lp
        sm = np.convolve(nll, np.ones(21) / 21.0, mode='same')
        low = sm < float(sm_thr)
        if fallback_mode == 'orig1500':
            best_run = (0, 1500, 1650)
        else:
            mid = len(wseq) // 2
            best_run = (0, max(0, mid - 75), min(len(wseq), mid + 75))
        i = 0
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
        if best_run[0] == 0:
            n_fallback_triggered += 1
        _, st, en = best_run
        sm5 = np.convolve(nll, np.ones(5) / 5.0, mode='same')
        lo_s, hi_s = max(0, st - 25), min(len(nll), st + 25)
        bs = np.where(sm5[lo_s:hi_s] < float(snap_thr))[0]
        if len(bs): st = lo_s + int(bs[0])
        lo_e, hi_e = max(0, en - 25), min(len(nll), en + 25)
        be = np.where(sm5[lo_e:hi_e] < float(snap_thr))[0]
        if len(be): en = lo_e + int(be[-1]) + 1
        spans_l6.append((st, en, nll))
        arr_slice = wseq[st:min(en, st + 240)]
        if len(arr_slice) < 120:
            if en > st:
                arr_slice = (wseq[st:en] * 4)[:120]
            else:
                mid = len(wseq) // 2
                arr_slice = wseq[1500:1620] if fallback_mode == 'orig1500' else wseq[mid - 60:mid + 60]
        arr_slice = arr_slice[:120]
        for ci, m in enumerate(it['payload']['t6']['candidate_motifs']):
            pref = (m * (120 // len(m) + 1))[:120]
            motif_fwd.append(pref + arr_slice)
            motif_meta.append((idx_m, ci, 120, len(arr_slice)))
    m_lps = sc.batch_logprobs_equal_len(motif_fwd)
    scores_by_item = defaultdict(list)
    for (idx_m, ci, plen, alen), mlp in zip(motif_meta, m_lps):
        scores_by_item[idx_m].append((float(mlp[plen - 1:plen - 1 + alen].mean()), ci))
    rows = []
    for idx_m, it in enumerate(items):
        st, en, nll = spans_l6[idx_m]
        cands = it['payload']['t6']['candidate_motifs']
        best_ci = max(scores_by_item[idx_m], key=lambda x: x[0])[1]
        m = cands[best_ci]
        cm = S.canon_motif(m)
        inner = nll[st + 10:max(st + 11, en - 10)]
        if len(inner) > 20:
            sp_idx = np.where(inner > 1.7)[0]
            n_sp, last_p = 0, -999
            for sp in sp_idx:
                if sp - last_p >= 12:
                    n_sp += 1; last_p = sp
            if n_sp == 0: comp, n_int = 'pure', 0
            elif n_sp <= 6: comp, n_int = 'interrupted', n_sp
            else: comp, n_int = 'compound', 1
        else:
            comp, n_int = 'pure', 0
        cnt = max(1, int(round((en - st) / len(m))))
        pr = {'motif_idx': best_ci, 'canonical_motif': cm, 'composition': comp,
              'n_interruptions': n_int, 'array_span': [int(st), int(en)], 'copy_number': cnt}
        tr = ans_map[it['item_id']]['truth']['t6']
        ho = bool(ans_map[it['item_id']]['meta'].get('held_out_motif'))
        rows.append(S.score_l6_item(tr, pr, cands, ho))
    mn = lambda xs: sum(xs) / len(xs) if xs else 0.0
    m_acc = mn([r['motif_ok'] for r in rows])
    ho_acc = mn([r['motif_ok'] for r in rows if r['heldout']])
    c_acc = mn([r['comp_score'] for r in rows])
    b1m = mn([r['boundary_1m'] for r in rows])
    biou = mn([r['boundary_iou'] for r in rows])
    cnt = mn([r['count_dual'] for r in rows])
    return {
        'n': len(rows), 'fallback_triggered': n_fallback_triggered,
        'sm_thr': sm_thr, 'snap_thr': snap_thr, 'fallback_mode': fallback_mode,
        'T5_Equal': round(100.0 * mn([m_acc, c_acc, b1m, cnt]), 2),
        'canonical_motif_acc': round(m_acc, 4), 'heldout_7motifs_acc': round(ho_acc, 4),
        'composition_acc': round(c_acc, 4), 'boundary_1motif_acc': round(b1m, 4),
        'boundary_iou_f1': round(biou, 4), 'count_dual_track': round(cnt, 4),
    }


def stage1_7b_flank_and_varflank():
    out_flank = OUT / 'evo2_7b_t5_75item_flank_nll.json'
    out_vf = OUT / 't5_varflank_evo2_7b.json'
    if out_flank.exists() and out_vf.exists():
        print('[Stage 1] Already complete, skipping.', flush=True)
        return
    t0 = time.time()
    print('=== [Stage 1] Evo 2 7B Base: 75-item T5 Flank NLL + T5 Random-Flank Challenge ===', flush=True)
    sc = E.BatchedEvo2(lora_path='')

    # 1a. Exact 75-item v1.0 T5 flank NLL matching run_gpu0_40b_part2.py verbatim!
    items_v1 = [it for it in S.load_jsonl(BENCH / 'dataset/items.jsonl') if it['level'] == 6]
    ans_v1 = {r['item_id']: r for r in S.load_jsonl(BENCH / 'private/answers.jsonl')}
    seqs_v1 = load_fa(BENCH / 'dataset/seqs.fa')
    win_seqs = [seqs_v1[it['seq_id']] for it in items_v1]
    win_lps = sc.batch_logprobs_bucketed(win_seqs, step=256)

    per_item = []
    all_fnll, all_rnll, all_flt = [], [], []
    t5_nlls = []
    for it, wseq, lp in zip(items_v1, win_seqs, win_lps):
        nll = -lp
        tsp = ans_v1[it['item_id']]['truth']['t6']['array_span']
        fmask = np.ones(len(nll), dtype=bool); fmask[tsp[0]:tsp[1]] = False
        sm21 = np.convolve(nll, np.ones(21) / 21.0, mode='same')
        fnll = float(nll[fmask].mean())
        rnll = float(nll[tsp[0]:tsp[1]].mean())
        flt = float((sm21[fmask] < 0.65).mean())
        all_fnll.append(fnll); all_rnll.append(rnll); all_flt.append(flt)
        t5_nlls.append((it, wseq, nll, sm21, tsp))
        per_item.append({
            'item_id': it['item_id'], 'locus_id': it['locus_id'],
            'gene': ans_v1[it['item_id']]['meta']['gene'],
            'true_span': tsp, 'flank_mean_nll': round(fnll, 4),
            'repeat_mean_nll': round(rnll, 4), 'flank_frac_sm21_lt_065': round(flt, 4),
        })

    # Same threshold sweep as 40B part2
    t5_sweep = {}
    for thr in [0.25, 0.35, 0.45, 0.55, 0.65]:
        ious, b1ms = [], []
        for it, wseq, nll, sm21, tsp in t5_nlls:
            low = sm21 < thr
            best_run, i = (0, 1500, 1650), 0
            while i < len(low):
                if low[i]:
                    st = i
                    while i < len(low):
                        if low[i]: i += 1
                        else:
                            j = i
                            while j < len(low) and not low[j] and j - i <= 24: j += 1
                            if j < len(low) and low[j]: i = j
                            else: break
                    if i - st > best_run[0]: best_run = (i - st, st, i)
                else: i += 1
            _, st, en = best_run
            sm5 = np.convolve(nll, np.ones(5) / 5.0, mode='same')
            bs = np.where(sm5[max(0, st - 25):min(len(nll), st + 25)] < thr + 0.07)[0]
            if len(bs): st = max(0, st - 25) + int(bs[0])
            be = np.where(sm5[max(0, en - 25):min(len(nll), en + 25)] < thr + 0.07)[0]
            if len(be): en = max(0, en - 25) + int(be[-1]) + 1
            ml = max(1, len(ans_v1[it['item_id']]['truth']['t6']['canonical_motif']))
            ious.append(S.span_iou([st, en], tsp))
            b1ms.append(1.0 if (abs(st - tsp[0]) <= ml and abs(en - tsp[1]) <= ml) else 0.0)
        t5_sweep[str(thr)] = {'mean_iou': round(float(np.mean(ious)), 4), 'boundary_1m': round(float(np.mean(b1ms)), 4)}

    flank_res = {
        'model': 'evo2_7b_base', 'n_items': len(items_v1),
        'mean_flank_nll': round(float(np.mean(all_fnll)), 4),
        'std_flank_nll': round(float(np.std(all_fnll)), 4),
        'mean_repeat_nll': round(float(np.mean(all_rnll)), 4),
        'mean_flank_frac_sm21_lt_065': round(float(np.mean(all_flt)), 4),
        'std_flank_frac_sm21_lt_065': round(float(np.std(all_flt)), 4),
        'median_flank_frac_sm21_lt_065': round(float(np.median(all_flt)), 4),
        'threshold_sweep': t5_sweep,
        'per_item': per_item,
        'elapsed_sec': round(time.time() - t0, 1),
    }
    out_flank.write_text(json.dumps(flank_res, indent=2) + '\n')
    print(f'[Stage 1a DONE] 7B 75-item flank_nll={flank_res["mean_flank_nll"]} repeat_nll={flank_res["mean_repeat_nll"]} flank_frac(<0.65)={flank_res["mean_flank_frac_sm21_lt_065"]}', flush=True)

    # 1b. T5 Random-Flank Challenge Set (7B Base & 7B Calib, both orig1500 and unbiased center fallback)
    vf_items = S.load_jsonl(VF_DIR / 'items.jsonl')
    vf_ans = {r['item_id']: r for r in S.load_jsonl(VF_DIR / 'answers.jsonl')}
    vf_seqs = load_fa(VF_DIR / 'seqs.fa')
    cal7 = json.loads((EXP / 'runs/train_calib_base/calib_base_train.json').read_text())
    vf_res = {
        'evo2_7b_base_origfb': eval_t5_nll_and_varflank(sc, vf_items, vf_ans, vf_seqs, 0.65, 0.72, 'orig1500'),
        'evo2_7b_base_centerfb': eval_t5_nll_and_varflank(sc, vf_items, vf_ans, vf_seqs, 0.65, 0.72, 'center'),
        'evo2_7b_calib_origfb': eval_t5_nll_and_varflank(sc, vf_items, vf_ans, vf_seqs, cal7['l6_sm_thr'], cal7['l6_snap_thr'], 'orig1500'),
        'evo2_7b_calib_centerfb': eval_t5_nll_and_varflank(sc, vf_items, vf_ans, vf_seqs, cal7['l6_sm_thr'], cal7['l6_snap_thr'], 'center'),
    }
    out_vf.write_text(json.dumps(vf_res, indent=2) + '\n')
    print('[Stage 1b DONE] T5 VarFlank Evo 2 7B:', json.dumps(vf_res), flush=True)
    del sc; gc.collect(); torch.cuda.empty_cache()


def stage2_3_lora_seed_calib(seed_num: int):
    tag = f'evo2_7b_codar_lora_seed{seed_num}_traincalib'
    cal_path = OUT / f'calib_lora_seed{seed_num}_train.json'
    sub_path = OUT / f'{tag}.jsonl'
    sc_path = OUT / f'{tag}.json'
    lora_pt = str(EXP / f'runs/lora_seed{seed_num}_r16/lora_v1_targeted_final.pt')
    if sub_path.exists() and sc_path.exists() and cal_path.exists():
        print(f'[LoRA Seed {seed_num}] Already complete, skipping.', flush=True)
        return
    t0 = time.time()
    print(f'=== [LoRA Seed {seed_num}] Fitting 11-param train-only calibrator + full 555-item eval ===', flush=True)
    if not cal_path.exists():
        TC.fit_on_train(lora_pt, cal_path, r=16, alpha=32)
        gc.collect(); torch.cuda.empty_cache()
    if not sub_path.exists():
        E.eval_shard(BENCH, shard_idx=0, n_shards=1, out_path=sub_path, lora_path=lora_pt, r=16, alpha=32, calib_json=str(cal_path))
        gc.collect(); torch.cuda.empty_cache()
    res = S.score_submission(BENCH, S.load_jsonl(sub_path))
    sc_path.write_text(json.dumps(res, indent=2, sort_keys=True) + '\n')
    eq = res['aggregation_schemes_percent']['equal_mean']
    geo = res['aggregation_schemes_percent']['gated_geometric']['main_total']
    print(f'=== [LoRA Seed {seed_num} CALIB DONE in {time.time()-t0:.1f}s] Equal={eq["main_total"]:.2f} Geo={geo:.2f} | L1={eq["L1"]:.2f} L2={eq["L2"]:.2f} L3={eq["L3"]:.2f} L5={eq["L5"]:.2f} L6={eq["L6"]:.2f} ===', flush=True)


def stage4_lora_s1_varflank():
    out_vf = OUT / 't5_varflank_lora_s1.json'
    if out_vf.exists():
        print('[Stage 4] Already complete, skipping.', flush=True)
        return
    print('=== [Stage 4] LoRA Seed 1 Train-Calib on T5 Random-Flank Challenge ===', flush=True)
    lora_pt = str(EXP / 'runs/lora_seed1_r16/lora_v1_targeted_final.pt')
    cal_l1 = json.loads((EXP / 'runs/lora_seed1_r16/calib_lora_seed1_train.json').read_text())
    sc = E.BatchedEvo2(lora_path=lora_pt, r=16, alpha=32)
    vf_items = S.load_jsonl(VF_DIR / 'items.jsonl')
    vf_ans = {r['item_id']: r for r in S.load_jsonl(VF_DIR / 'answers.jsonl')}
    vf_seqs = load_fa(VF_DIR / 'seqs.fa')
    vf_res = {
        'lora_s1_base_centerfb': eval_t5_nll_and_varflank(sc, vf_items, vf_ans, vf_seqs, 0.65, 0.72, 'center'),
        'lora_s1_calib_origfb': eval_t5_nll_and_varflank(sc, vf_items, vf_ans, vf_seqs, cal_l1['l6_sm_thr'], cal_l1['l6_snap_thr'], 'orig1500'),
        'lora_s1_calib_centerfb': eval_t5_nll_and_varflank(sc, vf_items, vf_ans, vf_seqs, cal_l1['l6_sm_thr'], cal_l1['l6_snap_thr'], 'center'),
    }
    out_vf.write_text(json.dumps(vf_res, indent=2) + '\n')
    print('[Stage 4 DONE] T5 VarFlank LoRA S1:', json.dumps(vf_res), flush=True)
    del sc; gc.collect(); torch.cuda.empty_cache()


class SingleGPU40BWrapper:
    """Single-GPU H20 (96GB) FP8 wrapper for Evo 2 40B exposing exact BatchedEvo2 scoring methods."""
    def __init__(self):
        from vortex.model.model import StripedHyena
        from vortex.model.utils import dotdict
        from evo2.models import CONFIG_MAP, CharLevelTokenizer
        t0 = time.time()
        cfg = yaml.safe_load(pkgutil.get_data('evo2', CONFIG_MAP['evo2_40b']))
        gc_cfg = dotdict(cfg, Loader=yaml.FullLoader)
        gc_cfg.use_fp8_input_projections = True
        m = StripedHyena(gc_cfg)
        safe_globals = [io.BytesIO]
        try:
            from transformer_engine.common.recipe import DelayedScaling, Format, _FormatHelper
            safe_globals.extend([DelayedScaling, Format, _FormatHelper])
        except ImportError:
            pass
        torch.serialization.add_safe_globals(safe_globals)
        with torch.inference_mode():
            state = torch.load(CKPT_40B, map_location='cpu', mmap=False, weights_only=True)
            m.to_bfloat16_except_pr_lc(to_float32=True)
            m.custom_load_state_dict(state)
            m.to_bfloat16_except_pr_lc()
            del state
            gc.collect()
        # Exact chunked compute_filter monkey-patch (zero approximation; cuts 7.56 GiB -> 0.45 GiB on L=16k)
        import types
        def _chunked_compute_filter(mod, L, device):
            mod.update_time(L, device)
            filter_dtype = torch.float32
            residues = mod.residues.to(filter_dtype)
            log_poles = mod.log_poles.to(filter_dtype)
            D = residues.shape[0]
            h = torch.empty((1, D, L), dtype=filter_dtype, device=device)
            t_buf = mod.t
            for d0 in range(0, D, 512):
                d1 = min(D, d0 + 512)
                h[0, d0:d1] = (residues[d0:d1, :, None] * (log_poles[d0:d1] * t_buf).exp()).sum(1)
            return h, filter_dtype, log_poles, residues
        n_patched = 0
        for mod in m.modules():
            if hasattr(mod, 'compute_filter') and hasattr(mod, 'residues') and hasattr(mod, 'log_poles'):
                if n_patched == 0:
                    with torch.inference_mode():
                        h_ref = mod.compute_filter(64, torch.device('cuda:0'))[0]
                        h_chk = _chunked_compute_filter(mod, 64, torch.device('cuda:0'))[0]
                        max_d = float((h_ref - h_chk).abs().max().item())
                    assert max_d < 1e-6, f'chunked compute_filter mismatch: {max_d}'
                    print(f'[Evo 2 40B] Verified exact chunked compute_filter (L=64 max_abs_diff={max_d:.2e})', flush=True)
                mod.compute_filter = types.MethodType(_chunked_compute_filter, mod)
                n_patched += 1
        print(f'[Evo 2 40B] Patched {n_patched} Hyena filter modules with 512-ch chunking.', flush=True)
        self.m = m.eval()
        self.tok = CharLevelTokenizer(512)
        self.peak_gb = torch.cuda.memory_allocated() / 1e9
        print(f'[Evo 2 40B Single-GPU FP8 READY] {time.time()-t0:.1f}s | VRAM={self.peak_gb:.2f}GB', flush=True)

    @torch.inference_mode()
    def batch_logprobs_equal_len(self, seqs: list[str]) -> list[np.ndarray]:
        if not seqs:
            return []
        L = len(seqs[0])
        # Keep VRAM cleanly < 92 GB on single 96 GB H20!
        max_b = 1 if L > 4096 else (2 if L > 2048 else 4)
        results = []
        for i in range(0, len(seqs), max_b):
            chunk = seqs[i:i + max_b]
            toks = [self.tok.tokenize(s) for s in chunk]
            x = torch.tensor(toks, dtype=torch.long, device='cuda:0')
            logits, _ = self.m(x)
            # BF16 log_softmax stays < 92GB even at L=14000!
            lp = F.log_softmax(logits[:, :-1, :], dim=-1)
            tgt = x[:, 1:].unsqueeze(-1)
            gathered = lp.gather(-1, tgt).squeeze(-1).float().cpu().numpy().astype(np.float32)
            for row in gathered:
                results.append(row)
            self.peak_gb = max(self.peak_gb, torch.cuda.max_memory_allocated() / 1e9)
            del x, logits, lp, tgt
            if L > 4096:
                torch.cuda.empty_cache()
        return results

    @torch.inference_mode()
    def batch_logprobs_bucketed(self, seqs: list[str], step: int = 256) -> list[np.ndarray]:
        if not seqs:
            return []
        buckets = defaultdict(list)
        for idx, s in enumerate(seqs):
            L = len(s)
            pL = ((L + step - 1) // step) * step
            buckets[pL].append((idx, s, L))
        out = [None] * len(seqs)
        for pL, grp in sorted(buckets.items()):
            padded = [s + ('A' * (pL - L)) for _, s, L in grp]
            lps = self.batch_logprobs_equal_len(padded)
            for (idx, _, L), arr in zip(grp, lps):
                out[idx] = arr[:L - 1]
        return out

    def cond_deltas_quantized(self, pairs: list[tuple[str, str, str]], max_side: int = 1024) -> list[float]:
        fwd, seen, meta = [], {}, []
        for idx, (a, b, ctl) in enumerate(pairs):
            la, lb = min(len(a), max_side), min(len(b), max_side)
            sa, sb, sc_s = a[:la], b[:lb], ctl[:la]
            s_pos = sa + sb
            if s_pos not in seen:
                seen[s_pos] = len(fwd); fwd.append(s_pos)
            s_neg = sc_s + sb
            if s_neg not in seen:
                seen[s_neg] = len(fwd); fwd.append(s_neg)
            meta.append((idx, seen[s_pos], seen[s_neg], la, lb))
        lps = self.batch_logprobs_bucketed(fwd, step=256)
        out = [0.0] * len(pairs)
        for idx, ip, ineg, la, lb in meta:
            lp_pos = lps[ip][la - 1:la - 1 + lb]
            lp_neg = lps[ineg][la - 1:la - 1 + lb]
            out[idx] = float(lp_pos.mean() - lp_neg.mean())
        return out


def stage5_40b_calib_and_eval():
    cal_path = OUT / 'calib_evo2_40b_train.json'
    sub_path = OUT / 'evo2_40b_base_traincalib.jsonl'
    sc_path = OUT / 'evo2_40b_base_traincalib.json'
    vf_path = OUT / 't5_varflank_evo2_40b.json'
    if cal_path.exists() and sub_path.exists() and sc_path.exists() and vf_path.exists():
        print('[Stage 5] Evo 2 40B already complete, skipping.', flush=True)
        return
    t0 = time.time()
    print('=== [Stage 5] Evo 2 40B Single-GPU FP8: 11-param Train-Only Calib + Full 555 Eval + T5 VarFlank ===', flush=True)
    sc40 = SingleGPU40BWrapper()

    # Monkey-patch E.BatchedEvo2 temporarily to reuse our already-loaded sc40 instance (zero double-load!)
    orig_cls = E.BatchedEvo2
    E.BatchedEvo2 = lambda *a, **kw: sc40
    try:
        if not cal_path.exists():
            TC.fit_on_train('', cal_path, r=16, alpha=32)
            # Update model label accurately
            c_obj = json.loads(cal_path.read_text())
            c_obj['model'] = 'EVO2_40B_BASE_SINGLE_GPU_FP8'
            cal_path.write_text(json.dumps(c_obj, indent=2) + '\n')
        if not sub_path.exists():
            E.eval_shard(BENCH, shard_idx=0, n_shards=1, out_path=sub_path, lora_path='', calib_json=str(cal_path))
        if not sc_path.exists():
            res = S.score_submission(BENCH, S.load_jsonl(sub_path))
            sc_path.write_text(json.dumps(res, indent=2, sort_keys=True) + '\n')
            eq = res['aggregation_schemes_percent']['equal_mean']
            geo = res['aggregation_schemes_percent']['gated_geometric']['main_total']
            print(f'=== [Evo 2 40B CALIB DONE in {time.time()-t0:.1f}s] Equal={eq["main_total"]:.2f} Geo={geo:.2f} | L1={eq["L1"]:.2f} L2={eq["L2"]:.2f} L3={eq["L3"]:.2f} L5={eq["L5"]:.2f} L6={eq["L6"]:.2f} ===', flush=True)
        if not vf_path.exists():
            vf_items = S.load_jsonl(VF_DIR / 'items.jsonl')
            vf_ans = {r['item_id']: r for r in S.load_jsonl(VF_DIR / 'answers.jsonl')}
            vf_seqs = load_fa(VF_DIR / 'seqs.fa')
            cal40 = json.loads(cal_path.read_text())
            vf_res = {
                'evo2_40b_base_centerfb': eval_t5_nll_and_varflank(sc40, vf_items, vf_ans, vf_seqs, 0.65, 0.72, 'center'),
                'evo2_40b_calib_origfb': eval_t5_nll_and_varflank(sc40, vf_items, vf_ans, vf_seqs, cal40['l6_sm_thr'], cal40['l6_snap_thr'], 'orig1500'),
                'evo2_40b_calib_centerfb': eval_t5_nll_and_varflank(sc40, vf_items, vf_ans, vf_seqs, cal40['l6_sm_thr'], cal40['l6_snap_thr'], 'center'),
            }
            vf_path.write_text(json.dumps(vf_res, indent=2) + '\n')
            print('[Stage 5b DONE] T5 VarFlank Evo 2 40B:', json.dumps(vf_res), flush=True)
    finally:
        E.BatchedEvo2 = orig_cls
        del sc40; gc.collect(); torch.cuda.empty_cache()


if __name__ == '__main__':
    t_all = time.time()
    stage1_7b_flank_and_varflank()
    stage2_3_lora_seed_calib(2)
    stage2_3_lora_seed_calib(3)
    stage4_lora_s1_varflank()
    stage5_40b_calib_and_eval()
    print(f'=== ALL B2 SINGLE-GPU EVO2 STAGES COMPLETE in {(time.time()-t_all)/60:.1f} min ===', flush=True)
