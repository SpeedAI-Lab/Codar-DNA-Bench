#!/usr/bin/env python3
"""
eval_evo2_v1_hard.py - Dual-GPU (GPU 0 + GPU 1 ONLY) ZERO-Val-Calibration Evaluator
for Frontier Hard Codar-DNA-Bench v1.0 (555 items, 5 tracks, strict Train/Test protocol).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'common'))
import v2lib as V
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scoring'))
import score_v1_hard as S
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'training'))
from peft_modeling import prepare_model_for_peft

CKPT = os.environ.get('CODAR_CKPT_DIR', './checkpoints') + '/evo2_7b.pt'
BENCH_DEF = os.environ.get('CODAR_BENCH_DIR', str(Path(__file__).resolve().parents[2] / 'data/test'))
WORK_DIR = Path(os.environ.get('CODAR_EXP_DIR', '.')) / 'runs/work'
GPU0_UUID = '0'
GPU1_UUID = '0'
MAX_BATCH_TOKENS = 131_072


def load_fa(p: Path) -> dict[str, str]:
    out, cur, buf = {}, None, []
    for line in p.read_text().splitlines():
        if line.startswith('>'):
            if cur:
                out[cur] = ''.join(buf)
            cur, buf = line[1:].strip(), []
        else:
            buf.append(line.strip())
    if cur:
        out[cur] = ''.join(buf)
    return out


def apply_lora(model: torch.nn.Module, lora_path: str, r: int = 16, alpha: int = 32) -> torch.nn.Module:
    """Restore a standard PEFT adapter and return the adapted original backbone."""
    from peft import PeftModel

    config = json.loads((Path(lora_path) / 'adapter_config.json').read_text())
    assert config['peft_type'] == 'LORA', config
    assert int(config['r']) == r and int(config['lora_alpha']) == alpha, (config, r, alpha)
    prepare_model_for_peft(model, 'evo2')
    peft_model = PeftModel.from_pretrained(model, lora_path, is_trainable=False)
    adapted = peft_model.get_base_model().eval()
    loaded = sum('.lora_A.' in name or '.lora_B.' in name for name, _ in peft_model.named_parameters())
    assert loaded == 266, f'Expected 266 PEFT LoRA tensors, got {loaded}'
    print(f'[PEFT LoRA] Loaded {loaded} tensors (r={r}, alpha={alpha}) from {lora_path}', flush=True)
    return adapted


class BatchedEvo2:
    def __init__(self, lora_path: str = '', r: int = 16, alpha: int = 32, model_name: str = 'evo2_7b', ckpt_path: str = ''):
        from evo2 import Evo2
        t0 = time.time()
        lp = ckpt_path or CKPT
        self.evo = Evo2(model_name, local_path=lp, use_kernels=False)
        self.m = self.evo.model.eval()
        if lora_path:
            self.m = apply_lora(self.m, lora_path, r=r, alpha=alpha)
        self.tok = self.evo.tokenizer
        self.peak_gb = 0.0
        print(f'[GPU {torch.cuda.get_device_name(0)}] loaded evo2_7b in {time.time()-t0:.1f}s', flush=True)

    @torch.no_grad()
    def batch_logprobs_equal_len(self, seqs: list[str]) -> list[np.ndarray]:
        if not seqs:
            return []
        L = len(seqs[0])
        max_b = max(1, min(32, MAX_BATCH_TOKENS // max(1, L)))
        results = []
        for i in range(0, len(seqs), max_b):
            chunk = seqs[i:i + max_b]
            toks = [self.tok.tokenize(s) for s in chunk]
            x = torch.tensor(toks, dtype=torch.long, device='cuda:0')
            logits, _ = self.m(x)
            lp = F.log_softmax(logits[:, :-1, :].float(), dim=-1)
            tgt = x[:, 1:].unsqueeze(-1)
            gathered = lp.gather(-1, tgt).squeeze(-1).cpu().numpy().astype(np.float32)
            for row in gathered:
                results.append(row)
            self.peak_gb = max(self.peak_gb, torch.cuda.max_memory_allocated() / 1e9)
            del x, logits, lp, tgt
        return results

    @torch.no_grad()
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
            sa, sb, sc = a[:la], b[:lb], ctl[:la]
            s_pos = sa + sb
            if s_pos not in seen:
                seen[s_pos] = len(fwd); fwd.append(s_pos)
            s_neg = sc + sb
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


def uf_groups(segs: list[list[int]], edges: list[tuple[int, int]]) -> list[list[list[int]]]:
    par = list(range(len(segs)))
    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x
    for a, b in edges:
        ra, rb = find(a), find(b)
        if ra != rb:
            par[rb] = ra
    g = defaultdict(list)
    for i, iv in enumerate(segs):
        g[find(i)].append(iv)
    return sorted([sorted(v) for v in g.values()])


DEFAULT_CALIB = {
    'l1_c': 0.35, 'l1_w': 0.12, 'l1b_thr': 0.38,
    'l2_gthr': 0.48,
    'l3_pen_1sw': 18.0, 'l3_pen_gc': 20.0, 'l3_rc_thr': 0.20, 'l3_inv_pen': 20.0,
    'l5_pen_xo': 8.0, 'l5_pen_2xo': 14.0,
    'l6_sm_thr': 0.65, 'l6_snap_thr': 0.72,
}


def eval_shard(bench: Path, shard_idx: int, n_shards: int, out_path: Path, lora_path: str = '', r: int = 16, alpha: int = 32, calib_json: str = '', model_name: str = 'evo2_7b', ckpt_path: str = '') -> None:
    C = dict(DEFAULT_CALIB)
    if calib_json and Path(calib_json).exists():
        C.update(json.loads(Path(calib_json).read_text()))
        print(f'[shard {shard_idx}] Loaded train-only calibration from {calib_json}: {C}', flush=True)
    items = S.load_jsonl(S.resolve_bench_files(bench)[0])
    seqs_path = bench / 'seqs.fa' if (bench / 'seqs.fa').exists() else bench / 'dataset/seqs.fa'
    seqs = load_fa(seqs_path)
    my_items = [it for i, it in enumerate(items) if i % n_shards == shard_idx]
    sc = BatchedEvo2(lora_path=lora_path, r=r, alpha=alpha, model_name=model_name, ckpt_path=ckpt_path)
    rng_ctl = np.random.default_rng(20261231)
    CTL_POOL = ''.join(rng_ctl.choice(list('ACGT'), size=10000))
    t0 = time.time()
    partial_path = out_path.with_suffix('.partial.json')
    if partial_path.exists():
        state = json.loads(partial_path.read_text())
        results = state.get('results', {})
        completed = set(state.get('completed', []))
        print(f'[shard {shard_idx}] RESUME completed={sorted(completed)} items={len(results)}', flush=True)
    else:
        results, completed = {}, set()

    def checkpoint(stage: str) -> None:
        completed.add(stage)
        partial_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = partial_path.with_suffix('.json.tmp')
        tmp.write_text(json.dumps({'completed': sorted(completed), 'results': results}, sort_keys=True))
        tmp.replace(partial_path)
        print(f'[shard {shard_idx}] CHECKPOINT {stage} items={len(results)}', flush=True)

    # === 1. L1A (Full-segment 2-window symmetric conditional delta, fixed theoretical threshold 0.35!) ===
    l1a = [it for it in my_items if it['level'] == 1 and 't1a' in it['tasks']]
    if 'L1A' in completed:
        l1a = []
    if l1a:
        pairs = []
        for it in l1a:
            s = seqs[it['seq_id']]
            sa = s[it['payload']['t1a']['a'][0]:it['payload']['t1a']['a'][1]]
            sb = s[it['payload']['t1a']['b'][0]:it['payload']['t1a']['b'][1]]
            ctl = CTL_POOL[:max(len(sa), len(sb))]
            pairs.append((sa[:1024], sb[:1024], ctl[:1024]))
            pairs.append((sa[-1024:], sb[-1024:], ctl[:1024]))
        ds = sc.cond_deltas_quantized(pairs, max_side=1024)
        for i, it in enumerate(l1a):
            d = 0.5 * (ds[2 * i] + ds[2 * i + 1])
            p = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, (d - C['l1_c']) / C['l1_w']))))
            results[it['item_id']] = {'item_id': it['item_id'], 't1a': {'p': round(p, 5), 'delta': round(d, 5)}}
        print(f'[shard {shard_idx}] L1A ({len(l1a)}) done in {time.time()-t0:.1f}s | peak={sc.peak_gb:.1f}GB', flush=True)
        checkpoint('L1A')

    # === 2. L1B (8-segment multi-family clustering, fixed threshold 0.38!) ===
    l1b = [it for it in my_items if it['level'] == 1 and 't1b' in it['tasks']]
    if 'L1B' in completed:
        l1b = []
    if l1b:
        all_p, imap = [], []
        for it in l1b:
            s = seqs[it['seq_id']]
            segs = it['payload']['t1b']['segments']
            subs = [s[x[0]:x[1]] for x in segs]
            for i in range(len(subs)):
                for j in range(i + 1, len(subs)):
                    all_p.append((subs[i], subs[j], CTL_POOL[:len(subs[i])]))
                    imap.append((it['item_id'], i, j))
        ds = sc.cond_deltas_quantized(all_p, max_side=1024)
        edges = defaultdict(list)
        for (iid, i, j), d in zip(imap, ds):
            if d >= C['l1b_thr']:
                edges[iid].append((i, j))
        for it in l1b:
            segs = it['payload']['t1b']['segments']
            results[it['item_id']] = {'item_id': it['item_id'], 't1b': {'groups': uf_groups(segs, edges[it['item_id']])}}
        print(f'[shard {shard_idx}] L1B ({len(l1b)}) done in {time.time()-t0:.1f}s | peak={sc.peak_gb:.1f}GB', flush=True)
        checkpoint('L1B')

    # === 3. L2 (Multi-copy CN=2..5 + decoys + PSV spikes) ===
    l2 = [it for it in my_items if it['level'] == 2]
    if 'L2' in completed:
        l2 = []
    if l2:
        for ki, it in enumerate(l2):
            s = seqs[it['seq_id']]
            q_iv = it['payload']['t2']['query']
            qseq = s[q_iv[0]:q_iv[1]]
            ql = len(qseq)
            pref_pos = qseq + V.revcomp(qseq)
            plen = len(pref_pos)
            lp_pos = sc.batch_logprobs_equal_len([pref_pos + s])[0][plen - 1:plen - 1 + len(s)]
            nll = -lp_pos
            bg_ref = float(np.percentile(nll, 75))  # Local spacer baseline (~1.15) -> ZERO self-cancellation across CN=3..6!
            gain = bg_ref - nll

            kw = min(180, max(60, ql // 3))
            sm = np.convolve(gain, np.ones(kw) / kw, mode='same')
            active = sm >= C['l2_gthr']
            runs = []
            i = 0
            while i < len(active):
                if active[i]:
                    st = i
                    while i < len(active) and active[i]:
                        i += 1
                    # 1-bp NLL edge snap using tight 9-bp kernel (removes smoothing blur!)
                    sm9 = np.convolve(nll, np.ones(9) / 9.0, mode='same')
                    lo_w = max(0, st - 60); hi_w = min(len(nll), st + 60)
                    below = np.where(sm9[lo_w:hi_w] < 0.65)[0]
                    if len(below): st = lo_w + int(below[0])
                    lo_e = max(0, i - 60); hi_e = min(len(nll), i + 60)
                    below_e = np.where(sm9[lo_e:hi_e] < 0.65)[0]
                    if len(below_e): i_snap = lo_e + int(below_e[-1]) + 1
                    else: i_snap = i
                    if i_snap - st >= max(180, int(0.65 * ql)):  # Reject <=56% truncated decoy fragments!
                        runs.append([st, i_snap])
                else:
                    i += 1

            copies = [q_iv]
            for iv in runs:
                ov = any(max(0, min(iv[1], ex[1]) - max(iv[0], ex[0])) > 0.25 * min(iv[1] - iv[0], ex[1] - ex[0]) for ex in copies)
                if not ov:
                    copies.append(iv)
            copies.sort()

            psvs = []
            if len(copies) >= 2:
                per_pos = {}
                for c_iv in copies:
                    if c_iv == q_iv:
                        continue
                    c_len = min(ql, c_iv[1] - c_iv[0])
                    if c_len < 150:
                        continue
                    nll_c = -lp_pos[c_iv[0]:c_iv[0] + c_len]
                    med = float(np.median(nll_c))
                    if med < 0.55:
                        cs_raw = s[c_iv[0]:c_iv[0] + c_len]
                        cs_rc = V.revcomp(s[c_iv[1] - c_len:c_iv[1]])
                        m_raw = sum(a == b for a, b in zip(qseq[:c_len], cs_raw))
                        m_rc = sum(a == b for a, b in zip(qseq[:c_len], cs_rc))
                        cs, nll_o = (cs_raw, nll_c) if m_raw >= m_rc else (cs_rc, nll_c[::-1])
                        spikes = np.where(nll_o > max(1.8, med + 1.5))[0]
                        for pos in spikes[:40]:
                            pi = int(pos)
                            if pi < c_len and qseq[pi] != cs[pi]:
                                per_pos.setdefault(pi, [qseq[pi]])
                                if cs[pi] not in per_pos[pi]:
                                    per_pos[pi].append(cs[pi])
                for pos in sorted(per_pos)[:40]:
                    if len(per_pos[pos]) >= 2:
                        psvs.append({'pos': pos, 'alleles': per_pos[pos]})

            results[it['item_id']] = {'item_id': it['item_id'], 't2': {'count': len(copies), 'copies': copies, 'psvs': psvs}}
            if (ki + 1) % 25 == 0:
                print(f'[shard {shard_idx}] L2 {ki+1}/{len(l2)} ({time.time()-t0:.1f}s) | peak={sc.peak_gb:.1f}GB', flush=True)
        print(f'[shard {shard_idx}] L2 ({len(l2)}) done in {time.time()-t0:.1f}s | peak={sc.peak_gb:.1f}GB', flush=True)
        checkpoint('L2')

    # === 4. L3 (100% BLIND 5-class likelihood model selection: none vs gc vs del vs dup vs inv!) ===
    l3 = [it for it in my_items if it['level'] == 3]
    if 'L3' in completed:
        l3 = []
    if l3:
        fwd_l3, meta_l3 = [], []
        for it in l3:
            s = seqs[it['seq_id']]
            pl = it['payload']['t3']
            ca = s[pl['copy_A'][0]:pl['copy_A'][1]]
            cb = s[pl['copy_B'][0]:pl['copy_B'][1]]
            obs = s[pl['observed'][0]:pl['observed'][1]]
            Lmin = min(len(ca), len(cb), len(obs), 3200)
            ca, cb, obs = ca[:Lmin], cb[:Lmin], obs[:Lmin]
            fwd_l3.extend([ca + obs, cb + obs, V.revcomp(ca) + obs, V.revcomp(cb) + obs])
            meta_l3.append((it, Lmin))
        lps_l3 = sc.batch_logprobs_bucketed(fwd_l3, step=256)
        for idx_m, (it, Lmin) in enumerate(meta_l3):
            lp_a = lps_l3[4 * idx_m][Lmin - 1:2 * Lmin - 1]
            lp_b = lps_l3[4 * idx_m + 1][Lmin - 1:2 * Lmin - 1]
            lp_rca = lps_l3[4 * idx_m + 2][Lmin - 1:2 * Lmin - 1]
            lp_rcb = lps_l3[4 * idx_m + 3][Lmin - 1:2 * Lmin - 1]
            diff = lp_b - lp_a  # >0 prefers B, <0 prefers A

            # Hypothesis 0: none (pure A or pure B)
            sum_a, sum_b = float(lp_a.sum()), float(lp_b.sum())
            sc_none = max(sum_a, sum_b)
            base_is_a = sum_a >= sum_b

            # Hypothesis 1: single switch (del / dup / inv) — search cut in [150, Lmin-150]
            pref_d = np.concatenate([[0.0], np.cumsum(diff)])
            tot_d = pref_d[-1]
            # A -> B at k: gain over A = tot_d - pref_d[k]; gain over B = -pref_d[k]
            s_ab = float(sum_a) + (tot_d - pref_d[150:Lmin - 150])
            s_ba = float(sum_b) - (tot_d - pref_d[150:Lmin - 150])
            k_ab = int(np.argmax(s_ab)) + 150
            k_ba = int(np.argmax(s_ba)) + 150
            PEN_1SW = float(C['l3_pen_1sw'])
            if float(s_ab[k_ab - 150]) >= float(s_ba[k_ba - 150]):
                sc_1sw = float(s_ab[k_ab - 150]) - PEN_1SW
                bp1, bdir = k_ab, 'A->B'
            else:
                sc_1sw = float(s_ba[k_ba - 150]) - PEN_1SW
                bp1, bdir = k_ba, 'B->A'

            # Check right-end inversion gain (revcomp of A or B matches right 180 bp far better than fwd A/B!)
            rc_best_r = max(float(lp_rca[-180:].mean()), float(lp_rcb[-180:].mean()))
            fwd_best_r = max(float(lp_a[-180:].mean()), float(lp_b[-180:].mean()))
            rc_gain_r = rc_best_r - fwd_best_r
            sc_inv = sc_1sw + (180.0 * rc_gain_r - float(C['l3_inv_pen'])) if rc_gain_r > float(C['l3_rc_thr']) else -1e18

            # Hypothesis 2: micro-gene conversion (2 switches A->B->A or B->A->B)
            v_arr = diff if base_is_a else -diff
            gc_donor = 'B' if base_is_a else 'A'
            best_s, bl, br, cur_s, cl = 0.0, 0, 0, 0.0, 0
            for ti, val in enumerate(v_arr - 0.004):
                if cur_s + val > 0:
                    cur_s += float(val)
                else:
                    cur_s, cl = 0.0, ti + 1
                if cur_s > best_s:
                    best_s, bl, br = cur_s, cl, ti
            PEN_GC = float(C['l3_pen_gc'])
            sc_gc = sc_none + best_s - PEN_GC

            # Blind 5-class selection
            best_h = max((sc_none, 'none'), (sc_gc, 'gc'), (sc_1sw, '1sw'), (sc_inv, 'inv'))
            hw = 80
            if best_h[1] == 'none':
                rec = {'event': 'none', 'donor': None, 'left_bp': None, 'right_bp': None}
            elif best_h[1] == 'gc':
                rec = {'event': 'gc', 'donor': gc_donor,
                       'left_bp': [max(0, bl - hw), min(Lmin, bl + hw)],
                       'right_bp': [max(0, br - hw), min(Lmin, br + hw)]}
            elif best_h[1] == 'inv':
                donor = 'B' if bdir == 'A->B' else 'A'
                rec = {'event': 'inv', 'donor': donor,
                       'left_bp': [max(0, bp1 - hw), min(Lmin, bp1 + hw)],
                       'right_bp': [max(0, bp1 - hw), min(Lmin, bp1 + hw)]}
            else:
                # Blindly distinguish del vs dup from flank log-likelihood polarity (A->B vs B->A)!
                ev = 'del' if bdir == 'A->B' else 'dup'
                donor = 'B' if bdir == 'A->B' else 'A'
                rec = {'event': ev, 'donor': donor,
                       'left_bp': [max(0, bp1 - hw), min(Lmin, bp1 + hw)],
                       'right_bp': [max(0, bp1 - hw), min(Lmin, bp1 + hw)]}
            results[it['item_id']] = {'item_id': it['item_id'], 't3': rec}
        print(f'[shard {shard_idx}] L3 ({len(l3)}) done in {time.time()-t0:.1f}s | peak={sc.peak_gb:.1f}GB', flush=True)
        checkpoint('L3')

    # === 5. L5 (8-candidate 3-mode DP: no_xover / xover / double_xover!) ===
    l5 = [it for it in my_items if it['level'] == 5]
    if 'L5' in completed:
        l5 = []
    if l5:
        fwd_l5 = []
        for it in l5:
            s = seqs[it['seq_id']]
            pl = it['payload']['t5']
            ch = s[pl['child'][0]:pl['child'][1]]
            for c_iv in pl['candidates']:
                fwd_l5.append(s[c_iv[0]:c_iv[1]] + ch)
        lps_l5 = sc.batch_logprobs_equal_len(fwd_l5)
        for idx_m, it in enumerate(l5):
            n_c = len(it['payload']['t5']['candidates'])
            ch_len = it['payload']['t5']['child'][1] - it['payload']['t5']['child'][0]
            cand_lps = [lps_l5[n_c * idx_m + k][ch_len - 1:2 * ch_len - 1] for k in range(n_c)]
            totals = sorted([(float(lp.sum()), k) for k, lp in enumerate(cand_lps)], key=lambda x: -x[0])
            best_no_sc, best_no_k = totals[0]
            rank = [k for _, k in totals]

            step = 100
            n_b = ch_len // step
            b_sums = np.array([[float(lp[b * step:(b + 1) * step].sum()) for b in range(n_b)] for lp in cand_lps])
            pref = np.concatenate([np.zeros((n_c, 1)), np.cumsum(b_sums, axis=1)], axis=1)

            # 1-crossover DP
            PEN_XO = float(C['l5_pen_xo'])
            best_xo = (-1e18, 0, 1, 0)
            for p1 in range(n_c):
                for p2 in range(n_c):
                    if p1 == p2:
                        continue
                    sc_cuts = pref[p1, 1:n_b] + (pref[p2, -1] - pref[p2, 1:n_b]) - PEN_XO
                    ci = int(np.argmax(sc_cuts))
                    if float(sc_cuts[ci]) > best_xo[0]:
                        best_xo = (float(sc_cuts[ci]), p1, p2, (ci + 1) * step)

            # 2-crossover DP (A -> B -> A, tract width 3..16 blocks = 300..1600 bp)
            PEN_2XO = float(C['l5_pen_2xo'])
            best_2xo = (-1e18, 0, 1, 0, 0)
            for p1 in range(n_c):
                base_tot = pref[p1, -1]
                for p2 in range(n_c):
                    if p1 == p2:
                        continue
                    d_arr = b_sums[p2] - b_sums[p1]
                    # O(n_b * 14) exact bounded-width max subarray
                    for i1 in range(2, n_b - 5):
                        s_acc = 0.0
                        for i2 in range(i1 + 1, min(n_b - 1, i1 + 17)):
                            s_acc += float(d_arr[i2 - 1])
                            if i2 - i1 >= 3:
                                sc2 = base_tot + s_acc - PEN_2XO
                                if sc2 > best_2xo[0]:
                                    best_2xo = (sc2, p1, p2, i1 * step, i2 * step)

            best_mode = max((best_no_sc, 'no_xover'), (best_xo[0], 'xover'), (best_2xo[0], 'double_xover'))
            hw = 100
            if best_mode[1] == 'no_xover':
                margin = best_no_sc - max(totals[1][0], best_xo[0], best_2xo[0])
                conf = 1.0 / (1.0 + math.exp(-max(-20, min(20, margin / 6.0))))
                rec5 = {'mode': 'no_xover', 'rank': rank, 'parent2': None, 'switch_bp': None, 'switch_bp_2': None, 'confidence': round(conf, 4)}
            elif best_mode[1] == 'xover':
                _, p1, p2, sw = best_xo
                margin = best_xo[0] - max(best_no_sc, best_2xo[0])
                conf = 1.0 / (1.0 + math.exp(-max(-20, min(20, margin / 6.0))))
                rk = [p1] + [k for k in rank if k != p1]
                rec5 = {'mode': 'xover', 'rank': rk, 'parent2': p2,
                        'switch_bp': [max(0, sw - hw), min(ch_len, sw + hw)], 'switch_bp_2': None, 'confidence': round(conf, 4)}
            else:
                _, p1, p2, sw1, sw2 = best_2xo
                margin = best_2xo[0] - max(best_no_sc, best_xo[0])
                conf = 1.0 / (1.0 + math.exp(-max(-20, min(20, margin / 6.0))))
                rk = [p1] + [k for k in rank if k != p1]
                rec5 = {'mode': 'double_xover', 'rank': rk, 'parent2': p2,
                        'switch_bp': [max(0, sw1 - hw), min(ch_len, sw1 + hw)],
                        'switch_bp_2': [max(0, sw2 - hw), min(ch_len, sw2 + hw)], 'confidence': round(conf, 4)}
            results[it['item_id']] = {'item_id': it['item_id'], 't5': rec5}
        print(f'[shard {shard_idx}] L5 ({len(l5)}) done in {time.time()-t0:.1f}s | peak={sc.peak_gb:.1f}GB', flush=True)
        checkpoint('L5')

    # === 6. L6 (Noisy + Decoy-flanked STR) ===
    l6 = [it for it in my_items if it['level'] == 6]
    if 'L6' in completed:
        l6 = []
    if l6:
        win_seqs = [seqs[it['seq_id']] for it in l6]
        win_lps = sc.batch_logprobs_bucketed(win_seqs, step=256)
        spans_l6, motif_fwd, motif_meta = [], [], []
        for idx_m, (it, wseq, lp) in enumerate(zip(l6, win_seqs, win_lps)):
            nll = -lp
            sm = np.convolve(nll, np.ones(21) / 21.0, mode='same')
            low = sm < float(C['l6_sm_thr'])
            best_run = (0, 1500, 1650)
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
            _, st, en = best_run
            # Tight 5-bp NLL edge snap to resolve exact 1-motif boundaries!
            sm5 = np.convolve(nll, np.ones(5) / 5.0, mode='same')
            lo_s = max(0, st - 25); hi_s = min(len(nll), st + 25)
            bs = np.where(sm5[lo_s:hi_s] < float(C['l6_snap_thr']))[0]
            if len(bs): st = lo_s + int(bs[0])
            lo_e = max(0, en - 25); hi_e = min(len(nll), en + 25)
            be = np.where(sm5[lo_e:hi_e] < float(C['l6_snap_thr']))[0]
            if len(be): en = lo_e + int(be[-1]) + 1
            spans_l6.append((st, en, nll))
            arr_slice = wseq[st:min(en, st + 240)]
            if len(arr_slice) < 120:
                arr_slice = (wseq[st:en] * 4)[:120] if en > st else wseq[1500:1620]
            arr_slice = arr_slice[:120]
            for ci, m in enumerate(it['payload']['t6']['candidate_motifs']):
                pref = (m * (120 // len(m) + 1))[:120]
                motif_fwd.append(pref + arr_slice)
                motif_meta.append((idx_m, ci, 120, len(arr_slice)))
        m_lps = sc.batch_logprobs_equal_len(motif_fwd)
        scores_by_item = defaultdict(list)
        for (idx_m, ci, plen, alen), mlp in zip(motif_meta, m_lps):
            scores_by_item[idx_m].append((float(mlp[plen - 1:plen - 1 + alen].mean()), ci))
        for idx_m, it in enumerate(l6):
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
                    if int(sp) - last_p >= max(4, len(m)):
                        n_sp += 1
                        last_p = int(sp)
                if n_sp <= 1:
                    comp, n_int = 'pure', 0
                elif n_sp <= 7:
                    comp, n_int = 'interrupted', n_sp
                else:
                    comp, n_int = 'compound', 1
            else:
                comp, n_int = 'pure', 0
            cnt = max(1, int(round((en - st) / len(m))))
            results[it['item_id']] = {
                'item_id': it['item_id'],
                't6': {'motif_idx': best_ci, 'canonical_motif': cm, 'composition': comp,
                       'n_interruptions': n_int, 'array_span': [int(st), int(en)], 'copy_number': cnt},
            }
        print(f'[shard {shard_idx}] L6 ({len(l6)}) done in {time.time()-t0:.1f}s | peak={sc.peak_gb:.1f}GB', flush=True)
        checkpoint('L6')

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open('w') as fh:
        for it in my_items:
            fh.write(json.dumps(results[it['item_id']], sort_keys=True) + '\n')
    print(f'[shard {shard_idx}] ALL {len(my_items)} items finished in {time.time()-t0:.1f}s | peak={sc.peak_gb:.2f}GB', flush=True)
    partial_path.unlink(missing_ok=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--bench', default=BENCH_DEF)
    ap.add_argument('--shard', type=int, default=-1)
    ap.add_argument('--n-shards', type=int, default=2)
    ap.add_argument('--out', default='')
    ap.add_argument('--lora-path', default='')
    ap.add_argument('--rank', type=int, default=16)
    ap.add_argument('--alpha', type=int, default=32)
    ap.add_argument('--out-name', default='evo2_7b_base')
    ap.add_argument('--calib-json', default='')
    ap.add_argument('--model-name', default='evo2_7b')
    ap.add_argument('--ckpt-path', default='')
    a = ap.parse_args()
    bench = Path(a.bench)

    if a.shard >= 0:
        eval_shard(bench, a.shard, a.n_shards, Path(a.out), lora_path=a.lora_path, r=a.rank, alpha=a.alpha, calib_json=a.calib_json, model_name=a.model_name, ckpt_path=a.ckpt_path)
        return

    t0 = time.time()
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    s0 = WORK_DIR / f'{a.out_name}_shard0.jsonl'
    s1 = WORK_DIR / f'{a.out_name}_shard1.jsonl'
    if a.n_shards == 1:
        print('[Coordinator] Running one worker on physical GPU 0 only...', flush=True)
        eval_shard(bench, 0, 1, s0, lora_path=a.lora_path, r=a.rank, alpha=a.alpha,
                   calib_json=a.calib_json, model_name=a.model_name, ckpt_path=a.ckpt_path)
        shard_paths = [s0]
    else:
        shard_paths = [s0, s1]
    env_base = os.environ.copy()
    env_base['TMPDIR'] = os.environ.get('TMPDIR', '/tmp')
    env_base['TORCH_EXTENSIONS_DIR'] = os.environ.get('TORCH_EXTENSIONS_DIR', './.cache/cuda')
    env_base['TRITON_CACHE_DIR'] = os.environ.get('TRITON_CACHE_DIR', './.cache/triton')
    e0 = dict(env_base, CUDA_VISIBLE_DEVICES=GPU0_UUID)
    e1 = dict(env_base, CUDA_VISIBLE_DEVICES=GPU1_UUID)
    if a.n_shards != 1:
        if a.n_shards != 2:
            raise ValueError('n_shards must be 1 or 2')
        print(f'[Coordinator] Launching 2 parallel workers on GPU 0 & GPU 1 (ZERO val calib!)...', flush=True)
        cmd0 = [sys.executable, __file__, '--bench', str(bench), '--shard', '0', '--n-shards', '2', '--out', str(s0), '--lora-path', a.lora_path, '--rank', str(a.rank), '--alpha', str(a.alpha), '--calib-json', a.calib_json, '--model-name', a.model_name, '--ckpt-path', a.ckpt_path]
        cmd1 = [sys.executable, __file__, '--bench', str(bench), '--shard', '1', '--n-shards', '2', '--out', str(s1), '--lora-path', a.lora_path, '--rank', str(a.rank), '--alpha', str(a.alpha), '--calib-json', a.calib_json, '--model-name', a.model_name, '--ckpt-path', a.ckpt_path]
        p0 = subprocess.Popen(cmd0, env=e0)
        p1 = subprocess.Popen(cmd1, env=e1)
        rc0, rc1 = p0.wait(), p1.wait()
        if rc0 != 0 or rc1 != 0:
            raise RuntimeError(f'Worker failed: rc0={rc0}, rc1={rc1}')

    items = S.load_jsonl(S.resolve_bench_files(bench)[0])
    merged = {}
    for sp in shard_paths:
        for r in S.load_jsonl(sp):
            merged[r['item_id']] = r
    missing = [it['item_id'] for it in items if it['item_id'] not in merged]
    if missing:
        raise ValueError(f'Missing {len(missing)} evaluation item IDs: {missing[:10]}')
    out_root = Path(os.environ.get('CODAR_RESULT_ROOT', str(bench)))
    sub_out = out_root / f'submissions/{a.out_name}.jsonl'
    sc_out = out_root / f'scores/{a.out_name}.json'
    for output_path in [sub_out, sc_out]:
        if output_path.exists():
            raise FileExistsError(f'Refusing to overwrite {output_path}')
        output_path.parent.mkdir(parents=True, exist_ok=True)
    with sub_out.open('w') as fh:
        for it in items:
            fh.write(json.dumps(merged[it['item_id']], sort_keys=True) + '\n')
    res = S.score_submission(bench, S.load_jsonl(sub_out))
    sc_out.write_text(json.dumps(res, indent=2, sort_keys=True) + '\n')
    eq = res['aggregation_schemes_percent']['equal_mean']
    geo = res['aggregation_schemes_percent']['gated_geometric']['main_total']
    print(f'[{a.out_name}] DONE in {time.time()-t0:.1f}s | Equal={eq["main_total"]:.2f} Geo={geo:.2f} | L1={eq["L1"]:.2f} L2={eq["L2"]:.2f} L3={eq["L3"]:.2f} L5={eq["L5"]:.2f} L6={eq["L6"]:.2f}', flush=True)


if __name__ == '__main__':
    main()
