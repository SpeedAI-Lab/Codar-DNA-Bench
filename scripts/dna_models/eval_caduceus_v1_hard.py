#!/usr/bin/env python3
"""
Bidirectional + Reverse-Complement Equivariant DNA LM Comparator: Caduceus-PS (131k, rcps=True)
Uses exact strided Masked-LM Pseudo-Log-Likelihood (PLL, Salazar et al. 2020; stride=16 -> 6.25% masking,
prefix 100% unmasked!) under the EXACT same readout protocol as Evo 2, PLUS train-only readout calibration!
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForMaskedLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scoring'))
import score_v1_hard as S

CAD_DIR = os.environ.get('CODAR_CKPT_DIR', './checkpoints') + '/caduceus_ps'
BENCH_DEF = os.environ.get('CODAR_BENCH_DIR', str(Path(__file__).resolve().parents[2] / 'data/test'))
TRAIN_JSONL = Path(os.environ.get('CODAR_TRAIN_JSONL', str(Path(__file__).resolve().parents[2] / 'data/train/train_v1_targeted.jsonl')))
WORK_DIR = Path(os.environ.get('CODAR_EXP_DIR', '.')) / 'runs/work'
GPU0_UUID = '0'
GPU1_UUID = '0'

# Character -> Caduceus token ID map (A=7, C=8, G=9, T=10, N=11, MASK=3)
BASE2ID = np.full(128, 11, dtype=np.int64)
for ch, tid in [('A', 7), ('C', 8), ('G', 9), ('T', 10), ('N', 11), ('a', 7), ('c', 8), ('g', 9), ('t', 10), ('n', 11)]:
    BASE2ID[ord(ch)] = tid
MASK_ID = 3


def load_fa(p: Path) -> dict[str, str]:
    out, cur, buf = {}, None, []
    for line in p.read_text().splitlines():
        if line.startswith('>'):
            if cur: out[cur] = ''.join(buf)
            cur, buf = line[1:].strip(), []
        else: buf.append(line.strip())
    if cur: out[cur] = ''.join(buf)
    return out


def uf_groups(segs, edges):
    par = list(range(len(segs)))
    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x
    for a, b in edges:
        ra, rb = find(a), find(b)
        if ra != rb: par[rb] = ra
    g = defaultdict(list)
    for i, iv in enumerate(segs): g[find(i)].append(iv)
    return sorted([sorted(v) for v in g.values()])


class CaduceusPLL:
    def __init__(self, stride: int = 16):
        t0 = time.time()
        self.stride = stride
        self.dev = torch.device('cuda:0')
        self.m = AutoModelForMaskedLM.from_pretrained(CAD_DIR, trust_remote_code=True, torch_dtype=torch.bfloat16).to(self.dev).eval()
        self.peak_gb = 0.0
        n_p = sum(p.numel() for p in self.m.parameters()) / 1e6
        print(f'[Caduceus-PS] Loaded {n_p:.2f}M params (rcps=True, bidir=True, stride={stride}) in {time.time()-t0:.1f}s', flush=True)

    @torch.no_grad()
    def pll_target_region(self, seq: str, target_start: int = 0) -> np.ndarray:
        """Exact strided Masked-LM PLL over seq[target_start:], keeping prefix seq[:target_start] 100% unmasked!"""
        L = len(seq)
        arr = BASE2ID[np.frombuffer(seq.encode('ascii'), dtype=np.uint8)]
        S_st = self.stride
        # Batch all S_st masked copies in 1 forward pass (for L<=16k, 16x16k=256k tokens fits easily in <4 GB!)
        x = torch.tensor(arr, dtype=torch.long, device=self.dev).unsqueeze(0).repeat(S_st, 1)
        pos_idx = torch.arange(target_start, L, device=self.dev)
        out_lp = torch.empty(L - target_start, dtype=torch.float32, device=self.dev)
        for r in range(S_st):
            m_pos = pos_idx[r::S_st]
            if len(m_pos):
                x[r, m_pos] = MASK_ID
        # Chunk along batch dim if sequence is very long (>10k)
        chunk = 16 if L <= 10000 else 8
        for b0 in range(0, S_st, chunk):
            b1 = min(S_st, b0 + chunk)
            logits = self.m(x[b0:b1]).logits.float()  # (B, L, V)
            lp = F.log_softmax(logits, dim=-1)
            for r in range(b0, b1):
                m_pos = pos_idx[r::S_st]
                if len(m_pos):
                    tgt = torch.tensor(arr[m_pos.cpu().numpy()], dtype=torch.long, device=self.dev)
                    out_lp[m_pos - target_start] = lp[r - b0, m_pos, tgt]
            del logits, lp
        self.peak_gb = max(self.peak_gb, torch.cuda.max_memory_allocated() / 1e9)
        return out_lp.cpu().numpy().astype(np.float32)

    @torch.no_grad()
    def cond_delta_pair(self, a: str, b: str, ctl: str, max_side: int = 1024) -> float:
        la, lb = min(len(a), max_side), min(len(b), max_side)
        sa, sb, sc = a[:la], b[:lb], ctl[:la]
        lp_pos = self.pll_target_region(sa + sb, target_start=la)
        lp_neg = self.pll_target_region(sc + sb, target_start=la)
        return float(lp_pos.mean() - lp_neg.mean())


DEFAULT_CALIB = {
    'l1_c': 0.35, 'l1_w': 0.12, 'l1b_thr': 0.38,
    'l2_gthr': 0.48,
    'l3_pen_1sw': 18.0, 'l3_pen_gc': 20.0, 'l3_rc_thr': 0.20,
    'l5_pen_xo': 8.0, 'l5_pen_2xo': 14.0,
    'l6_sm_thr': 0.65, 'l6_snap_thr': 0.72,
}


def fit_train_calib(sc: CaduceusPLL, out_json: Path) -> dict:
    t0 = time.time()
    rng = random.Random(20261207)
    rows = [json.loads(l) for l in TRAIN_JSONL.open() if l.strip()]
    by_t = defaultdict(list)
    for r in rows: by_t[r['task']].append(r)
    rng_ctl = np.random.default_rng(20261231)
    CTL_POOL = ''.join(rng_ctl.choice(list('ACGT'), size=10000))

    # L1
    l1_sub = rng.sample([r for r in by_t['L1'] if r['label'] == 1], 80) + rng.sample([r for r in by_t['L1'] if r['label'] == 0], 80)
    ds, ys = [], []
    for r in l1_sub:
        sa, sb = r['s1'], r['s2']
        ctl = CTL_POOL[:max(len(sa), len(sb))]
        d1 = sc.cond_delta_pair(sa[:1024], sb[:1024], ctl[:1024])
        d2 = sc.cond_delta_pair(sa[-1024:], sb[-1024:], ctl[:1024])
        ds.append(0.5 * (d1 + d2)); ys.append(float(r['label']))
    ds_a, y_a = np.array(ds), np.array(ys)
    best_l1 = (1e9, 0.05, 0.05)
    for c in np.linspace(-0.05, 0.50, 111):
        for w in [0.005, 0.01, 0.02, 0.04, 0.06, 0.10, 0.16]:
            p = 1.0 / (1.0 + np.exp(-np.clip((ds_a - c) / w, -20, 20)))
            br = float(np.mean((p - y_a) ** 2))
            if br < best_l1[0]: best_l1 = (br, float(c), float(w))
    best_f1 = (-1.0, best_l1[1])
    for thr in np.linspace(-0.05, 0.50, 111):
        pr = (ds_a >= thr).astype(int)
        tp = int(((pr == 1) & (y_a == 1)).sum()); fp = int(((pr == 1) & (y_a == 0)).sum()); fn = int(((pr == 0) & (y_a == 1)).sum())
        f1 = 2 * tp / max(1, 2 * tp + fp + fn)
        if f1 > best_f1[0]: best_f1 = (f1, float(thr))
    print(f'[Cad Calib L1] brier={best_l1[0]:.4f} c={best_l1[1]:.4f} w={best_l1[2]:.4f} f1_thr={best_f1[1]:.4f} (f1={best_f1[0]:.3f})', flush=True)

    # L2
    l2_sub = rng.sample(by_t['L2'], 40)
    l2_cache = []
    for r in l2_sub:
        q, win = r['q'], r['win']
        ql = len(q)
        pref = q + S.revcomp(q)
        lp = sc.pll_target_region(pref + win, target_start=len(pref))
        nll = -lp
        gain = float(np.percentile(nll, 75)) - nll
        kw = min(180, max(60, ql // 3))
        sm = np.convolve(gain, np.ones(kw) / kw, mode='same')
        l2_cache.append((sm, ql, len(r['spans'])))
    best_l2 = (-1.0, 0.10)
    for gthr in np.linspace(0.02, 0.60, 59):
        ok = 0
        for sm, ql, tcn in l2_cache:
            act = sm >= gthr; cnt = 0; i = 0
            while i < len(act):
                if act[i]:
                    st = i
                    while i < len(act) and act[i]: i += 1
                    if i - st >= max(180, int(0.60 * ql)): cnt += 1
                else: i += 1
            if max(1, cnt) == tcn: ok += 1
        if ok / len(l2_cache) > best_l2[0]: best_l2 = (ok / len(l2_cache), float(gthr))
    print(f'[Cad Calib L2] gthr={best_l2[1]:.3f} (train CN acc={best_l2[0]:.3f})', flush=True)

    # L3
    l3_sub = []
    for ev in ['gc', 'del', 'dup', 'inv', 'none']:
        l3_sub.extend(rng.sample([r for r in by_t['L3'] if r['ev'] == ev], 12))
    l3_feats = []
    for r in l3_sub:
        ca, cb, obs = r['ra'], r['rb'], r['obs']
        Lmin = min(len(ca), len(cb), len(obs), 3200)
        ca, cb, obs = ca[:Lmin], cb[:Lmin], obs[:Lmin]
        lp_a = sc.pll_target_region(ca + obs, target_start=Lmin)
        lp_b = sc.pll_target_region(cb + obs, target_start=Lmin)
        lp_rca = sc.pll_target_region(S.revcomp(ca) + obs, target_start=Lmin)
        lp_rcb = sc.pll_target_region(S.revcomp(cb) + obs, target_start=Lmin)
        diff = lp_b - lp_a
        sa, sb = float(lp_a.sum()), float(lp_b.sum())
        sc_none = max(sa, sb)
        pref_d = np.concatenate([[0.0], np.cumsum(diff)])
        tot_d = pref_d[-1]
        s_ab = sa + (tot_d - pref_d[150:Lmin - 150])
        s_ba = sb - (tot_d - pref_d[150:Lmin - 150])
        ma, mb = float(s_ab.max()), float(s_ba.max())
        raw_1sw, bdir = (ma, 'A->B') if ma >= mb else (mb, 'B->A')
        rc_gain = max(float(lp_rca[-180:].mean()), float(lp_rcb[-180:].mean())) - max(float(lp_a[-180:].mean()), float(lp_b[-180:].mean()))
        v_arr = diff if sa >= sb else -diff
        best_s, cur_s = 0.0, 0.0
        for val in (v_arr - 0.002):
            cur_s = cur_s + float(val) if cur_s + float(val) > 0 else 0.0
            if cur_s > best_s: best_s = cur_s
        l3_feats.append((r['ev'], sc_none, raw_1sw, bdir, rc_gain, best_s))
    best_l3 = (-1.0, 4.0, 6.0, 0.05)
    for p1 in [1.0, 2.0, 4.0, 8.0, 14.0]:
        for pgc in [1.0, 2.0, 4.0, 8.0, 14.0]:
            for rct in [0.01, 0.03, 0.06, 0.12]:
                ok = 0
                for ev, sc_none, raw_1sw, bdir, rc_gain, best_s in l3_feats:
                    sc_1sw = raw_1sw - p1
                    sc_inv = sc_1sw + (180.0 * rc_gain - 4.0) if rc_gain > rct else -1e18
                    sc_gc = sc_none + best_s - pgc
                    bh = max((sc_none, 'none'), (sc_gc, 'gc'), (sc_1sw, '1sw'), (sc_inv, 'inv'))[1]
                    pred = ('del' if bdir == 'A->B' else 'dup') if bh == '1sw' else bh
                    if pred == ev: ok += 1
                if ok / len(l3_feats) > best_l3[0]: best_l3 = (ok / len(l3_feats), p1, pgc, rct)
    print(f'[Cad Calib L3] pen_1sw={best_l3[1]} pen_gc={best_l3[2]} rc_thr={best_l3[3]} (train acc={best_l3[0]:.3f})', flush=True)

    # L5
    l5_sub = rng.sample(by_t['L5'], 40)
    l5_feats = []
    for r in l5_sub:
        ch = r['ch']; L = len(ch)
        clps = [sc.pll_target_region(c[:L] + ch, target_start=L) for c in r['cands']]
        best_no = max(float(lp.sum()) for lp in clps)
        step = 100; n_b = L // step
        bs = np.array([[float(lp[b * step:(b + 1) * step].sum()) for b in range(n_b)] for lp in clps])
        pref = np.concatenate([np.zeros((8, 1)), np.cumsum(bs, axis=1)], axis=1)
        raw_xo = max(float((pref[p1, 1:n_b] + pref[p2, -1] - pref[p2, 1:n_b]).max()) for p1 in range(8) for p2 in range(8) if p1 != p2)
        raw_2xo = -1e18
        for p1 in range(8):
            bt = pref[p1, -1]
            for p2 in range(8):
                if p1 == p2: continue
                da = bs[p2] - bs[p1]
                for i1 in range(2, n_b - 5):
                    acc = 0.0
                    for i2 in range(i1 + 1, min(n_b - 1, i1 + 17)):
                        acc += float(da[i2 - 1])
                        if i2 - i1 >= 3 and bt + acc > raw_2xo: raw_2xo = bt + acc
        l5_feats.append((r['mode'], best_no, raw_xo, raw_2xo))
    best_l5 = (-1.0, 2.0, 4.0)
    for px in [0.5, 1.0, 2.0, 4.0, 8.0]:
        for p2x in [1.0, 2.0, 4.0, 8.0, 14.0]:
            if p2x <= px: continue
            ok = sum(1 for m, bno, rxo, r2x in l5_feats if max((bno, 'no_xover'), (rxo - px, 'xover'), (r2x - p2x, 'double_xover'))[1] == m)
            if ok / len(l5_feats) > best_l5[0]: best_l5 = (ok / len(l5_feats), px, p2x)
    print(f'[Cad Calib L5] pen_xo={best_l5[1]} pen_2xo={best_l5[2]} (train acc={best_l5[0]:.3f})', flush=True)

    # L6
    l6_sub = rng.sample(by_t['L6'], 50)
    l6_nlls = [(-sc.pll_target_region(r['seq'], target_start=0), r['span']) for r in l6_sub]
    best_l6 = (-1.0, 0.85, 0.95)
    for sthr in [0.45, 0.65, 0.85, 1.00, 1.15]:
        for snthr in [0.55, 0.75, 0.95, 1.10, 1.25]:
            ious = []
            for nll, tsp in l6_nlls:
                sm = np.convolve(nll, np.ones(21) / 21.0, mode='same')
                low = sm < sthr; br = (0, 1200, 1350); i = 0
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
                        if i - st > br[0]: br = (i - st, st, i)
                    else: i += 1
                _, st, en = br
                sm5 = np.convolve(nll, np.ones(5) / 5.0, mode='same')
                bs = np.where(sm5[max(0, st - 25):min(len(nll), st + 25)] < snthr)[0]
                if len(bs): st = max(0, st - 25) + int(bs[0])
                be = np.where(sm5[max(0, en - 25):min(len(nll), en + 25)] < snthr)[0]
                if len(be): en = max(0, en - 25) + int(be[-1]) + 1
                ious.append(S.span_iou([st, en], tsp))
            if float(np.mean(ious)) > best_l6[0]: best_l6 = (float(np.mean(ious)), sthr, snthr)
    print(f'[Cad Calib L6] sm_thr={best_l6[1]} snap_thr={best_l6[2]} (train mean IoU={best_l6[0]:.3f})', flush=True)

    calib = {
        'model': 'Caduceus-PS-131k-rcps',
        'elapsed_sec': round(time.time() - t0, 1),
        'l1_c': round(best_l1[1], 4), 'l1_w': round(best_l1[2], 4), 'l1b_thr': round(best_f1[1], 4),
        'l2_gthr': round(best_l2[1], 4),
        'l3_pen_1sw': best_l3[1], 'l3_pen_gc': best_l3[2], 'l3_rc_thr': best_l3[3],
        'l5_pen_xo': best_l5[1], 'l5_pen_2xo': best_l5[2],
        'l6_sm_thr': best_l6[1], 'l6_snap_thr': best_l6[2],
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(calib, indent=2) + '\n')
    return calib


def eval_shard(bench: Path, shard_idx: int, n_shards: int, out_fixed: Path, out_calib: Path, calib_json: Path) -> None:
    items = S.load_jsonl(bench / 'dataset/items.jsonl')
    seqs = load_fa(bench / 'dataset/seqs.fa')
    my_items = [it for i, it in enumerate(items) if i % n_shards == shard_idx]
    sc = CaduceusPLL(stride=16)
    C_fix = dict(DEFAULT_CALIB)
    C_cal = dict(DEFAULT_CALIB)
    C_cal.update(json.loads(calib_json.read_text()))
    rng_ctl = np.random.default_rng(20261231)
    CTL_POOL = ''.join(rng_ctl.choice(list('ACGT'), size=10000))
    t0 = time.time()
    res_fix, res_cal = {}, {}

    # Compute raw PLLs ONCE and decode with BOTH fixed thresholds and train-calibrated thresholds!
    for idx_it, it in enumerate(my_items):
        iid, lvl, s = it['item_id'], it['level'], seqs[it['seq_id']]
        if lvl == 1 and 't1a' in it['tasks']:
            sa = s[it['payload']['t1a']['a'][0]:it['payload']['t1a']['a'][1]]
            sb = s[it['payload']['t1a']['b'][0]:it['payload']['t1a']['b'][1]]
            ctl = CTL_POOL[:max(len(sa), len(sb))]
            d = 0.5 * (sc.cond_delta_pair(sa[:1024], sb[:1024], ctl[:1024]) + sc.cond_delta_pair(sa[-1024:], sb[-1024:], ctl[:1024]))
            for out_d, C in [(res_fix, C_fix), (res_cal, C_cal)]:
                p = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, (d - C['l1_c']) / C['l1_w']))))
                out_d[iid] = {'item_id': iid, 't1a': {'p': round(p, 5), 'delta': round(d, 5)}}
        elif lvl == 1:
            segs = it['payload']['t1b']['segments']
            subs = [s[x[0]:x[1]] for x in segs]
            ds_e = []
            for i in range(len(subs)):
                for j in range(i + 1, len(subs)):
                    ds_e.append((i, j, sc.cond_delta_pair(subs[i], subs[j], CTL_POOL[:len(subs[i])])))
            for out_d, C in [(res_fix, C_fix), (res_cal, C_cal)]:
                edges = [(i, j) for i, j, d in ds_e if d >= C['l1b_thr']]
                out_d[iid] = {'item_id': iid, 't1b': {'groups': uf_groups(segs, edges)}}
        elif lvl == 2:
            q_iv = it['payload']['t2']['query']
            qseq = s[q_iv[0]:q_iv[1]]; ql = len(qseq)
            pref = qseq + S.revcomp(qseq)
            lp_pos = sc.pll_target_region(pref + s, target_start=len(pref))
            nll = -lp_pos
            gain = float(np.percentile(nll, 75)) - nll
            kw = min(180, max(60, ql // 3))
            sm = np.convolve(gain, np.ones(kw) / kw, mode='same')
            sm9 = np.convolve(nll, np.ones(9) / 9.0, mode='same')
            for out_d, C in [(res_fix, C_fix), (res_cal, C_cal)]:
                active = sm >= C['l2_gthr']; runs = []; i = 0
                while i < len(active):
                    if active[i]:
                        st = i
                        while i < len(active) and active[i]: i += 1
                        lo_w, hi_w = max(0, st - 60), min(len(nll), st + 60)
                        b1 = np.where(sm9[lo_w:hi_w] < float(np.percentile(nll, 35)))[0]
                        if len(b1): st = lo_w + int(b1[0])
                        lo_e, hi_e = max(0, i - 60), min(len(nll), i + 60)
                        b2 = np.where(sm9[lo_e:hi_e] < float(np.percentile(nll, 35)))[0]
                        i_snap = lo_e + int(b2[-1]) + 1 if len(b2) else i
                        if i_snap - st >= max(180, int(0.65 * ql)): runs.append([st, i_snap])
                    else: i += 1
                copies = [q_iv]
                for iv in runs:
                    if not any(max(0, min(iv[1], ex[1]) - max(iv[0], ex[0])) > 0.25 * min(iv[1] - iv[0], ex[1] - ex[0]) for ex in copies):
                        copies.append(iv)
                copies.sort()
                psvs = []
                if len(copies) >= 2:
                    per_pos = {}
                    for c_iv in copies:
                        if c_iv == q_iv: continue
                        c_len = min(ql, c_iv[1] - c_iv[0])
                        if c_len < 150: continue
                        nll_c = -lp_pos[c_iv[0]:c_iv[0] + c_len]
                        med = float(np.median(nll_c))
                        cs_raw = s[c_iv[0]:c_iv[0] + c_len]
                        cs_rc = S.revcomp(s[c_iv[1] - c_len:c_iv[1]])
                        cs, nll_o = (cs_raw, nll_c) if sum(a == b for a, b in zip(qseq[:c_len], cs_raw)) >= sum(a == b for a, b in zip(qseq[:c_len], cs_rc)) else (cs_rc, nll_c[::-1])
                        spikes = np.where(nll_o > max(1.8, med + 1.2))[0]
                        for pos in spikes[:40]:
                            pi = int(pos)
                            if pi < c_len and qseq[pi] != cs[pi]:
                                per_pos.setdefault(pi, [qseq[pi]])
                                if cs[pi] not in per_pos[pi]: per_pos[pi].append(cs[pi])
                    for pos in sorted(per_pos)[:40]:
                        if len(per_pos[pos]) >= 2: psvs.append({'pos': pos, 'alleles': per_pos[pos]})
                out_d[iid] = {'item_id': iid, 't2': {'count': len(copies), 'copies': copies, 'psvs': psvs}}
        elif lvl == 3:
            pl = it['payload']['t3']
            ca = s[pl['copy_A'][0]:pl['copy_A'][1]]; cb = s[pl['copy_B'][0]:pl['copy_B'][1]]; obs = s[pl['observed'][0]:pl['observed'][1]]
            Lmin = min(len(ca), len(cb), len(obs), 3200)
            ca, cb, obs = ca[:Lmin], cb[:Lmin], obs[:Lmin]
            lp_a = sc.pll_target_region(ca + obs, target_start=Lmin)
            lp_b = sc.pll_target_region(cb + obs, target_start=Lmin)
            lp_rca = sc.pll_target_region(S.revcomp(ca) + obs, target_start=Lmin)
            lp_rcb = sc.pll_target_region(S.revcomp(cb) + obs, target_start=Lmin)
            diff = lp_b - lp_a
            sum_a, sum_b = float(lp_a.sum()), float(lp_b.sum())
            sc_none = max(sum_a, sum_b); base_is_a = sum_a >= sum_b
            pref_d = np.concatenate([[0.0], np.cumsum(diff)]); tot_d = pref_d[-1]
            s_ab = sum_a + (tot_d - pref_d[150:Lmin - 150]); s_ba = sum_b - (tot_d - pref_d[150:Lmin - 150])
            k_ab = int(np.argmax(s_ab)) + 150; k_ba = int(np.argmax(s_ba)) + 150
            if float(s_ab[k_ab - 150]) >= float(s_ba[k_ba - 150]):
                raw_1sw, bp1, bdir = float(s_ab[k_ab - 150]), k_ab, 'A->B'
            else:
                raw_1sw, bp1, bdir = float(s_ba[k_ba - 150]), k_ba, 'B->A'
            rc_gain = max(float(lp_rca[-180:].mean()), float(lp_rcb[-180:].mean())) - max(float(lp_a[-180:].mean()), float(lp_b[-180:].mean()))
            v_arr = diff if base_is_a else -diff; gc_donor = 'B' if base_is_a else 'A'
            best_s, bl, br, cur_s, cl = 0.0, 0, 0, 0.0, 0
            for ti, val in enumerate(v_arr - 0.002):
                if cur_s + val > 0: cur_s += float(val)
                else: cur_s, cl = 0.0, ti + 1
                if cur_s > best_s: best_s, bl, br = cur_s, cl, ti
            hw = 80
            for out_d, C in [(res_fix, C_fix), (res_cal, C_cal)]:
                sc_1sw = raw_1sw - float(C['l3_pen_1sw'])
                sc_inv = sc_1sw + (180.0 * rc_gain - 4.0) if rc_gain > float(C['l3_rc_thr']) else -1e18
                sc_gc = sc_none + best_s - float(C['l3_pen_gc'])
                bh = max((sc_none, 'none'), (sc_gc, 'gc'), (sc_1sw, '1sw'), (sc_inv, 'inv'))[1]
                if bh == 'none': rec = {'event': 'none', 'donor': None, 'left_bp': None, 'right_bp': None}
                elif bh == 'gc': rec = {'event': 'gc', 'donor': gc_donor, 'left_bp': [max(0, bl - hw), min(Lmin, bl + hw)], 'right_bp': [max(0, br - hw), min(Lmin, br + hw)]}
                elif bh == 'inv': rec = {'event': 'inv', 'donor': 'B' if float(lp_rca[-180:].mean()) >= float(lp_rcb[-180:].mean()) else 'A', 'left_bp': [max(0, bp1 - hw), min(Lmin, bp1 + hw)], 'right_bp': [max(0, bp1 - hw), min(Lmin, bp1 + hw)]}
                else: rec = {'event': 'del' if bdir == 'A->B' else 'dup', 'donor': 'B' if bdir == 'A->B' else 'A', 'left_bp': [max(0, bp1 - hw), min(Lmin, bp1 + hw)], 'right_bp': [max(0, bp1 - hw), min(Lmin, bp1 + hw)]}
                out_d[iid] = {'item_id': iid, 't3': rec}
        elif lvl == 5:
            pl = it['payload']['t5']
            ch = s[pl['child'][0]:pl['child'][1]]; ch_len = len(ch); n_c = len(pl['candidates'])
            cand_lps = [sc.pll_target_region(s[c[0]:c[1]] + ch, target_start=ch_len) for c in pl['candidates']]
            totals = sorted([(float(lp.sum()), k) for k, lp in enumerate(cand_lps)], key=lambda x: -x[0])
            best_no_sc = totals[0][0]; rank = [k for _, k in totals]
            step = 100; n_b = ch_len // step
            bs = np.array([[float(lp[b * step:(b + 1) * step].sum()) for b in range(n_b)] for lp in cand_lps])
            pref = np.concatenate([np.zeros((n_c, 1)), np.cumsum(bs, axis=1)], axis=1)
            raw_xo = (-1e18, 0, 1, 0)
            for p1 in range(n_c):
                for p2 in range(n_c):
                    if p1 == p2: continue
                    scs = pref[p1, 1:n_b] + (pref[p2, -1] - pref[p2, 1:n_b])
                    ci = int(np.argmax(scs))
                    if float(scs[ci]) > raw_xo[0]: raw_xo = (float(scs[ci]), p1, p2, (ci + 1) * step)
            raw_2xo = (-1e18, 0, 1, 0, 0)
            for p1 in range(n_c):
                bt = pref[p1, -1]
                for p2 in range(n_c):
                    if p1 == p2: continue
                    da = bs[p2] - bs[p1]
                    for i1 in range(2, n_b - 5):
                        acc = 0.0
                        for i2 in range(i1 + 1, min(n_b - 1, i1 + 17)):
                            acc += float(da[i2 - 1])
                            if i2 - i1 >= 3 and bt + acc > raw_2xo[0]:
                                raw_2xo = (bt + acc, p1, p2, i1 * step, i2 * step)
            hw = 100
            for out_d, C in [(res_fix, C_fix), (res_cal, C_cal)]:
                sxo = raw_xo[0] - float(C['l5_pen_xo']); s2xo = raw_2xo[0] - float(C['l5_pen_2xo'])
                bm = max((best_no_sc, 'no_xover'), (sxo, 'xover'), (s2xo, 'double_xover'))[1]
                if bm == 'no_xover':
                    m = best_no_sc - max(totals[1][0], sxo, s2xo)
                    rec5 = {'mode': 'no_xover', 'rank': rank, 'parent2': None, 'switch_bp': None, 'switch_bp_2': None, 'confidence': round(1.0 / (1.0 + math.exp(-max(-20, min(20, m / 6.0)))), 4)}
                elif bm == 'xover':
                    _, p1, p2, sw = raw_xo; m = sxo - max(best_no_sc, s2xo)
                    rec5 = {'mode': 'xover', 'rank': [p1] + [k for k in rank if k != p1], 'parent2': p2, 'switch_bp': [max(0, sw - hw), min(ch_len, sw + hw)], 'switch_bp_2': None, 'confidence': round(1.0 / (1.0 + math.exp(-max(-20, min(20, m / 6.0)))), 4)}
                else:
                    _, p1, p2, sw1, sw2 = raw_2xo; m = s2xo - max(best_no_sc, sxo)
                    rec5 = {'mode': 'double_xover', 'rank': [p1] + [k for k in rank if k != p1], 'parent2': p2, 'switch_bp': [max(0, sw1 - hw), min(ch_len, sw1 + hw)], 'switch_bp_2': [max(0, sw2 - hw), min(ch_len, sw2 + hw)], 'confidence': round(1.0 / (1.0 + math.exp(-max(-20, min(20, m / 6.0)))), 4)}
                out_d[iid] = {'item_id': iid, 't5': rec5}
        elif lvl == 6:
            lp = sc.pll_target_region(s, target_start=0)
            nll = -lp
            sm = np.convolve(nll, np.ones(21) / 21.0, mode='same')
            sm5 = np.convolve(nll, np.ones(5) / 5.0, mode='same')
            cands = it['payload']['t6']['candidate_motifs']
            for out_d, C in [(res_fix, C_fix), (res_cal, C_cal)]:
                low = sm < float(C['l6_sm_thr']); br = (0, 1500, 1650); i = 0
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
                        if i - st > br[0]: br = (i - st, st, i)
                    else: i += 1
                _, st, en = br
                bs = np.where(sm5[max(0, st - 25):min(len(nll), st + 25)] < float(C['l6_snap_thr']))[0]
                if len(bs): st = max(0, st - 25) + int(bs[0])
                be = np.where(sm5[max(0, en - 25):min(len(nll), en + 25)] < float(C['l6_snap_thr']))[0]
                if len(be): en = max(0, en - 25) + int(be[-1]) + 1
                arr_sl = s[st:min(en, st + 240)]
                if len(arr_sl) < 120: arr_sl = (s[st:en] * 4)[:120] if en > st else s[1500:1620]
                arr_sl = arr_sl[:120]
                m_scs = []
                for ci, m in enumerate(cands):
                    pref = (m * (120 // len(m) + 1))[:120]
                    mlp = sc.pll_target_region(pref + arr_sl, target_start=120)
                    m_scs.append((float(mlp.mean()), ci))
                m_scs.sort(reverse=True)
                best_ci = m_scs[0][1]; best_m = cands[best_ci]
                # Composition from interior NLL spikes
                in_nll = nll[st:en] if en > st + 12 else nll[1500:1620]
                med_in = float(np.median(in_nll))
                pks = np.where(in_nll > med_in + 0.85)[0]
                n_pk, lp_i = 0, -99
                for pp in pks:
                    if int(pp) - lp_i >= 10: n_pk += 1; lp_i = int(pp)
                comp = 'pure' if n_pk == 0 else ('interrupted' if n_pk <= 5 else 'compound')
                cnt = max(1, int(round((en - st) / max(1, len(best_m)))))
                out_d[iid] = {'item_id': iid, 't6': {'motif_idx': best_ci, 'canonical_motif': S.canon_motif(best_m), 'composition': comp, 'n_interruptions': min(6, n_pk), 'array_span': [int(st), int(en)], 'copy_number': cnt}}
        if (idx_it + 1) % 50 == 0:
            print(f'[Cad shard {shard_idx}] {idx_it+1}/{len(my_items)} ({time.time()-t0:.1f}s) | peak={sc.peak_gb:.2f}GB', flush=True)

    for out_p, rd in [(out_fixed, res_fix), (out_calib, res_cal)]:
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with out_p.open('w') as fh:
            for it in my_items:
                fh.write(json.dumps(rd[it['item_id']], sort_keys=True) + '\n')
    print(f'[Cad shard {shard_idx}] ALL {len(my_items)} items DONE in {time.time()-t0:.1f}s | peak={sc.peak_gb:.2f}GB', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bench', default=BENCH_DEF)
    ap.add_argument('--shard', type=int, default=-1)
    ap.add_argument('--n-shards', type=int, default=2)
    ap.add_argument('--fit-calib', default='')
    ap.add_argument('--calib-json', default='')
    ap.add_argument('--out-fixed', default='')
    ap.add_argument('--out-calib', default='')
    a = ap.parse_args()
    bench = Path(a.bench)
    if a.fit_calib:
        sc = CaduceusPLL(stride=16)
        fit_train_calib(sc, Path(a.fit_calib))
        return
    if a.shard >= 0:
        eval_shard(bench, a.shard, a.n_shards, Path(a.out_fixed), Path(a.out_calib), Path(a.calib_json))
        return

    WORK_DIR.mkdir(parents=True, exist_ok=True)
    cal_j = WORK_DIR / 'caduceus_ps_calib_train.json'
    env0 = dict(os.environ, CUDA_VISIBLE_DEVICES=GPU0_UUID)
    env1 = dict(os.environ, CUDA_VISIBLE_DEVICES=GPU1_UUID)
    print('[Caduceus Coordinator] Step 1: Fit train-only calibrator on GPU 0...', flush=True)
    subprocess.run([sys.executable, __file__, '--fit-calib', str(cal_j)], env=env0, check=True)
    print('[Caduceus Coordinator] Step 2: Parallel 2-GPU eval (GPU 0 & GPU 1) for Fixed + Train-Calib...', flush=True)
    f0, f1 = WORK_DIR / 'cad_fix_s0.jsonl', WORK_DIR / 'cad_fix_s1.jsonl'
    c0, c1 = WORK_DIR / 'cad_cal_s0.jsonl', WORK_DIR / 'cad_cal_s1.jsonl'
    p0 = subprocess.Popen([sys.executable, __file__, '--shard', '0', '--n-shards', '2', '--calib-json', str(cal_j), '--out-fixed', str(f0), '--out-calib', str(c0)], env=env0)
    p1 = subprocess.Popen([sys.executable, __file__, '--shard', '1', '--n-shards', '2', '--calib-json', str(cal_j), '--out-fixed', str(f1), '--out-calib', str(c1)], env=env1)
    assert p0.wait() == 0 and p1.wait() == 0
    items = S.load_jsonl(bench / 'dataset/items.jsonl')
    for tag, s0, s1 in [('caduceus_ps', f0, f1), ('caduceus_ps_traincalib', c0, c1)]:
        merged = {}
        for sp in (s0, s1):
            for r in S.load_jsonl(sp): merged[r['item_id']] = r
        sub_p = bench / f'submissions/{tag}.jsonl'
        with sub_p.open('w') as fh:
            for it in items: fh.write(json.dumps(merged[it['item_id']], sort_keys=True) + '\n')
        res = S.score_submission(bench, S.load_jsonl(sub_p))
        (bench / f'scores/{tag}.json').write_text(json.dumps(res, indent=2, sort_keys=True) + '\n')
        eq = res['aggregation_schemes_percent']['equal_mean']
        geo = res['aggregation_schemes_percent']['gated_geometric']['main_total']
        print(f'=== {tag} === Equal={eq["main_total"]:.2f} Geo={geo:.2f} | L1={eq["L1"]:.2f} L2={eq["L2"]:.2f} L3={eq["L3"]:.2f} L5={eq["L5"]:.2f} L6={eq["L6"]:.2f}', flush=True)


if __name__ == '__main__':
    main()
