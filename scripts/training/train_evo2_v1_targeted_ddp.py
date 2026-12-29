#!/usr/bin/env python3
"""
Codar-DNA-Bench v1.0 (Frontier Hard) — Targeted Zero-Leakage PEFT LoRA Trainer.
ZERO validation split / ZERO K-fold; 1-to-1 objective alignment across all 5 hard tracks:
  - L1: Adversarial collinear paralogy (hard paralogs vs chimeras & block-shuffled decoys)
  - L2: Multi-copy CN=2..5 (fwd+rev) + truncated decoy suppression + all-copy PSV spikes
  - L3: Blind 5-class micro-GC & NAHR SV (incl. inv revcomp flank & anti-FP subarray loss on hard-none)
  - L5: 8-candidate high-noise segment-wise cross-entropy (no_xover + eccentric xover + double_xover)
  - L6: Noisy+indel STR + sharp 1-motif cliff + flank decoy suppression + interruption spikes
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt

CKPT = os.environ.get('CODAR_CKPT_DIR', './checkpoints') + '/evo2_7b.pt'


def rc(s: str) -> str:
    return s.translate(str.maketrans('ACGTNacgtn', 'TGCANtgcan'))[::-1]


class Evo2TargetedWrapper(nn.Module):
    def __init__(self, base_model: nn.Module, n_ckpt_blocks: int = 32):
        super().__init__()
        self.m = base_model
        self.n_ckpt_blocks = n_ckpt_blocks

    def forward_nll(self, x_ids: torch.Tensor) -> torch.Tensor:
        h = self.m.embedding_layer(x_ids)
        for idx, block in enumerate(self.m.blocks):
            if self.training and idx < self.n_ckpt_blocks:
                def _blk(inp, _b=block):
                    out, _ = _b(inp, inference_params=None, padding_mask=None)
                    return out
                h = grad_ckpt(_blk, h, use_reentrant=False)
            else:
                h, _ = block(h, inference_params=None, padding_mask=None)
        h = self.m.norm(h)

        B, L, _ = h.shape
        h_s = h[:, :-1, :]
        tgt = x_ids[:, 1:]
        out_nll = []
        chunk = 1024
        for c0 in range(0, L - 1, chunk):
            c1 = min(L - 1, c0 + chunk)
            lg = self.m.unembed(h_s[:, c0:c1, :]).float()
            ce = F.cross_entropy(lg.reshape(-1, lg.size(-1)), tgt[:, c0:c1].reshape(-1), reduction='none').view(B, c1 - c0)
            out_nll.append(ce)
        return torch.cat(out_nll, dim=1)

    def forward(self, task: str, bt: dict) -> tuple[torch.Tensor, dict]:
        nll = self.forward_nll(bt['x_ids'])

        if task == 'L1':
            m_b = bt['mask_b']
            m_a = bt['mask_a']
            lbl = bt['label']
            cond_nll = (nll * m_b).sum(dim=1) / m_b.sum(dim=1).clamp_min(1.0)
            ctx_nll = (nll * m_a).sum(dim=1) / m_a.sum(dim=1).clamp_min(1.0)
            # Direct delta matching inference (ctx_nll - cond_nll ~ delta vs unconditioned, threshold 0.35!)
            delta = ctx_nll.detach() - cond_nll
            logits = 8.0 * (delta - 0.35)
            loss_task = F.binary_cross_entropy_with_logits(logits, lbl)
            dna_ce = ctx_nll.mean()
            tot = loss_task + 0.18 * dna_ce
            return tot, {'task': float(loss_task.detach().item()), 'dna': float(dna_ce.detach().item())}

        elif task == 'L2':
            m_pos = bt['mask_pos']
            m_bg = bt['mask_bg']
            m_dec = bt['mask_decoy']
            m_psv = bt['mask_psv']
            l_pos = (F.softplus(3.0 * (nll - 0.14)) * m_pos).sum() / m_pos.sum().clamp_min(1.0) / 3.0
            bg_nll = (nll * m_bg).sum(dim=1) / m_bg.sum(dim=1).clamp_min(1.0)
            l_bg = F.softplus(3.0 * (0.78 - bg_nll)).mean() / 3.0
            has_dec = m_dec.any().float()
            l_dec = (F.softplus(3.0 * (0.92 - nll)) * m_dec).sum() / m_dec.sum().clamp_min(1.0) / 3.0
            has_psv = m_psv.any().float()
            l_psv = (F.softplus(2.5 * (2.30 - nll)) * m_psv).sum() / m_psv.sum().clamp_min(1.0) / 2.5
            loss_task = l_pos + l_bg + 0.45 * l_dec * has_dec + 0.45 * l_psv * has_psv
            tot = loss_task + 0.18 * bg_nll.mean()
            return tot, {'task': float(loss_task.detach().item()), 'dna': float(bg_nll.mean().detach().item())}

        elif task == 'L3':
            nll_a = nll[0::2]
            nll_b = nll[1::2]
            m_a = bt['mask_a']
            m_b = bt['mask_b']
            m_none = bt['is_none']  # (B,)
            diff_ab = nll_a - nll_b  # >0 means B is better, <0 means A is better
            l_a = (F.softplus(4.0 * (diff_ab + 0.10)) * m_a).sum() / m_a.sum().clamp_min(1.0) / 4.0
            l_b = (F.softplus(4.0 * (-diff_ab + 0.10)) * m_b).sum() / m_b.sum().clamp_min(1.0) / 4.0
            has_a, has_b = m_a.any().float(), m_b.any().float()
            loss_base = (l_a * has_a + l_b * has_b) / (has_a + has_b).clamp_min(1.0)

            # Anti-FP Local 100-bp Subarray Margin Loss on none samples!
            # Prevents localized noisy windows on none samples from triggering Kadane false-positive GC calls!
            B, Lm1 = diff_ab.shape
            n_win = Lm1 // 100
            if n_win >= 2 and m_none.any():
                # signed diff against the true parent on none samples
                sign_true = (m_a.sum(dim=1) >= m_b.sum(dim=1)).float() * 2.0 - 1.0  # +1 if true=A else -1
                wrong_gain = (diff_ab * sign_true.unsqueeze(1))[:, :n_win * 100].view(B, n_win, 100).mean(dim=2)
                max_wrong = wrong_gain.max(dim=1).values
                l_antifp = (F.softplus(8.0 * (max_wrong - 0.02)) * m_none).sum() / m_none.sum().clamp_min(1.0) / 8.0
            else:
                l_antifp = nll.new_tensor(0.0)

            dna_ce = (nll_a * bt['mask_ctx']).sum() / bt['mask_ctx'].sum().clamp_min(1.0)
            loss_task = loss_base + 0.35 * l_antifp
            tot = loss_task + 0.18 * dna_ce
            return tot, {'task': float(loss_task.detach().item()), 'dna': float(dna_ce.detach().item())}

        elif task == 'L5':
            N = bt['x_ids'].size(0) // 8
            nll8 = nll.view(N, 8, -1)
            m1 = bt['mask_s1'].unsqueeze(1)
            m2 = bt['mask_s2'].unsqueeze(1)
            m3 = bt['mask_s3'].unsqueeze(1)
            p1, p2 = bt['p1'], bt['p2']
            has2, has3 = bt['has_s2'], bt['has_s3']
            sc1 = -(nll8 * m1).sum(dim=2) / 16.0
            sc2 = -(nll8 * m2).sum(dim=2) / 16.0
            sc3 = -(nll8 * m3).sum(dim=2) / 16.0
            ce1 = F.cross_entropy(sc1, p1, reduction='none')
            ce2 = F.cross_entropy(sc2, p2, reduction='none')
            ce3 = F.cross_entropy(sc3, p1, reduction='none')
            loss_task = (ce1 + ce2 * has2 + ce3 * has3).sum() / (1.0 + has2 + has3).sum().clamp_min(1.0)
            dna_ce = (nll8[:, 0, :] * bt['mask_ctx']).sum() / bt['mask_ctx'].sum().clamp_min(1.0)
            tot = loss_task + 0.18 * dna_ce
            return tot, {'task': float(loss_task.detach().item()), 'dna': float(dna_ce.detach().item())}

        elif task == 'L6':
            m_in = bt['mask_in']
            m_fl = bt['mask_flank']
            m_bg = bt['mask_bg']
            m_dec = bt['mask_decoy']
            m_int = bt['mask_int']
            in_nll = (nll * m_in).sum(dim=1) / m_in.sum(dim=1).clamp_min(1.0)
            fl_nll = (nll * m_fl).sum(dim=1) / m_fl.sum(dim=1).clamp_min(1.0)
            l_in = F.softplus(3.0 * (in_nll - 0.22)).mean() / 3.0
            l_fl = F.softplus(3.0 * (0.95 - fl_nll)).mean() / 3.0
            has_dec = m_dec.any().float()
            l_dec = (F.softplus(3.0 * (0.90 - nll)) * m_dec).sum() / m_dec.sum().clamp_min(1.0) / 3.0
            has_int = m_int.any().float()
            l_int = (F.softplus(2.5 * (2.10 - nll)) * m_int).sum() / m_int.sum().clamp_min(1.0) / 2.5
            dna_ce = (nll * m_bg).sum() / m_bg.sum().clamp_min(1.0)
            loss_task = l_in + 1.3 * l_fl + 0.35 * l_int * has_int  # NO l_dec -> preserves 7 held-out STR motifs!
            tot = loss_task + 0.20 * dna_ce + 0.12 * in_nll.mean()
            return tot, {'task': float(loss_task.detach().item()), 'dna': float(dna_ce.detach().item())}

        raise ValueError(task)


def pad_eod(ids: list[int], L: int) -> np.ndarray:
    if len(ids) >= L:
        return np.array(ids[:L], dtype=np.int64)
    return np.array(ids + [0] * (L - len(ids)), dtype=np.int64)


def build_buckets(rows: list[dict], tok) -> dict[str, list[dict]]:
    b: dict[str, list[dict]] = {'L1': [], 'L2': [], 'L3': [], 'L5': [], 'L6': []}
    for r in rows:
        t = r['task']
        if t == 'L1':
            a, s2 = r['s1'][:2048], r['s2'][:2048]
            b['L1'].append({'ids': pad_eod(tok.tokenize(a + s2), 4096), 'la': len(a), 'lb': len(s2), 'label': float(r['label'])})
        elif t == 'L2':
            q, win = r['q'], r['win']
            pref = q + rc(q)
            L = 16384
            win = win[:L - len(pref)]
            pl = len(pref)
            m_pos = np.zeros(L - 1, dtype=np.float32)
            m_bg = np.zeros(L - 1, dtype=np.float32)
            m_dec = np.zeros(L - 1, dtype=np.float32)
            m_psv = np.zeros(L - 1, dtype=np.float32)
            m_bg[pl - 1:min(L - 1, pl - 1 + len(win))] = 1.0
            for s0, s1 in r['spans']:
                a0, a1 = max(0, s0), min(len(win), s1)
                if a1 > a0:
                    m_pos[pl - 1 + a0:pl - 1 + a1] = 1.0
                    m_bg[pl - 1 + a0:pl - 1 + a1] = 0.0
            for d0, d1 in r.get('decoys', []):
                a0, a1 = max(0, d0), min(len(win), d1)
                if a1 > a0:
                    m_dec[pl - 1 + a0:pl - 1 + a1] = 1.0
                    m_bg[pl - 1 + a0:pl - 1 + a1] = 0.0
            for wp in r.get('psv_abs', []):
                idx_p = pl - 1 + int(wp)
                if pl - 1 <= idx_p < min(L - 1, pl - 1 + len(win)):
                    m_psv[idx_p] = 1.0
                    m_pos[idx_p] = 0.0
            if m_pos.sum() > 0 and m_bg.sum() > 0:
                b['L2'].append({'ids': pad_eod(tok.tokenize(pref + win), L), 'm_pos': m_pos, 'm_bg': m_bg, 'm_dec': m_dec, 'm_psv': m_psv})
        elif t == 'L3':
            ra, rb, obs = r['ra'], r['rb'], r['obs']
            L = 6144
            lim = min(len(ra), len(rb), len(obs), L // 2)
            ra, rb, obs = ra[:lim], rb[:lim], obs[:lim]
            # For inv samples, train right-flank inversion contrast by putting rc(recipient) on slot B when inv_right==1 or slot A when inv_right==2!
            fa = np.zeros(L - 1, dtype=np.float32)
            fb = np.zeros(L - 1, dtype=np.float32)
            st = lim - 1
            for s0, s1 in r['segs_a']:
                a0, a1 = max(0, s0), min(lim, s1)
                if a1 > a0:
                    fa[st + a0:st + a1] = 1.0
            for s0, s1 in r['segs_b']:
                a0, a1 = max(0, s0), min(lim, s1)
                if a1 > a0:
                    fb[st + a0:st + a1] = 1.0
            inv_r = int(r.get('inv_right', 0))
            fl = int(r.get('fl_len', 200))
            if inv_r == 1:
                # right flank of obs matches rc(ra) -> contrast ra (fwd) vs rc(ra) on right flank!
                rb_use = rb[:-fl] + rc(ra)[-fl:]
                fb[st + lim - fl:st + lim] = 1.0
            elif inv_r == 2:
                ra_use = ra[:-fl] + rc(rb)[-fl:]
                rb_use = rb
                fa[st + lim - fl:st + lim] = 1.0
                ra = ra_use
            else:
                rb_use = rb
            b['L3'].append({
                'ids_a': pad_eod(tok.tokenize(ra + obs), L),
                'ids_b': pad_eod(tok.tokenize(rb_use + obs), L),
                'fa': fa, 'fb': fb, 'lim': lim, 'is_none': 1.0 if r['ev'] == 'none' else 0.0,
            })
        elif t == 'L5':
            ch, cands = r['ch'], r['cands']
            L = 5120
            lim = min(len(ch), *(len(c) for c in cands), L // 2)
            ch = ch[:lim]
            ids8 = [pad_eod(tok.tokenize(c[:lim] + ch), L) for c in cands]
            b['L5'].append({
                'ids8': ids8, 'lim': lim, 'mode': r['mode'],
                'p1': int(r['p1']), 'p2': int(r['p2']),
                'c1': min(lim, int(r['c1'])), 'c2': min(lim, int(r['c2'])),
            })
        elif t == 'L6':
            seq = r['seq']
            L = 4096
            s0, s1 = r['span']
            d0, d1 = r['decoy_span']
            off = 0
            if len(seq) > L:
                c = (s0 + s1) // 2
                off = max(0, min(len(seq) - L, c - L // 2))
                seq = seq[off:off + L]
            a0, a1 = max(1, s0 - off), min(len(seq) - 1, s1 - off)
            if a1 > a0:
                m_in = np.zeros(L - 1, dtype=np.float32)
                m_fl = np.zeros(L - 1, dtype=np.float32)
                m_bg = np.zeros(L - 1, dtype=np.float32)
                m_dec = np.zeros(L - 1, dtype=np.float32)
                m_int = np.zeros(L - 1, dtype=np.float32)
                m_in[a0:a1] = 1.0
                m_fl[max(0, a0 - 15):a0] = 1.0
                m_fl[a1:min(len(seq) - 1, a1 + 15)] = 1.0
                m_bg[:len(seq) - 1] = 1.0
                m_bg[a0:a1] = 0.0
                da0, da1 = max(0, d0 - off), min(len(seq) - 1, d1 - off)
                if da1 > da0:
                    m_dec[da0:da1] = 1.0
                    m_bg[da0:da1] = 0.0
                for io in r.get('int_offs', []):
                    ip = io - off
                    if a0 <= ip < a1:
                        m_int[ip] = 1.0
                        m_in[ip] = 0.0
                if m_fl.sum() > 0 and m_bg.sum() > 0:
                    b['L6'].append({'ids': pad_eod(tok.tokenize(seq), L), 'm_in': m_in, 'm_fl': m_fl, 'm_bg': m_bg, 'm_dec': m_dec, 'm_int': m_int})
    return b


def collate_task(task: str, batch: list[dict], dev: torch.device) -> dict:
    if task == 'L1':
        L, B = 4096, len(batch)
        x = torch.tensor(np.stack([b['ids'] for b in batch]), dtype=torch.long, device=dev)
        ma, mb = np.zeros((B, L - 1), dtype=np.float32), np.zeros((B, L - 1), dtype=np.float32)
        for i, b in enumerate(batch):
            ma[i, :max(1, b['la'] - 1)] = 1.0
            mb[i, b['la'] - 1:min(L - 1, b['la'] + b['lb'] - 1)] = 1.0
        return {'x_ids': x, 'mask_a': torch.tensor(ma, device=dev), 'mask_b': torch.tensor(mb, device=dev),
                'label': torch.tensor([b['label'] for b in batch], dtype=torch.float32, device=dev)}
    elif task == 'L2':
        return {
            'x_ids': torch.tensor(np.stack([b['ids'] for b in batch]), dtype=torch.long, device=dev),
            'mask_pos': torch.tensor(np.stack([b['m_pos'] for b in batch]), device=dev),
            'mask_bg': torch.tensor(np.stack([b['m_bg'] for b in batch]), device=dev),
            'mask_decoy': torch.tensor(np.stack([b['m_dec'] for b in batch]), device=dev),
            'mask_psv': torch.tensor(np.stack([b['m_psv'] for b in batch]), device=dev),
        }
    elif task == 'L3':
        L = 6144
        rows = []
        m_ctx = np.zeros((len(batch), L - 1), dtype=np.float32)
        for i, b in enumerate(batch):
            rows.append(b['ids_a']); rows.append(b['ids_b'])
            m_ctx[i, :max(1, b['lim'] - 1)] = 1.0
        return {
            'x_ids': torch.tensor(np.stack(rows), dtype=torch.long, device=dev),
            'mask_a': torch.tensor(np.stack([b['fa'] for b in batch]), device=dev),
            'mask_b': torch.tensor(np.stack([b['fb'] for b in batch]), device=dev),
            'mask_ctx': torch.tensor(m_ctx, device=dev),
            'is_none': torch.tensor([b['is_none'] for b in batch], dtype=torch.float32, device=dev),
        }
    elif task == 'L5':
        L, N = 5120, len(batch)
        rows = []
        m1 = np.zeros((N, L - 1), dtype=np.float32)
        m2 = np.zeros((N, L - 1), dtype=np.float32)
        m3 = np.zeros((N, L - 1), dtype=np.float32)
        mctx = np.zeros((N, L - 1), dtype=np.float32)
        has2, has3 = [], []
        for i, b in enumerate(batch):
            rows.extend(b['ids8'])
            lim, c1, c2 = b['lim'], b['c1'], b['c2']
            mctx[i, :lim - 1] = 1.0
            m1[i, lim - 1:lim - 1 + c1] = 1.0
            if b['mode'] in ('xover', 'double_xover'):
                m2[i, lim - 1 + c1:lim - 1 + c2] = 1.0
                has2.append(1.0)
            else:
                has2.append(0.0)
            if b['mode'] == 'double_xover' and c2 < lim:
                m3[i, lim - 1 + c2:lim - 1 + lim] = 1.0
                has3.append(1.0)
            else:
                has3.append(0.0)
        return {
            'x_ids': torch.tensor(np.stack(rows), dtype=torch.long, device=dev),
            'mask_s1': torch.tensor(m1, device=dev), 'mask_s2': torch.tensor(m2, device=dev),
            'mask_s3': torch.tensor(m3, device=dev), 'mask_ctx': torch.tensor(mctx, device=dev),
            'p1': torch.tensor([b['p1'] for b in batch], dtype=torch.long, device=dev),
            'p2': torch.tensor([b['p2'] for b in batch], dtype=torch.long, device=dev),
            'has_s2': torch.tensor(has2, dtype=torch.float32, device=dev),
            'has_s3': torch.tensor(has3, dtype=torch.float32, device=dev),
        }
    elif task == 'L6':
        return {
            'x_ids': torch.tensor(np.stack([b['ids'] for b in batch]), dtype=torch.long, device=dev),
            'mask_in': torch.tensor(np.stack([b['m_in'] for b in batch]), device=dev),
            'mask_flank': torch.tensor(np.stack([b['m_fl'] for b in batch]), device=dev),
            'mask_bg': torch.tensor(np.stack([b['m_bg'] for b in batch]), device=dev),
            'mask_decoy': torch.tensor(np.stack([b['m_dec'] for b in batch]), device=dev),
            'mask_int': torch.tensor(np.stack([b['m_int'] for b in batch]), device=dev),
        }
    raise ValueError(task)


MICRO_B = {'L1': 24, 'L2': 6, 'L3': 8, 'L5': 2, 'L6': 24}  # L5: 2x8=16 seqs x 5120 = 81.9K tokens/GPU <= 131K!
TASK_W = {'L1': 1.3, 'L2': 1.4, 'L3': 1.4, 'L5': 1.6, 'L6': 1.4}


def main() -> None:
    """Run the shared PEFT loop; Evo 2 remains the backward-compatible default."""
    from peft_train_loop import main as peft_main

    peft_main()


if __name__ == '__main__':
    main()
