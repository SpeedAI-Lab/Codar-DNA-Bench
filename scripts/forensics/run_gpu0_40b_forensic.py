#!/usr/bin/env python3
"""
Self-gating GPU-0 Forensic Audit: Why did Evo 2 40B score lower than Evo 2 7B?
Strictly confined to physical GPU 0 (UUID 0)
and authorized write root ${CODAR_WORK_ROOT:-.}.

Tests ALL hypotheses decisively:
  H1 (GRCh38 Memorization / Baseline Cancellation):
      - Decompose T1a into lp_pos=log P(b|a), lp_neg=log P(b|ctl), lp_uncond=log P(b).
      - Run 20-pair SYNTHETIC random-DNA control (12% diverged paralog vs 24-bp shuffled, ZERO GRCh38 exposure!).
      - Measure T5 GRCh38 flank NLL vs STR repeat NLL on 40B-failed T5 items + test tighter/relative thresholds!
      - Measure T2 spacer bg_q75 NLL vs copy NLL on 40B-failed T2 items!
  H2 (Inference / FP8 / Batching / Multi-GPU / BOS Bug):
      - Single-GPU (GPU 0), batch_size=1 (no padding), comparing TE FP8 (default) vs PURE BF16 (use_fp8=False),
        plus prepend_bos=True check on worst T1a items!
  H3 (Overhang Sensitivity):
      - Strip 8% random flank overhangs from the 50 T1a hard paralogs.
"""
from __future__ import annotations

import gc
import json
import math
import os
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

GPU0_UUID = '0'
ROOT = Path(os.environ.get('CODAR_WORK_ROOT', str(Path(__file__).resolve().parents[2])))
OUT_DIR = ROOT / 'experiments/codar-dna-bench-v1-hard/runs/p0_audit'
OUT_DIR.mkdir(parents=True, exist_ok=True)

os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0')
os.environ['TMPDIR'] = str(ROOT / 'runtime/tmp')
os.environ['TORCH_EXTENSIONS_DIR'] = str(ROOT / 'runtime/cache/cuda')
os.environ['TRITON_CACHE_DIR'] = str(ROOT / 'runtime/cache/triton')
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

BENCH = ROOT / 'benchmarks/Codar-DNA-Bench-v1-hard'
CKPT_7B = str(ROOT / 'runtime/checkpoints/evo2_7b/bda0089f92582d5baabf0f22d9fc85f3588f6b58/evo2_7b.pt')
CKPT_7B_BASE = str(ROOT / 'runtime/checkpoints/evo2_7b_base/074097e9dc788e8bfe045d6495b9f6153a7c6bfc/evo2_7b_base.pt')
CKPT_40B = str(ROOT / 'runtime/checkpoints/evo2_40b/d529aa57c30771814217ad89baaeaf6e2315c7d7/evo2_40b.pt')

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'dna_models'))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'common'))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scoring'))
import score_v1_hard as S
import v2lib as V


def gpu0_mem_used_mib() -> int:
    out = subprocess.check_output(
        ['nvidia-smi', f'--id={GPU0_UUID}', '--query-gpu=memory.used', '--format=csv,noheader,nounits'],
        text=True,
    ).strip()
    return int(out.splitlines()[0].strip())


def wait_for_gpu0(max_wait_sec: int = 3000) -> None:
    t0 = time.time()
    while True:
        used = gpu0_mem_used_mib()
        if used < 500:
            print(f'[GPU0 Gate] GPU 0 is FREE ({used} MiB used) after waiting {time.time()-t0:.0f}s! Starting forensic suite...', flush=True)
            return
        if time.time() - t0 > max_wait_sec:
            raise RuntimeError(f'GPU 0 stayed busy ({used} MiB) past {max_wait_sec}s')
        print(f'[GPU0 Gate] Waiting for GPU 0 ({used} MiB used, elapsed {time.time()-t0:.0f}s)...', flush=True)
        time.sleep(20)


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


def make_synthetic_controls(n: int = 20, L: int = 1200) -> list[dict]:
    """20 random DNA sequences (ZERO GRCh38 pretraining exposure!):
    paired with (a) 12%-diverged collinear paralog (matching hard paralogs) and
    (b) 24-bp block-shuffled copy of the same sequence."""
    rng = np.random.default_rng(20261214)
    bases = np.array(list('ACGT'))
    out = []
    for i in range(n):
        a = ''.join(rng.choice(bases, size=L))
        # Collinear 12% diverged paralog (+ 1.5% noise ~ 13.5% total divergence, matching T1a hard paralogs!)
        arr = list(a)
        mut_mask = rng.random(L) < 0.135
        for pos in np.where(mut_mask)[0]:
            arr[pos] = str(rng.choice([b for b in 'ACGT' if b != arr[pos]]))
        b_par = ''.join(arr)
        # 24-bp block-shuffled copy with 1.5% noise (matching T1a B_block_shuffled!)
        arr2 = list(a)
        for pos in np.where(rng.random(L) < 0.015)[0]:
            arr2[pos] = str(rng.choice([b for b in 'ACGT' if b != arr2[pos]]))
        s2 = ''.join(arr2)
        blks = [s2[j:j + 24] for j in range(0, L, 24)]
        rng.shuffle(blks)
        b_shuf = ''.join(blks)
        out.append({'id': f'SYN-{i+1:02d}', 'a': a, 'b_par': b_par, 'b_shuf': b_shuf})
    return out


def main():
    wait_for_gpu0()

    import torch
    import torch.nn.functional as F
    import pkgutil
    import yaml
    from vortex.model.model import StripedHyena
    from vortex.model.utils import dotdict, load_checkpoint
    from evo2.models import CONFIG_MAP, CharLevelTokenizer

    items = S.load_jsonl(BENCH / 'dataset/items.jsonl')
    ans_map = {r['item_id']: r for r in S.load_jsonl(BENCH / 'private/answers.jsonl')}
    seqs = load_fa(BENCH / 'dataset/seqs.fa')
    sub7 = {r['item_id']: r for r in S.load_jsonl(BENCH / 'submissions/evo2_7b_base.jsonl')}
    sub40 = {r['item_id']: r for r in S.load_jsonl(BENCH / 'submissions/evo2_40b_base.jsonl')}

    rng_ctl = np.random.default_rng(20261231)
    CTL_POOL = ''.join(rng_ctl.choice(list('ACGT'), size=10000))

    l1a_items = [it for it in items if it['level'] == 1 and 't1a' in it['tasks']]
    t2_failed = [it for it in items if it['level'] == 2
                 and S.score_l2_item(ans_map[it['item_id']]['truth']['t2'], sub7[it['item_id']]['t2'])['count_exact'] == 1.0
                 and S.score_l2_item(ans_map[it['item_id']]['truth']['t2'], sub40[it['item_id']]['t2'])['count_exact'] == 0.0]
    t3_failed = [it for it in items if it['level'] == 3
                 and sub7[it['item_id']]['t3']['event'] == ans_map[it['item_id']]['truth']['t3']['event']
                 and sub40[it['item_id']]['t3']['event'] != ans_map[it['item_id']]['truth']['t3']['event']]
    t5_failed = [it for it in items if it['level'] == 6
                 and S.score_l6_item(ans_map[it['item_id']]['truth']['t6'], sub7[it['item_id']]['t6'], it['payload']['t6']['candidate_motifs'], False)['motif_ok'] == 1.0
                 and S.score_l6_item(ans_map[it['item_id']]['truth']['t6'], sub40[it['item_id']]['t6'], it['payload']['t6']['candidate_motifs'], False)['motif_ok'] == 0.0]
    l6_all = [it for it in items if it['level'] == 6]
    syn_controls = make_synthetic_controls(n=20, L=1200)

    print(f'Targets: L1A=100, SYN=20, T2_failed={len(t2_failed)}, T3_failed={len(t3_failed)}, T5_failed={len(t5_failed)}, T5_all={len(l6_all)}', flush=True)

    @torch.no_grad()
    def seq_lp(model, tok, s: str, prepend_bos: bool = False) -> np.ndarray:
        toks = tok.tokenize(s)
        if prepend_bos:
            toks = [tok.eod_id] + toks
        x = torch.tensor([toks], dtype=torch.long, device='cuda:0')
        logits, _ = model(x)
        lp = F.log_softmax(logits[:, :-1, :].float(), dim=-1)
        tgt = x[:, 1:].to(logits.device).unsqueeze(-1)
        arr = lp.gather(-1, tgt).squeeze(-1)[0].cpu().numpy().astype(np.float32)
        del x, logits, lp, tgt
        return arr[1:] if prepend_bos else arr

    def load_model(model_name: str, ckpt_path: str, use_fp8: bool):
        t0 = time.time()
        cfg = yaml.safe_load(pkgutil.get_data('evo2', CONFIG_MAP[model_name]))
        gc_cfg = dotdict(cfg, Loader=yaml.FullLoader)
        gc_cfg.use_fp8_input_projections = bool(use_fp8)
        m = StripedHyena(gc_cfg)
        load_checkpoint(m, ckpt_path)
        m.eval()
        print(f'[Loaded {model_name} fp8={use_fp8}] {time.time()-t0:.1f}s | VRAM={torch.cuda.memory_allocated()/1e9:.2f}GB', flush=True)
        return m, CharLevelTokenizer(512)

    def eval_t1a_and_syn(m, tok, tag: str, check_overhang: bool = True, check_bos: bool = False) -> dict:
        t0 = time.time()
        by_tier = defaultdict(lambda: defaultdict(list))
        s_delta, s_pos, s_unc, s_noovh, ys = [], [], [], [], []
        rows = []
        for it in l1a_items:
            iid = it['item_id']
            tier = ans_map[iid]['meta']['tier']
            y = int(ans_map[iid]['truth']['t1a']['y'])
            s = seqs[it['seq_id']]
            sa = s[it['payload']['t1a']['a'][0]:it['payload']['t1a']['a'][1]]
            sb = s[it['payload']['t1a']['b'][0]:it['payload']['t1a']['b'][1]]
            ctl = CTL_POOL[:max(len(sa), len(sb))]
            lps, lns, lus = [], [], []
            for a_w, b_w in [(sa[:1024], sb[:1024]), (sa[-1024:], sb[-1024:])]:
                la, lb = len(a_w), len(b_w)
                c_w = ctl[:la]
                lps.append(float(seq_lp(m, tok, a_w + b_w)[la - 1:la - 1 + lb].mean()))
                lns.append(float(seq_lp(m, tok, c_w + b_w)[la - 1:la - 1 + lb].mean()))
                lus.append(float(seq_lp(m, tok, b_w).mean()))
            lp_p, lp_n, lp_u = 0.5 * sum(lps), 0.5 * sum(lns), 0.5 * sum(lus)
            d = lp_p - lp_n
            du = lp_p - lp_u

            d_no = d
            if check_overhang and tier == 'A_hard_paralog':
                tr_a, tr_b = int(len(sa) * 0.05), int(len(sb) * 0.05)
                sa2, sb2 = sa[tr_a:len(sa) - tr_a], sb[tr_b:len(sb) - tr_b]
                lp2, ln2 = [], []
                for a_w, b_w in [(sa2[:1024], sb2[:1024]), (sa2[-1024:], sb2[-1024:])]:
                    la, lb = len(a_w), len(b_w)
                    c_w = ctl[:la]
                    lp2.append(float(seq_lp(m, tok, a_w + b_w)[la - 1:la - 1 + lb].mean()))
                    ln2.append(float(seq_lp(m, tok, c_w + b_w)[la - 1:la - 1 + lb].mean()))
                d_no = 0.5 * sum(lp2) - 0.5 * sum(ln2)
                by_tier[tier]['lp_pos_no_ovh'].append(0.5 * sum(lp2))
                by_tier[tier]['lp_neg_no_ovh'].append(0.5 * sum(ln2))

            by_tier[tier]['lp_pos'].append(lp_p)
            by_tier[tier]['lp_neg'].append(lp_n)
            by_tier[tier]['lp_unc'].append(lp_u)
            by_tier[tier]['delta'].append(d)
            by_tier[tier]['delta_unc'].append(du)
            by_tier[tier]['delta_no_ovh'].append(d_no)
            s_delta.append(d); s_pos.append(lp_p); s_unc.append(du); s_noovh.append(d_no); ys.append(y)
            rows.append({
                'id': iid, 'locus': it['locus_id'], 'tier': tier,
                'lp_pos': round(lp_p, 4), 'lp_neg': round(lp_n, 4), 'lp_unc': round(lp_u, 4),
                'delta': round(d, 4), 'delta_no_ovh': round(d_no, 4),
                'orig_7b_d': sub7[iid]['t1a']['delta'], 'orig_40b_d': sub40[iid]['t1a']['delta'],
            })

        # Synthetic non-GRCh38 control!
        syn_par_p, syn_par_n, syn_par_d = [], [], []
        syn_sh_p, syn_sh_n, syn_sh_d = [], [], []
        for sc_it in syn_controls:
            a, bp, bs = sc_it['a'][:1024], sc_it['b_par'][:1024], sc_it['b_shuf'][:1024]
            c = CTL_POOL[:1024]
            pp = float(seq_lp(m, tok, a + bp)[1023:2047].mean())
            pn = float(seq_lp(m, tok, c + bp)[1023:2047].mean())
            sp = float(seq_lp(m, tok, a + bs)[1023:2047].mean())
            sn = float(seq_lp(m, tok, c + bs)[1023:2047].mean())
            syn_par_p.append(pp); syn_par_n.append(pn); syn_par_d.append(pp - pn)
            syn_sh_p.append(sp); syn_sh_n.append(sn); syn_sh_d.append(sp - sn)
        syn_auc = S.auroc(syn_par_d + syn_sh_d, [1] * len(syn_par_d) + [0] * len(syn_sh_d))

        bos_check = []
        if check_bos:
            # Test prepend_bos=True on 5 worst hard paralogs + 5 shuffled decoys
            sample_ids = ['L1A-0010', 'L1A-0027', 'L1A-0001', 'L1A-0002', 'L1A-0029',
                          'L1A-0080', 'L1A-0093', 'L1A-0100', 'L1A-0089', 'L1A-0097']
            id_to_it = {it['item_id']: it for it in l1a_items}
            for iid in sample_ids:
                it = id_to_it[iid]
                s = seqs[it['seq_id']]
                sa = s[it['payload']['t1a']['a'][0]:it['payload']['t1a']['a'][1]][:1024]
                sb = s[it['payload']['t1a']['b'][0]:it['payload']['t1a']['b'][1]][:1024]
                c = CTL_POOL[:len(sa)]
                lp_p_b = float(seq_lp(m, tok, sa + sb, prepend_bos=True)[len(sa) - 1:len(sa) - 1 + len(sb)].mean())
                lp_n_b = float(seq_lp(m, tok, c + sb, prepend_bos=True)[len(sa) - 1:len(sa) - 1 + len(sb)].mean())
                bos_check.append({'id': iid, 'tier': ans_map[iid]['meta']['tier'],
                                  'bos_lp_pos': round(lp_p_b, 4), 'bos_lp_neg': round(lp_n_b, 4),
                                  'bos_delta': round(lp_p_b - lp_n_b, 4)})

        summary = {
            'tag': tag,
            'elapsed_sec': round(time.time() - t0, 1),
            'auroc_delta': round(S.auroc(s_delta, ys), 4),
            'auroc_lp_pos': round(S.auroc(s_pos, ys), 4),
            'auroc_pos_minus_unc': round(S.auroc(s_unc, ys), 4),
            'auroc_no_ovh': round(S.auroc(s_noovh, ys), 4),
            'by_tier': {
                t: {k: round(float(np.mean(v)), 4) for k, v in d.items()}
                for t, d in by_tier.items()
            },
            'synthetic_non_grch38': {
                'paralog_lp_pos': round(float(np.mean(syn_par_p)), 4),
                'paralog_lp_neg': round(float(np.mean(syn_par_n)), 4),
                'paralog_delta': round(float(np.mean(syn_par_d)), 4),
                'shuffled_lp_pos': round(float(np.mean(syn_sh_p)), 4),
                'shuffled_lp_neg': round(float(np.mean(syn_sh_n)), 4),
                'shuffled_delta': round(float(np.mean(syn_sh_d)), 4),
                'synthetic_auroc': round(syn_auc, 4),
            },
            'bos_check': bos_check,
            'rows': rows,
        }
        print(f'\n========== {tag} ({summary["elapsed_sec"]}s) ==========', flush=True)
        for t in ['A_hard_paralog', 'B_partial_chimera', 'B_block_shuffled']:
            print(f'  {t:18s}: {summary["by_tier"][t]}', flush=True)
        print(f'  REAL AUROC: delta={summary["auroc_delta"]} | lp_pos={summary["auroc_lp_pos"]} | pos-unc={summary["auroc_pos_minus_unc"]} | no_ovh={summary["auroc_no_ovh"]}', flush=True)
        print(f'  SYNTHETIC (ZERO GRCh38): {summary["synthetic_non_grch38"]}', flush=True)
        if bos_check:
            print(f'  BOS check (5 hard vs 5 shuf): {[(x["id"], x["bos_delta"]) for x in bos_check]}', flush=True)
        return summary

    def eval_failed_t2_t3_t5(m, tok, tag: str, run_all_t5: bool = False) -> dict:
        out = {'tag': tag, 't2': [], 't3': [], 't5_failed': [], 't5_threshold_sweep': {}}
        # T2 failed (7 items)
        for it in t2_failed:
            s = seqs[it['seq_id']]
            q_iv = it['payload']['t2']['query']
            qseq = s[q_iv[0]:q_iv[1]]
            ql = len(qseq)
            pref = qseq + V.revcomp(qseq)
            plen = len(pref)
            nll = -seq_lp(m, tok, pref + s)[plen - 1:plen - 1 + len(s)]
            bg_ref = float(np.percentile(nll, 75))
            gain = bg_ref - nll
            kw = min(180, max(60, ql // 3))
            sm = np.convolve(gain, np.ones(kw) / kw, mode='same')
            # Measure mean NLL on true copies vs spacer background!
            t_cps = ans_map[it['item_id']]['truth']['t2']['copies']
            mask = np.zeros(len(nll), dtype=bool)
            for a, b in t_cps:
                mask[a:b] = True
            copy_nll = float(nll[mask].mean())
            spacer_nll = float(nll[~mask].mean())
            # Standard threshold 0.48 + check sweep
            def count_at(thr):
                active = sm >= thr
                runs, i = [], 0
                while i < len(active):
                    if active[i]:
                        st = i
                        while i < len(active) and active[i]: i += 1
                        sm9 = np.convolve(nll, np.ones(9) / 9.0, mode='same')
                        b1 = np.where(sm9[max(0, st - 60):min(len(nll), st + 60)] < 0.65)[0]
                        if len(b1): st = max(0, st - 60) + int(b1[0])
                        b2 = np.where(sm9[max(0, i - 60):min(len(nll), i + 60)] < 0.65)[0]
                        i_s = max(0, i - 60) + int(b2[-1]) + 1 if len(b2) else i
                        if i_s - st >= max(180, int(0.65 * ql)): runs.append([st, i_s])
                    else: i += 1
                cps = [q_iv]
                for iv in runs:
                    if not any(max(0, min(iv[1], ex[1]) - max(iv[0], ex[0])) > 0.25 * min(iv[1] - iv[0], ex[1] - ex[0]) for ex in cps):
                        cps.append(iv)
                return len(cps)
            tr_cn = ans_map[it['item_id']]['truth']['t2']['count']
            rec = {
                'id': it['item_id'], 'true_cn': tr_cn,
                'pred_048': count_at(0.48), 'orig_40b': sub40[it['item_id']]['t2']['count'],
                'bg_q75': round(bg_ref, 4), 'spacer_nll': round(spacer_nll, 4), 'copy_nll': round(copy_nll, 4),
            }
            out['t2'].append(rec)
            print(f'  [{tag}] T2 {rec}', flush=True)

        # T3 failed (5 items)
        for it in t3_failed:
            s = seqs[it['seq_id']]; pl = it['payload']['t3']
            ca, cb, obs = s[pl['copy_A'][0]:pl['copy_A'][1]], s[pl['copy_B'][0]:pl['copy_B'][1]], s[pl['observed'][0]:pl['observed'][1]]
            Lmin = min(len(ca), len(cb), len(obs), 3200)
            ca, cb, obs = ca[:Lmin], cb[:Lmin], obs[:Lmin]
            lp_a = seq_lp(m, tok, ca + obs)[Lmin - 1:2 * Lmin - 1]
            lp_b = seq_lp(m, tok, cb + obs)[Lmin - 1:2 * Lmin - 1]
            diff = lp_b - lp_a
            sum_a, sum_b = float(lp_a.sum()), float(lp_b.sum())
            sc_none = max(sum_a, sum_b); base_is_a = sum_a >= sum_b
            pref_d = np.concatenate([[0.0], np.cumsum(diff)]); tot_d = pref_d[-1]
            s_ab = sum_a + (tot_d - pref_d[150:Lmin - 150])
            s_ba = sum_b - (tot_d - pref_d[150:Lmin - 150])
            raw_1sw = max(float(s_ab.max()), float(s_ba.max()))
            bdir = 'A->B' if float(s_ab.max()) >= float(s_ba.max()) else 'B->A'
            v_arr = diff if base_is_a else -diff
            best_s, cur_s = 0.0, 0.0
            for val in (v_arr - 0.004):
                cur_s = cur_s + float(val) if cur_s + float(val) > 0 else 0.0
                if cur_s > best_s: best_s = cur_s
            def pred_at(pen_1sw, pen_gc):
                bh = max((sc_none, 'none'), (sc_none + best_s - pen_gc, 'gc'), (raw_1sw - pen_1sw, '1sw'))[1]
                return ('del' if bdir == 'A->B' else 'dup') if bh == '1sw' else bh
            tr_ev = ans_map[it['item_id']]['truth']['t3']['event']
            rec = {
                'id': it['item_id'], 'true': tr_ev,
                'pred_fix': pred_at(18.0, 20.0), 'pred_cal': pred_at(6.0, 10.0),
                'orig_40b': sub40[it['item_id']]['t3']['event'],
                'gc_gain': round(best_s, 2), 'sw_gain': round(raw_1sw - sc_none, 2),
                'mean_nll_obs': round(float(-max(lp_a.mean(), lp_b.mean())), 4),
            }
            out['t3'].append(rec)
            print(f'  [{tag}] T3 {rec}', flush=True)

        # T5: inspect flank NLL vs repeat NLL on the 10 failed items (and sweep thresholds across all 75 T5 items if run_all_t5!)
        t5_list = l6_all if run_all_t5 else t5_failed
        failed_ids = {it['item_id'] for it in t5_failed}
        t5_nlls = []
        for it in t5_list:
            wseq = seqs[it['seq_id']]
            nll = -seq_lp(m, tok, wseq)
            tsp = ans_map[it['item_id']]['truth']['t6']['array_span']
            flank_mask = np.ones(len(nll), dtype=bool)
            flank_mask[tsp[0]:tsp[1]] = False
            flank_nll = float(nll[flank_mask].mean())
            flank_p10 = float(np.percentile(nll[flank_mask], 10))
            flank_frac_lt065 = float((np.convolve(nll, np.ones(21)/21.0, mode='same')[flank_mask] < 0.65).mean())
            rep_nll = float(nll[tsp[0]:tsp[1]].mean())
            t5_nlls.append((it, wseq, nll, tsp))
            if it['item_id'] in failed_ids:
                rec = {
                    'id': it['item_id'], 'gene': ans_map[it['item_id']]['meta']['gene'],
                    'true_motif': ans_map[it['item_id']]['truth']['t6']['canonical_motif'],
                    'orig_40b_motif': sub40[it['item_id']]['t6']['canonical_motif'],
                    'true_span': tsp, 'orig_40b_span': sub40[it['item_id']]['t6']['array_span'],
                    'flank_mean_nll': round(flank_nll, 4), 'flank_p10_nll': round(flank_p10, 4),
                    'flank_frac_sm_lt_065': round(flank_frac_lt065, 4), 'repeat_mean_nll': round(rep_nll, 4),
                }
                out['t5_failed'].append(rec)
                print(f'  [{tag}] T5 {rec}', flush=True)

        if run_all_t5:
            for thr in [0.25, 0.35, 0.45, 0.55, 0.65]:
                ious, b1ms = [], []
                for it, wseq, nll, tsp in t5_nlls:
                    sm = np.convolve(nll, np.ones(21) / 21.0, mode='same')
                    low = sm < thr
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
                    ml = max(1, len(ans_map[it['item_id']]['truth']['t6']['canonical_motif']))
                    ious.append(S.span_iou([st, en], tsp))
                    b1ms.append(1.0 if (abs(st - tsp[0]) <= ml and abs(en - tsp[1]) <= ml) else 0.0)
                out['t5_threshold_sweep'][str(thr)] = {'mean_iou': round(float(np.mean(ious)), 4), 'b1m': round(float(np.mean(b1ms)), 4)}
            print(f'  [{tag}] T5 75-item threshold sweep: {out["t5_threshold_sweep"]}', flush=True)
        return out

    all_res = {}

    # 1. Evo 2 7B (1M, FP8=True)
    m7, tok = load_model('evo2_7b', CKPT_7B, use_fp8=True)
    all_res['evo2_7b_fp8'] = eval_t1a_and_syn(m7, tok, 'Evo2-7B (1M, FP8=True, bs=1)')
    all_res['evo2_7b_failed_ref'] = eval_failed_t2_t3_t5(m7, tok, 'Evo2-7B FP8', run_all_t5=True)
    del m7; gc.collect(); torch.cuda.empty_cache()

    # 2. Evo 2 7B (1M, Pure BF16 FP8=False)
    m7_bf16, tok = load_model('evo2_7b', CKPT_7B, use_fp8=False)
    all_res['evo2_7b_bf16'] = eval_t1a_and_syn(m7_bf16, tok, 'Evo2-7B (1M, Pure BF16 FP8=False, bs=1)', check_overhang=False)
    del m7_bf16; gc.collect(); torch.cuda.empty_cache()

    # 3. Evo 2 7B Base (8K, FP8=True)
    m7b, tok = load_model('evo2_7b_base', CKPT_7B_BASE, use_fp8=True)
    all_res['evo2_7b_8k'] = eval_t1a_and_syn(m7b, tok, 'Evo2-7B-Base (8K, FP8=True, bs=1)', check_overhang=False)
    del m7b; gc.collect(); torch.cuda.empty_cache()

    # 4. Evo 2 40B (1M, FP8=True, SINGLE GPU 0, bs=1)
    m40_fp8, tok = load_model('evo2_40b', CKPT_40B, use_fp8=True)
    all_res['evo2_40b_fp8'] = eval_t1a_and_syn(m40_fp8, tok, 'Evo2-40B (1M, FP8=True, SINGLE GPU 0, bs=1)', check_overhang=True, check_bos=True)
    all_res['evo2_40b_fp8_failed'] = eval_failed_t2_t3_t5(m40_fp8, tok, 'Evo2-40B FP8 bs=1', run_all_t5=True)
    del m40_fp8; gc.collect(); torch.cuda.empty_cache()

    # 5. Evo 2 40B (1M, PURE BF16 FP8=False, SINGLE GPU 0, bs=1)
    m40_bf16, tok = load_model('evo2_40b', CKPT_40B, use_fp8=False)
    all_res['evo2_40b_bf16'] = eval_t1a_and_syn(m40_bf16, tok, 'Evo2-40B (1M, Pure BF16 FP8=False, SINGLE GPU 0, bs=1)', check_overhang=False)
    all_res['evo2_40b_bf16_failed'] = eval_failed_t2_t3_t5(m40_bf16, tok, 'Evo2-40B Pure BF16 bs=1', run_all_t5=False)
    del m40_bf16; gc.collect(); torch.cuda.empty_cache()

    out_p = OUT_DIR / 'forensic_40b_vs_7b_results.json'
    out_p.write_text(json.dumps(all_res, indent=2) + '\n')
    print(f'\n=== ALL GPU 0 FORENSIC DIAGNOSTICS COMPLETE! Saved to {out_p} ===', flush=True)


if __name__ == '__main__':
    main()
