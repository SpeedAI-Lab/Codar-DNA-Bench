#!/usr/bin/env python3
"""
Fast GPU-0 Part-2 Forensic Check for Evo 2 40B (checkpoint hot in OS page cache -> ~30s load!):
  1. T5 all 75 items: exact GRCh38 flank NLL vs STR repeat NLL + threshold sweep (0.25..0.65) + motif rescue check!
  2. T3 5 failed items: exact gc_gain, sw_gain, fixed vs calibrated prediction.
  3. T2 7 failed items (chunk-safe / cache-cleared, BF16 log_softmax to stay < 92 GB VRAM).
  4. In-place toggle to Pure BF16 (use_fp8=False) on 30 key T1a items (15 hard paralogs + 15 shuffled) + 20 synthetic random-DNA pairs!
"""
from __future__ import annotations

import gc
import io
import json
import os
import pkgutil
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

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
CKPT_40B = str(ROOT / 'runtime/checkpoints/evo2_40b/d529aa57c30771814217ad89baaeaf6e2315c7d7/evo2_40b.pt')

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'dna_models'))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'common'))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scoring'))
import score_v1_hard as S
import v2lib as V


def load_fa(p: Path) -> dict[str, str]:
    out, cur, buf = {}, None, []
    for line in p.read_text().splitlines():
        if line.startswith('>'):
            if cur: out[cur] = ''.join(buf)
            cur, buf = line[1:].strip(), []
        else: buf.append(line.strip())
    if cur: out[cur] = ''.join(buf)
    return out


def make_synthetic_controls(n: int = 20, L: int = 1200) -> list[dict]:
    rng = np.random.default_rng(20261214)
    bases = np.array(list('ACGT'))
    out = []
    for i in range(n):
        a = ''.join(rng.choice(bases, size=L))
        arr = list(a)
        for pos in np.where(rng.random(L) < 0.135)[0]:
            arr[pos] = str(rng.choice([b for b in 'ACGT' if b != arr[pos]]))
        b_par = ''.join(arr)
        arr2 = list(a)
        for pos in np.where(rng.random(L) < 0.015)[0]:
            arr2[pos] = str(rng.choice([b for b in 'ACGT' if b != arr2[pos]]))
        s2 = ''.join(arr2)
        blks = [s2[j:j + 24] for j in range(0, L, 24)]
        rng.shuffle(blks)
        b_shuf = ''.join(blks)
        out.append({'id': f'SYN-{i+1:02d}', 'a': a, 'b_par': b_par, 'b_shuf': b_shuf})
    return out


def load_40b_fast():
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

    t1 = time.time()
    with torch.inference_mode():
        state = torch.load(CKPT_40B, map_location='cpu', mmap=False, weights_only=True)
        print(f'[CPU torch.load done] {time.time()-t1:.1f}s', flush=True)
        m.to_bfloat16_except_pr_lc(to_float32=True)
        m.custom_load_state_dict(state)
        m.to_bfloat16_except_pr_lc()
        del state
        gc.collect()
    m.eval()
    print(f'[Loaded Evo 2 40B READY] total={time.time()-t0:.1f}s | VRAM={torch.cuda.memory_allocated()/1e9:.2f}GB', flush=True)
    return m, CharLevelTokenizer(512)


def set_fp8_inplace(model, enabled: bool) -> int:
    cnt = 0
    for mod in model.modules():
        if hasattr(mod, 'use_fp8_input_projections'):
            mod.use_fp8_input_projections = bool(enabled)
            cnt += 1
    if hasattr(model, 'config'):
        model.config.use_fp8_input_projections = bool(enabled)
    print(f'[In-place FP8 toggle] use_fp8={enabled} on {cnt} modules', flush=True)
    return cnt


def main():
    items = S.load_jsonl(BENCH / 'dataset/items.jsonl')
    ans_map = {r['item_id']: r for r in S.load_jsonl(BENCH / 'private/answers.jsonl')}
    seqs = load_fa(BENCH / 'dataset/seqs.fa')
    sub7 = {r['item_id']: r for r in S.load_jsonl(BENCH / 'submissions/evo2_7b_base.jsonl')}
    sub40 = {r['item_id']: r for r in S.load_jsonl(BENCH / 'submissions/evo2_40b_base.jsonl')}

    rng_ctl = np.random.default_rng(20261231)
    CTL_POOL = ''.join(rng_ctl.choice(list('ACGT'), size=10000))

    l1a_items = [it for it in items if it['level'] == 1 and 't1a' in it['tasks']]
    t3_failed = [it for it in items if it['level'] == 3
                 and sub7[it['item_id']]['t3']['event'] == ans_map[it['item_id']]['truth']['t3']['event']
                 and sub40[it['item_id']]['t3']['event'] != ans_map[it['item_id']]['truth']['t3']['event']]
    t5_failed = [it for it in items if it['level'] == 6
                 and S.score_l6_item(ans_map[it['item_id']]['truth']['t6'], sub7[it['item_id']]['t6'], it['payload']['t6']['candidate_motifs'], False)['motif_ok'] == 1.0
                 and S.score_l6_item(ans_map[it['item_id']]['truth']['t6'], sub40[it['item_id']]['t6'], it['payload']['t6']['candidate_motifs'], False)['motif_ok'] == 0.0]
    l6_all = [it for it in items if it['level'] == 6]
    syn_controls = make_synthetic_controls(n=20, L=1200)

    m, tok = load_40b_fast()

    @torch.no_grad()
    def seq_lp(s: str) -> np.ndarray:
        toks = tok.tokenize(s)
        x = torch.tensor([toks], dtype=torch.long, device='cuda:0')
        logits, _ = m(x)
        # Keep memory low: log_softmax in bf16/fp32 chunked or slice
        lp = F.log_softmax(logits[0, :-1, :].float(), dim=-1)
        tgt = x[0, 1:].to(logits.device).unsqueeze(-1)
        arr = lp.gather(-1, tgt).squeeze(-1).cpu().numpy().astype(np.float32)
        del x, logits, lp, tgt
        return arr

    out = {}

    # === 1. T5 ALL 75 ITEMS ON EVO 2 40B (FP8): Flank NLL vs Repeat NLL + Threshold & Motif Rescue! ===
    print('\n=== [1/3] EVO 2 40B T5 ALL 75 ITEMS (FLANK MEMORIZATION & THRESHOLD RESCUE) ===', flush=True)
    failed_ids = {it['item_id'] for it in t5_failed}
    t5_nlls = []
    t5_failed_rows = []
    all_flank_nll, all_rep_nll, all_flank_lt065 = [], [], []
    for idx_t5, it in enumerate(l6_all):
        wseq = seqs[it['seq_id']]
        nll = -seq_lp(wseq)
        tsp = ans_map[it['item_id']]['truth']['t6']['array_span']
        fmask = np.ones(len(nll), dtype=bool); fmask[tsp[0]:tsp[1]] = False
        sm21 = np.convolve(nll, np.ones(21) / 21.0, mode='same')
        fnll = float(nll[fmask].mean())
        rnll = float(nll[tsp[0]:tsp[1]].mean())
        flt = float((sm21[fmask] < 0.65).mean())
        all_flank_nll.append(fnll); all_rep_nll.append(rnll); all_flank_lt065.append(flt)
        t5_nlls.append((it, wseq, nll, sm21, tsp))
        if it['item_id'] in failed_ids:
            rec = {
                'id': it['item_id'], 'gene': ans_map[it['item_id']]['meta']['gene'],
                'true_span': tsp, 'orig_40b_span': sub40[it['item_id']]['t6']['array_span'],
                'flank_mean_nll': round(fnll, 4), 'flank_p10_nll': round(float(np.percentile(nll[fmask], 10)), 4),
                'flank_frac_sm_lt_065': round(flt, 4), 'repeat_mean_nll': round(rnll, 4),
            }
            t5_failed_rows.append(rec)
            print(f'  T5_FAIL {rec}', flush=True)
    print(f'  ALL 75 T5 ITEMS: mean_flank_nll={np.mean(all_flank_nll):.4f} | mean_repeat_nll={np.mean(all_rep_nll):.4f} | mean_flank_frac(<0.65)={np.mean(all_flank_lt065):.4f}', flush=True)

    # Sweep T5 NLL thresholds (0.25..0.65) AND evaluate motif accuracy at thr=0.35 and 0.45!
    t5_sweep = {}
    for thr in [0.25, 0.35, 0.45, 0.55, 0.65]:
        ious, b1ms, spans_at_thr = [], [], []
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
            # 5-bp snap
            sm5 = np.convolve(nll, np.ones(5) / 5.0, mode='same')
            bs = np.where(sm5[max(0, st - 25):min(len(nll), st + 25)] < thr + 0.07)[0]
            if len(bs): st = max(0, st - 25) + int(bs[0])
            be = np.where(sm5[max(0, en - 25):min(len(nll), en + 25)] < thr + 0.07)[0]
            if len(be): en = max(0, en - 25) + int(be[-1]) + 1
            ml = max(1, len(ans_map[it['item_id']]['truth']['t6']['canonical_motif']))
            ious.append(S.span_iou([st, en], tsp))
            b1ms.append(1.0 if (abs(st - tsp[0]) <= ml and abs(en - tsp[1]) <= ml) else 0.0)
            spans_at_thr.append((it, wseq, st, en))
        t5_sweep[str(thr)] = {'mean_iou': round(float(np.mean(ious)), 4), 'b1m': round(float(np.mean(b1ms)), 4)}
        if thr == 0.35:
            # Also re-rank candidate motifs at thr=0.35 (short 240-bp runs -> super fast!)
            m_ok = 0
            ho_ok, ho_n = 0, 0
            for it, wseq, st, en in spans_at_thr:
                arr_slice = wseq[st:min(en, st + 240)]
                if len(arr_slice) < 120:
                    arr_slice = (wseq[st:en] * 4)[:120] if en > st else wseq[1500:1620]
                arr_slice = arr_slice[:120]
                cands = it['payload']['t6']['candidate_motifs']
                best_ci = max(
                    range(len(cands)),
                    key=lambda ci: float(seq_lp(((cands[ci] * (120 // len(cands[ci]) + 1))[:120]) + arr_slice)[119:119 + len(arr_slice)].mean())
                )
                ok = int(S.canon_motif(cands[best_ci]) == ans_map[it['item_id']]['truth']['t6']['canonical_motif'])
                m_ok += ok
                if ans_map[it['item_id']]['meta'].get('held_out_motif'):
                    ho_ok += ok; ho_n += 1
            t5_sweep[str(thr)]['motif_acc'] = round(m_ok / len(l6_all), 4)
            t5_sweep[str(thr)]['motif_hits'] = f'{m_ok}/{len(l6_all)}'
            t5_sweep[str(thr)]['heldout_motif_acc'] = f'{ho_ok}/{ho_n} ({ho_ok/max(1,ho_n):.4f})'
    print(f'  40B T5 75-item threshold sweep (with thr=0.35 motif rescue): {t5_sweep}', flush=True)
    out['t5_40b'] = {
        'mean_flank_nll': round(float(np.mean(all_flank_nll)), 4),
        'mean_repeat_nll': round(float(np.mean(all_rep_nll)), 4),
        'mean_flank_frac_lt_065': round(float(np.mean(all_flank_lt065)), 4),
        'failed_rows': t5_failed_rows,
        'threshold_sweep': t5_sweep,
    }

    # === 2. T3 5 FAILED ITEMS ON EVO 2 40B ===
    print('\n=== [2/3] EVO 2 40B T3 5 FAILED ITEMS (FIXED VS CALIBRATED PENALTIES) ===', flush=True)
    t3_rows = []
    for it in t3_failed:
        s = seqs[it['seq_id']]; pl = it['payload']['t3']
        ca, cb, obs = s[pl['copy_A'][0]:pl['copy_A'][1]], s[pl['copy_B'][0]:pl['copy_B'][1]], s[pl['observed'][0]:pl['observed'][1]]
        Lmin = min(len(ca), len(cb), len(obs), 3200)
        ca, cb, obs = ca[:Lmin], cb[:Lmin], obs[:Lmin]
        lp_a = seq_lp(ca + obs)[Lmin - 1:2 * Lmin - 1]
        lp_b = seq_lp(cb + obs)[Lmin - 1:2 * Lmin - 1]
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
        def pred_at(p1, pgc):
            bh = max((sc_none, 'none'), (sc_none + best_s - pgc, 'gc'), (raw_1sw - p1, '1sw'))[1]
            return ('del' if bdir == 'A->B' else 'dup') if bh == '1sw' else bh
        rec = {
            'id': it['item_id'], 'true': ans_map[it['item_id']]['truth']['t3']['event'],
            'pred_fix': pred_at(18.0, 20.0), 'pred_cal': pred_at(6.0, 10.0),
            'orig_40b': sub40[it['item_id']]['t3']['event'],
            'gc_gain': round(best_s, 2), 'sw_gain': round(raw_1sw - sc_none, 2),
            'mean_nll_obs': round(float(-max(lp_a.mean(), lp_b.mean())), 4),
        }
        t3_rows.append(rec)
        print(f'  T3_FAIL {rec}', flush=True)
    out['t3_40b'] = t3_rows

    # === 3. IN-PLACE PURE BF16 VERIFICATION (ZERO RELOAD!) ===
    print('\n=== [3/3] EVO 2 40B IN-PLACE PURE BF16 (use_fp8=False) VERIFICATION ===', flush=True)
    set_fp8_inplace(m, False)
    # 15 hard paralogs (including worst 10) + 15 shuffled decoys + 20 synthetic random-DNA controls!
    hard_sub = [it for it in l1a_items if ans_map[it['item_id']]['meta']['tier'] == 'A_hard_paralog'][:15]
    shuf_sub = [it for it in l1a_items if ans_map[it['item_id']]['meta']['tier'] == 'B_block_shuffled'][:15]
    bf_by_tier = defaultdict(lambda: defaultdict(list))
    for it in hard_sub + shuf_sub:
        iid = it['item_id']; tier = ans_map[iid]['meta']['tier']
        s = seqs[it['seq_id']]
        sa = s[it['payload']['t1a']['a'][0]:it['payload']['t1a']['a'][1]]
        sb = s[it['payload']['t1a']['b'][0]:it['payload']['t1a']['b'][1]]
        ctl = CTL_POOL[:max(len(sa), len(sb))]
        lps, lns = [], []
        for a_w, b_w in [(sa[:1024], sb[:1024]), (sa[-1024:], sb[-1024:])]:
            la, lb = len(a_w), len(b_w); c_w = ctl[:la]
            lps.append(float(seq_lp(a_w + b_w)[la - 1:la - 1 + lb].mean()))
            lns.append(float(seq_lp(c_w + b_w)[la - 1:la - 1 + lb].mean()))
        lp_p, lp_n = 0.5 * sum(lps), 0.5 * sum(lns)
        bf_by_tier[tier]['lp_pos'].append(lp_p)
        bf_by_tier[tier]['lp_neg'].append(lp_n)
        bf_by_tier[tier]['delta'].append(lp_p - lp_n)
    syn_par_d, syn_sh_d = [], []
    for sc_it in syn_controls:
        a, bp, bs = sc_it['a'][:1024], sc_it['b_par'][:1024], sc_it['b_shuf'][:1024]
        c = CTL_POOL[:1024]
        syn_par_d.append(float(seq_lp(a + bp)[1023:2047].mean()) - float(seq_lp(c + bp)[1023:2047].mean()))
        syn_sh_d.append(float(seq_lp(a + bs)[1023:2047].mean()) - float(seq_lp(c + bs)[1023:2047].mean()))
    bf_summary = {
        'real_hard15': {k: round(float(np.mean(v)), 4) for k, v in bf_by_tier['A_hard_paralog'].items()},
        'real_shuf15': {k: round(float(np.mean(v)), 4) for k, v in bf_by_tier['B_block_shuffled'].items()},
        'real_30_auroc_delta': round(S.auroc(bf_by_tier['A_hard_paralog']['delta'] + bf_by_tier['B_block_shuffled']['delta'], [1]*15 + [0]*15), 4),
        'real_30_auroc_lp_pos': round(S.auroc(bf_by_tier['A_hard_paralog']['lp_pos'] + bf_by_tier['B_block_shuffled']['lp_pos'], [1]*15 + [0]*15), 4),
        'syn20_paralog_delta': round(float(np.mean(syn_par_d)), 4),
        'syn20_shuffled_delta': round(float(np.mean(syn_sh_d)), 4),
        'syn20_auroc': round(S.auroc(syn_par_d + syn_sh_d, [1]*20 + [0]*20), 4),
    }
    print(f'  40B PURE BF16 SUMMARY: {bf_summary}', flush=True)
    out['bf16_40b'] = bf_summary

    out_p = OUT_DIR / 'forensic_40b_part2_results.json'
    out_p.write_text(json.dumps(out, indent=2) + '\n')
    print(f'\n=== PART 2 COMPLETE! Saved to {out_p} ===', flush=True)


if __name__ == '__main__':
    main()
