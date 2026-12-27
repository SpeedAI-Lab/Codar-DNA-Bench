#!/usr/bin/env python3
"""Evaluate Caduceus-PS (fixed + train-calibrated) on the T5 VarFlank challenge set (75 items)."""
import json, os, sys, time
from pathlib import Path
import numpy as np

REPO = Path('/cloud/cloud-s3fs/research/yangzx/Codar-DNA-Bench-v1-public')
sys.path.insert(0, str(REPO / 'scripts/common'))
sys.path.insert(0, str(REPO / 'scripts/scoring'))
sys.path.insert(0, str(REPO / 'scripts/dna_models'))

import score_v1_hard as S
import eval_caduceus_v1_hard as C

VF_DIR = REPO / 'data/challenge/t5_varflank'
OUT_P = REPO / 'results/audit_b2/t5_varflank_caduceus.json'
CAL_P = Path('/cloud/cloud-s3fs/research/yangzx/dna_llm/experiments/codar-dna-bench-v1-hard/runs/caduceus_ps/caduceus_ps_calib_train.json')


def load_fasta(fp):
    seqs, cur, buf = {}, None, []
    for line in Path(fp).read_text().splitlines():
        line = line.strip()
        if not line: continue
        if line.startswith('>'):
            if cur is not None: seqs[cur] = ''.join(buf)
            cur = line[1:].split()[0]; buf = []
        else:
            buf.append(line)
    if cur is not None: seqs[cur] = ''.join(buf)
    return seqs


def eval_from_cached_nll(sc, items, seqs, ans_map, nll_cache, cfg, fb_mode='center'):
    m_list = []
    ho_ok = []
    fb_count = 0
    for it in items:
        iid = it['item_id']
        s = seqs[it['seq_id']]
        cands = it['payload']['t6']['candidate_motifs']
        nll = nll_cache[iid]
        sm21 = np.convolve(nll, np.ones(21) / 21.0, mode='same')
        sm5 = np.convolve(nll, np.ones(5) / 5.0, mode='same')
        low = sm21 < float(cfg['l6_sm_thr'])
        br = (0, 0, 0)
        i = 0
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
        if br[0] == 0:
            fb_count += 1
            if fb_mode == 'orig1500':
                st, en = 1500, max(1560, len(s) - 1500)
            else:
                st, en = len(s) // 2 - 100, len(s) // 2 + 100
        else:
            _, st, en = br
            bs = np.where(sm5[max(0, st - 25):min(len(nll), st + 25)] < float(cfg['l6_snap_thr']))[0]
            if len(bs): st = max(0, st - 25) + int(bs[0])
            be = np.where(sm5[max(0, en - 25):min(len(nll), en + 25)] < float(cfg['l6_snap_thr']))[0]
            if len(be): en = max(0, en - 25) + int(be[-1]) + 1
        arr_sl = s[st:min(en, st + 240)]
        if len(arr_sl) < 120:
            arr_sl = (s[st:en] * 4)[:120] if en > st else s[len(s)//2 - 60:len(s)//2 + 60]
        arr_sl = arr_sl[:120]
        m_scs = []
        for ci, m in enumerate(cands):
            pref = (m * (120 // len(m) + 1))[:120]
            mlp = sc.pll_target_region(pref + arr_sl, target_start=120)
            m_scs.append((float(mlp.mean()), ci))
        m_scs.sort(reverse=True)
        best_ci = m_scs[0][1]
        best_m = cands[best_ci]
        in_nll = nll[st:en] if en > st + 12 else nll[len(s)//2 - 60:len(s)//2 + 60]
        med_in = float(np.median(in_nll))
        pks = np.where(in_nll > med_in + 0.85)[0]
        n_pk, lp_i = 0, -99
        for pp in pks:
            if int(pp) - lp_i >= 10: n_pk += 1; lp_i = int(pp)
        comp = 'pure' if n_pk == 0 else ('interrupted' if n_pk <= 5 else 'compound')
        cnt = max(1, int(round((en - st) / max(1, len(best_m)))))
        pred = {
            'motif_idx': best_ci, 'canonical_motif': S.canon_motif(best_m),
            'composition': comp, 'n_interruptions': min(6, n_pk),
            'array_span': [int(st), int(en)], 'copy_number': cnt,
        }
        tr = ans_map[iid]['truth']['t6']
        d = S.score_l6_item(tr, pred, cands, bool(ans_map[iid].get('meta', {}).get('is_held_out_motif')))
        m_list.append(d)
        if ans_map[iid].get('meta', {}).get('is_held_out_motif'):
            ho_ok.append(d['motif_ok'])
    mot = float(np.mean([x['motif_ok'] for x in m_list]))
    cmp_v = float(np.mean([x['comp_score'] for x in m_list]))
    b1m = float(np.mean([x['boundary_1m'] for x in m_list]))
    iou = float(np.mean([x['boundary_iou'] for x in m_list]))
    cnt_v = float(np.mean([x['count_dual'] for x in m_list]))
    ho = float(np.mean(ho_ok)) if ho_ok else 0.0
    t5_eq = round(25.0 * (mot + cmp_v + b1m + cnt_v), 2)
    return {
        'n': len(items), 'fallback_triggered': fb_count,
        'sm_thr': float(cfg['l6_sm_thr']), 'snap_thr': float(cfg['l6_snap_thr']),
        'fallback_mode': fb_mode, 'T5_Equal': t5_eq,
        'canonical_motif_acc': round(mot, 4), 'heldout_7motifs_acc': round(ho, 4),
        'composition_acc': round(cmp_v, 4), 'boundary_1motif_acc': round(b1m, 4),
        'boundary_iou_f1': round(iou, 4), 'count_dual_track': round(cnt_v, 4),
    }


def main():
    t0 = time.time()
    items = S.load_jsonl(VF_DIR / 'items.jsonl')
    ans_map = {r['item_id']: r for r in S.load_jsonl(VF_DIR / 'answers.jsonl')}
    seqs = load_fasta(VF_DIR / 'seqs.fa')
    cal = json.loads(CAL_P.read_text()) if CAL_P.exists() else {'l6_sm_thr': 0.55, 'l6_snap_thr': 0.65}
    fix = {'l6_sm_thr': 0.65, 'l6_snap_thr': 0.72}
    if os.environ.get('CADUCEUS_MODEL_DIR'):
        C.CAD_DIR = os.environ['CADUCEUS_MODEL_DIR']
    sc = C.CaduceusPLL(stride=16)
    nll_cache = {it['item_id']: -sc.pll_target_region(seqs[it['seq_id']], target_start=0) for it in items}
    print(f'[Caduceus VarFlank] Cached 75 PLL profiles in {time.time()-t0:.1f}s', flush=True)
    res = {
        'caduceus_ps_fixed_origfb': eval_from_cached_nll(sc, items, seqs, ans_map, nll_cache, fix, 'orig1500'),
        'caduceus_ps_fixed_centerfb': eval_from_cached_nll(sc, items, seqs, ans_map, nll_cache, fix, 'center'),
        'caduceus_ps_calib_origfb': eval_from_cached_nll(sc, items, seqs, ans_map, nll_cache, cal, 'orig1500'),
        'caduceus_ps_calib_centerfb': eval_from_cached_nll(sc, items, seqs, ans_map, nll_cache, cal, 'center'),
        'elapsed_sec': round(time.time() - t0, 1),
    }
    OUT_P.parent.mkdir(parents=True, exist_ok=True)
    OUT_P.write_text(json.dumps(res, indent=2) + '\n')
    print(json.dumps(res, indent=2), flush=True)


if __name__ == '__main__':
    main()
