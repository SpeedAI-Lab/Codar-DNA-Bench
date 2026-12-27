#!/usr/bin/env python3
"""Run Stage 5c (Evo 2 40B T5 VarFlank) in parallel on authorized GPU 5 using already-fitted calib_evo2_40b_train.json."""
import gc, json, os, sys, time
from pathlib import Path
import torch

REPO = Path('/cloud/cloud-s3fs/research/yangzx/Codar-DNA-Bench-v1-public')
sys.path.insert(0, str(REPO / 'scripts/forensics'))
import run_b2_single_gpu as B2

OUT = REPO / 'results/audit_b2'
VF_DIR = REPO / 'data/challenge/t5_varflank'

def main():
    t0 = time.time()
    cal_path = OUT / 'calib_evo2_40b_train.json'
    vf_path = OUT / 't5_varflank_evo2_40b.json'
    tmp_path = OUT / 't5_varflank_evo2_40b.json.tmp'
    assert cal_path.exists(), f'Missing {cal_path}'
    if vf_path.exists():
        print('[GPU 5 Stage 5c] Already exists, skipping.', flush=True)
        return
    cal40 = json.loads(cal_path.read_text())
    sc40 = B2.SingleGPU40BWrapper()
    vf_items = B2.S.load_jsonl(VF_DIR / 'items.jsonl')
    vf_ans = {r['item_id']: r for r in B2.S.load_jsonl(VF_DIR / 'answers.jsonl')}
    vf_seqs = B2.load_fa(VF_DIR / 'seqs.fa')
    vf_res = {
        'evo2_40b_base_centerfb': B2.eval_t5_nll_and_varflank(sc40, vf_items, vf_ans, vf_seqs, 0.65, 0.72, 'center'),
        'evo2_40b_calib_origfb': B2.eval_t5_nll_and_varflank(sc40, vf_items, vf_ans, vf_seqs, cal40['l6_sm_thr'], cal40['l6_snap_thr'], 'orig1500'),
        'evo2_40b_calib_centerfb': B2.eval_t5_nll_and_varflank(sc40, vf_items, vf_ans, vf_seqs, cal40['l6_sm_thr'], cal40['l6_snap_thr'], 'center'),
        'elapsed_sec': round(time.time() - t0, 1),
    }
    tmp_path.write_text(json.dumps(vf_res, indent=2) + '\n')
    os.replace(tmp_path, vf_path)
    print(f'[GPU 5 Stage 5c DONE in {time.time()-t0:.1f}s] {json.dumps(vf_res)}', flush=True)
    del sc40; gc.collect(); torch.cuda.empty_cache()

if __name__ == '__main__':
    main()
