#!/usr/bin/env python3
"""2-GPU Model-Parallel Evaluator for Evo 2 40B (50 layers split across GPU 0 + GPU 1 ONLY!)."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'dna_models'))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scoring'))
import eval_evo2_v1_hard as E
import score_v1_hard as S

# Override batch_logprobs_equal_len for 2-GPU pipeline-parallel Evo 2 40B (logits sit on last GPU!)
E.MAX_BATCH_TOKENS = 32_768
CKPT_40B = os.environ.get('CODAR_CKPT_DIR', './checkpoints') + '/evo2_40b.pt'


@torch.no_grad()
def batch_logprobs_40b(self, seqs: list[str]) -> list[np.ndarray]:
    if not seqs:
        return []
    L = len(seqs[0])
    max_b = max(1, min(16, E.MAX_BATCH_TOKENS // max(1, L)))
    results = []
    for i in range(0, len(seqs), max_b):
        chunk = seqs[i:i + max_b]
        toks = [self.tok.tokenize(s) for s in chunk]
        x = torch.tensor(toks, dtype=torch.long, device='cuda:0')
        logits, _ = self.m(x)
        lp = F.log_softmax(logits[:, :-1, :].float(), dim=-1)
        tgt = x[:, 1:].to(logits.device).unsqueeze(-1)
        gathered = lp.gather(-1, tgt).squeeze(-1).cpu().numpy().astype(np.float32)
        for row in gathered:
            results.append(row)
        self.peak_gb = max(self.peak_gb, max(torch.cuda.max_memory_allocated(g) for g in range(torch.cuda.device_count())) / 1e9)
        del x, logits, lp, tgt
    return results


E.BatchedEvo2.batch_logprobs_equal_len = batch_logprobs_40b


def main():
    t0 = time.time()
    bench = Path(E.BENCH_DEF)
    out_sub = bench / 'submissions/evo2_40b_base.jsonl'
    print(f'[Evo 2 40B] Starting 2-GPU model-parallel evaluation from {CKPT_40B} on {torch.cuda.device_count()} GPUs...', flush=True)
    E.eval_shard(bench, shard_idx=0, n_shards=1, out_path=out_sub, lora_path='', model_name='evo2_40b', ckpt_path=CKPT_40B)
    res = S.score_submission(bench, S.load_jsonl(out_sub))
    (bench / 'scores/evo2_40b_base.json').write_text(json.dumps(res, indent=2, sort_keys=True) + '\n')
    eq = res['aggregation_schemes_percent']['equal_mean']
    geo = res['aggregation_schemes_percent']['gated_geometric']['main_total']
    print(f'=== EVO 2 40B BASE DONE in {time.time()-t0:.1f}s === Equal={eq["main_total"]:.2f} Geo={geo:.2f} | L1={eq["L1"]:.2f} L2={eq["L2"]:.2f} L3={eq["L3"]:.2f} L5={eq["L5"]:.2f} L6={eq["L6"]:.2f}', flush=True)


if __name__ == '__main__':
    main()
