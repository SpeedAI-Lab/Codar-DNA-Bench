#!/usr/bin/env python3
"""
Generate a metadata-masked evaluation view (items_blind.jsonl + seqs_blind.fa)
from the locked Codar-DNA-Bench v1.0 test set WITHOUT modifying frozen v1.0 files.
- Removes `subtask` (which encoded class labels on 395/555 items in raw items.jsonl).
- Replaces sequential `item_id` (which encoded T1a y=1/0 in L1A-0001..0050 vs 0051..0100)
  with deterministically shuffled opaque IDs `CDB-0001..CDB-0555`.
- Omits locus identifiers and re-keys FASTA records in shuffled order. The public release
  is for retrospective analysis, not a secret test set.
- Writes audit mapping + SHA-256 verification to data/audit/blind_id_mapping.json.
"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TEST_DIR = ROOT / "data/test"
AUDIT_DIR = ROOT / "data/audit"
AUDIT_DIR.mkdir(parents=True, exist_ok=True)


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def fasta(path):
    pairs = [record.splitlines() for record in path.read_text().split('>') if record.strip()]
    seq = {p[0]: ''.join(p[1:]) for p in pairs}
    if len(seq) != len(pairs) or not all(seq.values()):
        raise ValueError('Duplicate or empty FASTA record')
    return seq

def verify_view(test=TEST_DIR, audit=AUDIT_DIR):
    orig = {v['item_id']:v for v in map(json.loads,(test/'items.jsonl').read_text().splitlines())}
    rows = list(map(json.loads,(test/'items_blind.jsonl').read_text().splitlines()))
    meta = json.loads((audit/'blind_id_mapping.json').read_text())
    ids = {v['blind_id']:v['orig_item_id'] for v in meta['mapping']}
    a,b = fasta(test/'seqs.fa'),fasta(test/'seqs_blind.fa')
    assert len(rows)==len(ids)==len(meta['mapping'])==len(a)==len(b)==len(orig)==555
    assert set(ids.values())==set(orig) and list(b)==[r['seq_id'] for r in rows]
    assert meta['blind_seqs_sha256']==sha256_file(test/'seqs_blind.fa')
    assert meta['items_blind_sha256']==sha256_file(test/'items_blind.jsonl')
    for j,r in enumerate(rows,1):
        bid=f'CDB-{j:04d}'
        o=orig[ids[bid]]
        assert r==dict(item_id=bid,level=o['level'],tasks=o['tasks'],payload=o['payload'],seq_id='Q-'+bid)
        assert b[r['seq_id']]==a[o['seq_id']]
        assert not any(t in json.dumps(r) for t in ('S_L','L1A-','subtask','locus_id','truth'))

def main() -> None:
    items = [json.loads(l) for l in (TEST_DIR / "items.jsonl").open() if l.strip()]
    ans = {r["item_id"]: r for r in (json.loads(l) for l in (TEST_DIR / "answers.jsonl").open() if l.strip())}
    assert len(items) == 555

    rng = random.Random(20261216)
    perm = list(range(len(items)))
    rng.shuffle(perm)

    blind_items = []
    mapping = []
    original = fasta(TEST_DIR/'seqs.fa')
    seqout = TEST_DIR/'seqs_blind.fa'
    records = []
    for new_idx, orig_idx in enumerate(perm, start=1):
        it = items[orig_idx]
        bid = f"CDB-{new_idx:04d}"
        sid = 'Q-' + bid
        records.append('>'+sid+'\n'+original[it['seq_id']]+'\n')
        b_rec = {
            "item_id": bid,
            "level": it["level"],
            "tasks": it["tasks"],
            "seq_id": sid,
            "payload": it["payload"],
        }
        blind_items.append(b_rec)
        mapping.append({
            "blind_id": bid,
            "orig_item_id": it["item_id"],
            "level": it["level"],
            "task": it["tasks"][0],
            "orig_locus_id": it["locus_id"],
            "blind_seq_id": sid,
            "orig_seq_id": it['seq_id'],
        })

    seqout.write_text(''.join(records))
    out_blind = TEST_DIR / "items_blind.jsonl"
    with out_blind.open("w", encoding="utf-8") as fh:
        for r in blind_items:
            fh.write(json.dumps(r, sort_keys=True) + "\n")

    # Verify zero label leakage from subtask removal and T1a ordering correlation
    assert all("subtask" not in r for r in blind_items)
    t1a_pos_ranks = [
        int(m["blind_id"].split("-")[1])
        for m in mapping
        if m["task"] == "t1a" and ans[m["orig_item_id"]]["truth"]["t1a"]["y"] == 1
    ]
    t1a_neg_ranks = [
        int(m["blind_id"].split("-")[1])
        for m in mapping
        if m["task"] == "t1a" and ans[m["orig_item_id"]]["truth"]["t1a"]["y"] == 0
    ]
    # Compute rank-biserial / AUROC of blind_id rank for predicting T1a y=1
    wins = sum(1.0 if p < n else (0.5 if p == n else 0.0) for p in t1a_pos_ranks for n in t1a_neg_ranks)
    order_auc = wins / (len(t1a_pos_ranks) * len(t1a_neg_ranks))

    meta = {
        "seed": 20261216,
        "n_items": len(blind_items),
        "items_blind_sha256": sha256_file(out_blind),
        "orig_items_sha256": sha256_file(TEST_DIR / "items.jsonl"),
        "orig_seqs_sha256": sha256_file(TEST_DIR / "seqs.fa"),
        "blind_seqs_sha256": sha256_file(seqout),
        "subtask_field_removed": all('subtask' not in r for r in blind_items),
        "t1a_blind_id_order_auroc": round(order_auc, 4),
        "mapping": mapping,
    }
    out_map = AUDIT_DIR / "blind_id_mapping.json"
    out_map.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    verify_view()
    print(f"Wrote {out_blind} ({len(blind_items)} items, sha256={meta['items_blind_sha256'][:16]}...), T1a order AUROC={order_auc:.4f}")


if __name__ == "__main__":
    main()
