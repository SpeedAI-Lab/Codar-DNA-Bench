#!/usr/bin/env python3
"""Build a deterministic synthetic recovery corpus when the original train archive is absent.

This is a NEW protocol input, not a reconstruction of the missing original bytes.
All records are synthetic; test sequences are used only for exclusion screening.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import random
from collections import Counter
from pathlib import Path

BASES = "ACGT"
TASK_TARGETS = {"L1": 4800, "L2": 4000, "L3": 3500, "L5": 3000, "L6": 2400}
MOTIFS = [
    "AAG", "ATG", "ACG", "CCG", "CTG", "AGG", "AACG", "AATG",
    "ACAG", "ATGC", "CCGG", "AAGG", "AAAT", "ATCT", "AGCT", "ACCT",
    "AATT", "AGAT", "AAT", "ACT", "ATC", "AGC", "GCC", "GTC",
]
TRANSPOSE = str.maketrans("ACGTNacgtn", "TGCANtgcan")


def rc(sequence: str) -> str:
    return sequence.translate(TRANSPOSE)[::-1]


def canon_motif(motif: str) -> str:
    values = [motif[i:] + motif[:i] for i in range(len(motif))]
    reverse = rc(motif)
    return min(values + [reverse[i:] + reverse[:i] for i in range(len(reverse))])


def mutate(sequence: str, rate: float, rng: random.Random) -> str:
    result = list(sequence)
    for index, base in enumerate(result):
        if base in BASES and rng.random() < rate:
            result[index] = rng.choice([b for b in BASES if b != base])
    return "".join(result)


def mutate_and_indel(sequence: str, sub_rate: float, indel_rate: float, rng: random.Random) -> str:
    result = []
    for base in sequence:
        value = rng.random()
        if value < indel_rate * 0.5:
            continue
        if value < indel_rate:
            result.extend([base, rng.choice(BASES)])
        elif value < indel_rate + sub_rate:
            result.append(rng.choice([b for b in BASES if b != base]))
        else:
            result.append(base)
    return "".join(result)


def block_shuffle(sequence: str, size: int, rng: random.Random) -> str:
    blocks = [sequence[i:i + size] for i in range(0, len(sequence), size)]
    original = list(blocks)
    for _ in range(10):
        rng.shuffle(blocks)
        if blocks != original:
            break
    return "".join(blocks)


def task_counts(total: int) -> dict[str, int]:
    if total < len(TASK_TARGETS):
        raise ValueError(f"Need at least {len(TASK_TARGETS)} records, got {total}")
    denominator = sum(TASK_TARGETS.values())
    raw = {task: value * total / denominator for task, value in TASK_TARGETS.items()}
    counts = {task: math.floor(value) for task, value in raw.items()}
    order = sorted(TASK_TARGETS, key=lambda task: raw[task] - counts[task], reverse=True)
    for task in order[:total - sum(counts.values())]:
        counts[task] += 1
    if any(value < 1 for value in counts.values()):
        raise ValueError(f"Every task must be nonempty: {counts}")
    return counts


def load_test_inputs(test_dir: Path):
    def sha(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    fasta = test_dir / "seqs.fa"
    answers_path = test_dir / "answers.jsonl"
    items_path = test_dir / "items.jsonl"
    sequences = []
    current = None
    for line in fasta.read_text().splitlines():
        if line.startswith(">"):
            current = []
            sequences.append(current)
        elif current is not None:
            current.append(line.strip())
    test_kmers = set()
    for parts in sequences:
        sequence = "".join(parts).upper()
        for strand in [sequence, rc(sequence)]:
            for index in range(0, max(0, len(strand) - 19), 20):
                test_kmers.add(strand[index:index + 20])
    answers = [json.loads(line) for line in answers_path.read_text().splitlines() if line.strip()]
    items = [json.loads(line) for line in items_path.read_text().splitlines() if line.strip()]
    held_out = {
        row["truth"]["t6"]["canonical_motif"]
        for row in answers if row.get("meta", {}).get("held_out_motif")
    }
    all_test_motifs = {
        row["truth"]["t6"]["canonical_motif"]
        for row in answers if row["item_id"].startswith("L6-")
    }
    provenance = {
        "test_items_sha256": sha(items_path),
        "test_answers_sha256": sha(answers_path),
        "test_fasta_sha256": sha(fasta),
        "test_item_count": len(items),
        "test_answer_count": len(answers),
        "test_fasta_records": len(sequences),
        "dual_strand_20mer_count_stride20": len(test_kmers),
        "withheld_motifs": sorted(held_out),
        "all_test_motifs_excluded": sorted(all_test_motifs),
    }
    return test_kmers, held_out, all_test_motifs, provenance


def make_l1(index: int, rng: random.Random):
    length = rng.randint(900, 1800)
    source = "".join(rng.choices(BASES, k=length))
    positive = index % 4 in [0, 1]
    if positive:
        first = mutate(source, 0.010, rng)
        second = mutate(source, rng.uniform(0.02, 0.06), rng)
    else:
        first = mutate(source, 0.010, rng)
        if index % 4 == 2:
            donor = mutate(source, 0.025, rng)
            split = int(length * rng.uniform(0.43, 0.48))
            background = "".join(rng.choices(BASES, k=length - split))
            insert = rng.randrange(len(background) + 1)
            second = background[:insert] + donor[:split] + background[insert:]
        else:
            second = block_shuffle(mutate(source, 0.02, rng), 24, rng)
    return {
        "id": f"TR_L1_{index:05d}", "task": "L1", "locus_id": f"SYN_L1_{index // 12:05d}",
        "s1": first, "s2": second, "label": int(positive),
    }


def make_l2(index: int, rng: random.Random):
    query_length = rng.randint(700, 900)
    original = "".join(rng.choices(BASES, k=query_length))
    copies = [original]
    while len(copies) < index % 4 + 3:
        copies.append(mutate(rng.choice(copies), rng.uniform(0.015, 0.045), rng))
    elements = []
    for copy_index, copy in enumerate(copies):
        noisy = copy if copy_index == 0 else mutate(copy, 0.005, rng)
        strand = "+" if copy_index == 0 else rng.choice(["+", "-"])
        placed = noisy if strand == "+" else rc(noisy)
        elements.append((placed, True, noisy, strand, copy_index))
    for _ in range(rng.choice([0, 1, 1, 2])):
        length = int(query_length * rng.uniform(0.46, 0.56))
        start = rng.randrange(query_length - length + 1)
        decoy = mutate(original[start:start + length], 0.02, rng)
        elements.append((rc(decoy) if rng.random() < 0.5 else decoy, False, "", "+", -1))
    rng.shuffle(elements)
    parts = []
    spans, decoys, psvs = [], [], []
    cursor = 0
    for element_index, element in enumerate(elements):
        separator = "".join(rng.choices(BASES, k=rng.randint(300, 500)))
        parts.append(separator)
        cursor += len(separator)
        sequence, is_copy, oriented, strand, copy_index = element
        interval = [cursor, cursor + len(sequence)]
        parts.append(sequence)
        cursor += len(sequence)
        if is_copy:
            spans.append(interval)
            if copy_index:
                for position in range(query_length):
                    if original[position] != oriented[position]:
                        psvs.append(interval[0] + position if strand == "+" else interval[1] - 1 - position)
        else:
            decoys.append(interval)
        if element_index + 1 == len(elements):
            parts.append("".join(rng.choices(BASES, k=rng.randint(300, 500))))
    window = "".join(parts)
    record = {
        "id": f"TR_L2_{index:05d}", "task": "L2", "locus_id": f"SYN_L2_{index // 8:05d}",
        "q": original, "win": window, "spans": spans, "decoys": decoys, "psv_abs": psvs[:120],
    }
    if len(window) + 2 * query_length > 16384:
        raise ValueError("L2 shape exceeds the frozen training bucket")
    return record


def make_l3(index: int, rng: random.Random):
    events = ["gc", "gc", "del", "dup", "inv", "none"]
    event = events[index % len(events)]
    length = rng.randint(1100, 1500)
    sequence_a = "".join(rng.choices(BASES, k=length))
    sequence_b = mutate(sequence_a, rng.uniform(0.025, 0.050), rng)
    recipient, donor = (sequence_a, sequence_b) if index % 2 == 0 else (sequence_b, sequence_a)
    donor_label = "B" if index % 2 == 0 else "A"
    flank_length = rng.randint(180, 260)
    flanks = ["".join(rng.choices(BASES, k=flank_length)) for _ in range(4)]
    fl_a, fr_a, fl_b, fr_b = flanks
    cand_a, cand_b = (recipient, donor) if index % 2 == 0 else (donor, recipient)
    ra, rb = fl_a + cand_a + fr_a, fl_b + cand_b + fr_b
    fl_rec, fr_rec = (fl_a, fr_a) if index % 2 == 0 else (fl_b, fr_b)
    psvs = [i for i, (a, b) in enumerate(zip(sequence_a, sequence_b)) if a != b]
    segs_a, segs_b = [], []
    inv_right = 0
    total = len(ra)
    if event == "gc":
        count = rng.randint(3, 9)
        start = rng.randint(3, len(psvs) - count - 4)
        left, right = psvs[start], psvs[start + count - 1] + 1
        observed = mutate(fl_rec + recipient[:left] + donor[left:right] + recipient[right:] + fr_rec, 0.008, rng)
        bl, br = flank_length + left, flank_length + right
        if donor_label == "B":
            segs_a, segs_b = [[0, bl], [br, total]], [[bl, br]]
        else:
            segs_b, segs_a = [[0, bl], [br, total]], [[bl, br]]
    elif event in {"del", "dup"}:
        point = psvs[rng.randint(len(psvs) // 4, 3 * len(psvs) // 4)]
        boundary = flank_length + point
        if event == "del":
            observed = mutate(fl_a + cand_a[:point] + cand_b[point:] + fr_b, 0.008, rng)
            segs_a, segs_b = [[0, boundary]], [[boundary, total]]
        else:
            observed = mutate(fl_b + cand_b[:point] + cand_a[point:] + fr_a, 0.008, rng)
            segs_b, segs_a = [[0, boundary]], [[boundary, total]]
    elif event == "inv":
        point = psvs[rng.randint(len(psvs) // 4, 3 * len(psvs) // 4)]
        observed = mutate(fl_rec + recipient[:point] + donor[point:] + rc(fr_rec), 0.008, rng)
        boundary = flank_length + point
        inv_right = 1 if donor_label == "B" else 2
        if donor_label == "B":
            segs_a, segs_b = [[0, boundary]], [[boundary, total - flank_length]]
        else:
            segs_b, segs_a = [[0, boundary]], [[boundary, total - flank_length]]
    else:
        observed_list = list(mutate(fl_rec + recipient + fr_rec, 0.008, rng))
        position = rng.randint(flank_length + 100, flank_length + length - 100)
        for offset in rng.sample(range(40), 3):
            base = observed_list[position + offset]
            observed_list[position + offset] = rng.choice([b for b in BASES if b != base])
        observed = "".join(observed_list)
        if donor_label == "B":
            segs_a = [[0, total]]
        else:
            segs_b = [[0, total]]
    return {
        "id": f"TR_L3_{index:05d}", "task": "L3", "locus_id": f"SYN_L3_{index // 6:05d}",
        "ev": event, "ra": ra, "rb": rb, "obs": observed,
        "segs_a": segs_a, "segs_b": segs_b, "inv_right": inv_right, "fl_len": flank_length,
    }


def make_l5(index: int, rng: random.Random):
    modes = ["no_xover"] * 2 + ["xover"] * 5 + ["double_xover"] * 3
    mode = modes[index % len(modes)]
    length = 2560
    base_list = list("".join(rng.choices(BASES, k=length)))
    positions = sorted(rng.sample(range(20, length - 20), rng.randint(55, 85)))
    alternatives = {p: rng.choice([b for b in BASES if b != base_list[p]]) for p in positions}
    candidates = []
    seen = set()
    for _ in range(20):
        if len(candidates) == 8:
            break
        haplotype = list(base_list)
        for position in rng.sample(positions, rng.randint(12, 32)):
            haplotype[position] = alternatives[position]
        sequence = "".join(haplotype)
        if sequence not in seen:
            candidates.append(sequence)
            seen.add(sequence)
    noise = rng.uniform(0.010, 0.015)
    if mode == "no_xover":
        p1 = rng.randrange(8)
        p2, c1, c2 = p1, length, length
        child = mutate(candidates[p1], noise, rng)
    else:
        p1, p2 = rng.sample(range(8), 2)
        differences = [p for p in positions if candidates[p1][p] != candidates[p2][p]]
        if mode == "xover":
            choice = rng.randint(max(2, int(len(differences) * 0.14)), min(len(differences) - 3, int(len(differences) * 0.86)))
            c1, c2 = differences[choice], length
            child = mutate(candidates[p1][:c1] + candidates[p2][c1:], noise, rng)
        else:
            first = rng.randint(2, max(2, len(differences) // 3))
            second = rng.randint(min(len(differences) - 3, first + 4), min(len(differences) - 3, max(first + 4, first + len(differences) // 3)))
            c1, c2 = differences[first], differences[second] + 1
            child = mutate(candidates[p1][:c1] + candidates[p2][c1:c2] + candidates[p1][c2:], noise, rng)
    return {
        "id": f"TR_L5_{index:05d}", "task": "L5", "locus_id": f"SYN_HAP_{index:05d}",
        "mode": mode, "ch": child, "cands": candidates, "p1": p1, "p2": p2, "c1": c1, "c2": c2,
    }


def make_l6(index: int, motifs: list[str], rng: random.Random):
    motif = motifs[index % len(motifs)]
    canonical = canon_motif(motif)
    variants = ["pure", "interrupted", "interrupted", "compound", "compound"]
    variant = variants[index % len(variants)]
    decoy = rng.choice([m for m in MOTIFS if canon_motif(m) != canonical])
    copies = rng.randint(20, 70)
    interruptions = []
    if variant == "pure":
        clean = motif * copies
    elif variant == "interrupted":
        units = [motif] * copies
        midpoint = len(motif) // 2
        changed = motif[:midpoint] + ("A" if motif[midpoint] != "A" else "T") + motif[midpoint + 1:]
        for position in sorted(rng.sample(range(2, copies - 2), rng.randint(2, min(6, copies // 6)))):
            units[position] = changed
            interruptions.append(position * len(motif) + midpoint)
        clean = "".join(units)
    else:
        clean = motif * copies + decoy * rng.randint(8, 16)
    left = "".join(rng.choices(BASES, k=1200))
    right = "".join(rng.choices(BASES, k=1200))
    decoy_array = decoy * rng.randint(9, 15)
    decoy_position = rng.randint(200, 650)
    left = left[:decoy_position] + decoy_array + left[decoy_position + len(decoy_array):]
    left_noisy = mutate_and_indel(left, 0.015, 0.004, rng)
    array_noisy = mutate_and_indel(clean, 0.015, 0.005, rng)
    right_noisy = mutate_and_indel(right, 0.015, 0.004, rng)
    span = [len(left_noisy), len(left_noisy) + len(array_noisy)]
    decoy_span = [max(0, decoy_position - 10), min(len(left_noisy), decoy_position + len(decoy_array) + 10)]
    return {
        "id": f"TR_L6_{index:05d}", "task": "L6", "locus_id": f"SYN_STR_{index // 10:05d}",
        "canon_motif": canonical, "seq": left_noisy + array_noisy + right_noisy,
        "span": span, "decoy_span": decoy_span, "vtype": variant,
        "int_offs": [span[0] + offset for offset in interruptions if span[0] + offset < span[1]],
    }


def kmer_containment(record: dict, test_kmers: set[str]) -> float:
    sequences = []
    for key, value in record.items():
        if key in {"s1", "s2", "q", "win", "ra", "rb", "obs", "ch", "seq"}:
            sequences.append(value)
        elif key == "cands":
            sequences.extend(value)
    hits = total = 0
    for sequence in sequences:
        for index in range(0, max(0, len(sequence) - 19), 20):
            total += 1
            hits += sequence[index:index + 20] in test_kmers
    return hits / total if total else 0.0


def build_dataset(test_dir: Path, total: int, seed: int):
    test_kmers, held_out, all_test_motifs, provenance = load_test_inputs(test_dir)
    available_motifs = [m for m in MOTIFS if canon_motif(m) not in all_test_motifs]
    if len(available_motifs) < 4:
        raise ValueError("Too few non-test repeat motifs remain for synthetic training")
    rng = random.Random(seed)
    counts = task_counts(total)
    rows = []
    for task, count in counts.items():
        for index in range(count):
            for attempt in range(1000):
                if task == "L1":
                    row = make_l1(index, rng)
                elif task == "L2":
                    row = make_l2(index, rng)
                elif task == "L3":
                    row = make_l3(index, rng)
                elif task == "L5":
                    row = make_l5(index, rng)
                else:
                    row = make_l6(index, available_motifs, rng)
                containment = kmer_containment(row, test_kmers)
                if containment < 0.05:
                    break
            else:
                raise ValueError(f"Test 20-mer gate rejected too many candidates for {row['id']}")
            row["test_20mer_containment"] = round(containment, 8)
            rows.append(row)
    ids = [row["id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate synthetic record IDs")
    rng.shuffle(rows)
    audit = {
        "dataset": "Codar-DNA-Bench synthetic recovery training corpus; NOT the missing original archive",
        "generator": "build_synthetic_recovery_train.py",
        "seed": seed,
        "total_records": len(rows),
        "task_counts": dict(Counter(row["task"] for row in rows)),
        "unique_record_ids": len(set(ids)),
        "unique_locus_ids": len({row["locus_id"] for row in rows}),
        "max_dual_strand_20mer_containment_stride20": max(row["test_20mer_containment"] for row in rows),
        "excluded_withheld_motifs": sorted(held_out),
        "training_motifs": sorted({row["canon_motif"] for row in rows if "canon_motif" in row}),
        "test_provenance": provenance,
        "protocol_deviation": "New fully synthetic training data; original train_v1_targeted.jsonl.gz was not supplied and is not claimed to be reproduced.",
    }
    if set(audit["training_motifs"]) & held_out:
        raise ValueError("A withheld repeat motif leaked into training")
    return rows, audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--test-dir", default=str(Path(__file__).resolve().parents[2] / "data/test"))
    parser.add_argument("--total-records", type=int, default=14141)
    parser.add_argument("--seed", type=int, default=20261221)
    args = parser.parse_args()
    output = Path(args.output_dir)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing non-empty output directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    rows, audit = build_dataset(Path(args.test_dir), args.total_records, args.seed)
    archive = output / "train_synthetic_recovery.jsonl.gz"
    digest = hashlib.sha256()
    with archive.open("wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as handle:
        for row in rows:
            payload = (json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n").encode()
            handle.write(payload)
            digest.update(payload)
    manifest = {
        "filename": archive.name,
        "records": len(rows),
        "size_bytes": archive.stat().st_size,
        "sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
        "uncompressed_sha256": digest.hexdigest(),
        "note": "New synthetic recovery corpus; not the original train_v1_targeted.jsonl.gz archive.",
    }
    (output / "RECONSTRUCTED_TRAIN_MANIFEST.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    (output / "RECONSTRUCTED_TRAIN_AUDIT.json").write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
    print(json.dumps(manifest, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
