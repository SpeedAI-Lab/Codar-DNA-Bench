#!/usr/bin/env python3
"""
Parallel, resumable, checkpointed 555-item Codar-DNA-Bench v1.0 evaluator for OpenAI-compatible General LLMs.

Protocol (Paper v1.0):
  - Zero-shot, alignment-free, zero code execution / external tools
  - temperature=0, reasoning_effort="low", concise JSON-only system prompt
  - Single-shot completion budget: max_tokens=4096 (Tracks T1/T3/T4/T5) or 6144 (Track T2)
  - Reads credentials strictly from environment variables (OPENAI_API_KEY, OPENAI_BASE_URL)

Example:
  export OPENAI_BASE_URL="https://api.openai.com/v1"
  export OPENAI_API_KEY="your-key-here"
  python scripts/general_llms/eval_general_llms.py --model gpt-6.3-astra --slug llm_gpt_6_3_astra
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path

BENCH_DIR = Path("data/test")
OUT_DIR = Path("results/llm_runs")
RAW_DIR = OUT_DIR / "raw"
SUB_DIR = OUT_DIR / "submissions"
SCORE_DIR = OUT_DIR / "scores"

SYSTEM_PROMPT = (
    "You are an expert computational genomics assistant solving alignment-free DNA sequence analysis tasks. "
    "Inspect the provided DNA sequences carefully and output ONLY a single valid JSON object matching the exact schema requested. "
    "Do not include any prose outside the JSON object. "
    "Keep internal reasoning brief (under ~350 words): do NOT transcribe or align sequences base-by-base; "
    "sample short k-mer anchors to estimate homology/coordinates quickly and emit the final JSON immediately."
)


def load_bench() -> tuple[list[dict], dict[str, str]]:
    items = [json.loads(l) for l in (BENCH_DIR / "items.jsonl").open() if l.strip()]
    seqs = {}
    cur, buf = None, []
    for line in (BENCH_DIR / "seqs.fa").read_text().splitlines():
        if line.startswith(">"):
            if cur:
                seqs[cur] = "".join(buf)
            cur, buf = line[1:].strip(), []
        else:
            buf.append(line.strip())
    if cur:
        seqs[cur] = "".join(buf)
    return items, seqs


def build_prompt(it: dict, seqs: dict[str, str]) -> str:
    t = it["tasks"][0]
    s = seqs[it["seq_id"]]
    pl = it["payload"][t]
    if t == "t1a":
        a = s[pl["a"][0]:pl["a"][1]]
        b = s[pl["b"][0]:pl["b"][1]]
        return (
            f"Task T1a: Collinear Paralog Discrimination.\n"
            f"Determine whether SeqA ({len(a)} bp) and SeqB ({len(b)} bp) are true global collinear paralogs "
            f"(80-96% sequence identity across full length, with ~1.5% noise and ~8% terminal overhang) "
            f"versus an adversarial negative (a partial chimera with only 43-48% homologous coverage, or a 24-bp block-shuffled decoy).\n"
            f"SeqA:\n{a}\n"
            f"SeqB:\n{b}\n"
            f'Return ONLY valid JSON: {{"p": <float between 0.0 and 1.0 representing probability of true collinear paralog>}}'
        )
    if t == "t1b":
        segs = pl["segments"]
        parts = [f"Seg{i} ({b - a} bp):\n{s[a:b]}" for i, (a, b) in enumerate(segs)]
        return (
            f"Task T1b: 8-Segment Multi-Family Paralog Clustering.\n"
            f"Cluster segments Seg0..Seg{len(segs)-1} into homologous paralog families (3 true families plus 2 unrelated singleton decoys; "
            f"copies may be on forward or reverse-complement strand).\n"
            + "\n".join(parts)
            + '\nReturn ONLY valid JSON partitioning all indices 0..7 into lists of segment indices, e.g. {"groups": [[0, 3], [1, 4, 6], [2, 5], [7]]}.'
        )
    if t == "t2":
        q = pl["query"]
        ql = q[1] - q[0]
        return (
            f"Task T2: Multi-Copy Tracking and Single-Base PSV Calling.\n"
            f"Window length = {len(s)} bp (0-based coordinates [0, {len(s)}]). "
            f"Reference query copy is at [{q[0]}, {q[1]}] ({ql} bp).\n"
            f"Find ALL full-length homologous copies (>=65% of query length, forward or reverse-complement strand, INCLUDING the reference query [{q[0]}, {q[1]}] itself; "
            f"ignore truncated 46-56% decoys). Also call single-base paralogous sequence variants (PSVs: 0-based position within the query [0..{ql-1}] and observed alleles across copies, max 40).\n"
            f"Window:\n{s}\n"
            f'Return ONLY valid JSON: {{"count": <int>, "copies": [[start, end], ...], "psvs": [{{"pos": <int>, "alleles": ["A", "G"]}}, ...]}}'
        )
    if t == "t3":
        ca = s[pl["copy_A"][0]:pl["copy_A"][1]]
        cb = s[pl["copy_B"][0]:pl["copy_B"][1]]
        ob = s[pl["observed"][0]:pl["observed"][1]]
        return (
            f"Task T3: Blind Five-Class Structural Rearrangement Classification.\n"
            f"Classify Observed ({len(ob)} bp, coordinates [0, {len(ob)}]) relative to paralogous Copy_A ({len(ca)} bp) and Copy_B ({len(cb)} bp) into one of five classes:\n"
            f'- "gc": internal micro-gene conversion tract (2 switches A->B->A or B->A->B; donor is the converted tract source "B" or "A"; give left_bp [s,e] and right_bp [s,e])\n'
            f'- "del": NAHR deletion (single switch A->B; donor "B"; give left_bp [s,e] and right_bp [s,e] around breakpoint)\n'
            f'- "dup": reciprocal NAHR duplication (single switch B->A; donor "A"; give left_bp [s,e] and right_bp [s,e])\n'
            f'- "inv": non-collinear inversion (right segment reverse-complemented; donor "A" or "B"; give left_bp [s,e] and right_bp [s,e])\n'
            f'- "none": pure Copy_A or Copy_B with sequencing error burst (donor null, left_bp null, right_bp null)\n'
            f"Copy_A:\n{ca}\n"
            f"Copy_B:\n{cb}\n"
            f"Observed:\n{ob}\n"
            f'Return ONLY valid JSON: {{"event": "gc"|"del"|"dup"|"inv"|"none", "donor": "A"|"B"|null, "left_bp": [s, e]|null, "right_bp": [s, e]|null}}'
        )
    if t == "t5":
        ch = s[pl["child"][0]:pl["child"][1]]
        cands = [f"Cand{i} ({b - a} bp):\n{s[a:b]}" for i, (a, b) in enumerate(pl["candidates"])]
        return (
            f"Task T4: Eight-Haplotype Recombination Attribution.\n"
            f"Compare Child ({len(ch)} bp, 0-based [0, {len(ch)}], carrying ~1.0-1.5% sequencing noise) against 8 phased parental haplotypes Cand0..Cand7.\n"
            f'Classify recombination mode: "no_xover" (pure single parent), "xover" (single crossover parent1->parent2 with switch_bp [s,e]), '
            f'or "double_xover" (parent1->parent2->parent1 with switch_bp [s1,e1] and switch_bp_2 [s2,e2]). '
            f"Provide rank (permutation of all 8 indices 0..7 with primary parent1 first), parent2 (int or null), switch_bp, switch_bp_2, and confidence (0.0..1.0).\n"
            f"Child:\n{ch}\n"
            + "\n".join(cands)
            + '\nReturn ONLY valid JSON: {"mode": "no_xover"|"xover"|"double_xover", "rank": [0,1,2,3,4,5,6,7], "parent2": <int|null>, "switch_bp": [s, e]|null, "switch_bp_2": [s, e]|null, "confidence": <float>}'
        )
    if t == "t6":
        cands = pl["candidate_motifs"]
        return (
            f"Task T5: Noisy Tandem-Repeat Parsing.\n"
            f"Window length = {len(s)} bp (0-based [0, {len(s)}]). Candidate motifs (0-indexed): {cands}.\n"
            f"Ignore any short flanking distractor repeat and locate the main expanded tandem-repeat array (subject to ~1.5% substitution and ~0.5% indel noise). "
            f'Identify motif_idx (0..{len(cands)-1}), canonical_motif, composition ("pure", "interrupted", or "compound"), '
            f"n_interruptions (int), array_span ([start, end] 0-based coordinates), and copy_number (int).\n"
            f"Window:\n{s}\n"
            f'Return ONLY valid JSON: {{"motif_idx": <int>, "canonical_motif": "<str>", "composition": "pure"|"interrupted"|"compound", "n_interruptions": <int>, "array_span": [start, end], "copy_number": <int>}}'
        )
    raise ValueError(f"Unknown task {t}")


def extract_json_obj(text: str) -> dict | None:
    if not text:
        return None
    s = text.strip()
    # Try fenced blocks first (last block preferred)
    fenced = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", s, flags=re.S | re.I)
    for cand in reversed(fenced):
        try:
            obj = json.loads(re.sub(r",\s*([}\]])", r"\1", cand))
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    # Direct parse
    try:
        obj = json.loads(re.sub(r",\s*([}\]])", r"\1", s))
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    # Balanced brace scan from rightmost '{' backwards or largest valid dict
    objs = []
    depth, start = 0, -1
    in_str, esc = False, False
    for idx, ch in enumerate(s):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            if depth == 0:
                start = idx
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and start >= 0:
                chunk = s[start:idx + 1]
                try:
                    obj = json.loads(re.sub(r",\s*([}\]])", r"\1", chunk))
                    if isinstance(obj, dict):
                        objs.append(obj)
                except Exception:
                    pass
                start = -1
    return objs[-1] if objs else None


def normalize_prediction(it: dict, obj: dict | None) -> tuple[dict, bool]:
    iid = it["item_id"]
    t = it["tasks"][0]
    pl = it["payload"][t]
    if not isinstance(obj, dict):
        return ({"item_id": iid, t: {}}, False)
    # Allow wrapper {t: {...}} or flat {...}
    d = obj.get(t) if isinstance(obj.get(t), dict) else obj

    if t == "t1a":
        p = d.get("p", d.get("probability", d.get("prob")))
        if isinstance(p, (int, float)):
            return ({"item_id": iid, "t1a": {"p": round(min(1.0, max(0.0, float(p))), 5)}}, True)
        return ({"item_id": iid, "t1a": {"p": 0.5}}, False)

    if t == "t1b":
        segs = pl["segments"]
        raw_g = d.get("groups")
        if not isinstance(raw_g, list):
            return ({"item_id": iid, "t1b": {"groups": []}}, False)
        groups = []
        for grp in raw_g:
            if not isinstance(grp, list):
                continue
            mapped = []
            for elem in grp:
                if isinstance(elem, int) and 0 <= elem < len(segs):
                    mapped.append(segs[elem])
                elif isinstance(elem, str):
                    m = re.search(r"(\d+)", elem)
                    if m and 0 <= int(m.group(1)) < len(segs):
                        mapped.append(segs[int(m.group(1))])
                elif isinstance(elem, list) and len(elem) == 2 and all(isinstance(x, (int, float)) for x in elem):
                    mapped.append([int(elem[0]), int(elem[1])])
            if mapped:
                groups.append(sorted(mapped))
        return ({"item_id": iid, "t1b": {"groups": sorted(groups)}}, bool(groups))

    if t == "t2":
        cnt = d.get("count")
        cps_raw = d.get("copies") if isinstance(d.get("copies"), list) else []
        cps = []
        for iv in cps_raw:
            if isinstance(iv, list) and len(iv) == 2 and all(isinstance(x, (int, float)) for x in iv):
                a, b = int(iv[0]), int(iv[1])
                if b > a:
                    cps.append([a, b])
        if not isinstance(cnt, (int, float)):
            cnt = len(cps) if cps else 1
        psvs_raw = d.get("psvs") if isinstance(d.get("psvs"), list) else []
        psvs = []
        for pv in psvs_raw[:40]:
            if isinstance(pv, dict) and isinstance(pv.get("pos"), (int, float)):
                als = [str(x).upper() for x in (pv.get("alleles") or []) if str(x).upper() in ("A", "C", "G", "T")]
                psvs.append({"pos": int(pv["pos"]), "alleles": als})
        ok = ("count" in d) or bool(cps)
        return ({"item_id": iid, "t2": {"count": int(round(cnt)), "copies": cps, "psvs": psvs}}, ok)

    if t == "t3":
        ev = str(d.get("event", "")).lower().strip()
        if ev not in ("gc", "del", "dup", "inv", "none"):
            return ({"item_id": iid, "t3": {"event": "none", "donor": None, "left_bp": None, "right_bp": None}}, False)
        donor = d.get("donor")
        if isinstance(donor, str):
            donor = donor.strip().upper()
            if donor not in ("A", "B"):
                donor = None
        else:
            donor = None
        def norm_iv(v):
            if isinstance(v, list) and len(v) == 2 and all(isinstance(x, (int, float)) for x in v):
                return [int(min(v[0], v[1])), int(max(v[0], v[1]))]
            if isinstance(v, (int, float)):
                x = int(v)
                return [max(0, x - 80), x + 80]
            return None
        lb = norm_iv(d.get("left_bp"))
        rb = norm_iv(d.get("right_bp"))
        if ev != "none" and lb is not None and rb is None:
            rb = lb
        return ({"item_id": iid, "t3": {"event": ev, "donor": donor, "left_bp": lb, "right_bp": rb}}, True)

    if t == "t5":
        mode = str(d.get("mode", "")).lower().strip()
        if mode not in ("no_xover", "xover", "double_xover"):
            return ({"item_id": iid, "t5": {"mode": "no_xover", "rank": list(range(8)), "parent2": None, "switch_bp": None, "switch_bp_2": None, "confidence": 0.5}}, False)
        rk_raw = d.get("rank")
        rk = []
        if isinstance(rk_raw, list):
            for x in rk_raw:
                if isinstance(x, int) and 0 <= x < 8 and x not in rk:
                    rk.append(x)
        for k in range(8):
            if k not in rk:
                rk.append(k)
        p2 = d.get("parent2")
        p2 = int(p2) if isinstance(p2, (int, float)) and 0 <= int(p2) < 8 else None
        def norm_iv(v):
            if isinstance(v, list) and len(v) == 2 and all(isinstance(x, (int, float)) for x in v):
                return [int(min(v[0], v[1])), int(max(v[0], v[1]))]
            if isinstance(v, (int, float)):
                x = int(v)
                return [max(0, x - 100), x + 100]
            return None
        conf = d.get("confidence", 0.5)
        conf = min(1.0, max(0.0, float(conf))) if isinstance(conf, (int, float)) else 0.5
        return ({
            "item_id": iid,
            "t5": {
                "mode": mode, "rank": rk, "parent2": p2,
                "switch_bp": norm_iv(d.get("switch_bp")),
                "switch_bp_2": norm_iv(d.get("switch_bp_2")),
                "confidence": round(conf, 4),
            },
        }, True)

    if t == "t6":
        cands = pl["candidate_motifs"]
        midx = d.get("motif_idx")
        midx = int(midx) if isinstance(midx, (int, float)) and 0 <= int(midx) < len(cands) else None
        cm = str(d.get("canonical_motif") or "").strip().upper()
        if midx is None and cm:
            for ci, c in enumerate(cands):
                if c.upper() == cm:
                    midx = ci
                    break
        if midx is None:
            midx = 0
        if not cm:
            cm = cands[midx]
        comp = str(d.get("composition", "pure")).lower().strip()
        if comp not in ("pure", "interrupted", "compound"):
            comp = "pure"
        n_int = d.get("n_interruptions", 0)
        n_int = int(round(n_int)) if isinstance(n_int, (int, float)) else 0
        sp = d.get("array_span")
        if isinstance(sp, list) and len(sp) == 2 and all(isinstance(x, (int, float)) for x in sp):
            span = [int(min(sp[0], sp[1])), int(max(sp[0], sp[1]))]
        else:
            span = [0, 0]
        cn = d.get("copy_number", 1)
        cn = max(1, int(round(cn))) if isinstance(cn, (int, float)) else 1
        ok = ("motif_idx" in d or "canonical_motif" in d) and span[1] > span[0]
        return ({
            "item_id": iid,
            "t6": {
                "motif_idx": midx, "canonical_motif": cm, "composition": comp,
                "n_interruptions": n_int, "array_span": span, "copy_number": cn,
            },
        }, ok)

    return ({"item_id": iid, t: {}}, False)


def call_api_stream(url: str, secret: str, model_id: str, prompt: str, max_tokens: int, timeout_s: int) -> dict:
    payload = {
        "model": model_id,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "max_tokens": max_tokens,
        "temperature": 0,
        "reasoning_effort": "low",
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        url.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {secret}",
            "Content-Type": "application/json",
            "User-Agent": "codar-dna-bench/1.0",
        },
        method="POST",
    )
    content_parts, reason_parts = [], []
    finish_reason = "stop"
    usage = {}
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            dstr = line[5:].strip()
            if dstr == "[DONE]":
                break
            try:
                j = json.loads(dstr)
            except Exception:
                continue
            if j.get("usage"):
                usage = j["usage"]
            chs = j.get("choices") or []
            if chs:
                c0 = chs[0]
                if c0.get("finish_reason"):
                    finish_reason = c0["finish_reason"]
                delta = c0.get("delta") or {}
                if delta.get("content"):
                    content_parts.append(delta["content"])
                if delta.get("reasoning_content"):
                    reason_parts.append(delta["reasoning_content"])
    return {
        "choices": [{
            "finish_reason": finish_reason,
            "message": {
                "content": "".join(content_parts),
                "reasoning_content": "".join(reason_parts),
            },
        }],
        "usage": usage,
    }


def call_api(url: str, secret: str, model_id: str, prompt: str, max_tokens: int, timeout_s: int) -> dict:
    if model_id == "claude-opus-5-5":
        return call_api_stream(url, secret, model_id, prompt, max_tokens, timeout_s)
    payload = {
        "model": model_id,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "max_tokens": max_tokens,
        "temperature": 0,
        "reasoning_effort": "low",
    }
    req = urllib.request.Request(
        url.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {secret}",
            "Content-Type": "application/json",
            "User-Agent": "codar-dna-bench/1.0",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        if e.code == 400:
            body_txt = e.read().decode("utf-8", errors="replace")
            if "stream" in body_txt.lower():
                return call_api_stream(url, secret, model_id, prompt, max_tokens, timeout_s)
            raise urllib.error.HTTPError(e.url, e.code, body_txt[:160], e.headers, None)
        raise


def eval_single_model(spec, items: list[dict], seqs: dict[str, str], creds: dict[str, str]) -> dict:
    slug, model_id, p_url, p_key, f_url, f_key, conc, timeout_s = spec
    raw_path = RAW_DIR / f"{slug}.jsonl"
    lock = threading.Lock()

    # Load already-completed items (resumable!)
    done_map: dict[str, dict] = {}
    if raw_path.exists():
        for line in raw_path.read_text().splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                # Keep all valid ok items; also keep already budget-capped ok items (except old glm-5.4 truncations which we rescue cleanly under effort=low!)
                if rec.get("status") == "ok" and (rec.get("parse_ok") or (slug != "llm_glm_5_4" and rec.get("max_tokens_used", 0) >= 4096)):
                    done_map[rec["item_id"]] = rec
            except Exception:
                pass

    todo = [it for it in items if it["item_id"] not in done_map]
    print(f"[{slug}] Starting: {len(done_map)}/555 cached, {len(todo)} remaining (conc={conc}, timeout={timeout_s}s)", flush=True)

    t_start = time.time()
    counter = {"n": len(done_map), "ok": sum(1 for r in done_map.values() if r.get("parse_ok")),
               "pt": sum(r.get("prompt_tokens", 0) for r in done_map.values()),
               "ct": sum(r.get("completion_tokens", 0) for r in done_map.values()),
               "rt": sum(r.get("reasoning_tokens", 0) for r in done_map.values()),
               "err": 0}

    def run_item(it: dict) -> dict:
        iid = it["item_id"]
        task = it["tasks"][0]
        prompt = build_prompt(it, seqs)
        # Strict single-shot low-reasoning token cap (6144 for T2 PSV list, 4096 for all other tracks; NO 16384 retry!)
        max_tok = 6144 if task == "t2" else 4096
        last_err = ""
        tot_pt, tot_ct, tot_rt = 0, 0, 0
        t0 = time.time()

        for attempt in range(5):
            use_url, use_key = (p_url, p_key)
            if f_url and attempt >= 3:
                use_url, use_key = (f_url, f_key)
            try:
                body = call_api(use_url, creds[use_key], model_id, prompt, max_tok, timeout_s)
                ch = body["choices"][0]
                msg = ch.get("message", {})
                content = (msg.get("content") or "").strip()
                rc = (msg.get("reasoning_content") or "").strip()
                fin = ch.get("finish_reason", "")
                u = body.get("usage", {})
                pt = int(u.get("prompt_tokens") or 0)
                ct = int(u.get("completion_tokens") or 0)
                rt = int(((u.get("completion_tokens_details") or {}).get("reasoning_tokens")) or 0)
                tot_pt += pt; tot_ct += ct; tot_rt += rt

                obj = extract_json_obj(content)
                sub, parse_ok = normalize_prediction(it, obj)

                # Last-resort: if still not parseable in content, check end of reasoning_content for JSON
                if not parse_ok and rc:
                    obj_rc = extract_json_obj(rc[-2000:])
                    sub_rc, ok_rc = normalize_prediction(it, obj_rc)
                    if ok_rc:
                        sub, parse_ok = sub_rc, True

                rec = {
                    "item_id": iid, "task": task, "model": model_id, "status": "ok",
                    "finish_reason": fin, "parse_ok": parse_ok, "max_tokens_used": max_tok,
                    "prompt_chars": len(prompt), "prompt_tokens": tot_pt,
                    "completion_tokens": tot_ct, "reasoning_tokens": tot_rt,
                    "latency_s": round(time.time() - t0, 2),
                    "attempts": attempt + 1, "submission": sub,
                    "raw_tail": content[-200:] if not parse_ok else "",
                }
                return rec
            except urllib.error.HTTPError as e:
                code = e.code
                try:
                    msg_e = e.read().decode("utf-8", errors="replace")[:160].replace("\n", " ")
                except Exception:
                    msg_e = ""
                last_err = f"HTTP {code}: {msg_e}"
                if code == 402:
                    # Insufficient balance — stop retrying immediately so we don't spam the API
                    break
                if code in (429, 500, 502, 503, 504, 520, 522, 524):
                    sleep_s = min(60.0, (2.5 ** attempt) + random.uniform(0.5, 2.5))
                    time.sleep(sleep_s)
                    continue
                if code == 400 and max_tok > 8192:
                    max_tok = 8192
                    continue
                # Non-retryable 4xx -> still try fallback if available
                if f_url and attempt < 3:
                    time.sleep(2.0)
                    continue
                break
            except Exception as e:
                last_err = f"{type(e).__name__}: {str(e)[:140]}"
                sleep_s = min(45.0, (2.0 ** attempt) + random.uniform(0.5, 2.0))
                time.sleep(sleep_s)

        sub_empty, _ = normalize_prediction(it, None)
        return {
            "item_id": iid, "task": task, "model": model_id, "status": "error",
            "finish_reason": "error", "parse_ok": False, "max_tokens_used": max_tok,
            "prompt_chars": len(prompt), "prompt_tokens": tot_pt,
            "completion_tokens": tot_ct, "reasoning_tokens": tot_rt,
            "latency_s": round(time.time() - t0, 2),
            "attempts": 7, "error": last_err, "submission": sub_empty,
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as ex:
        futs = [ex.submit(run_item, it) for it in todo]
        for fut in concurrent.futures.as_completed(futs):
            rec = fut.result()
            with lock:
                done_map[rec["item_id"]] = rec
                with raw_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                counter["n"] += 1
                if rec.get("parse_ok"):
                    counter["ok"] += 1
                if rec.get("status") != "ok":
                    counter["err"] += 1
                counter["pt"] += rec.get("prompt_tokens", 0)
                counter["ct"] += rec.get("completion_tokens", 0)
                counter["rt"] += rec.get("reasoning_tokens", 0)
                if counter["n"] % 25 == 0 or counter["n"] == len(items):
                    el = time.time() - t_start
                    print(
                        f"[{slug:26s}] {counter['n']:3d}/555 | parse_ok={counter['ok']:3d} err={counter['err']:2d} | "
                        f"in={counter['pt']/1e6:.2f}M out={counter['ct']/1e6:.2f}M (reason={counter['rt']/1e6:.2f}M) | {el/60:.1f}m",
                        flush=True,
                    )

    # Assemble clean ordered 555-item submission JSONL and score (if local sklearn available, else score on H20)
    sub_path = SUB_DIR / f"{slug}.jsonl"
    with sub_path.open("w", encoding="utf-8") as fh:
        for it in items:
            rec = done_map[it["item_id"]]
            fh.write(json.dumps(rec["submission"], sort_keys=True) + "\n")

    eq = {"main_total": -1.0, "L1": -1.0, "L2": -1.0, "L3": -1.0, "L5": -1.0, "L6": -1.0}
    geo = -1.0
    try:
        sys.path.insert(0, str(Path("scripts/scoring").resolve()))
        import score_v1_hard as S
        score = S.score_submission(BENCH_DIR, S.load_jsonl(sub_path))
        (SCORE_DIR / f"{slug}.json").write_text(json.dumps(score, indent=2, sort_keys=True) + "\n")
        eq = score["aggregation_schemes_percent"]["equal_mean"]
        geo = score["aggregation_schemes_percent"]["gated_geometric"]["main_total"]
    except Exception as se:
        print(f"[{slug}] Local score_v1_hard deferred to H20 ({se})", flush=True)

    # Summarize per-track actual token usage
    by_track = defaultdict(lambda: {"n": 0, "parse_ok": 0, "err": 0, "pt": 0, "ct": 0, "rt": 0})
    for it in items:
        r = done_map[it["item_id"]]
        bt = by_track[r["task"]]
        bt["n"] += 1
        bt["parse_ok"] += int(bool(r.get("parse_ok")))
        bt["err"] += int(r.get("status") != "ok")
        bt["pt"] += int(r.get("prompt_tokens", 0))
        bt["ct"] += int(r.get("completion_tokens", 0))
        bt["rt"] += int(r.get("reasoning_tokens", 0))

    summary = {
        "slug": slug, "model_id": model_id,
        "equal_mean": eq, "gated_geometric_total": geo,
        "parse_ok": counter["ok"], "errors": counter["err"],
        "prompt_tokens": counter["pt"], "completion_tokens": counter["ct"],
        "reasoning_tokens": counter["rt"],
        "total_tokens": counter["pt"] + counter["ct"],
        "by_track": dict(by_track),
        "elapsed_sec": round(time.time() - t_start, 1),
    }
    print(
        f"=== DONE {slug:26s} | Equal={eq['main_total']:5.2f} Geo={geo:5.2f} | "
        f"T1={eq['L1']:5.2f} T2={eq['L2']:5.2f} T3={eq['L3']:5.2f} T4={eq['L5']:5.2f} T5={eq['L6']:5.2f} | "
        f"parse_ok={counter['ok']}/555 tot_tok={(counter['pt']+counter['ct'])/1e6:.2f}M ===",
        flush=True,
    )
    return summary


def main():
    global BENCH_DIR, OUT_DIR, RAW_DIR, SUB_DIR, SCORE_DIR
    ap = argparse.ArgumentParser(description="Evaluate an OpenAI-compatible LLM on Codar-DNA-Bench v1.0 (555 items)")
    ap.add_argument("--model", required=True, help="API model identifier (e.g., gpt-6.3-astra, claude-opus-5-5)")
    ap.add_argument("--slug", default=None, help="Output filename slug (defaults to sanitized model id)")
    ap.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"))
    ap.add_argument("--api-key-env", default="OPENAI_API_KEY", help="Env var holding the API key")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--timeout", type=int, default=240)
    ap.add_argument("--bench-dir", default="data/test")
    ap.add_argument("--out-dir", default="results/llm_runs")
    args = ap.parse_args()

    api_key = os.environ.get(args.api_key_env, "").strip()
    if not api_key:
        raise SystemExit(f"Missing API key: please export {args.api_key_env} before running.")

    BENCH_DIR = Path(args.bench_dir)
    OUT_DIR = Path(args.out_dir)
    RAW_DIR = OUT_DIR / "raw"
    SUB_DIR = OUT_DIR / "submissions"
    SCORE_DIR = OUT_DIR / "scores"
    for d in (OUT_DIR, RAW_DIR, SUB_DIR, SCORE_DIR):
        d.mkdir(parents=True, exist_ok=True)

    slug = args.slug or ("llm_" + re.sub(r"[^a-zA-Z0-9]+", "_", args.model).strip("_").lower())
    creds = {"api_key": api_key}
    spec = (slug, args.model, args.base_url.rstrip("/"), "api_key", None, None, args.concurrency, args.timeout)
    items, seqs = load_bench()
    print(f"Evaluating {args.model} ({slug}) across {len(items)} Codar-DNA-Bench items...", flush=True)
    eval_single_model(spec, items, seqs, creds)


if __name__ == "__main__":
    main()
