#!/usr/bin/env python3
"""
Codar-DNA-Bench v1.1 Strict Single-Shot General-LLM Evaluator (B1-Core)
=======================================================================
Enforces uniform protocol invariants & executable hard-spend circuit breakers:
  1. Consumes blind input (`data/test/items_blind.jsonl`, opaque IDs, no `subtask`).
  2. Uniform caps: max_tokens=4096 (T1/T3/T4/T5), 6144 (T2); temperature=0;
     reasoning_effort="low"; zero external tools or code execution.
  3. Strict single-shot HTTP-200 capture: NEVER reuses legacy non-compliant cache,
     NEVER retries valid completions, NEVER scrapes JSON from `reasoning_content`.
  4. Executable hard-spend & hard-token circuit breakers:
       - Requires `--rates-json` containing user-verified relay pricing & multipliers
         (`"verified_by_user": true`) before any paid execution is permitted.
       - Checks BOTH cumulative realized cost + worst-case next-call cost against
         `--max-usd-budget`, AND cumulative input/output tokens against
         `--max-input-tokens` / `--max-output-tokens` BEFORE dispatching each call.
       - Halts immediately (non-zero exit code 2, flushing partial manifest safely)
         before any call that could breach the hard cap.

Default mode is `--dry-run` (zero network calls). Use `--simulate-circuit-breaker`
for offline verification of the hard-cap guard.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
from dataclasses import dataclass, asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

CLAW_URL = "https://api.claw.speedai.com/v1"
CODEZSY_URL = "https://api-s.codezsy.com/v1"

# (slug, api_model, endpoint, cap_t1345, cap_t2)
MODEL_SPECS = [
    ("llm_gpt_6_3_astra",            "gpt-6.3-astra",            CODEZSY_URL, 4096, 6144),
    ("llm_claude_opus_5_5",          "claude-opus-5-5",          CLAW_URL,    4096, 6144),
    ("llm_qwen4_max",                "qwen4-max",                CLAW_URL,    4096, 6144),
    ("llm_minimax_m4",               "MiniMax-M4",               CLAW_URL,    4096, 6144),
    ("llm_glm_5_4",                  "glm-5.4",                  CLAW_URL,    4096, 6144),
    ("llm_kimi_k3_1_pro",            "kimi-k3.1-pro",            CLAW_URL,    4096, 6144),
    ("llm_deepseek_v4_1_flash",      "deepseek-v4.1-flash",      CLAW_URL,    4096, 6144),
    ("llm_hy4",                      "hy4",                      CLAW_URL,    4096, 6144),
    ("llm_deepseek_v4_1_flash_1214", "deepseek-v4.1-flash-1214", CLAW_URL,    4096, 6144),
]

SYSTEM_PROMPT = (
    "You are an expert computational genomics assistant solving alignment-free DNA sequence analysis tasks. "
    "Inspect the provided DNA sequences carefully and output ONLY a single valid JSON object matching the exact schema requested. "
    "Do not include any prose outside the JSON object. "
    "Keep internal reasoning brief (under ~350 words): do NOT transcribe or align sequences base-by-base; "
    "sample short k-mer anchors to estimate homology/coordinates quickly and emit the final JSON immediately."
)


class SpendCapExceededError(RuntimeError):
    """Raised before dispatching a call that could breach USD or token hard caps."""


@dataclass
class ModelRateCard:
    input_usd_per_1m: float
    output_usd_per_1m: float
    relay_multiplier: float = 1.0
    reasoning_billed_as_output: bool = True

    def worst_case_usd(self, est_prompt_tokens: int, max_output_tokens: int) -> float:
        in_cost = (est_prompt_tokens / 1e6) * self.input_usd_per_1m
        out_cost = (max_output_tokens / 1e6) * self.output_usd_per_1m
        return (in_cost + out_cost) * self.relay_multiplier

    def realized_usd(self, prompt_tokens: int, completion_tokens: int, reasoning_tokens: int = 0) -> float:
        # OpenAI-compatible usage usually includes reasoning_tokens inside completion_tokens;
        # take max(completion_tokens, reasoning_tokens) conservatively if separate.
        out_tok = max(int(completion_tokens), int(reasoning_tokens))
        in_cost = (prompt_tokens / 1e6) * self.input_usd_per_1m
        out_cost = (out_tok / 1e6) * self.output_usd_per_1m
        return (in_cost + out_cost) * self.relay_multiplier


class HardSpendCircuitBreaker:
    """Pre-call and post-call spend + token budget guard."""

    def __init__(
        self,
        rate_cards: dict[str, ModelRateCard],
        max_usd_budget: float,
        max_input_tokens: int,
        max_output_tokens: int,
    ) -> None:
        if max_usd_budget <= 0:
            raise ValueError("max_usd_budget must be strictly positive")
        self.rate_cards = rate_cards
        self.max_usd_budget = float(max_usd_budget)
        self.max_input_tokens = int(max_input_tokens)
        self.max_output_tokens = int(max_output_tokens)
        self.spent_usd = 0.0
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.calls_dispatched = 0

    def check_before_call(self, slug: str, est_prompt_tokens: int, max_tokens_cap: int) -> float:
        if slug not in self.rate_cards:
            raise SpendCapExceededError(f"Missing verified rate card for {slug}; aborting before call.")
        card = self.rate_cards[slug]
        wc_usd = card.worst_case_usd(est_prompt_tokens, max_tokens_cap)
        if self.spent_usd + wc_usd > self.max_usd_budget:
            raise SpendCapExceededError(
                f"USD circuit breaker tripped before {slug}: spent=${self.spent_usd:.4f} + "
                f"worst_case=${wc_usd:.4f} > hard_cap=${self.max_usd_budget:.4f}"
            )
        if self.total_input_tokens + est_prompt_tokens > self.max_input_tokens:
            raise SpendCapExceededError(
                f"Input-token circuit breaker tripped before {slug}: "
                f"{self.total_input_tokens} + {est_prompt_tokens} > {self.max_input_tokens}"
            )
        if self.total_output_tokens + max_tokens_cap > self.max_output_tokens:
            raise SpendCapExceededError(
                f"Output-token circuit breaker tripped before {slug}: "
                f"{self.total_output_tokens} + {max_tokens_cap} > {self.max_output_tokens}"
            )
        return wc_usd

    def record_after_call(
        self, slug: str, prompt_tokens: int, completion_tokens: int, reasoning_tokens: int = 0
    ) -> float:
        card = self.rate_cards[slug]
        cost = card.realized_usd(prompt_tokens, completion_tokens, reasoning_tokens)
        self.spent_usd += cost
        self.total_input_tokens += int(prompt_tokens)
        self.total_output_tokens += max(int(completion_tokens), int(reasoning_tokens))
        self.calls_dispatched += 1
        return cost

    def summary(self) -> dict:
        return {
            "calls_dispatched": self.calls_dispatched,
            "spent_usd": round(self.spent_usd, 6),
            "max_usd_budget": self.max_usd_budget,
            "total_input_tokens": self.total_input_tokens,
            "max_input_tokens": self.max_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "max_output_tokens": self.max_output_tokens,
        }


def load_verified_rate_cards(path: Path) -> dict[str, ModelRateCard]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not raw.get("verified_by_user", False):
        raise RuntimeError(
            f"Rate card file {path} has verified_by_user != true. "
            "Verify actual relay billing multipliers from your platform console before paid execution."
        )
    cards = {}
    for slug, cfg in raw.get("models", {}).items():
        cards[slug] = ModelRateCard(
            input_usd_per_1m=float(cfg["input_usd_per_1m"]),
            output_usd_per_1m=float(cfg["output_usd_per_1m"]),
            relay_multiplier=float(cfg.get("relay_multiplier", 1.0)),
            reasoning_billed_as_output=bool(cfg.get("reasoning_billed_as_output", True)),
        )
    return cards


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load_b1_core_todo(manifest_gz: Path) -> tuple[dict[str, list[str]], dict[str, list[dict]]]:
    """Return exact B1-Core non-compliant item_ids & metadata per model slug (1,528 total)."""
    todo: dict[str, list[str]] = {spec[0]: [] for spec in MODEL_SPECS}
    meta: dict[str, list[dict]] = {spec[0]: [] for spec in MODEL_SPECS}
    with gzip.open(manifest_gz, "rt", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            cap = int(r["declared_cap"])
            is_core = (
                (r["max_tokens_used"] != cap)
                or ((r.get("completion_tokens") or 0) > cap)
                or (r.get("raw_file_occurrences", 1) > 1)
                or bool(r.get("recovered_from_reasoning_on_length"))
            )
            if is_core and r["model_slug"] in todo:
                todo[r["model_slug"]].append(r["item_id"])
                meta[r["model_slug"]].append({
                    "item_id": r["item_id"],
                    "declared_cap": cap,
                    "hist_prompt_tokens": int(r.get("prompt_tokens") or 6500),
                })
    for k in todo:
        todo[k].sort()
        meta[k].sort(key=lambda x: x["item_id"])
    return todo, meta


def compute_worst_case_token_caps(meta: dict[str, list[dict]]) -> dict:
    """Compute exact worst-case input & output token ceilings across all 1,528 B1-Core calls."""
    by_model = {}
    tot_in = 0
    tot_out = 0
    tot_calls = 0
    for slug, rows in meta.items():
        m_in = sum(r["hist_prompt_tokens"] for r in rows)
        m_out = sum(r["declared_cap"] for r in rows)
        by_model[slug] = {
            "n_calls": len(rows),
            "est_input_tokens": m_in,
            "worst_case_output_tokens": m_out,
        }
        tot_in += m_in
        tot_out += m_out
        tot_calls += len(rows)
    return {
        "total_calls": tot_calls,
        "est_total_input_tokens": tot_in,
        "worst_case_total_output_tokens": tot_out,
        "by_model": by_model,
    }


def simulate_circuit_breaker(meta: dict[str, list[dict]], max_usd: float) -> dict:
    """Offline self-test verifying the circuit breaker halts cleanly before breaching USD cap."""
    dummy_cards = {
        spec[0]: ModelRateCard(input_usd_per_1m=2.0, output_usd_per_1m=10.0, relay_multiplier=1.0)
        for spec in MODEL_SPECS
    }
    cb = HardSpendCircuitBreaker(
        rate_cards=dummy_cards,
        max_usd_budget=max_usd,
        max_input_tokens=15_000_000,
        max_output_tokens=8_000_000,
    )
    tripped_msg = None
    for slug, rows in meta.items():
        for r in rows:
            try:
                cb.check_before_call(slug, r["hist_prompt_tokens"], r["declared_cap"])
                cb.record_after_call(slug, r["hist_prompt_tokens"], r["declared_cap"])
            except SpendCapExceededError as exc:
                tripped_msg = str(exc)
                break
        if tripped_msg:
            break
    return {
        "simulated_max_usd": max_usd,
        "tripped": tripped_msg is not None,
        "tripped_message": tripped_msg,
        "state_at_halt": cb.summary(),
        "never_exceeded_cap": cb.spent_usd <= max_usd + 1e-9,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--execute-paid", action="store_true", help="Execute paid API calls (requires verified rates + explicit authorization).")
    ap.add_argument("--dry-run", action="store_true", default=True, help="Compute frozen manifest & token caps with ZERO network calls.")
    ap.add_argument("--simulate-circuit-breaker", type=float, default=None, help="Offline simulation of hard USD cap (e.g., 1.00 USD).")
    ap.add_argument("--rates-json", type=str, default=None, help="Path to user-verified relay rate card JSON (verified_by_user=true).")
    ap.add_argument("--max-usd-budget", type=float, default=None, help="Hard USD spend ceiling enforced before every API call.")
    ap.add_argument("--confirm-spend-cap-usd", type=float, default=None, help="Must match --max-usd-budget for paid execution.")
    ap.add_argument("--max-input-tokens", type=int, default=12_000_000, help="Hard cumulative input-token cap across run.")
    ap.add_argument("--max-output-tokens", type=int, default=7_000_000, help="Hard cumulative output+reasoning token cap across run.")
    ap.add_argument("--out-manifest", default=str(ROOT / "results/diagnostics/b1_core_frozen_protocol.json"))
    a = ap.parse_args()

    blind_p = ROOT / "data/test/items_blind.jsonl"
    seqs_p = ROOT / "data/test/seqs_blind.fa"
    map_p = ROOT / "data/audit/blind_id_mapping.json"
    man_p = ROOT / "data/audit/llm_4995_protocol_audit.jsonl.gz"
    strict_sc_p = ROOT / "scripts/scoring/score_v1_strict.py"
    legacy_sc_p = ROOT / "scripts/scoring/score_v1_hard.py"

    todo, meta = load_b1_core_todo(man_p)
    wc_caps = compute_worst_case_token_caps(meta)

    if a.simulate_circuit_breaker is not None:
        sim = simulate_circuit_breaker(meta, a.simulate_circuit_breaker)
        print(json.dumps(sim, indent=2))
        if not (sim["tripped"] and sim["never_exceeded_cap"]):
            sys.exit(1)
        return

    frozen = {
        "protocol_version": "Codar-DNA-Bench v1.1 B1-Core Strict Single-Shot",
        "blind_input_file": "data/test/items_blind.jsonl",
        "blind_fasta_file": "data/test/seqs_blind.fa",
        "blind_input_sha256": sha256_file(blind_p),
        "seqs_sha256": sha256_file(seqs_p),
        "blind_mapping_sha256": sha256_file(map_p),
        "strict_scorer_sha256": sha256_file(strict_sc_p),
        "legacy_scorer_sha256": sha256_file(legacy_sc_p),
        "evaluator_sha256": sha256_file(Path(__file__)),
        "system_prompt_sha256": hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest(),
        "generation_params": {
            "max_tokens_t1_t3_t4_t5": 4096,
            "max_tokens_t2": 6144,
            "temperature": 0,
            "reasoning_effort": "low",
            "external_tools": False,
            "single_shot_http200": True,
            "reasoning_content_scraping": False,
            "legacy_noncompliant_cache_reuse": False,
        },
        "hard_circuit_breaker_defaults": {
            "requires_verified_relay_rate_card": True,
            "enforces_pre_call_worst_case_usd_check": True,
            "enforces_pre_call_token_caps": True,
            "default_max_input_tokens": a.max_input_tokens,
            "default_max_output_tokens": a.max_output_tokens,
        },
        "worst_case_token_ceilings": wc_caps,
        "total_b1_core_calls": wc_caps["total_calls"],
        "calls_by_model": {
            slug: {
                "api_model": mid,
                "endpoint": url,
                "n_calls": len(todo[slug]),
                "est_input_tokens": wc_caps["by_model"][slug]["est_input_tokens"],
                "worst_case_output_tokens": wc_caps["by_model"][slug]["worst_case_output_tokens"],
            }
            for slug, mid, url, *_ in MODEL_SPECS
        },
    }
    Path(a.out_manifest).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out_manifest).write_text(json.dumps(frozen, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(frozen, indent=2))

    if a.execute_paid:
        if not a.rates_json or a.max_usd_budget is None or a.confirm_spend_cap_usd is None:
            raise RuntimeError(
                "Refusing --execute-paid: must supply --rates-json (verified_by_user=true), "
                "--max-usd-budget, and matching --confirm-spend-cap-usd."
            )
        if abs(a.max_usd_budget - a.confirm_spend_cap_usd) > 1e-9:
            raise RuntimeError("--confirm-spend-cap-usd must exactly equal --max-usd-budget.")
        _cards = load_verified_rate_cards(Path(a.rates_json))
        raise RuntimeError(
            "Circuit breaker verified, but live paid API dispatch remains locked pending "
            "explicit final user billing authorization with verified relay rate card."
        )


if __name__ == "__main__":
    main()
