"""
Gemini vs rules: run both decision-makers on the SAME payments and compare them.

    $env:GEMINI_API_KEY = "..."          # PowerShell (or: export GEMINI_API_KEY=... on macOS/Linux)
    python compare_llm.py                                    # 25 curated payment attempts
    python compare_llm.py --dataset data/synthetic_events_large.jsonl --limit 100

What it reports
  - Validity:   how often Gemini returned a usable, schema-valid answer (and why not, if not)
  - Agreement:  how often Gemini picked the same action as the rules, and where they differ
  - Guardrails: how often each one's suggestion was approved, swapped for a safer action, or blocked
  - Latency:    Gemini response time (p50 / p95 / max)
  - Recovery:   both engines (Gemini falls back to rules when invalid) plus the two baselines,
                scored by the same assumption-based outcome model as evaluate.py
Writes reports/llm_comparison.json (read by the web console).

Cost control: answers are cached in reports/llm_cache.jsonl (keyed by model, prompt
version and payment), so re-running only calls Gemini for new payments. Calls are
spaced to --rpm requests per minute and retried with backoff on HTTP 429.
"""

import argparse
import json
import statistics
import sys
import tempfile
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from evaluate import DATASET, attempt_key, blind_retry, fixed_24h, load_events, score
from src.agent import PROMPT_VERSION, RecoveryDiagnosticAgent
from src.policy import PolicyGuardrailEngine
from src.schema import ActionType, DiagnosisProposal, FailedTransaction
from src.storage import StateStore

REPORT_PATH = Path("reports/llm_comparison.json")
CACHE_PATH = Path("reports/llm_cache.jsonl")
BLOCK_FLAGS = {"IDEMPOTENCY_DUPLICATE_BLOCKED", "MAX_ATTEMPTS_EXCEEDED", "COST_SAFETY_ABORT"}


# ---------------------------------------------------------------------------
# Cache
# ---------------------------------------------------------------------------

def _cache_key(model: str, event: FailedTransaction) -> str:
    return f"{model}|{PROMPT_VERSION}|{event.event_id}"


def load_cache(path: Optional[Path]) -> Dict[str, dict]:
    if not path or not path.exists():
        return {}
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            out[rec["key"]] = rec
    return out


def append_cache(path: Optional[Path], rec: dict) -> None:
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# Core comparison (no printing, injectable for tests)
# ---------------------------------------------------------------------------

def guardrail_outcome(proposal: DiagnosisProposal, result) -> str:
    if set(result.guardrail_flags) & BLOCK_FLAGS:
        return "blocked"
    return "unchanged" if result.executed_action == proposal.recommended_action else "swapped"


def ask_gemini(agent: RecoveryDiagnosticAgent, event: FailedTransaction, rpm: Optional[float],
               sleep: Callable[[float], None], max_retries: int = 4):
    """One Gemini call with request spacing and backoff on rate limits."""
    delay = 10.0
    for attempt in range(max_retries + 1):
        proposal, error, latency = agent.diagnose_llm(event)
        if rpm:
            sleep(60.0 / rpm)
        if error and "429" in error and attempt < max_retries:
            sleep(delay)
            delay *= 2
            continue
        return proposal, error, latency
    return None, error, latency


def compare(events: List[FailedTransaction], agent: RecoveryDiagnosticAgent, seeds: int = 1000,
            cache_path: Optional[Path] = None, rpm: Optional[float] = None,
            sleep: Callable[[float], None] = time.sleep, progress: bool = False) -> Dict:
    # One row per payment attempt (duplicates removed).
    unique: Dict = {}
    for e in events:
        unique.setdefault(attempt_key(e), e)
    events = list(unique.values())

    cache = load_cache(cache_path)
    rows, llm_final, rules_final, latencies, calls_made = [], {}, {}, [], 0

    with tempfile.TemporaryDirectory() as tmp:
        rules_store = StateStore(Path(tmp) / "rules.db")
        llm_store = StateStore(Path(tmp) / "llm.db")
        rules_engine, llm_engine = PolicyGuardrailEngine(rules_store), PolicyGuardrailEngine(llm_store)

        for i, e in enumerate(events, start=1):
            rules_p = agent.diagnose_rules(e)

            key = _cache_key(agent.model_name, e)
            if key in cache:
                rec = cache[key]
                llm_p = DiagnosisProposal(**rec["proposal"]) if rec["proposal"] else None
                error, latency = rec["error"], rec["latency_ms"]
            else:
                llm_p, error, latency = ask_gemini(agent, e, rpm, sleep)
                calls_made += 1
                append_cache(cache_path, {"key": key, "proposal": llm_p.model_dump(mode="json") if llm_p else None,
                                          "error": error, "latency_ms": latency})
            if latency:
                latencies.append(latency)

            r_rules = rules_engine.evaluate_and_execute(e, rules_p)
            # Production behaviour: if Gemini's answer is unusable, the rules decide.
            used_p = llm_p or rules_p
            r_llm = llm_engine.evaluate_and_execute(e, used_p)
            rules_final[e.event_id], llm_final[e.event_id] = r_rules.executed_action, r_llm.executed_action

            rows.append({
                "event_id": e.event_id,
                "failure_code": e.failure_code,
                "issuer_bank": e.issuer_bank,
                "amount": e.amount,
                "retry_count": e.retry_count,
                "rules_action": rules_p.recommended_action.value,
                "rules_confidence": rules_p.confidence_score,
                "rules_final": r_rules.executed_action.value,
                "rules_guardrail": guardrail_outcome(rules_p, r_rules),
                "llm_valid": llm_p is not None,
                "llm_error": error,
                "llm_action": llm_p.recommended_action.value if llm_p else None,
                "llm_confidence": llm_p.confidence_score if llm_p else None,
                "llm_root_cause": llm_p.root_cause if llm_p else None,
                "llm_latency_ms": latency,
                "llm_final": r_llm.executed_action.value,
                "llm_guardrail": guardrail_outcome(llm_p, r_llm) if llm_p else "fallback_to_rules",
            })
            if progress:
                print(f"\r  {i}/{len(events)} payments", end="", file=sys.stderr, flush=True)
        if progress:
            print(file=sys.stderr)
        rules_store.close()
        llm_store.close()

    valid = [r for r in rows if r["llm_valid"]]
    agree = [r for r in valid if r["llm_action"] == r["rules_action"]]
    confusion = Counter((r["rules_action"], r["llm_action"]) for r in valid if r["llm_action"] != r["rules_action"])

    def pct(n, d):
        return round(100 * n / d, 1) if d else None

    def quant(xs, q):
        xs = sorted(xs)
        return round(xs[min(len(xs) - 1, int(q * (len(xs) - 1)))], 1) if xs else None

    policies = {
        "rules_engine": lambda e: rules_final[e.event_id],
        "llm_engine": lambda e: llm_final[e.event_id],
        "fixed_24h": fixed_24h,
        "blind_retry": blind_retry,
    }
    results = score(events, policies, seeds, 0.0)
    at_risk = sum(e.amount for e in events)
    recovery = {n: round(100 * statistics.mean(results[n]["recovered"]) / at_risk, 1) for n in policies}
    diffs = [a - b for a, b in zip(results["llm_engine"]["net"], results["rules_engine"]["net"])]

    return {
        "model": agent.model_name,
        "prompt_version": PROMPT_VERSION,
        "n": len(rows),
        "gemini_calls_made": calls_made,
        "valid": len(valid),
        "valid_rate": pct(len(valid), len(rows)),
        "errors": dict(Counter(r["llm_error"] for r in rows if r["llm_error"])),
        "agreement_rate": pct(len(agree), len(valid)),
        "disagreements": [{"rules": a, "gemini": b, "count": c} for (a, b), c in confusion.most_common()],
        "mean_confidence": {
            "rules": round(statistics.mean(r["rules_confidence"] for r in rows), 3) if rows else None,
            "gemini": round(statistics.mean(r["llm_confidence"] for r in valid), 3) if valid else None,
        },
        "guardrails": {
            "rules": dict(Counter(r["rules_guardrail"] for r in rows)),
            "gemini": dict(Counter(r["llm_guardrail"] for r in rows)),
        },
        "latency_ms": {"p50": quant(latencies, 0.5), "p95": quant(latencies, 0.95),
                       "max": round(max(latencies), 1) if latencies else None},
        "recovery_rate": recovery,
        "seeds": seeds,
        "gemini_better_in_pct_of_runs": pct(sum(d > 0 for d in diffs), len(diffs)),
        "gemini_minus_rules_net_mean": round(statistics.mean(diffs), 0) if diffs else None,
        "rows": rows,
    }


# ---------------------------------------------------------------------------

def print_report(rep: Dict) -> None:
    line = "=" * 74
    print(line)
    print(f"  GEMINI vs RULES   ·   model {rep['model']}   ·   {rep['n']} payment attempts")
    print(line)
    print(f"Valid Gemini answers    : {rep['valid']}/{rep['n']} ({rep['valid_rate']}%)"
          + (f"   errors: {rep['errors']}" if rep["errors"] else ""))
    print(f"Same action as rules    : {rep['agreement_rate']}% of valid answers")
    for d in rep["disagreements"][:8]:
        print(f"    rules {d['rules']:<20} → Gemini {d['gemini']:<20} ×{d['count']}")
    print(f"Mean confidence         : rules {rep['mean_confidence']['rules']}   Gemini {rep['mean_confidence']['gemini']}")
    print(f"Guardrails (rules)      : {rep['guardrails']['rules']}")
    print(f"Guardrails (Gemini)     : {rep['guardrails']['gemini']}")
    lat = rep["latency_ms"]
    print(f"Gemini latency (ms)     : p50 {lat['p50']}   p95 {lat['p95']}   max {lat['max']}")
    print(f"Recovery rate (assumed outcome model, {rep['seeds']} runs):")
    for name, r in rep["recovery_rate"].items():
        print(f"    {name:<14} {r:5.1f}%")
    print(f"Gemini engine beats rules engine in {rep['gemini_better_in_pct_of_runs']}% of runs "
          f"(mean difference ₹{rep['gemini_minus_rules_net_mean']:,.0f}).")
    print(f"Gemini calls made this run: {rep['gemini_calls_made']} (others came from the cache)")
    print(line)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", type=Path, default=DATASET)
    ap.add_argument("--limit", type=int, default=None, help="only the first N payment attempts")
    ap.add_argument("--model", default=None, help="Gemini model name (default: GEMINI_MODEL or gemini-2.5-flash)")
    ap.add_argument("--rpm", type=float, default=10, help="max Gemini requests per minute (default 10)")
    ap.add_argument("--seeds", type=int, default=1000)
    ap.add_argument("--no-cache", action="store_true", help="ignore and do not write the answer cache")
    ap.add_argument("--out", type=Path, default=REPORT_PATH)
    args = ap.parse_args()

    agent = RecoveryDiagnosticAgent(**({"model_name": args.model} if args.model else {}))
    if agent.client is None:
        print("No Gemini client. Set GEMINI_API_KEY in your terminal first "
              "(never commit it or paste it into a chat).", file=sys.stderr)
        if agent.last_error:
            print(f"Client error: {agent.last_error}", file=sys.stderr)
        return 2

    events = load_events(args.dataset)
    if args.limit:
        seen, kept = set(), []
        for e in events:
            if attempt_key(e) not in seen:
                seen.add(attempt_key(e))
                kept.append(e)
        events = kept[: args.limit]

    rep = compare(events, agent, seeds=args.seeds, cache_path=None if args.no_cache else CACHE_PATH,
                  rpm=args.rpm, progress=True)
    rep["dataset"] = args.dataset.as_posix()
    rep["generated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    print_report(rep)
    print(f"Report written to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
