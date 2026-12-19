"""
Evaluation harness for the AI Revenue Recovery Orchestration Engine.

What it measures
----------------
1. Recovery performance: the AI engine vs two simple baselines, all scored by
   the SAME outcome model (src/outcome_model.py) with the SAME random draws per
   event, over many seeds. Results are reported as mean and a 95% interval.
     - blind_retry : retry immediately (what "no intelligence" looks like)
     - fixed_24h   : always retry after 24h (a stronger naive baseline)
   All strategies stop after 3 prior attempts, so the comparison is fair.
2. Idempotency: duplicates are sent THROUGH the guardrail engine (not filtered
   out beforehand), and the whole dataset is replayed to check nothing runs twice.

Caveat: the outcome model's probabilities are assumptions, not real data.
Use --perturb to see how much the conclusion depends on them.

Usage:
  python evaluate.py                 # 1000 seeds, fixed assumptions
  python evaluate.py --perturb 0.15  # also shift every probability by up to ±0.15
  python evaluate.py --seeds 200 --quiet
"""

import argparse
import json
import random
import statistics
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Callable, Dict, List

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from src.agent import RecoveryDiagnosticAgent
from src.outcome_model import (
    ACTION_COST,
    perturbed_table,
    success_probability,
)
from src.policy import MAX_RETRY_ATTEMPTS, PolicyGuardrailEngine
from src.schema import ActionType, FailedTransaction
from src.storage import StateStore
from src.tools import check_bank_health

DATASET = Path("data/synthetic_events.jsonl")


# ---------------------------------------------------------------------------
# Strategies: each maps an event to the action it would take.
# ---------------------------------------------------------------------------

def blind_retry(event: FailedTransaction) -> ActionType:
    return ActionType.RETRY_IMMEDIATE if event.retry_count < MAX_RETRY_ATTEMPTS else ActionType.ABSTAIN


def fixed_24h(event: FailedTransaction) -> ActionType:
    return ActionType.RETRY_24H if event.retry_count < MAX_RETRY_ATTEMPTS else ActionType.ABSTAIN


def load_events(path: Path) -> List[FailedTransaction]:
    with open(path, "r", encoding="utf-8") as f:
        return [FailedTransaction(**json.loads(line)) for line in f if line.strip()]


def run_engine(events: List[FailedTransaction], store: StateStore) -> Dict:
    """
    Run every event (duplicates included) through agent + guardrails once.
    The engine's decisions do not depend on the random seed, so one pass is enough;
    the seeds only affect which outcomes succeed.
    """
    agent = RecoveryDiagnosticAgent()
    engine = PolicyGuardrailEngine(state_store=store)

    actions: Dict[str, ActionType] = {}
    event_source: Dict[str, str] = {}
    sources: Counter = Counter()
    seen: set = set()
    dup_blocked = dup_executed = 0

    for event in events:
        proposal = agent.diagnose(event)
        result = engine.evaluate_and_execute(event, proposal)
        if event.event_id in seen:
            if "IDEMPOTENCY_DUPLICATE_BLOCKED" in result.guardrail_flags:
                dup_blocked += 1
            else:
                dup_executed += 1
            continue
        seen.add(event.event_id)
        actions[event.event_id] = result.executed_action
        event_source[event.event_id] = agent.last_source
        sources[agent.last_source] += 1

    return {
        "actions": actions,
        "event_source": event_source,
        "sources": sources,
        "dup_blocked": dup_blocked,
        "dup_executed": dup_executed,
        "engine": engine,
        "agent": agent,
    }


def replay_check(events: List[FailedTransaction], run: Dict) -> int:
    """Send the whole dataset again on the same store. Returns how many executed (should be 0)."""
    executed = 0
    for event in events:
        result = run["engine"].evaluate_and_execute(event, run["agent"].diagnose(event))
        if "IDEMPOTENCY_DUPLICATE_BLOCKED" not in result.guardrail_flags:
            executed += 1
    return executed


def same_transaction_check(events: List[FailedTransaction], run: Dict) -> bool:
    """
    Probe: the same payment attempt (same transaction_id and retry_count)
    redelivered under a NEW event_id.
    Returns True if the engine blocks it (safe), False if it would act twice.
    """
    original = events[0]
    clone = original.model_copy(update={"event_id": original.event_id + "_redelivered"})
    result = run["engine"].evaluate_and_execute(clone, run["agent"].diagnose(clone))
    return "IDEMPOTENCY_DUPLICATE_BLOCKED" in result.guardrail_flags


# ---------------------------------------------------------------------------
# Monte Carlo scoring
# ---------------------------------------------------------------------------

def score(
    events: List[FailedTransaction],
    policies: Dict[str, Callable[[FailedTransaction], ActionType]],
    seeds: int,
    perturb: float,
) -> Dict[str, Dict[str, List[float]]]:
    """
    For each seed, draw ONE uniform number per event and reuse it for every
    strategy (common random numbers), so differences come from the actions chosen,
    not from luck.
    """
    bank_status = {e.event_id: check_bank_health(e.issuer_bank)["status"] for e in events}
    out = {name: {"recovered": [], "cost": [], "net": []} for name in policies}

    for seed in range(seeds):
        rng = random.Random(seed)
        table = perturbed_table(rng, perturb) if perturb > 0 else None
        draws = {e.event_id: rng.random() for e in events}

        for name, policy in policies.items():
            recovered = cost = 0.0
            for e in events:
                action = policy(e)
                cost += ACTION_COST[action]
                p = success_probability(action, e.failure_code, bank_status[e.event_id], e.retry_count, table)
                if draws[e.event_id] < p:
                    recovered += e.amount
            out[name]["recovered"].append(recovered)
            out[name]["cost"].append(cost)
            out[name]["net"].append(recovered - cost)
    return out


def interval(values: List[float]) -> str:
    s = sorted(values)
    lo, hi = s[int(0.025 * (len(s) - 1))], s[int(0.975 * (len(s) - 1))]
    return f"{statistics.mean(values):>10,.0f}  [{lo:>9,.0f} – {hi:>9,.0f}]"


def expected_by_code(events, policies) -> Dict[str, Dict[str, float]]:
    """Exact expected recovery rate (% of at-risk INR) per failure code, no sampling."""
    at_risk: Dict[str, float] = defaultdict(float)
    exp: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for e in events:
        status = check_bank_health(e.issuer_bank)["status"]
        at_risk[e.failure_code] += e.amount
        for name, policy in policies.items():
            exp[e.failure_code][name] += e.amount * success_probability(
                policy(e), e.failure_code, status, e.retry_count
            )
    return {code: {n: 100 * v / at_risk[code] for n, v in row.items()} for code, row in exp.items()}


# ---------------------------------------------------------------------------

STRATEGIES = ("ai_engine", "blind_retry", "fixed_24h")


def compute_evaluation(seeds: int = 1000, perturb: float = 0.0, dataset: Path = DATASET) -> Dict:
    """
    Run the full evaluation and return plain data (no printing), so both the CLI
    report and the Streamlit dashboard use exactly the same numbers.
    """
    all_events = load_events(dataset)

    with tempfile.TemporaryDirectory() as tmp:
        store = StateStore(db_path=Path(tmp) / "eval_state.db")
        run = run_engine(all_events, store)
        replay_executed = replay_check(all_events, run)
        same_tx_blocked = same_transaction_check(all_events, run)
        store.close()

    unique: Dict[str, FailedTransaction] = {}
    for e in all_events:
        unique.setdefault(e.event_id, e)
    events = list(unique.values())
    at_risk = sum(e.amount for e in events)

    actions = run["actions"]
    policies = {
        "ai_engine": lambda e: actions[e.event_id],
        "blind_retry": blind_retry,
        "fixed_24h": fixed_24h,
    }
    results = score(events, policies, seeds, perturb)

    # Paired differences: engine minus each baseline, per seed.
    lifts = {
        b: [a - c for a, c in zip(results["ai_engine"]["net"], results[b]["net"])]
        for b in ("blind_retry", "fixed_24h")
    }

    # One row per unique event, with each strategy's action and success probability.
    event_rows = []
    for e in events:
        status = check_bank_health(e.issuer_bank)["status"]
        row = {
            "event_id": e.event_id,
            "failure_code": e.failure_code,
            "issuer_bank": e.issuer_bank,
            "bank_status": status,
            "amount": e.amount,
            "retry_count": e.retry_count,
            "decided_by": run["event_source"][e.event_id],
        }
        for name, policy in policies.items():
            act = policy(e)
            row[f"{name}_action"] = act.value
            row[f"{name}_p"] = success_probability(act, e.failure_code, status, e.retry_count)
        event_rows.append(row)

    return {
        "seeds": seeds,
        "perturb": perturb,
        "n_rows": len(all_events),
        "n_unique": len(events),
        "at_risk": at_risk,
        "events": event_rows,
        "results": results,
        "lifts": lifts,
        "by_code": expected_by_code(events, policies),
        "sources": dict(run["sources"]),
        "dup_executed": run["dup_executed"],
        "dup_blocked": run["dup_blocked"],
        "replay_executed": replay_executed,
        "same_tx_blocked": same_tx_blocked,
    }


def run_evaluation(seeds: int = 1000, perturb: float = 0.0, verbose: bool = True) -> Dict:
    ev = compute_evaluation(seeds, perturb)
    results, lifts, at_risk = ev["results"], ev["lifts"], ev["at_risk"]

    line = "=" * 78
    print(line)
    print("  REVENUE RECOVERY EVALUATION")
    print(line)
    print(f"Events: {ev['n_rows']} rows, {ev['n_unique']} unique   |   At-risk revenue: ₹{at_risk:,.0f}")
    print(f"Seeds: {seeds}   |   Probability perturbation: ±{perturb:.2f}")
    print("Engine decisions made by: " + ", ".join(f"{k}={v}" for k, v in ev["sources"].items()))
    if ev["sources"].get("llm", 0) == 0:
        print("  NOTE: no LLM decisions. This run measures the rule-based fallback, not Gemini.")
    biggest = max(ev["events"], key=lambda r: r["amount"])
    print(f"  NOTE: the largest event ({biggest['event_id']}, ₹{biggest['amount']:,.0f}) is "
          f"{100 * biggest['amount'] / at_risk:.0f}% of at-risk revenue; results swing a lot on it.")

    print("\nNet recovered revenue (recovered − action cost), ₹  mean  [95% interval]")
    for name in STRATEGIES:
        r = results[name]
        rate = 100 * statistics.mean(r["recovered"]) / at_risk
        print(f"  {name:<12} {interval(r['net'])}   recovery rate {rate:5.1f}%   cost ₹{statistics.mean(r['cost']):,.2f}")

    print("\nEngine lift over baseline (paired, same random draws)")
    for b, diffs in lifts.items():
        win = 100 * sum(d > 0 for d in diffs) / len(diffs)
        print(f"  vs {b:<12} {interval(diffs)}   engine better in {win:5.1f}% of seeds")

    if verbose:
        print("\nExpected recovery rate by failure code (exact, % of that code's at-risk INR)")
        print(f"  {'failure_code':<24}{'ai_engine':>10}{'blind':>10}{'fixed_24h':>11}   engine action(s)")
        acts = defaultdict(Counter)
        for r in ev["events"]:
            acts[r["failure_code"]][r["ai_engine_action"]] += 1
        for code, row in sorted(ev["by_code"].items()):
            a = ", ".join(f"{k}×{v}" for k, v in acts[code].items())
            print(f"  {code:<24}{row['ai_engine']:>9.1f}%{row['blind_retry']:>9.1f}%{row['fixed_24h']:>10.1f}%   {a}")

    print("\nIdempotency checks (all routed through the guardrail engine)")
    ok = lambda c: "PASS" if c else "FAIL"
    print(f"  In-batch duplicate event_id blocked       : {ok(ev['dup_executed'] == 0)} "
          f"({ev['dup_blocked']} blocked, {ev['dup_executed']} executed)")
    print(f"  Full dataset replay, nothing re-executed   : {ok(ev['replay_executed'] == 0)} "
          f"({ev['replay_executed']} executed of {ev['n_rows']})")
    print(f"  Same transaction_id, new event_id blocked  : {ok(ev['same_tx_blocked'])}"
          + ("" if ev["same_tx_blocked"] else "  <- this payment could be acted on twice"))

    print("\nReminder: success probabilities and costs are ASSUMPTIONS (src/outcome_model.py),")
    print("not measured data. Read these numbers as 'if those assumptions hold'.")
    print(line)
    return ev


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate the Revenue Recovery Engine")
    parser.add_argument("--seeds", type=int, default=1000, help="Monte Carlo seeds (default 1000)")
    parser.add_argument("--perturb", type=float, default=0.0,
                        help="Shift each success probability by up to ±this per seed (sensitivity test)")
    parser.add_argument("--quiet", action="store_true", help="Hide the per-failure-code table")
    args = parser.parse_args()

    summary = run_evaluation(seeds=args.seeds, perturb=args.perturb, verbose=not args.quiet)
    # Fail (exit 1) on any idempotency violation so this can gate CI.
    failed = summary["dup_executed"] or summary["replay_executed"] or not summary["same_tx_blocked"]
    sys.exit(1 if failed else 0)
