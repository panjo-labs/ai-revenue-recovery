"""
Evaluation harness for the AI Revenue Recovery Orchestration Engine.

What it measures
----------------
1. Recovery performance: the engine vs two simple baselines, all scored by the
   SAME outcome model (src/outcome_model.py) with the SAME random draws per
   payment, over many seeds. Results are reported as mean and a 95% interval.
     - blind_retry : retry immediately (what "no intelligence" looks like)
     - fixed_24h   : always retry after 24h (a stronger naive baseline)
   All strategies stop after 3 prior attempts, so the comparison is fair.
2. Break-even: how wrong the assumption table would have to be before the
   engine stops beating each baseline (exact expected values, no sampling).
3. Idempotency: duplicates are sent THROUGH the guardrail engine (not filtered
   out beforehand), and the whole dataset is replayed to check nothing runs twice.

The unit of evaluation is one payment ATTEMPT: (transaction_id, retry_count).
A redelivery of the same attempt under a new event_id is a duplicate, not new revenue.

Caveat: the outcome model's probabilities are assumptions, not real data.

Usage:
  python evaluate.py                                        # 26 curated payments, rules
  python evaluate.py --dataset data/synthetic_events_large.jsonl
  python evaluate.py --perturb 0.15                         # shift every chance by up to ±0.15
  python evaluate.py --llm                                  # Gemini (with rule fallback), needs GEMINI_API_KEY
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
from typing import Callable, Dict, List, Optional, Tuple

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from src.agent import RecoveryDiagnosticAgent
import numpy as np

from src.outcome_model import (
    ACTION_COST, SUCCESS_PROB, adjustment, base_probability, perturbed_table, success_probability,
)
from src.policy import MAX_RETRY_ATTEMPTS, PolicyGuardrailEngine
from src.schema import ActionType, FailedTransaction
from src.storage import StateStore
from src.tools import check_bank_health

DATASET = Path("data/synthetic_events.jsonl")
LARGE_DATASET = Path("data/synthetic_events_large.jsonl")
BLOCKED = "IDEMPOTENCY_DUPLICATE_BLOCKED"

RETRY_ACTIONS = {ActionType.RETRY_IMMEDIATE, ActionType.RETRY_6H, ActionType.RETRY_24H}
CONTACT_ACTIONS = {ActionType.SEND_WHATSAPP_NUDGE, ActionType.UPDATE_CARD_LINK, ActionType.ESCALATE_MANUAL}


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


def attempt_key(e: FailedTransaction) -> Tuple[str, int]:
    return (e.transaction_id, e.retry_count)


def run_engine(events: List[FailedTransaction], store: StateStore, use_llm: bool = False) -> Dict:
    """
    Run every event (duplicates included) through agent + guardrails once.
    The engine's decisions do not depend on the random seed, so one pass is enough;
    the seeds only affect which outcomes succeed.
    """
    agent = RecoveryDiagnosticAgent(use_llm=use_llm)
    engine = PolicyGuardrailEngine(state_store=store)

    actions: Dict[str, ActionType] = {}
    proposals: Dict[str, object] = {}
    event_source: Dict[str, str] = {}
    sources: Counter = Counter()
    seen: set = set()
    dup_blocked = dup_executed = 0

    for event in events:
        proposal = agent.diagnose(event)
        proposals[event.event_id] = proposal
        result = engine.evaluate_and_execute(event, proposal)
        if attempt_key(event) in seen:
            if BLOCKED in result.guardrail_flags:
                dup_blocked += 1
            else:
                dup_executed += 1
            continue
        seen.add(attempt_key(event))
        actions[event.event_id] = result.executed_action
        event_source[event.event_id] = agent.last_source
        sources[agent.last_source] += 1

    return {
        "actions": actions,
        "proposals": proposals,
        "event_source": event_source,
        "sources": sources,
        "dup_blocked": dup_blocked,
        "dup_executed": dup_executed,
        "engine": engine,
        "agent": agent,
    }


def _proposal(run: Dict, event: FailedTransaction):
    # Replays only test the locks, so reuse the first diagnosis (no extra LLM calls).
    return run["proposals"].get(event.event_id) or run["agent"].diagnose_rules(event)


def replay_check(events: List[FailedTransaction], run: Dict) -> int:
    """Send the whole dataset again on the same store. Returns how many executed (should be 0)."""
    executed = 0
    for event in events:
        result = run["engine"].evaluate_and_execute(event, _proposal(run, event))
        if BLOCKED not in result.guardrail_flags:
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
    result = run["engine"].evaluate_and_execute(clone, _proposal(run, original))
    return BLOCKED in result.guardrail_flags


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
    amounts = np.array([e.amount for e in events])
    chosen = {name: [policy(e) for e in events] for name, policy in policies.items()}
    # Per payment: (failure code, action, fixed adjustment). Only the table can vary by seed.
    parts = {
        name: [(e.failure_code, a, adjustment(a, bank_status[e.event_id], e.retry_count))
               for e, a in zip(events, acts)]
        for name, acts in chosen.items()
    }
    costs = {name: float(sum(ACTION_COST[a] for a in acts)) for name, acts in chosen.items()}

    def probs(name, table):
        return np.clip([base_probability(a, c, table) * k for c, a, k in parts[name]], 0.0, 1.0)

    fixed = {name: probs(name, None) for name in policies} if perturb <= 0 else None
    draws = np.empty((seeds, len(events)))
    recovered = {name: np.empty(seeds) for name in policies}

    for seed in range(seeds):
        rng = random.Random(seed)
        table = perturbed_table(rng, perturb) if perturb > 0 else None
        draws[seed] = [rng.random() for _ in events]
        for name in policies:
            p = fixed[name] if fixed is not None else probs(name, table)
            recovered[name][seed] = float(amounts[draws[seed] < p].sum())

    return {
        name: {
            "recovered": recovered[name].tolist(),
            "cost": [costs[name]] * seeds,
            "net": (recovered[name] - costs[name]).tolist(),
        }
        for name in policies
    }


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
# Break-even analysis
# ---------------------------------------------------------------------------

def scaled_table(contact_scale: float = 1.0, retry_scale: float = 1.0) -> Dict:
    """Assumption table with customer-contact and/or retry chances multiplied."""
    out = {}
    for code, row in SUCCESS_PROB.items():
        out[code] = {}
        for act, p in row.items():
            k = contact_scale if act in CONTACT_ACTIONS else retry_scale if act in RETRY_ACTIONS else 1.0
            out[code][act] = min(1.0, p * k)
    return out


_STATUS_CACHE: Dict[str, str] = {}


def _status(bank: str) -> str:
    if bank not in _STATUS_CACHE:
        _STATUS_CACHE[bank] = check_bank_health(bank)["status"]
    return _STATUS_CACHE[bank]


def expected_net(events, chosen: Dict[str, ActionType], table) -> float:
    total = 0.0
    for e in events:
        a = chosen[e.event_id]
        total += e.amount * success_probability(a, e.failure_code, _status(e.issuer_bank), e.retry_count, table) \
            - ACTION_COST[a]
    return total


def breakeven(events, policies) -> Dict:
    """
    Two stress tests against each baseline, using exact expected values:
      - contact_min_share: the engine stays ahead as long as customer-contact actions
        (WhatsApp nudge, card-update link, escalation) work at least this share as
        often as assumed. 0 = ahead even if they never work; None = already behind.
      - retry_max_boost: the engine stays ahead until every retry's success chance is
        multiplied by this factor. None = still ahead at 3x.
    Also returns curves for plotting (contact scale 0 → 1).
    """
    chosen = {name: {e.event_id: policy(e) for e in events} for name, policy in policies.items()}
    grid = [i / 100 for i in range(0, 101)]
    curves = {name: [expected_net(events, chosen[name], scaled_table(contact_scale=m)) for m in grid]
              for name in policies}

    out = {"contact_grid": grid, "contact_curves": curves}
    for base in ("blind_retry", "fixed_24h"):
        eng, bas = curves["ai_engine"], curves[base]
        if eng[-1] < bas[-1]:
            m_star = None
        else:
            m_star = next((m for m, x, y in zip(grid, eng, bas) if x >= y), 0.0)
        k_star = None
        for k in [1 + i / 100 for i in range(0, 201)]:
            t = scaled_table(retry_scale=k)
            if expected_net(events, chosen["ai_engine"], t) < expected_net(events, chosen[base], t):
                k_star = k
                break
        out[base] = {"contact_min_share": m_star, "retry_max_boost": k_star}
    return out


# ---------------------------------------------------------------------------

STRATEGIES = ("ai_engine", "blind_retry", "fixed_24h")


def compute_evaluation(seeds: int = 1000, perturb: float = 0.0, dataset: Path = DATASET,
                       use_llm: bool = False) -> Dict:
    """
    Run the full evaluation and return plain data (no printing), so both the CLI
    report and the Streamlit dashboard use exactly the same numbers.
    """
    dataset = Path(dataset)
    all_events = load_events(dataset)

    with tempfile.TemporaryDirectory() as tmp:
        store = StateStore(db_path=Path(tmp) / "eval_state.db")
        run = run_engine(all_events, store, use_llm=use_llm)
        replay_executed = replay_check(all_events, run)
        same_tx_blocked = same_transaction_check(all_events, run)
        store.close()

    unique: Dict[Tuple[str, int], FailedTransaction] = {}
    for e in all_events:
        unique.setdefault(attempt_key(e), e)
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
        "dataset": dataset.as_posix(),
        "seeds": seeds,
        "perturb": perturb,
        "n_rows": len(all_events),
        "n_unique": len(events),
        "at_risk": at_risk,
        "events": event_rows,
        "results": results,
        "lifts": lifts,
        "by_code": expected_by_code(events, policies),
        "breakeven": breakeven(events, policies),
        "sources": dict(run["sources"]),
        "dup_executed": run["dup_executed"],
        "dup_blocked": run["dup_blocked"],
        "replay_executed": replay_executed,
        "same_tx_blocked": same_tx_blocked,
    }


def describe_breakeven(b: Dict) -> Tuple[str, str]:
    m, k = b["contact_min_share"], b["retry_max_boost"]
    if m is None:
        contact = "engine is BEHIND even at the assumed rates"
    elif m == 0:
        contact = "engine stays ahead even if customer contact never works"
    else:
        contact = f"engine stays ahead while customer contact works ≥ {m:.0%} as often as assumed"
    retry = ("engine stays ahead even if retries work 3x as often as assumed" if k is None
             else f"engine falls behind if retries work {k:.2f}x as often as assumed")
    return contact, retry


def run_evaluation(seeds: int = 1000, perturb: float = 0.0, verbose: bool = True,
                   dataset: Path = DATASET, use_llm: bool = False) -> Dict:
    ev = compute_evaluation(seeds, perturb, dataset, use_llm)
    results, lifts, at_risk = ev["results"], ev["lifts"], ev["at_risk"]

    line = "=" * 78
    print(line)
    print("  REVENUE RECOVERY EVALUATION")
    print(line)
    print(f"Dataset: {ev['dataset']}")
    print(f"Events: {ev['n_rows']} rows, {ev['n_unique']} unique payment attempts   |   At-risk revenue: ₹{at_risk:,.0f}")
    print(f"Seeds: {seeds}   |   Probability perturbation: ±{perturb:.2f}")
    print("Engine decisions made by: " + ", ".join(f"{k}={v}" for k, v in ev["sources"].items()))
    if ev["sources"].get("llm", 0) == 0:
        print("  NOTE: no LLM decisions. This run measures the rule-based engine (use --llm or compare_llm.py).")
    biggest = max(ev["events"], key=lambda r: r["amount"])
    print(f"  NOTE: the largest payment ({biggest['event_id']}, ₹{biggest['amount']:,.0f}) is "
          f"{100 * biggest['amount'] / at_risk:.1f}% of at-risk revenue.")

    print("\nNet recovered revenue (recovered − action cost), ₹  mean  [95% interval]")
    for name in STRATEGIES:
        r = results[name]
        rate = 100 * statistics.mean(r["recovered"]) / at_risk
        print(f"  {name:<12} {interval(r['net'])}   recovery rate {rate:5.1f}%   cost ₹{statistics.mean(r['cost']):,.2f}")

    print("\nEngine lift over baseline (paired, same random draws)")
    for b, diffs in lifts.items():
        win = 100 * sum(d > 0 for d in diffs) / len(diffs)
        print(f"  vs {b:<12} {interval(diffs)}   engine better in {win:5.1f}% of seeds")

    print("\nBreak-even: how wrong must the assumptions be for the engine to lose?")
    for b in ("fixed_24h", "blind_retry"):
        contact, retry = describe_breakeven(ev["breakeven"][b])
        print(f"  vs {b:<12} {contact};\n  {'':16}{retry}.")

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
    print(f"  Repeated deliveries blocked                : {ok(ev['dup_executed'] == 0)} "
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
    parser.add_argument("--dataset", type=Path, default=DATASET, help=f"JSONL of failed payments (default {DATASET})")
    parser.add_argument("--seeds", type=int, default=1000, help="Monte Carlo seeds (default 1000)")
    parser.add_argument("--perturb", type=float, default=0.0,
                        help="Shift each success probability by up to ±this per seed (sensitivity test)")
    parser.add_argument("--llm", action="store_true",
                        help="Let Gemini make the decisions (falls back to rules). Needs GEMINI_API_KEY.")
    parser.add_argument("--quiet", action="store_true", help="Hide the per-failure-code table")
    args = parser.parse_args()

    summary = run_evaluation(seeds=args.seeds, perturb=args.perturb, verbose=not args.quiet,
                             dataset=args.dataset, use_llm=args.llm)
    # Fail (exit 1) on any idempotency violation so this can gate CI.
    failed = summary["dup_executed"] or summary["replay_executed"] or not summary["same_tx_blocked"]
    sys.exit(1 if failed else 0)
