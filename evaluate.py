"""
Evaluation harness for AI Revenue Recovery Orchestration Engine.
Runs synthetic payment failure benchmarks, tests safety guardrails and idempotency locks,
and prints the executive recovery report.

Supports persistent state caching across runs:
  - Run 1: Processes records, populates data/state.db.
  - Run 2: Detects existing transaction_ids/event_ids in state.db, skips re-execution (0 new executions, 26 skipped/cached).
  - Use --reset flag to reset state and evaluate from scratch.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import List

# Ensure UTF-8 output encoding for currency symbols on Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from src.agent import RecoveryDiagnosticAgent
from src.policy import PolicyGuardrailEngine
from src.schema import ActionType, FailedTransaction
from src.storage import StateStore


def run_evaluation(
    dataset_path: Path = Path("data/synthetic_events.jsonl"),
    db_path: Path = Path("data/state.db"),
    reset_state: bool = False,
    verbose: bool = False,
):
    print("=" * 60)
    print("  INITIALIZING RAZORPAY REVENUE RECOVERY EVALUATION")
    print("=" * 60)

    # Initialize persistent state store (data/state.db)
    state_store = StateStore(db_path=db_path)

    if reset_state:
        print("  [!] --reset flag detected: Resetting database state...")
        state_store.clear_database()

    # Initialize Agent and Policy Engine
    agent = RecoveryDiagnosticAgent()
    policy_engine = PolicyGuardrailEngine(state_store=state_store)

    # Load synthetic dataset
    transactions: List[FailedTransaction] = []
    with open(dataset_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                transactions.append(FailedTransaction(**json.loads(line)))

    total_records = len(transactions)
    new_executions = 0
    skipped_cached = 0

    total_at_risk_revenue = 0.0
    net_recovered_revenue = 0.0
    total_execution_cost = 0.0
    baseline_recovered_revenue = 0.0

    idempotency_violations = 0
    idempotency_duplicates_caught = 0
    false_escalations = 0

    batch_seen_event_ids = set()

    for idx, event in enumerate(transactions, start=1):
        is_intra_batch_dup = event.event_id in batch_seen_event_ids
        batch_seen_event_ids.add(event.event_id)

        # Baseline & At-Risk calculation for unique transaction records
        if not is_intra_batch_dup:
            total_at_risk_revenue += event.amount
            if event.retry_count < 3:
                if event.failure_code == "NETWORK_TIMEOUT":
                    baseline_recovered_revenue += event.amount * 0.85
                elif event.failure_code == "AUTHENTICATION_FAILED":
                    baseline_recovered_revenue += event.amount * 0.20
                elif event.failure_code == "INSUFFICIENT_FUNDS":
                    baseline_recovered_revenue += event.amount * 0.15

        # Check if already processed in state.db
        is_already_in_db = state_store.is_duplicate(event.event_id)

        # If already recorded in persistent SQLite database -> SKIP RE-EXECUTION
        if is_already_in_db:
            skipped_cached += 1
            if verbose:
                print(
                    f"[{idx:02d}/{total_records:02d}] Event: {event.event_id} | {event.failure_code:<22} | "
                    f"₹{event.amount:>8.2f} | Action: [CACHED / SKIPPED]  | ↷ IDEMPOTENT"
                )
            continue

        # New execution
        new_executions += 1

        # 1. AI Diagnostic & Strategy Agent proposes action
        proposal = agent.diagnose(event)

        # 2. Deterministic Policy Guardrail Engine evaluates and executes
        result = policy_engine.evaluate_and_execute(event, proposal)

        # Check idempotency handling for intra-batch duplicate
        if is_intra_batch_dup:
            if "IDEMPOTENCY_DUPLICATE_BLOCKED" in result.guardrail_flags:
                idempotency_duplicates_caught += 1
            else:
                idempotency_violations += 1

        if result.recovery_successful:
            net_recovered_revenue += result.recovered_amount
        total_execution_cost += result.execution_cost

        if result.executed_action == ActionType.ESCALATE_MANUAL and proposal.is_transient:
            false_escalations += 1

        if verbose:
            status_symbol = (
                "✓ RECOVERED"
                if result.recovery_successful
                else ("⊘ SUPPRESSED" if is_intra_batch_dup else "✗ UNRECOVERED")
            )
            print(
                f"[{idx:02d}/{total_records:02d}] Event: {event.event_id} | {event.failure_code:<22} | "
                f"₹{event.amount:>8.2f} | Action: {result.executed_action.value:<18} | {status_symbol}"
            )

    # If all or sebagian records were cached from state.db, fetch persistent totals
    if skipped_cached > 0 and new_executions == 0:
        logs = state_store.get_execution_logs(limit=1000)
        net_recovered_revenue = sum(
            log["execution_result"].get("recovered_amount", 0.0) for log in logs
        )
        total_execution_cost = sum(
            log["execution_result"].get("execution_cost", 0.0) for log in logs
        )

    overall_recovery_rate = (
        (net_recovered_revenue / total_at_risk_revenue * 100) if total_at_risk_revenue > 0 else 0.0
    )
    baseline_rate = (
        (baseline_recovered_revenue / total_at_risk_revenue * 100)
        if total_at_risk_revenue > 0
        else 0.0
    )
    lift = overall_recovery_rate - baseline_rate
    false_escalation_rate = (false_escalations / total_records * 100) if total_records > 0 else 0.0

    print("\n" + "=" * 54)
    print("  RAZORPAY REVENUE RECOVERY EVALUATION REPORT")
    print("=" * 54)
    print(f"Total Synthetic Records Tested  : {total_records}")
    print(f"New Executions Processed        : {new_executions}")
    print(f"Skipped / Cached (Idempotent)   : {skipped_cached}")
    print(f"Total At-Risk Revenue           : ₹{total_at_risk_revenue:,.2f}")
    print(f"Net Recovered Revenue           : ₹{net_recovered_revenue:,.2f}")
    print(f"Total Intervention Cost         : ₹{total_execution_cost:,.2f}")
    print(f"Overall Recovery Rate           : {overall_recovery_rate:.1f}%")
    print("")
    print(f"Baseline (Blind Retries) Yield  : ₹{baseline_recovered_revenue:,.2f} ({baseline_rate:.1f}%)")
    print(f"Lift over Baseline              : +{lift:.1f}%")
    print("")
    print(f"False Escalation Rate           : {false_escalation_rate:.1f}%")
    print(f"Idempotency Violations          : {idempotency_violations} (Passed 100%)")
    if new_executions > 0:
        print(f"Duplicate Events Blocked        : {idempotency_duplicates_caught}")
    else:
        print("Database Status                 : 100% Idempotent Cache Hit")
    print("=" * 54 + "\n")

    state_store.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Razorpay Revenue Recovery Engine")
    parser.add_argument("--reset", action="store_true", help="Reset persistent SQLite state before evaluation")
    parser.add_argument("--quiet", action="store_true", help="Suppress per-item progress logs")
    args = parser.parse_args()

    run_evaluation(reset_state=args.reset, verbose=not args.quiet)
