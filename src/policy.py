"""
Deterministic Policy Guardrail Engine.
Strictly non-LLM Python layer enforcing safety invariants, idempotency locks,
economic boundaries, and execution verification.
"""

import random
from datetime import datetime, timezone
from typing import List, Tuple
from src.schema import (
    ActionType,
    BankStatus,
    DiagnosisProposal,
    ExecutionResult,
    FailedTransaction,
)
from src.storage import StateStore
from src.tools import (
    check_bank_health,
    schedule_payment_retry,
    send_customer_notification,
    simulate_recovery_outcome,
)

CONFIDENCE_THRESHOLD = 0.85
MAX_RETRY_ATTEMPTS = 3


class PolicyGuardrailEngine:
    """
    Deterministic gatekeeper that validates LLM proposals against hard business constraints
    and manages execution dispatch.
    """

    def __init__(self, state_store: StateStore):
        self.state_store = state_store

    def evaluate_and_execute(
        self,
        event: FailedTransaction,
        proposal: DiagnosisProposal,
    ) -> ExecutionResult:
        """
        Validates the proposed action against all safety invariants and dispatches approved actions.
        """
        now_str = datetime.now(timezone.utc).isoformat()
        guardrail_flags: List[str] = []

        # 1. Invariant 1: Idempotency Lock Check (At-Most-Once Execution)
        # Locks on both the event and the (payment, attempt number), so a redelivered
        # failure with a new event_id is also caught.
        block_reason = self.state_store.try_acquire_lock(
            event_id=event.event_id,
            transaction_id=event.transaction_id,
            retry_count=event.retry_count,
        )
        if block_reason is not None:
            guardrail_flags.append("IDEMPOTENCY_DUPLICATE_BLOCKED")
            reasons = {
                "DUPLICATE_EVENT_ID": "Event has already been processed or is pending execution.",
                "DUPLICATE_ATTEMPT": "This payment attempt was already handled under a different event ID.",
                "ALREADY_RECOVERED": "This payment has already been recovered.",
                "ATTEMPT_IN_FLIGHT": "An earlier recovery attempt for this payment is still pending.",
            }
            result = ExecutionResult(
                event_id=event.event_id,
                transaction_id=event.transaction_id,
                approved=False,
                executed_action=ActionType.ABSTAIN,
                reason=f"Idempotency lock violation: {reasons.get(block_reason, block_reason)}",
                guardrail_flags=guardrail_flags,
                recovery_successful=False,
                recovered_amount=0.0,
                execution_cost=0.0,
                execution_timestamp=now_str,
                audit_log={
                    "violation": block_reason,
                    "event_id": event.event_id,
                    "transaction_id": event.transaction_id,
                    "retry_count": event.retry_count,
                },
            )
            return result

        guardrail_flags.append("IDEMPOTENCY_LOCK_ACQUIRED")

        # 2. Invariant 2: Max Attempts Constraint (<= 3 attempts)
        if event.retry_count >= MAX_RETRY_ATTEMPTS:
            guardrail_flags.append("MAX_ATTEMPTS_EXCEEDED")
            self.state_store.update_idempotency_status(event.event_id, "REJECTED_MAX_ATTEMPTS")
            result = ExecutionResult(
                event_id=event.event_id,
                transaction_id=event.transaction_id,
                approved=False,
                executed_action=ActionType.ABSTAIN,
                reason=f"Exceeded maximum allowable recovery attempts ({event.retry_count} >= {MAX_RETRY_ATTEMPTS}).",
                guardrail_flags=guardrail_flags,
                recovery_successful=False,
                recovered_amount=0.0,
                execution_cost=0.0,
                execution_timestamp=now_str,
                audit_log={"retry_count": event.retry_count, "max_allowed": MAX_RETRY_ATTEMPTS},
            )
            self._log_audit(event, proposal, result, "REJECTED")
            return result

        # 3. Invariant 3: Economic Cost Safety Check
        if proposal.action_cost >= event.amount:
            guardrail_flags.append("COST_SAFETY_ABORT")
            self.state_store.update_idempotency_status(event.event_id, "REJECTED_COST")
            result = ExecutionResult(
                event_id=event.event_id,
                transaction_id=event.transaction_id,
                approved=False,
                executed_action=ActionType.ABSTAIN,
                reason=f"Intervention cost (₹{proposal.action_cost:.2f}) exceeds or equals transaction value (₹{event.amount:.2f}).",
                guardrail_flags=guardrail_flags,
                recovery_successful=False,
                recovered_amount=0.0,
                execution_cost=0.0,
                execution_timestamp=now_str,
                audit_log={"action_cost": proposal.action_cost, "amount": event.amount},
            )
            self._log_audit(event, proposal, result, "REJECTED")
            return result

        # 4. Invariant 4: Confidence Score Gating & Deterministic Fallbacks
        final_action = proposal.recommended_action
        if proposal.confidence_score < CONFIDENCE_THRESHOLD:
            guardrail_flags.append("LOW_CONFIDENCE_FALLBACK")
            if proposal.is_transient:
                final_action = ActionType.RETRY_24H
                decision_reason = f"Confidence {proposal.confidence_score:.2f} < {CONFIDENCE_THRESHOLD}; degraded to safe RETRY_24H fallback."
            else:
                final_action = ActionType.ABSTAIN
                decision_reason = f"Confidence {proposal.confidence_score:.2f} < {CONFIDENCE_THRESHOLD}; aborted via ABSTAIN fallback."
        else:
            guardrail_flags.append("CONFIDENCE_THRESHOLD_PASSED")
            decision_reason = f"Confidence {proposal.confidence_score:.2f} >= {CONFIDENCE_THRESHOLD}; proposal approved."

        # 5. Invariant 5: Bank Downtime Safety Override
        bank_telemetry = check_bank_health(event.issuer_bank)
        bank_status = bank_telemetry.get("status")
        if bank_status == BankStatus.DOWN.value and final_action == ActionType.RETRY_IMMEDIATE:
            guardrail_flags.append("BANK_DOWN_OVERRIDE")
            final_action = ActionType.RETRY_6H
            decision_reason += " (Overridden from immediate retry to RETRY_6H due to active bank outage)."

        # 6. Invariant 6: Expired Card Rule
        if event.failure_code == "EXPIRED_CARD" and final_action in [
            ActionType.RETRY_IMMEDIATE,
            ActionType.RETRY_6H,
            ActionType.RETRY_24H,
        ]:
            guardrail_flags.append("EXPIRED_CARD_OVERRIDE")
            final_action = ActionType.UPDATE_CARD_LINK
            decision_reason += " (Overridden retry to UPDATE_CARD_LINK for expired card)."

        # Step 7: Dispatch Approved Action to Mock Systems
        execution_cost = proposal.action_cost if final_action != ActionType.ABSTAIN else 0.0
        dispatch_metadata = self._dispatch_action(event, final_action, proposal)

        # Step 8: Simulate Recovery Outcome
        is_recovered = simulate_recovery_outcome(
            action=final_action,
            failure_code=event.failure_code,
            bank_health=bank_status,
            retry_count=event.retry_count,
            amount=event.amount,
            # Seeded per transaction + action so the same decision always
            # simulates the same outcome (reproducible demos and audit logs).
            rng=random.Random(f"{event.transaction_id}:{final_action.value}"),
        )

        recovered_amount = event.amount if is_recovered else 0.0
        self.state_store.update_idempotency_status(
            event.event_id, "COMPLETED" if is_recovered else "EXECUTED"
        )

        result = ExecutionResult(
            event_id=event.event_id,
            transaction_id=event.transaction_id,
            approved=True if final_action != ActionType.ABSTAIN else False,
            executed_action=final_action,
            reason=decision_reason,
            guardrail_flags=guardrail_flags,
            recovery_successful=is_recovered,
            recovered_amount=recovered_amount,
            execution_cost=execution_cost,
            execution_timestamp=now_str,
            audit_log={
                "proposal": proposal.model_dump(),
                "dispatch": dispatch_metadata,
                "bank_telemetry": bank_telemetry,
                "flags": guardrail_flags,
            },
        )

        self._log_audit(event, proposal, result, "EXECUTED")
        return result

    def _dispatch_action(
        self, event: FailedTransaction, action: ActionType, proposal: DiagnosisProposal
    ) -> dict:
        """Dispatches physical mock action according to approved strategy."""
        if action in [ActionType.RETRY_6H, ActionType.RETRY_24H, ActionType.RETRY_IMMEDIATE]:
            delay = proposal.suggested_retry_delay_hours or (6 if action == ActionType.RETRY_6H else (24 if action == ActionType.RETRY_24H else 0))
            return schedule_payment_retry(event.transaction_id, delay)

        elif action == ActionType.SEND_WHATSAPP_NUDGE:
            return send_customer_notification(
                customer_id=event.customer_id,
                channel="WHATSAPP",
                template="PAYMENT_RETRY_1CLICK_NUDGE",
                payload={"amount": event.amount, "currency": event.currency},
            )

        elif action == ActionType.UPDATE_CARD_LINK:
            return send_customer_notification(
                customer_id=event.customer_id,
                channel="WHATSAPP",
                template="UPDATE_EXPIRED_CARD_LINK",
                payload={"update_url": f"https://rzp.io/l/card_update_{event.transaction_id}"},
            )

        return {"action": action.value, "status": "NO_DISPATCH_NEEDED"}

    def _log_audit(
        self,
        event: FailedTransaction,
        proposal: DiagnosisProposal,
        result: ExecutionResult,
        status: str,
    ):
        """Records full audit record in SQLite WAL state store."""
        self.state_store.record_execution(
            event_id=event.event_id,
            transaction_id=event.transaction_id,
            failure_code=event.failure_code,
            amount=event.amount,
            currency=event.currency,
            diagnosis_proposal=proposal.model_dump(),
            policy_decision={
                "approved": result.approved,
                "executed_action": result.executed_action.value,
                "reason": result.reason,
                "flags": result.guardrail_flags,
            },
            execution_result=result.model_dump(),
            status=status,
        )
