"""
Unit and Integration Tests for AI Revenue Recovery Engine using standard library unittest.
"""

import tempfile
import unittest
from pathlib import Path

from src.agent import RecoveryDiagnosticAgent
from src.policy import PolicyGuardrailEngine
from src.schema import ActionType, CustomerTier, FailedTransaction
from src.storage import StateStore
from src.tools import check_bank_health, schedule_payment_retry


class TestRevenueRecoveryEngine(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        db_path = Path(self.temp_dir.name) / "test_recovery_state.db"
        self.state_store = StateStore(db_path=db_path)
        self.state_store.clear_database()
        self.agent = RecoveryDiagnosticAgent()
        self.policy_engine = PolicyGuardrailEngine(state_store=self.state_store)

    def tearDown(self):
        if hasattr(self, "state_store") and self.state_store:
            self.state_store.close()
        self.temp_dir.cleanup()

    def test_bank_health_tool(self):
        hdfc = check_bank_health("HDFC")
        self.assertEqual(hdfc["status"], "HEALTHY")

        sbi = check_bank_health("SBI")
        self.assertEqual(sbi["status"], "DOWN")
        self.assertGreater(sbi["estimated_recovery_minutes"], 0)

    def test_idempotency_locking(self):
        event = FailedTransaction(
            event_id="evt_test_idem_001",
            transaction_id="pay_test_001",
            customer_id="cust_001",
            customer_tier=CustomerTier.STANDARD,
            amount=1999.0,
            currency="INR",
            failure_code="BANK_DOWNTIME",
            raw_error_message="Issuer 503 error",
            issuer_bank="SBI",
            retry_count=0,
            timestamp="2026-09-02T10:00:00Z",
        )

        # 1. First execution must be approved and locked
        proposal1 = self.agent.diagnose(event)
        res1 = self.policy_engine.evaluate_and_execute(event, proposal1)
        self.assertTrue(res1.approved)
        self.assertIn("IDEMPOTENCY_LOCK_ACQUIRED", res1.guardrail_flags)

        # 2. Duplicate submission must be blocked
        proposal2 = self.agent.diagnose(event)
        res2 = self.policy_engine.evaluate_and_execute(event, proposal2)
        self.assertFalse(res2.approved)
        self.assertEqual(res2.executed_action, ActionType.ABSTAIN)
        self.assertIn("IDEMPOTENCY_DUPLICATE_BLOCKED", res2.guardrail_flags)

    def test_max_attempts_guardrail(self):
        event = FailedTransaction(
            event_id="evt_test_max_retry",
            transaction_id="pay_test_002",
            customer_id="cust_002",
            customer_tier=CustomerTier.STANDARD,
            amount=2500.0,
            currency="INR",
            failure_code="INSUFFICIENT_FUNDS",
            raw_error_message="Insufficient balance",
            issuer_bank="HDFC",
            retry_count=3,  # Max allowed is 3, so retry_count >= 3 is rejected
            timestamp="2026-09-02T10:00:00Z",
        )
        proposal = self.agent.diagnose(event)
        res = self.policy_engine.evaluate_and_execute(event, proposal)
        self.assertFalse(res.approved)
        self.assertEqual(res.executed_action, ActionType.ABSTAIN)
        self.assertIn("MAX_ATTEMPTS_EXCEEDED", res.guardrail_flags)

    def test_expired_card_strategy(self):
        event = FailedTransaction(
            event_id="evt_test_expired_card",
            transaction_id="pay_test_003",
            customer_id="cust_003",
            customer_tier=CustomerTier.VIP,
            amount=5000.0,
            currency="INR",
            failure_code="EXPIRED_CARD",
            raw_error_message="Card validity expired 08/26",
            issuer_bank="ICICI",
            retry_count=0,
            timestamp="2026-09-02T10:00:00Z",
        )
        proposal = self.agent.diagnose(event)
        self.assertEqual(proposal.recommended_action, ActionType.UPDATE_CARD_LINK)

        res = self.policy_engine.evaluate_and_execute(event, proposal)
        self.assertTrue(res.approved)
        self.assertEqual(res.executed_action, ActionType.UPDATE_CARD_LINK)
        self.assertTrue(res.recovery_successful)


if __name__ == "__main__":
    unittest.main()
