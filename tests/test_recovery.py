"""
Unit and Integration Tests for AI Revenue Recovery Engine using standard library unittest.
"""

import contextlib
import io
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from evaluate import run_evaluation
from src.agent import RecoveryDiagnosticAgent
from src.outcome_model import DECLINE_RULES, SUCCESS_PROB, success_probability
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
        self.agent = RecoveryDiagnosticAgent(use_llm=False)  # tests never call a paid API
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

    def _event(self, event_id, retry_count=0, failure_code="NETWORK_TIMEOUT", tx="pay_same_tx"):
        return FailedTransaction(
            event_id=event_id,
            transaction_id=tx,
            customer_id="cust_tx",
            amount=1000.0,
            failure_code=failure_code,
            raw_error_message="test",
            issuer_bank="HDFC",
            retry_count=retry_count,
            timestamp="2026-09-02T10:00:00Z",
        )

    def _run(self, event):
        return self.policy_engine.evaluate_and_execute(event, self.agent.diagnose(event))

    def test_same_payment_new_event_id_is_blocked(self):
        self._run(self._event("evt_a"))
        res = self._run(self._event("evt_a_redelivered"))  # same tx, same attempt number
        self.assertFalse(res.approved)
        self.assertIn("IDEMPOTENCY_DUPLICATE_BLOCKED", res.guardrail_flags)
        self.assertIn(res.audit_log["violation"], ("DUPLICATE_ATTEMPT", "ALREADY_RECOVERED"))

    def test_next_attempt_allowed_after_failed_one(self):
        store = self.state_store
        self.assertTrue(store.acquire_idempotency_lock("evt_1", "pay_x", 0))
        store.update_idempotency_status("evt_1", "EXECUTED")  # attempt ran, not recovered
        self.assertIsNone(store.try_acquire_lock("evt_2", "pay_x", 1))

    def test_blocked_after_payment_recovered(self):
        store = self.state_store
        store.try_acquire_lock("evt_1", "pay_y", 0)
        store.update_idempotency_status("evt_1", "COMPLETED")
        self.assertEqual(store.try_acquire_lock("evt_2", "pay_y", 1), "ALREADY_RECOVERED")

    def test_blocked_while_attempt_in_flight(self):
        store = self.state_store
        store.try_acquire_lock("evt_1", "pay_z", 0)  # left PENDING
        self.assertEqual(store.try_acquire_lock("evt_2", "pay_z", 1), "ATTEMPT_IN_FLIGHT")

    def test_lock_reasons(self):
        store = self.state_store
        self.assertIsNone(store.try_acquire_lock("evt_1", "pay_w", 0))
        store.update_idempotency_status("evt_1", "EXECUTED")
        self.assertEqual(store.try_acquire_lock("evt_1", "pay_w", 0), "DUPLICATE_EVENT_ID")
        self.assertEqual(store.try_acquire_lock("evt_9", "pay_w", 0), "DUPLICATE_ATTEMPT")

    def test_old_database_is_migrated(self):
        import sqlite3
        old = Path(self.temp_dir.name) / "old.db"
        c = sqlite3.connect(old)
        c.execute("CREATE TABLE idempotency_locks (event_id TEXT PRIMARY KEY, transaction_id TEXT NOT NULL, "
                  "status TEXT NOT NULL, locked_at TEXT NOT NULL, updated_at TEXT NOT NULL);")
        c.execute("INSERT INTO idempotency_locks VALUES ('evt_old','pay_old','EXECUTED','t','t');")
        c.commit(); c.close()
        store = StateStore(db_path=old)
        try:
            self.assertIsNone(store.try_acquire_lock("evt_new", "pay_old", 1))
            self.assertEqual(store.try_acquire_lock("evt_old", "pay_old", 5), "DUPLICATE_EVENT_ID")
        finally:
            store.close()  # before tearDown deletes the temp folder (Windows file locks)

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
        # Outcome is probabilistic but seeded per transaction, so it must be reproducible.
        store2 = StateStore(db_path=Path(self.temp_dir.name) / "second.db")
        res2 = PolicyGuardrailEngine(store2).evaluate_and_execute(event, proposal)
        store2.close()
        self.assertEqual(res.recovery_successful, res2.recovery_successful)


class TestLockTimeout(unittest.TestCase):
    """A process that crashes mid-payment must not block that payment forever."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = StateStore(db_path=Path(self.tmp.name) / "ttl.db", lock_ttl_seconds=60)

    def tearDown(self):
        self.store.close()
        self.tmp.cleanup()

    def _age_lock(self, event_id, seconds):
        old = (datetime.now(timezone.utc) - timedelta(seconds=seconds)).isoformat()
        with self.store.transaction() as conn:
            conn.execute("UPDATE idempotency_locks SET locked_at = ? WHERE event_id = ?;", (old, event_id))

    def _status(self, event_id):
        return self.store.get_idempotency_record(event_id)["status"]

    def test_fresh_pending_lock_still_blocks(self):
        self.store.try_acquire_lock("evt_1", "pay_1", 0)  # left PENDING, as after a crash
        self.assertEqual(self.store.try_acquire_lock("evt_1", "pay_1", 0), "DUPLICATE_EVENT_ID")
        self.assertEqual(self.store.try_acquire_lock("evt_2", "pay_1", 1), "ATTEMPT_IN_FLIGHT")

    def test_same_event_can_retry_after_lock_expires(self):
        self.store.try_acquire_lock("evt_1", "pay_1", 0)
        self._age_lock("evt_1", 120)
        self.assertIsNone(self.store.try_acquire_lock("evt_1", "pay_1", 0))
        self.assertEqual(self._status("evt_1"), "PENDING")

    def test_redelivery_with_new_event_id_allowed_after_expiry(self):
        self.store.try_acquire_lock("evt_1", "pay_1", 0)
        self._age_lock("evt_1", 120)
        self.assertIsNone(self.store.try_acquire_lock("evt_9", "pay_1", 0))
        self.assertEqual(self._status("evt_1"), "EXPIRED")

    def test_next_attempt_not_blocked_by_expired_lock(self):
        self.store.try_acquire_lock("evt_1", "pay_1", 0)
        self._age_lock("evt_1", 120)
        self.assertIsNone(self.store.try_acquire_lock("evt_2", "pay_1", 1))

    def test_finished_locks_never_expire(self):
        self.store.try_acquire_lock("evt_1", "pay_1", 0)
        self.store.update_idempotency_status("evt_1", "COMPLETED")
        self._age_lock("evt_1", 10_000)
        self.assertEqual(self.store.try_acquire_lock("evt_1", "pay_1", 0), "DUPLICATE_EVENT_ID")
        self.assertEqual(self.store.try_acquire_lock("evt_2", "pay_1", 1), "ALREADY_RECOVERED")


class TestDiagnosisAtDownBank(unittest.TestCase):
    """SBI is DOWN in the mock registry. Card/customer failures must not be blamed on the outage."""

    def setUp(self):
        self.agent = RecoveryDiagnosticAgent(use_llm=False)  # force the rule-based path

    def _diagnose(self, code, msg="test error"):
        return self.agent.diagnose(FailedTransaction(
            event_id="evt_x", transaction_id="pay_x", customer_id="c", amount=1000.0,
            failure_code=code, raw_error_message=msg, issuer_bank="SBI",
            timestamp="2026-09-02T10:00:00Z",
        ))

    def test_expired_card_gets_card_link_not_retry(self):
        # Regression: evt_1014 was proposed RETRY_6H and only the guardrail fixed it.
        self.assertEqual(self._diagnose("EXPIRED_CARD").recommended_action, ActionType.UPDATE_CARD_LINK)

    def test_customer_side_failures_keep_their_own_diagnosis(self):
        for code in ("INSUFFICIENT_FUNDS", "CARD_LIMIT_EXCEEDED", "DO_NOT_HONOR", "AUTHENTICATION_FAILED"):
            self.assertNotIn("outage", self._diagnose(code).root_cause.lower(), code)

    def test_outage_still_explains_timeouts_and_unknown_errors(self):
        for code in ("BANK_DOWNTIME", "NETWORK_TIMEOUT", "UNKNOWN_ERROR"):
            p = self._diagnose(code)
            self.assertIn(p.recommended_action, (ActionType.RETRY_6H, ActionType.RETRY_24H), code)
            self.assertIn("outage", p.root_cause.lower(), code)

    def test_wrong_cvv_asks_customer_to_re_enter_details(self):
        # Found by the 500-payment dataset: CVV failures used to fall through to "do nothing".
        self.assertEqual(self._diagnose("INVALID_CVV").recommended_action, ActionType.UPDATE_CARD_LINK)

    def test_otp_message_is_not_blamed_on_outage(self):
        p = self._diagnose("UNKNOWN_ERROR", "OTP not entered in time")
        self.assertEqual(p.recommended_action, ActionType.SEND_WHATSAPP_NUDGE)

    def test_expired_card_at_down_bank_needs_no_guardrail_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = StateStore(db_path=Path(tmp) / "s.db")
            try:
                event = FailedTransaction(
                    event_id="evt_y", transaction_id="pay_y", customer_id="c", amount=1200.0,
                    failure_code="EXPIRED_CARD", raw_error_message="expired", issuer_bank="SBI",
                    timestamp="2026-09-02T10:00:00Z",
                )
                res = PolicyGuardrailEngine(store).evaluate_and_execute(event, self.agent.diagnose(event))
            finally:
                store.close()
        self.assertEqual(res.executed_action, ActionType.UPDATE_CARD_LINK)
        self.assertNotIn("EXPIRED_CARD_OVERRIDE", res.guardrail_flags)


class TestOutcomeModel(unittest.TestCase):
    """The outcome model must not hand out free wins to any strategy."""

    def test_abstain_never_recovers(self):
        for code in SUCCESS_PROB:
            self.assertEqual(success_probability(ActionType.ABSTAIN, code, "HEALTHY", 0), 0.0)

    def test_expired_card_cannot_be_retried(self):
        for act in (ActionType.RETRY_IMMEDIATE, ActionType.RETRY_6H, ActionType.RETRY_24H):
            self.assertEqual(success_probability(act, "EXPIRED_CARD", "HEALTHY", 0), 0.0)

    def test_no_action_is_guaranteed(self):
        for code, row in SUCCESS_PROB.items():
            for act, p in row.items():
                self.assertLess(p, 1.0, f"{code}/{act} is a guaranteed win")

    def test_table_respects_network_decline_rules(self):
        # Where the networks say resending the same card details cannot work,
        # the table must give every retry a 0% chance.
        retries = (ActionType.RETRY_IMMEDIATE, ActionType.RETRY_6H, ActionType.RETRY_24H)
        for code, rule in DECLINE_RULES.items():
            if not rule["retry_can_work"]:
                for act in retries:
                    self.assertEqual(SUCCESS_PROB[code][act], 0.0, f"{code}/{act}")
        self.assertEqual(set(DECLINE_RULES), set(SUCCESS_PROB))

    def test_bank_down_hurts_immediate_retry(self):
        healthy = success_probability(ActionType.RETRY_IMMEDIATE, "BANK_DOWNTIME", "HEALTHY", 0)
        down = success_probability(ActionType.RETRY_IMMEDIATE, "BANK_DOWNTIME", "DOWN", 0)
        self.assertLess(down, healthy)


class TestEvaluationHarness(unittest.TestCase):

    def test_duplicates_go_through_guardrails(self):
        with contextlib.redirect_stdout(io.StringIO()):
            summary = run_evaluation(seeds=20, verbose=False)
        # The dataset contains one repeated event_id; it must reach the engine and be blocked.
        self.assertEqual(summary["dup_blocked"], 1)
        self.assertEqual(summary["dup_executed"], 0)
        self.assertEqual(summary["replay_executed"], 0)
        self.assertTrue(summary["same_tx_blocked"])
        # Every strategy is scored on the same number of seeds.
        self.assertEqual({len(r["net"]) for r in summary["results"].values()}, {20})


if __name__ == "__main__":
    unittest.main()
