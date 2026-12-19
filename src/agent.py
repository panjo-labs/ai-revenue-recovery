"""
AI Diagnostic & Recovery Strategy Agent.
Uses Google GenAI SDK / Antigravity Agent with structured schema outputs and tool integrations.
"""

import os
import json
from typing import Optional
from src.schema import ActionType, BankStatus, DiagnosisProposal, FailedTransaction
from src.tools import check_bank_health

# Failures caused by the card or the customer, not the bank's systems. A bank
# outage cannot explain these, so they keep their own diagnosis even when the
# bank is down.
CARD_OR_CUSTOMER_CODES = {
    "INSUFFICIENT_FUNDS", "EXPIRED_CARD", "AUTHENTICATION_FAILED",
    "CARD_LIMIT_EXCEEDED", "DO_NOT_HONOR", "INVALID_CVV",
}

# Check for Gemini API Key
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")


class RecoveryDiagnosticAgent:
    """
    Agent responsible for analyzing raw unstructured payment error logs,
    querying external bank health telemetry, and generating typed DiagnosisProposals.
    """

    def __init__(self, model_name: str = "gemini-2.5-flash", api_key: Optional[str] = None):
        self.model_name = model_name
        self.api_key = api_key or GEMINI_API_KEY
        self.client = None
        # Which path produced the most recent proposal: "llm" or "rules".
        self.last_source: Optional[str] = None

        if self.api_key:
            try:
                from google import genai
                self.client = genai.Client(api_key=self.api_key)
            except Exception as e:
                # Log or fallback gracefully
                self.client = None

    def diagnose(self, event: FailedTransaction) -> DiagnosisProposal:
        """
        Diagnoses the failed transaction by analyzing error payload and bank health telemetry.
        Returns a validated DiagnosisProposal.
        """
        # Step 1: Query issuer bank health telemetry
        bank_health = check_bank_health(event.issuer_bank)
        bank_status = bank_health.get("status", BankStatus.HEALTHY.value)

        # Step 2: Attempt LLM diagnosis if Gemini client is active
        if self.client:
            try:
                proposal = self._call_gemini_agent(event, bank_health)
                if proposal:
                    self.last_source = "llm"
                    return proposal
            except Exception:
                pass

        # Step 3: High-fidelity deterministic diagnosis fallback
        self.last_source = "rules"
        return self._rule_based_diagnose(event, bank_health)

    def _call_gemini_agent(
        self, event: FailedTransaction, bank_health: dict
    ) -> Optional[DiagnosisProposal]:
        """Invokes Gemini model using structured output schema."""
        prompt = f"""
You are an expert AI Payment Diagnostic Agent for Razorpay Revenue Recovery.
Analyze the following failed transaction event and real-time bank health telemetry.

TRANSACTION DETAILS:
- Event ID: {event.event_id}
- Transaction ID: {event.transaction_id}
- Amount: {event.currency} {event.amount}
- Customer Tier: {event.customer_tier.value}
- Failure Code: {event.failure_code}
- Raw Error: {event.raw_error_message}
- Issuer Bank: {event.issuer_bank}
- Retry Count: {event.retry_count}

BANK HEALTH TELEMETRY:
- Status: {bank_health.get('status')}
- Uptime %: {bank_health.get('uptime_pct')}%
- Latency: {bank_health.get('avg_latency_ms')} ms
- Active Incident: {bank_health.get('active_incident')}
- Estimated Recovery: {bank_health.get('estimated_recovery_minutes')} minutes

Produce a structured diagnosis with root_cause, confidence_score (0.0-1.0), is_transient (bool), recommended_action (RETRY_IMMEDIATE, RETRY_6H, RETRY_24H, SEND_WHATSAPP_NUDGE, UPDATE_CARD_LINK, ABSTAIN, ESCALATE_MANUAL), action_cost in INR, estimated_success_prob (0.0-1.0), reasoning, and suggested_retry_delay_hours.
"""
        response = self.client.models.generate_content(
            model=self.model_name,
            contents=prompt,
            config={
                "response_mime_type": "application/json",
                "response_schema": DiagnosisProposal,
                "temperature": 0.1,
            },
        )
        if response and response.text:
            data = json.loads(response.text)
            return DiagnosisProposal(**data)
        return None

    def _rule_based_diagnose(
        self, event: FailedTransaction, bank_health: dict
    ) -> DiagnosisProposal:
        """
        High-fidelity diagnostic reasoner matching payment gateway industry standards.
        """
        code = event.failure_code.upper()
        bank_status = bank_health.get("status", BankStatus.HEALTHY.value)
        raw = event.raw_error_message.lower()

        # A bank outage explains timeouts and unclassified errors, but not card- or
        # customer-side failures: retrying an expired card later still fails, even
        # once the bank is back. Those keep their own diagnosis below.
        outage_explains_it = code not in CARD_OR_CUSTOMER_CODES and "otp" not in raw
        if code == "BANK_DOWNTIME" or (bank_status == BankStatus.DOWN.value and outage_explains_it):
            recovery_mins = bank_health.get("estimated_recovery_minutes", 120)
            delay_h = 6 if recovery_mins <= 360 else 24
            return DiagnosisProposal(
                root_cause=f"Issuer bank ({event.issuer_bank}) Core Banking System outage. Latency: {bank_health.get('avg_latency_ms')}ms.",
                confidence_score=0.96,
                is_transient=True,
                recommended_action=ActionType.RETRY_6H if delay_h == 6 else ActionType.RETRY_24H,
                action_cost=2.0,
                estimated_success_prob=0.88,
                reasoning=f"Bank {event.issuer_bank} is currently DOWN ({bank_health.get('active_incident') or 'Maintenance'}). Scheduled retry after recovery avoids spam penalties.",
                suggested_retry_delay_hours=delay_h,
            )

        elif code == "INSUFFICIENT_FUNDS":
            return DiagnosisProposal(
                root_cause="Customer account has inadequate balance at the time of charge attempt.",
                confidence_score=0.92,
                is_transient=True,
                recommended_action=ActionType.SEND_WHATSAPP_NUDGE,
                action_cost=0.50,
                estimated_success_prob=0.78,
                reasoning="Instant WhatsApp notification prompts customer to add balance or select an alternate payment method.",
                suggested_retry_delay_hours=12,
            )

        elif code == "EXPIRED_CARD":
            return DiagnosisProposal(
                root_cause="Saved payment token/card has passed its expiration date.",
                confidence_score=0.98,
                is_transient=False,
                recommended_action=ActionType.UPDATE_CARD_LINK,
                action_cost=1.00,
                estimated_success_prob=0.82,
                reasoning="Retrying an expired card directly will always fail. Sending a seamless card update link allows customer to refresh credentials.",
                suggested_retry_delay_hours=None,
            )

        elif code in ["NETWORK_TIMEOUT", "GATEWAY_TIMEOUT"]:
            return DiagnosisProposal(
                root_cause="Transient network gateway drop during payment capture handshake.",
                confidence_score=0.90,
                is_transient=True,
                recommended_action=ActionType.RETRY_6H,
                action_cost=1.50,
                estimated_success_prob=0.85,
                reasoning="Network timeouts are transient; exponential backoff retry yields high success without bothering the customer.",
                suggested_retry_delay_hours=6,
            )

        elif code == "AUTHENTICATION_FAILED" or "otp" in raw:
            return DiagnosisProposal(
                root_cause="3D-Secure 2FA OTP expired or abandoned by customer.",
                confidence_score=0.88,
                is_transient=True,
                recommended_action=ActionType.SEND_WHATSAPP_NUDGE,
                action_cost=0.50,
                estimated_success_prob=0.74,
                reasoning="Sending a 1-click retry payment link via WhatsApp allows the customer to immediately re-authenticate 2FA.",
                suggested_retry_delay_hours=None,
            )

        elif code == "CARD_LIMIT_EXCEEDED":
            return DiagnosisProposal(
                root_cause="Customer daily or single-transaction spending limit exceeded.",
                confidence_score=0.89,
                is_transient=True,
                recommended_action=ActionType.SEND_WHATSAPP_NUDGE,
                action_cost=0.50,
                estimated_success_prob=0.70,
                reasoning="WhatsApp nudge allows customer to increase card limit in bank app or use alternate payment method.",
                suggested_retry_delay_hours=24,
            )

        elif code == "DO_NOT_HONOR":
            return DiagnosisProposal(
                root_cause="Issuer fraud risk block or restriction on card profile.",
                confidence_score=0.86,
                is_transient=False,
                recommended_action=ActionType.SEND_WHATSAPP_NUDGE,
                action_cost=0.50,
                estimated_success_prob=0.60,
                reasoning="Generic decline from issuer; prompt customer to authorize with bank or choose UPI/Netbanking.",
                suggested_retry_delay_hours=None,
            )

        else:
            # Low confidence or unknown failure
            return DiagnosisProposal(
                root_cause=f"Unclassified failure response: {event.raw_error_message}",
                confidence_score=0.65,
                is_transient=False,
                recommended_action=ActionType.ABSTAIN,
                action_cost=0.0,
                estimated_success_prob=0.10,
                reasoning="Insufficient confidence to justify recovery intervention cost.",
                suggested_retry_delay_hours=None,
            )
