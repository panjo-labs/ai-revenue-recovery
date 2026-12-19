"""
Shared outcome model for simulating whether a recovery action succeeds.

WHY THIS FILE EXISTS
--------------------
The old simulator returned True/False from if/else rules written alongside the
engine's own rules, so it rubber-stamped whatever the engine chose. This
module replaces it with ONE table of success probabilities that every strategy
(the AI engine and each baseline) is scored against, with the same random
draws per event. No strategy gets its own referee.

IMPORTANT: THESE NUMBERS ARE ASSUMPTIONS, NOT MEASUREMENTS
---------------------------------------------------------
None of the probabilities or costs below come from real Razorpay or issuer
data. They are hand-set guesses based on general reasoning about each failure
type (e.g. "an expired card cannot succeed on retry", "a daily card limit
usually resets within 24h"). Treat any result computed from them as
"what happens IF these assumptions hold". `evaluate.py --perturb` re-runs the
benchmark with randomly shifted probabilities to show how sensitive the
conclusion is to these guesses. Replace this table with measured rates as soon
as real data is available.

WHAT IS GROUNDED IN PUBLISHED RULES (see DECLINE_RULES below)
--------------------------------------------------------------
The exact percentages are guesses, but WHICH actions can work at all follows
the card networks' published decline categories:
  - Visa category 3 ("data quality", e.g. wrong CVV or expiry date): resending
    the same card details cannot succeed, so every retry probability is 0.
  - Visa category 2 ("cannot approve at this time", e.g. insufficient funds,
    issuer unavailable): retries are allowed, within the network's reattempt
    limits (Visa: 15 reattempts in 30 days). This engine stops at 3.
  - Visa category 4 (generic, e.g. "do not honor"): retries allowed but limited.
Sources (verify against the current rules before relying on them):
  - Visa, "Updates to rules for declined transaction resubmission and use of
    authorization response codes": https://usa.visa.com/content/dam/VCOM/global/support-legal/documents/updates-to-rules-for-declined-transaction-resubmission-and-use-of-authorization-response-codes.pdf
  - Mastercard Merchant Advice Codes (02 = retry later, 03 = do not retry), as
    documented by processors, e.g. https://developer.paypal.com/braintree/docs/reference/general/merchant-responses/merchant-advice-codes/
"""

import random
from typing import Dict, Optional

from src.schema import ActionType, BankStatus

A = ActionType

# P(recovered | failure_code, action), before bank-health and retry-count adjustments.
SUCCESS_PROB: Dict[str, Dict[ActionType, float]] = {
    # Transient network blip: almost any retry works; customer contact is unnecessary.
    "NETWORK_TIMEOUT": {
        A.RETRY_IMMEDIATE: 0.70, A.RETRY_6H: 0.75, A.RETRY_24H: 0.70,
        A.SEND_WHATSAPP_NUDGE: 0.55, A.UPDATE_CARD_LINK: 0.10, A.ESCALATE_MANUAL: 0.40,
    },
    # Issuer outage: success depends on whether the bank is back (see BANK_MODIFIER).
    "BANK_DOWNTIME": {
        A.RETRY_IMMEDIATE: 0.60, A.RETRY_6H: 0.70, A.RETRY_24H: 0.75,
        A.SEND_WHATSAPP_NUDGE: 0.40, A.UPDATE_CARD_LINK: 0.05, A.ESCALATE_MANUAL: 0.40,
    },
    # Balance may be topped up later; a nudge helps but is far from guaranteed.
    "INSUFFICIENT_FUNDS": {
        A.RETRY_IMMEDIATE: 0.10, A.RETRY_6H: 0.25, A.RETRY_24H: 0.35,
        A.SEND_WHATSAPP_NUDGE: 0.45, A.UPDATE_CARD_LINK: 0.10, A.ESCALATE_MANUAL: 0.30,
    },
    # A retry on an expired card cannot succeed; only new card details can.
    "EXPIRED_CARD": {
        A.RETRY_IMMEDIATE: 0.00, A.RETRY_6H: 0.00, A.RETRY_24H: 0.00,
        A.SEND_WHATSAPP_NUDGE: 0.25, A.UPDATE_CARD_LINK: 0.55, A.ESCALATE_MANUAL: 0.30,
    },
    # 2FA/OTP needs the customer present; a server-side retry rarely gets through.
    "AUTHENTICATION_FAILED": {
        A.RETRY_IMMEDIATE: 0.15, A.RETRY_6H: 0.15, A.RETRY_24H: 0.15,
        A.SEND_WHATSAPP_NUDGE: 0.45, A.UPDATE_CARD_LINK: 0.20, A.ESCALATE_MANUAL: 0.30,
    },
    # Daily limits usually reset, so a 24h retry is a reasonable naive choice.
    "CARD_LIMIT_EXCEEDED": {
        A.RETRY_IMMEDIATE: 0.05, A.RETRY_6H: 0.15, A.RETRY_24H: 0.40,
        A.SEND_WHATSAPP_NUDGE: 0.40, A.UPDATE_CARD_LINK: 0.20, A.ESCALATE_MANUAL: 0.30,
    },
    # Visa category 3 (data quality): resending the same wrong CVV cannot succeed.
    "INVALID_CVV": {
        A.RETRY_IMMEDIATE: 0.00, A.RETRY_6H: 0.00, A.RETRY_24H: 0.00,
        A.SEND_WHATSAPP_NUDGE: 0.40, A.UPDATE_CARD_LINK: 0.45, A.ESCALATE_MANUAL: 0.30,
    },
    # Generic issuer decline: hard to recover by any route.
    "DO_NOT_HONOR": {
        A.RETRY_IMMEDIATE: 0.10, A.RETRY_6H: 0.15, A.RETRY_24H: 0.20,
        A.SEND_WHATSAPP_NUDGE: 0.30, A.UPDATE_CARD_LINK: 0.25, A.ESCALATE_MANUAL: 0.30,
    },
}

# How the card networks classify each failure (ISO 8583 response code where one
# applies). "retry_can_work" = whether resending the same card details can ever
# succeed. Not network declines: NETWORK_TIMEOUT (no issuer answer was received)
# and AUTHENTICATION_FAILED (3-D Secure, before authorisation).
DECLINE_RULES: Dict[str, Dict[str, object]] = {
    "BANK_DOWNTIME":         {"iso_code": "91", "visa_category": 2, "retry_can_work": True},
    "INSUFFICIENT_FUNDS":    {"iso_code": "51", "visa_category": 2, "retry_can_work": True},
    "CARD_LIMIT_EXCEEDED":   {"iso_code": "61", "visa_category": 2, "retry_can_work": True},
    "EXPIRED_CARD":          {"iso_code": "54", "visa_category": 3, "retry_can_work": False},
    "INVALID_CVV":           {"iso_code": "N7", "visa_category": 3, "retry_can_work": False},
    "DO_NOT_HONOR":          {"iso_code": "05", "visa_category": 4, "retry_can_work": True},
    "NETWORK_TIMEOUT":       {"iso_code": None, "visa_category": None, "retry_can_work": True},
    "AUTHENTICATION_FAILED": {"iso_code": None, "visa_category": None, "retry_can_work": True},
}

# Used for any failure code not listed above.
DEFAULT_PROB: Dict[ActionType, float] = {
    A.RETRY_IMMEDIATE: 0.20, A.RETRY_6H: 0.25, A.RETRY_24H: 0.25,
    A.SEND_WHATSAPP_NUDGE: 0.25, A.UPDATE_CARD_LINK: 0.15, A.ESCALATE_MANUAL: 0.30,
}

# Multiplier on retry actions depending on issuer health *right now*.
# A delayed retry is mostly insulated from a current outage.
BANK_MODIFIER: Dict[ActionType, Dict[str, float]] = {
    A.RETRY_IMMEDIATE: {BankStatus.DOWN.value: 0.10, BankStatus.DEGRADED.value: 0.60},
    A.RETRY_6H: {BankStatus.DOWN.value: 0.85, BankStatus.DEGRADED.value: 0.90},
    A.RETRY_24H: {BankStatus.DOWN.value: 0.95, BankStatus.DEGRADED.value: 0.95},
}

# Each earlier failed attempt makes the next one less likely to work.
PRIOR_ATTEMPT_DECAY = 0.85

# Cost per action in INR (assumed). ESCALATE_MANUAL includes ops staff time.
ACTION_COST: Dict[ActionType, float] = {
    A.RETRY_IMMEDIATE: 1.50, A.RETRY_6H: 1.50, A.RETRY_24H: 1.50,
    A.SEND_WHATSAPP_NUDGE: 0.50, A.UPDATE_CARD_LINK: 1.00,
    A.ESCALATE_MANUAL: 25.00, A.ABSTAIN: 0.00,
}


def base_probability(
    action: ActionType, failure_code: str,
    table: Optional[Dict[str, Dict[ActionType, float]]] = None,
) -> float:
    """Table value for (failure, action), before bank-health and retry adjustments."""
    if action == A.ABSTAIN:
        return 0.0
    table = table if table is not None else SUCCESS_PROB
    row = table.get(failure_code.upper(), DEFAULT_PROB)
    return row.get(action, DEFAULT_PROB.get(action, 0.0))


def adjustment(action: ActionType, bank_status: str, retry_count: int) -> float:
    """Multiplier from current bank health and earlier failed attempts (independent of the table)."""
    return BANK_MODIFIER.get(action, {}).get(bank_status, 1.0) * PRIOR_ATTEMPT_DECAY ** max(retry_count, 0)


def success_probability(
    action: ActionType,
    failure_code: str,
    bank_status: str,
    retry_count: int,
    table: Optional[Dict[str, Dict[ActionType, float]]] = None,
) -> float:
    """Probability that `action` recovers a payment with this failure context."""
    p = base_probability(action, failure_code, table) * adjustment(action, bank_status, retry_count)
    return max(0.0, min(1.0, p))


def perturbed_table(rng: random.Random, spread: float) -> Dict[str, Dict[ActionType, float]]:
    """
    Copy of SUCCESS_PROB with every entry shifted by uniform(-spread, +spread),
    clipped to [0, 1]. Used for sensitivity analysis. Entries that are exactly 0
    (physically impossible outcomes, like retrying an expired card) stay 0.
    """
    out: Dict[str, Dict[ActionType, float]] = {}
    for code, row in SUCCESS_PROB.items():
        out[code] = {
            act: (0.0 if p == 0.0 else max(0.0, min(1.0, p + rng.uniform(-spread, spread))))
            for act, p in row.items()
        }
    return out


def sample_recovery(
    action: ActionType,
    failure_code: str,
    bank_status: str,
    retry_count: int,
    rng: random.Random,
) -> bool:
    """Draw one success/failure outcome from the model."""
    return rng.random() < success_probability(action, failure_code, bank_status, retry_count)
