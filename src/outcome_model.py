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
    "INVALID_CVV": {
        A.RETRY_IMMEDIATE: 0.02, A.RETRY_6H: 0.02, A.RETRY_24H: 0.02,
        A.SEND_WHATSAPP_NUDGE: 0.40, A.UPDATE_CARD_LINK: 0.45, A.ESCALATE_MANUAL: 0.30,
    },
    # Generic issuer decline: hard to recover by any route.
    "DO_NOT_HONOR": {
        A.RETRY_IMMEDIATE: 0.10, A.RETRY_6H: 0.15, A.RETRY_24H: 0.20,
        A.SEND_WHATSAPP_NUDGE: 0.30, A.UPDATE_CARD_LINK: 0.25, A.ESCALATE_MANUAL: 0.30,
    },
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


def success_probability(
    action: ActionType,
    failure_code: str,
    bank_status: str,
    retry_count: int,
    table: Optional[Dict[str, Dict[ActionType, float]]] = None,
) -> float:
    """Probability that `action` recovers a payment with this failure context."""
    if action == A.ABSTAIN:
        return 0.0
    table = table if table is not None else SUCCESS_PROB
    row = table.get(failure_code.upper(), DEFAULT_PROB)
    p = row.get(action, DEFAULT_PROB.get(action, 0.0))
    p *= BANK_MODIFIER.get(action, {}).get(bank_status, 1.0)
    p *= PRIOR_ATTEMPT_DECAY ** max(retry_count, 0)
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
