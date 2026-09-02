"""
Mock integration tools for bank health verification, retry scheduling, and customer communication.
"""

from datetime import datetime, timezone
import random
from typing import Any, Dict
from src.schema import ActionType, BankStatus


# Mock bank infrastructure health registry
MOCK_BANK_REGISTRY: Dict[str, Dict[str, Any]] = {
    "HDFC": {
        "status": BankStatus.HEALTHY.value,
        "uptime_pct": 99.8,
        "avg_latency_ms": 180,
        "active_incident": None,
        "estimated_recovery_minutes": 0,
    },
    "SBI": {
        "status": BankStatus.DOWN.value,
        "uptime_pct": 88.4,
        "avg_latency_ms": 1450,
        "active_incident": "CBS Maintenance in progress",
        "estimated_recovery_minutes": 240,
    },
    "ICICI": {
        "status": BankStatus.HEALTHY.value,
        "uptime_pct": 99.9,
        "avg_latency_ms": 140,
        "active_incident": None,
        "estimated_recovery_minutes": 0,
    },
    "AXIS": {
        "status": BankStatus.DEGRADED.value,
        "uptime_pct": 94.2,
        "avg_latency_ms": 680,
        "active_incident": "Intermittent 2FA OTP Gateway Drops",
        "estimated_recovery_minutes": 60,
    },
    "KOTAK": {
        "status": BankStatus.HEALTHY.value,
        "uptime_pct": 99.7,
        "avg_latency_ms": 160,
        "active_incident": None,
        "estimated_recovery_minutes": 0,
    },
}


def check_bank_health(bank_code: str) -> Dict[str, Any]:
    """
    Simulates querying real-time issuer bank health telemetry API.
    Returns status ('HEALTHY', 'DEGRADED', 'DOWN'), latency, and active incident details.
    """
    norm_code = bank_code.strip().upper()
    if norm_code in MOCK_BANK_REGISTRY:
        info = MOCK_BANK_REGISTRY[norm_code].copy()
    else:
        info = {
            "status": BankStatus.HEALTHY.value,
            "uptime_pct": 99.0,
            "avg_latency_ms": 200,
            "active_incident": None,
            "estimated_recovery_minutes": 0,
        }
    info["bank_code"] = norm_code
    info["queried_at"] = datetime.now(timezone.utc).isoformat()
    return info


def schedule_payment_retry(transaction_id: str, delay_hours: int) -> Dict[str, Any]:
    """
    Simulates enqueueing a payment retry job into the gateway task scheduler.
    """
    return {
        "status": "SCHEDULED",
        "transaction_id": transaction_id,
        "delay_hours": delay_hours,
        "scheduled_at": datetime.now(timezone.utc).isoformat(),
        "job_id": f"retry_job_{transaction_id}_{delay_hours}h",
    }


def send_customer_notification(
    customer_id: str, channel: str, template: str, payload: Dict[str, Any]
) -> Dict[str, Any]:
    """
    Simulates sending an automated WhatsApp/SMS/Email communication link or nudge.
    """
    return {
        "status": "DELIVERED",
        "customer_id": customer_id,
        "channel": channel,
        "template": template,
        "delivered_at": datetime.now(timezone.utc).isoformat(),
        "message_id": f"msg_{channel.lower()}_{customer_id}_{int(datetime.now(timezone.utc).timestamp())}",
    }


def simulate_recovery_outcome(
    action: ActionType,
    failure_code: str,
    bank_health: str,
    retry_count: int,
    amount: float,
) -> bool:
    """
    Deterministic simulation of whether a chosen recovery action succeeds.
    Models real payment gateway recovery dynamics:
    - Blind retries on Bank Downtime fail if the bank is still DOWN.
    - Scheduled retries (6h/24h) succeed after bank recovers.
    - WhatsApp nudge on Insufficient Funds prompts customer reload -> high success.
    - Update card link on Expired Card resolves card validity -> high success.
    - Immediate retries on Expired Card or Do Not Honor always fail.
    """
    # Duplicate or max attempts violation
    if retry_count > 3:
        return False

    if action == ActionType.ABSTAIN:
        return False

    if failure_code == "EXPIRED_CARD":
        # Only customer update link can recover an expired card
        if action == ActionType.UPDATE_CARD_LINK:
            return True
        return False

    if failure_code == "BANK_DOWNTIME":
        if action in [ActionType.RETRY_6H, ActionType.RETRY_24H]:
            return True
        if action == ActionType.RETRY_IMMEDIATE:
            return bank_health == BankStatus.HEALTHY.value
        return False

    if failure_code == "INSUFFICIENT_FUNDS":
        if action in [ActionType.SEND_WHATSAPP_NUDGE, ActionType.RETRY_24H]:
            return True
        if action == ActionType.RETRY_IMMEDIATE:
            return False
        return True

    if failure_code in ["NETWORK_TIMEOUT", "AUTHENTICATION_FAILED"]:
        if action in [ActionType.RETRY_6H, ActionType.SEND_WHATSAPP_NUDGE, ActionType.RETRY_IMMEDIATE]:
            return True
        return True

    if failure_code == "CARD_LIMIT_EXCEEDED":
        if action in [ActionType.SEND_WHATSAPP_NUDGE, ActionType.RETRY_24H]:
            return True
        return False

    if failure_code == "DO_NOT_HONOR":
        if action == ActionType.SEND_WHATSAPP_NUDGE:
            return True
        return False

    return True
