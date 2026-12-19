"""
Mock integration tools for bank health verification, retry scheduling, and customer communication.
"""

from datetime import datetime, timezone
import random
from typing import Any, Dict, Optional
from src.outcome_model import sample_recovery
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
    rng: Optional[random.Random] = None,
) -> bool:
    """
    Simulates whether a recovery action succeeds by sampling from the shared,
    assumption-based outcome model in src/outcome_model.py (the same model the
    evaluation harness scores every strategy against).
    Pass a seeded `rng` for reproducible results.
    """
    return sample_recovery(action, failure_code, bank_health, retry_count, rng or random.Random())
