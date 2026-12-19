"""
Generate the larger synthetic test set: data/synthetic_events_large.jsonl

    python scripts/generate_dataset.py            # 500 payments, seed 42
    python scripts/generate_dataset.py --n 2000 --seed 7 --out data/my_set.jsonl

Every number below is an ASSUMPTION chosen to look plausible, not taken from
real payment data. The point of this set is not realism. It gives a bigger,
reproducible sample so that:
  - no single payment dominates the results (in the 26-event set, one payment
    is 19% of all at-risk money);
  - the uncertainty ranges get narrower;
  - duplicate deliveries and same-payment redeliveries are tested at scale.
See data/DATASET.md for the full description.
"""

import argparse
import json
import math
import random
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

# Share of each failure type (assumed).
FAILURE_MIX = {
    "INSUFFICIENT_FUNDS": 0.30,
    "DO_NOT_HONOR": 0.15,
    "AUTHENTICATION_FAILED": 0.15,
    "NETWORK_TIMEOUT": 0.10,
    "EXPIRED_CARD": 0.10,
    "BANK_DOWNTIME": 0.08,
    "CARD_LIMIT_EXCEEDED": 0.07,
    "INVALID_CVV": 0.05,
}

BANK_MIX = {"HDFC": 0.25, "SBI": 0.25, "ICICI": 0.20, "AXIS": 0.15, "KOTAK": 0.15}
# Outage failures only come from banks that are down or degraded in the mock registry.
OUTAGE_BANKS = {"SBI": 0.7, "AXIS": 0.3}

RETRY_MIX = {0: 0.70, 1: 0.16, 2: 0.08, 3: 0.04, 4: 0.02}
TIER_MIX = {"STANDARD": 0.80, "VIP": 0.15, "ENTERPRISE": 0.05}

# Amount in INR: log-normal with a median of about ₹1,500, clipped to ₹49–₹2,00,000.
AMOUNT_MEDIAN, AMOUNT_SIGMA, AMOUNT_MIN, AMOUNT_MAX = 1500, 1.0, 49, 200_000

# Raw gateway messages, using the ISO 8583 response code where one applies.
MESSAGES = {
    "INSUFFICIENT_FUNDS": [
        "Declined by issuing bank: insufficient funds (Code: 51)",
        "Balance insufficient for debit transaction (Code: 51)",
    ],
    "DO_NOT_HONOR": ["Do not honor (Code: 05)", "Transaction declined by issuer: do not honour (05)"],
    "AUTHENTICATION_FAILED": [
        "3DS authentication failed: OTP not entered within validity window",
        "Cardholder abandoned OTP challenge",
    ],
    "NETWORK_TIMEOUT": [
        "Gateway timeout while awaiting issuer response (504)",
        "Connection reset during authorisation request",
    ],
    "EXPIRED_CARD": ["Expired card (Code: 54)", "Card validation failure: token past expiry date (Code: 54)"],
    "BANK_DOWNTIME": [
        "Issuer or switch inoperative (Code: 91)",
        "Issuer bank CBS node connection reset by peer (503 Service Unavailable)",
    ],
    "CARD_LIMIT_EXCEEDED": ["Exceeds withdrawal amount limit (Code: 61)", "Daily spend limit exceeded (61)"],
    "INVALID_CVV": ["CVV2 verification failed (Code: N7)", "Card security code mismatch (N7)"],
}

N_EXACT_DUPLICATES = 10      # same event delivered twice (same event_id)
N_REDELIVERIES = 10          # same payment attempt, new event_id


def pick(rng: random.Random, weights: dict):
    return rng.choices(list(weights), weights=list(weights.values()), k=1)[0]


def amount(rng: random.Random) -> float:
    a = math.exp(rng.gauss(math.log(AMOUNT_MEDIAN), AMOUNT_SIGMA))
    a = min(max(a, AMOUNT_MIN), AMOUNT_MAX)
    return float(max(AMOUNT_MIN, round(a, -1) - 1))  # price-like endings: ₹1,499 not ₹1,503.27


def generate(n: int, seed: int) -> list:
    rng = random.Random(seed)
    start = datetime(2026, 9, 1, tzinfo=timezone.utc)
    events = []
    for i in range(1, n + 1):
        code = pick(rng, FAILURE_MIX)
        bank = pick(rng, OUTAGE_BANKS if code == "BANK_DOWNTIME" else BANK_MIX)
        ts = start + timedelta(seconds=rng.randint(0, 7 * 24 * 3600))
        events.append({
            "event_id": f"evt_g{i:05d}",
            "transaction_id": f"pay_g{i:05d}",
            "customer_id": f"cust_g{rng.randint(1, n // 2):05d}",
            "customer_tier": pick(rng, TIER_MIX),
            "amount": amount(rng),
            "currency": "INR",
            "failure_code": code,
            "raw_error_message": rng.choice(MESSAGES[code]),
            "issuer_bank": bank,
            "retry_count": pick(rng, RETRY_MIX),
            "timestamp": ts.isoformat().replace("+00:00", "Z"),
        })

    # Duplicates are appended after the originals, as a gateway would redeliver them.
    for e in rng.sample(events[:n], N_EXACT_DUPLICATES):
        events.append(dict(e))
    for k, e in enumerate(rng.sample(events[:n], N_REDELIVERIES), start=1):
        events.append(dict(e, event_id=f"{e['event_id']}_redelivery{k}"))
    return events


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=500, help="number of unique failed payments")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=Path("data/synthetic_events_large.jsonl"))
    args = ap.parse_args()

    events = generate(args.n, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        for e in events:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    print(f"Wrote {len(events)} rows ({args.n} unique payments, {N_EXACT_DUPLICATES} exact duplicates, "
          f"{N_REDELIVERIES} redeliveries) to {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
