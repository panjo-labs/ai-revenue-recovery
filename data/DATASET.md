# Datasets

Both datasets are **synthetic**. No real payment, customer or bank data is used anywhere in this project.

| File | Rows | Unique payment attempts | Made by | Use it for |
|---|---|---|---|---|
| `synthetic_events.jsonl` | 26 | 25 | Hand-written | Demos and readable examples: one clear case per failure type |
| `synthetic_events_large.jsonl` | 520 | 500 | `scripts/generate_dataset.py` (seed 42) | Evaluation: narrower uncertainty ranges, no single payment dominating |

A **payment attempt** is one `(transaction_id, retry_count)` pair. Repeated deliveries of the same
attempt are duplicates, not extra revenue.

## How the large set is generated

Regenerate it exactly with:

```bash
python scripts/generate_dataset.py          # same seed → identical file
```

Every number below is an **assumption chosen to look plausible**. None of them was measured.

| Field | Assumed distribution |
|---|---|
| Failure type | Low balance 30%, bank declined (do not honour) 15%, OTP / 2FA failed 15%, network timeout 10%, expired card 10%, bank down 8%, card limit 7%, wrong CVV 5% |
| Bank | HDFC 25%, SBI 25%, ICICI 20%, AXIS 15%, KOTAK 15%. *Bank-down* failures come only from SBI (70%) or AXIS (30%), the banks that are down or degraded in the mock registry |
| Amount (₹) | Log-normal, median ≈ ₹1,500, clipped to ₹49 – ₹2,00,000, rounded to price-like endings (₹1,499) |
| Earlier attempts | 0: 70%, 1: 16%, 2: 8%, 3: 4%, 4: 2% |
| Customer tier | Standard 80%, VIP 15%, Enterprise 5% |
| Error message | Two templates per failure type, using the ISO 8583 response code where one exists (e.g. 51, 54, 91, N7) |
| Duplicates | 10 exact repeats (same `event_id`) and 10 redeliveries of the same attempt under a new `event_id` |

## What this dataset can and cannot tell you

**Can:** whether the engine's decisions beat simple strategies *under the stated assumptions*, with
tighter uncertainty ranges than 26 payments allow. It can also show whether the duplicate protection
holds at scale.

**Cannot:** real-world recovery rates. Results depend on two sets of guesses:

1. **The failure mix above.** The engine gains most on customer-side failures (low balance, OTP, expired
   card, wrong CVV). A mix with more bank outages and timeouts would narrow its lead over retrying
   after 24 hours. Try a different mix by editing `FAILURE_MIX` in the generator.
2. **The success chances in `src/outcome_model.py`.** Run `python evaluate.py --perturb 0.15` and read
   the break-even section to see how much they can be wrong before the conclusion flips.

**What is grounded in published rules:** which actions can work at all. For example, card networks
classify an expired card or wrong CVV as a data-quality decline, so resending the same card details
always scores 0%. Sources are listed in `src/outcome_model.py`.
