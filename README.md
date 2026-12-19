# 🛡️ AI Revenue Recovery Engine

**When an online payment fails, this engine decides the smartest *safe* way to win it back.**
An AI suggests what to do; fixed safety rules check that suggestion before anything happens.

🚀 **Live demo:** [open the web console on Streamlit Cloud](https://ai-revenue-recovery-exme64hrcucrqtgxdxhnv4.streamlit.app/)

---

## 📑 Contents

1. [Project info](#1--project-info)
2. [The problem](#2--the-problem)
3. [What this project does](#3--what-this-project-does)
4. [How it works, step by step](#4--how-it-works-step-by-step)
5. [Key characteristics](#5--key-characteristics)
6. [What the important pieces mean](#6--what-the-important-pieces-mean)
7. [Project structure](#7--project-structure)
8. [Getting started](#8--getting-started)
9. [Using the web console](#9--using-the-web-console)
10. [Results](#10--results)
11. [Limitations and what's simulated](#11--limitations-and-whats-simulated)
12. [Known gaps and next steps](#12--known-gaps-and-next-steps)

---

## 1. 📌 Project info

| | |
|---|---|
| **Name** | AI Revenue Recovery Orchestration Engine |
| **Built for** | Track 03: AI Revenue Recovery, Razorpay AI Buildathon |
| **Language** | Python 3.10+ |
| **AI model** | Google Gemini 2.5 Flash (optional; a rule-based fallback runs without it) |
| **Main libraries** | Pydantic (data checking), SQLite (storage and locks), Streamlit + Plotly (web console), NumPy / pandas (evaluation) |
| **Tests** | 20 unit tests (`tests/test_recovery.py`) |

---

## 2. ❓ The problem

### Problem statement

> Online payments fail all the time: the customer's bank is down, the card has expired, there isn't
> enough balance, or the OTP step was abandoned. Each failure is revenue the merchant may lose.
> The usual fix is a **blind retry schedule**: charge the card again every few hours, whatever the
> reason for the failure. Build a system that **recovers more of this revenue** by choosing the right
> action for each failure, **without ever charging a customer twice** and with **every decision explained
> and recorded**.

### Why blind retries fall short

Blind retries treat every failure the same, but failures are very different:

| The payment failed because… | Retrying the card… | What would actually help |
|---|---|---|
| 🏦 The bank was down | Fails again while the bank is still down | Wait until the bank is back, then retry |
| 💳 The card expired | **Can never work** | Ask the customer to update their card |
| 💸 Not enough balance | Usually fails again | Remind the customer to add money or pay another way |
| 🔐 The OTP step was abandoned | Can't work, because the customer isn't there | Send the customer a link to try again |
| 📶 The network dropped | Often works | Retry, ideally after a short wait |

Repeated failed retries also cost money in fees and can get a merchant flagged by banks.
And any automated system that touches money has one golden rule: **never charge someone twice**.

---

## 3. 💡 What this project does

For every failed payment, the engine:

1. **Works out why it failed** by reading the error and checking the customer's bank.
2. **Picks the best recovery action**: retry now, retry later, message the customer, send a card-update link, or do nothing.
3. **Runs that choice past fixed safety rules** that the AI cannot override.
4. **Carries out the approved action once, and only once**, and records the whole decision.

The key idea: **the AI suggests, plain code decides.** The AI is good at reading messy error messages,
but it can be wrong or overconfident. So it never touches money directly. Every suggestion passes six
hard-coded checks first.

---

## 4. 🔄 How it works, step by step

```mermaid
flowchart LR
    E[Failed payment] --> B[1. Check the bank]
    B --> A[2. AI diagnoses<br/>and suggests an action]
    A --> G{3. Six safety<br/>checks}
    G -->|approved or swapped<br/>for a safer action| X[4. Carry out the action]
    G -->|blocked| N[Do nothing]
    X --> L[(5. Lock + audit log)]
    N --> L
```

### Step 1: A failed payment arrives
The payment gateway reports a failure: the amount, the bank, a failure code (such as `EXPIRED_CARD`),
the raw error message, and how many times it has already been retried. Pydantic checks the data is
well-formed (`src/schema.py`).

### Step 2: Check the bank's health
The engine looks up whether the customer's bank is **HEALTHY**, **DEGRADED** or **DOWN** (`src/tools.py`).
A down bank means an instant retry is pointless.

### Step 3: Diagnose and suggest an action
The **diagnostic agent** (`src/agent.py`) reads the error and bank status, then returns:
- the likely **root cause**
- one **recommended action**
- a **confidence score** (0–100%) and a short **reason**

If a Gemini API key is set, Gemini does this. Otherwise a **rule-based fallback** does it, so the project
always runs. The console and evaluation both show which one made each decision.

### Step 4: Run the safety checks (the guardrails)
The **policy engine** (`src/policy.py`) is plain Python with no AI. It checks the suggestion in order:

| # | Check | If it fails |
|---|---|---|
| 1 | **No double processing.** Has this payment attempt been handled already? | ⛔ Blocked |
| 2 | **Retry limit.** Fewer than 3 earlier attempts? | ⛔ Blocked |
| 3 | **Cost check.** Does the action cost less than the payment is worth? | ⛔ Blocked |
| 4 | **Confidence.** Is the AI at least 85% sure? | 🔁 Swapped for a safe default (retry in 24h, or do nothing) |
| 5 | **Bank down.** Is it suggesting an instant retry while the bank is down? | 🔁 Swapped for a retry in 6h |
| 6 | **Expired card.** Is it suggesting a retry on an expired card? | 🔁 Swapped for a card-update link |

### Step 5: Carry out the action
The approved action is sent: a retry is scheduled, or a WhatsApp message goes out. In this project these
are **mock** functions, so nothing real is charged or sent.

### Step 6: Lock and record everything
Before anything runs, the engine takes a **lock** in SQLite (`src/storage.py`), so the same payment
attempt can never run twice, even if two requests arrive at once. Every decision is saved to an **audit log**:
the input, the bank status, the AI's suggestion, which checks passed, and the final action.

### Worked example
> An **expired card** payment of ₹1,499 arrives from ICICI.
> 1. ICICI is **healthy**, so the bank isn't the problem.
> 2. The agent diagnoses "card past its expiry date" and suggests **`UPDATE_CARD_LINK`**, 98% confident.
> 3. All six checks pass: first attempt, ₹1 action cost is below ₹1,499, confidence is above 85%.
> 4. The customer gets a WhatsApp link to update their card.
> 5. The lock and audit record are saved. If the same failure is delivered again, it is blocked.

---

## 5. ⭐ Key characteristics

- **🧠 AI suggests, code decides.** The AI never acts on money directly. Six fixed rules can block or change its suggestion.
- **🔒 At most once.** A database lock stops the same payment attempt from running twice. This covers a repeated event, the same payment arriving under a new event ID, a payment that is already recovered, and one that is still in progress. A genuine next attempt is still allowed.
- **📏 Works without AI.** With no API key, a rule-based fallback makes the decisions, so the project always runs.
- **🧾 Fully explainable.** Every decision records why it was made and which checks it passed. The console explains each step in plain language.
- **⚖️ Honest evaluation.** The engine is compared against two simple strategies using the **same** outcome model and the **same** random luck, over many runs, with uncertainty ranges.
- **🧪 Tested.** 20 unit tests cover the guardrails, the locks, the outcome model and the evaluation.

---

## 6. 🧩 What the important pieces mean

### Failure codes (why the payment failed)
| Code | Meaning |
|---|---|
| `BANK_DOWNTIME` | The customer's bank was offline or overloaded |
| `NETWORK_TIMEOUT` | The connection dropped mid-payment |
| `INSUFFICIENT_FUNDS` | Not enough money in the account |
| `EXPIRED_CARD` | The saved card has expired |
| `AUTHENTICATION_FAILED` | The OTP / 2FA step failed or was abandoned |
| `CARD_LIMIT_EXCEEDED` | The card's daily or per-payment limit was hit |
| `DO_NOT_HONOR` | The bank declined without a reason |
| `INVALID_CVV` | Wrong CVV entered |

### Actions (what the engine can do)
| Action | What it does | Cost (assumed) |
|---|---|---|
| `RETRY_IMMEDIATE` | Charge the card again right now | ₹1.50 |
| `RETRY_6H` / `RETRY_24H` | Schedule a retry in 6 or 24 hours | ₹1.50 |
| `SEND_WHATSAPP_NUDGE` | Message the customer a 1-click link to pay again | ₹0.50 |
| `UPDATE_CARD_LINK` | Send a link to update card details | ₹1.00 |
| `ESCALATE_MANUAL` | Hand it to a human operations agent | ₹25.00 |
| `ABSTAIN` | Do nothing: not safe or not worth it | ₹0.00 |

### Key terms
| Term | Meaning |
|---|---|
| **Idempotency / lock** | A database record that stops the same payment attempt from being acted on twice |
| **Retry count** | How many times this payment was already tried |
| **Confidence** | How sure the AI says it is about its suggestion |
| **Baseline** | A simple strategy to compare against. If the engine can't beat it, it isn't adding value |
| **Outcome model** | A table of assumed chances that each action recovers each failure type |
| **Lift** | How much more the engine recovers than a baseline, on the same simulated luck |

---

## 7. 📁 Project structure

```text
ai-revenue-recovery/
├── app.py                      # Streamlit web console (7 tabs, explained in section 9)
├── evaluate.py                 # Evaluation: engine vs baselines, over many simulated runs
├── requirements.txt            # Python dependencies
├── README.md                   # This file
├── .streamlit/
│   └── config.toml             # Console theme: light & dark palettes, Inter font, one blue accent
│
├── src/                        # The engine itself
│   ├── schema.py               # Data shapes: failed payment, AI suggestion, final result
│   ├── agent.py                # Step 3: diagnoses the failure (Gemini, or rule-based fallback)
│   ├── policy.py               # Step 4: the six safety checks, then dispatch (no AI here)
│   ├── storage.py              # Step 6: SQLite locks (no double processing) and audit log
│   ├── tools.py                # Steps 2 & 5: mock bank-health lookup, retry scheduler, WhatsApp sender
│   ├── outcome_model.py        # Assumed success chances and costs, shared by every strategy
│   ├── charts.py               # Chart builders for the web console (readable labels, fixed colours)
│   └── ui.py                   # Console building blocks: header, step cards, pipeline strip, checklist
│
├── data/
│   └── synthetic_events.jsonl  # 26 hand-written test payments (one repeated on purpose)
│
├── tests/
│   └── test_recovery.py        # 20 unit tests
│
└── assets/                     # Design diagrams
```

**How the files connect:** `app.py` and `evaluate.py` both drive the same engine:
`agent.py` → `policy.py` → `storage.py`, with `tools.py` for the mock outside world.
The app calls `evaluate.compute_evaluation()`, so the console and the command line always show the same numbers.
The console's look comes from three places: the theme in `.streamlit/config.toml`, custom blocks in `src/ui.py`,
and chart styling in `src/charts.py`.

---

## 8. 🚀 Getting started

### 1. Install
```bash
pip install -r requirements.txt
```

### 2. Open the web console
```bash
python -m streamlit run app.py
```
Then open the address it prints (usually http://localhost:8501). Start with the **📖 How it works** tab.

### 3. Run the evaluation in the terminal
```bash
python evaluate.py                 # engine vs baselines, 1000 simulated runs
python evaluate.py --perturb 0.15  # also shift every assumed chance by up to ±0.15
python evaluate.py --seeds 200 --quiet
```
It exits with an error if any duplicate-protection check fails, so it can be used in CI.

### 4. Run the tests
```bash
python -m unittest tests/test_recovery.py
```

### 5. (Optional) Use Gemini instead of the rule-based fallback
Set the key as an environment variable before starting. A `.env` file is **not** read automatically.
```bash
# macOS / Linux
export GEMINI_API_KEY="your-key"
# Windows PowerShell
$env:GEMINI_API_KEY = "your-key"
```
Never commit your key. `.env` files are already in `.gitignore`.

---

## 9. 🖥️ Using the web console

The console works in light and dark mode. Every chart has a one-line "how to read this" note,
and codes are shown as plain names ("Expired card", "WhatsApp nudge").

| Tab | What you can do |
|---|---|
| 📖 **How it works** | Read the pipeline in plain language, with a flow diagram, every action and failure type, what's real vs simulated, and the assumption table |
| 📈 **Evaluation** | See whether the engine beats simple strategies: result ranges, run-by-run wins and losses, results by failure type, where the money is, and the safety checks. Sliders change the number of runs and how much to doubt the assumptions |
| ⚡ **Try a payment** | Pick a ready-made scenario (bank outage, expired card, retry limit, ₹1 cost check, low confidence…) and follow it step by step through all six checks. Replay buttons show the duplicate protection working |
| 🚀 **Batch run** | Send all 26 test payments through the real pipeline and save the results |
| 📊 **Live results** | See everything processed so far, and every time the guardrails overruled the AI |
| 🏦 **Bank health** | See the (mock) status and latency of each bank and how it affects decisions |
| 🗄️ **Audit trail** | Inspect the locks and the full log of decisions with their reasons |

---

## 10. 📊 Results

Rule-based fallback (no API key), 1000 simulated runs, assumptions taken as given:

| Strategy | What it does | Money recovered | Engine better in |
|---|---|---|---|
| **AI engine** | Picks an action per failure, checked by guardrails | **54.1%** | – |
| Retry after 24h | Always retries once, 24 hours later | 49.3% | 84.5% of runs |
| Blind retry | Always retries immediately | 27.7% | 100% of runs |

**How to read this**
- The engine **clearly beats blind retrying**.
- Its lead over the simple *retry after 24h* rule is **real but not certain**: in about 15% of runs the simple rule did as well or better.
- The engine wins most on **expired cards** (55% vs 0%) and **abandoned OTPs** (45% vs 15%), where contacting the customer beats retrying.
- It loses slightly on **bank outages**, where it picks a 6-hour retry but a 24-hour retry scores higher under these assumptions.

**Safety checks (all pass):** a repeated event is blocked; replaying the whole dataset runs nothing again;
the same payment under a new event ID is blocked.

---

## 11. ⚠️ Limitations and what's simulated

Please read this before quoting any number above.

| Part | Real or simulated? |
|---|---|
| Safety checks, locks, audit log | ✅ Real code that really runs |
| AI diagnosis | ✅ Real Gemini call **if** a key is set; otherwise rules |
| Bank health | 🟡 Fixed mock values (SBI is always down) |
| Retries and WhatsApp messages | 🟡 Mocked: nothing is charged or sent |
| Whether a recovery succeeds | 🟡 Drawn from an **assumption table** (`src/outcome_model.py`), not real data |
| Test payments | 🟡 26 hand-written examples |

- **The success chances are guesses.** All results mean "*if* these assumptions hold". Use `--perturb` to see how sensitive the conclusion is.
- **The dataset is small.** With 25 unique payments, and one worth 19% of all at-risk money, results swing a lot.
- **The published numbers measure the rule-based fallback, not Gemini.**

---

## 12. 🧭 Known gaps and next steps

- **Stuck locks.** If the process crashes mid-payment, its lock stays `PENDING` and blocks later attempts for that payment. This is safe (no double charge), but it needs a timeout.
- **Evaluate Gemini properly.** Run the evaluation with a key and compare Gemini against the rules on the same data.
- **The AI sets its own cost and confidence.** The cost check uses the AI's own estimate. Costs should come from a fixed table, and self-reported confidence should be treated with care.
- **Real data.** Replace the assumption table and the mock bank status with measured rates.
- **Tidy-up.** `fastapi`, `uvicorn` and `google-antigravity` are listed in `requirements.txt` but not used. `readme1.md` is an older design spec.
