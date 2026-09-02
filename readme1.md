# Technical Specification Document

**Project Title:** AI Revenue Recovery Orchestration Engine  
**Track:** Track 03 — AI Revenue Recovery (Razorpay AI Buildathon)  
**Target Role:** AI Builder Intern  

---

## 1. Problem Statement & Scope

### Executive Summary
Payment processing failures in subscription and checkout flows cost merchants billions annually. Traditional gateways address payment failures using **blind retry schedules** (e.g., retrying every 2 hours), which causes high issuer bank rejection penalties, increases fraud risk flags, and causes avoidable churn.

This project implements an **AI-driven, deterministic payment recovery layer**. It analyzes failed transaction logs, evaluates bank status and customer history, and executes bounded recovery actions—all while ensuring zero double-charges via database-level idempotency locks.

### Key Requirements & Constraints
* **Bounded Execution:** The LLM cannot execute financial transactions directly. It only proposes actions.
* **Strict Idempotency:** Any transaction attempt can only be processed **at most once**.
* **Auditability:** Every decision must generate a structured JSON execution log.
* **Cost Safety:** Interventions are automatically aborted if the transaction value is less than the intervention cost.

---

## 2. Multi-Agent Architecture

To keep the system lightweight, clean, and explainable, we divide responsibility across **3 distinct single-purpose agents**:

![Multi-Agent Architecture](assets/image1.png)

### Agent Roles & Breakdown

| Agent Name | Engine / Type | Specific Task | Output Schema |
| :--- | :--- | :--- | :--- |
| **1. Triage & Diagnostic Agent** | Gemini 1.5/2.5 Flash | Parses raw error codes (`BANK_DOWNTIME`, `INSUFFICIENT_FUNDS`, `EXPIRED_CARD`), calls external status APIs, and determines root cause. | `DiagnosisOutput` |
| **2. Recovery Strategy Agent** | Gemini 1.5/2.5 Flash | Chooses the optimal recovery path (`RETRY_6H`, `SEND_WHATSAPP_NUDGE`, `UPDATE_CARD_LINK`, `ABSTAIN`) based on success probabilities and action execution costs. | `StrategyProposal` |
| **3. Policy Guardrail Agent** | Deterministic Python Engine | **Strictly non-LLM.** Intercepts LLM proposals, checks SQLite Write-Ahead-Log (WAL) locks, enforces max attempt rules ($\le 3$), and executes the actual database/mock API call. | `ExecutionResult` |

---

## 3. Web Console Layout & Component Architecture

The interface should be clean, operator-focused, and prioritize scannability.

**GitHub Reference:** [https://github.com/srikrishna0603/razorpay-buildathon](https://github.com/srikrishna0603/razorpay-buildathon)

![Web Console Layout](assets/image2.png)

### Recommended UI Stack
* **Framework:** React 18 / Vite
* **Styling:** Tailwind CSS + Shadcn UI
* **State Management:** Simple REST/FastAPI polling (`http://localhost:8000/events`)

---

## 4. Technical System Design & Invariants

![Technical System Design & Invariants](assets/image3.png)

### Safety Contracts (Engineered Invariants)
* **At-Most-Once Execution:** Primary Key constraint on `event_id` prevents duplicate charges even under concurrent requests.
* **Deterministic Fallbacks:** If the LLM throws an error or fails validation, the system gracefully degrades to `RETRY_24H` or `ABSTAIN`.
* **Audit Trail:** Every action stores prompt input, tool responses, LLM proposal, and the final deterministic verdict.

---

## 5. Evaluation Harness & Metrics

Your repository should include an evaluation script (`python evaluate.py`) that runs against your synthetic dataset and outputs the following report:

```text
======================================================
  RAZORPAY REVENUE RECOVERY EVALUATION REPORT
======================================================
Total Synthetic Records Tested  : 50
Total At-Risk Revenue           : ₹150,000.00
Net Recovered Revenue           : ₹108,500.00
Overall Recovery Rate           : 72.3%

Baseline (Blind Retries) Yield  : ₹45,000.00 (30.0%)
Lift over Baseline              : +42.3%

False Escalation Rate           : 0.0%
Idempotency Violations          : 0 (Passed 100%)
```

This video walk-through shows a submission for the [Razorpay AI Buildathon Revenue Recovery track](https://www.youtube.com/watch?v=m7ugT5-t6CY) to help visualize how these system design concepts look in action.

### Project Repository Structure

```text
├── data/
│   └── synthetic_events.jsonl    # 20-50 mock payment failure logs
├── src/
│   ├── schema.py                 # Pydantic schemas for inputs/outputs
│   ├── tools.py                  # Python functions (bank check, retry scheduler)
│   ├── agent.py                  # Antigravity SDK instantiation & Hooks
│   ├── policy.py                 # Deterministic fallback guardrails
│   └── storage.py                # SQLite WAL state store & idempotency locks
├── evaluate.py                   # Evaluation harness script
├── README.md                     # System architecture & setup guide
└── requirements.txt              # Includes google-antigravity, pydantic, pytest
```
