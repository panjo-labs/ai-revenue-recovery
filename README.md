# AI Revenue Recovery Orchestration Engine

Built for **Track 03 — AI Revenue Recovery (Razorpay AI Buildathon)**.

An AI-driven, deterministic payment recovery orchestration engine that replaces blind retry schedules with intelligent, bank-aware recovery actions and deterministic safety guardrails.

---

## 🌐 Live Demonstration

🚀 **Deployed Web Console:** [https://ai-revenue-recovery-exme64hrcucrqtgxdxhnv4.streamlit.app/](https://ai-revenue-recovery-exme64hrcucrqtgxdxhnv4.streamlit.app/)

### Instructions:
1. Open the **Live Web Console** link above to access the operator dashboard.
2. Navigate to **Batch Dataset Runner** to trigger 1-click evaluation over the 26 synthetic transaction events.
3. Use the **Single Event Simulator** to test custom failures and observe real-time multi-agent reasoning traces.
4. Inspect the **Executive Dashboard** and **Bank Telemetry Health** tabs to analyze recovery lift and bank node statuses.

---

## 🏗️ Architecture

```mermaid
flowchart TD
    E[Failed Transaction Event] --> O[FastAPI / Evaluation Orchestrator]
    
    subgraph "Agentic Diagnostic Layer (LLM)"
    O -->|Unstructured Error Logs + Bank Telemetry| A[Recovery Diagnostic Agent]
    A -->|Typed DiagnosisProposal| O
    end
    
    subgraph "Deterministic Policy Guardrails (Strict Non-LLM)"
    O --> P[Policy Guardrail Engine]
    P -->|Primary Key Lock Check| S[(SQLite WAL State Store)]
    P -->|Max Attempts Check <= 3| P
    P -->|Confidence Check >= 0.85| P
    P -->|Cost Safety Check| P
    end
    
    P -->|Approved Recovery Action| X[Executor / Dispatcher]
    X -->|Update Status| S
    X -->|Output| R[ExecutionResult]
```

---

## 📁 Repository Structure

```text
├── data/
│   └── synthetic_events.jsonl    # 26 realistic payment failure test events
├── src/
│   ├── __init__.py
│   ├── schema.py                 # Pydantic models (FailedTransaction, DiagnosisProposal, ExecutionResult)
│   ├── tools.py                  # Mock tools (check_bank_health, schedule_payment_retry, customer nudges)
│   ├── agent.py                  # AI Diagnostic Agent (Google GenAI / Antigravity Agent integration)
│   ├── policy.py                 # Deterministic Policy Guardrail Engine
│   └── storage.py                # SQLite WAL State Store with atomic idempotency locks
├── tests/
│   └── test_recovery.py          # Unit test suite
├── evaluate.py                   # Evaluation harness and metrics reporter
├── requirements.txt              # Project dependencies
└── README.md                     # Documentation
```

---

## 🚀 Quickstart & Usage

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Evaluation Benchmark
```bash
# Run against persistent database (skips already processed records on subsequent runs)
python evaluate.py

# Or reset database to run fresh benchmark from scratch
python evaluate.py --reset
```

### 3. Launch Streamlit Web Console
```bash
python -m streamlit run app.py
```

### 4. Run Unit Tests
```bash
python -m unittest tests/test_recovery.py
```

---

## 🛡️ Safety Invariants & Guardrails

1. **At-Most-Once Execution:** Atomic SQLite WAL primary key locks prevent duplicate charges or retry races.
2. **Max Attempts Guardrail:** Transactions with $\ge 3$ prior retries are automatically aborted to avoid bank spam fees.
3. **Confidence Threshold:** LLM proposals with confidence $< 0.85$ fallback to safe `RETRY_24H` or `ABSTAIN`.
4. **Economic Safety:** Actions where intervention cost exceeds transaction value are aborted immediately.
5. **Full Auditability:** Every decision records prompt input, telemetry, LLM proposal, and deterministic verdict.
