"""
AI Revenue Recovery Orchestration Engine - Streamlit Web Console
Track 03: AI Revenue Recovery (Razorpay AI Buildathon)

Run with:  python -m streamlit run app.py
"""

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from evaluate import compute_evaluation
from src import charts
from src.agent import RecoveryDiagnosticAgent
from src.outcome_model import ACTION_COST, SUCCESS_PROB, success_probability
from src.policy import CONFIDENCE_THRESHOLD, MAX_RETRY_ATTEMPTS, PolicyGuardrailEngine
from src.schema import ActionType, CustomerTier, FailedTransaction
from src.storage import StateStore
from src.tools import MOCK_BANK_REGISTRY, check_bank_health

st.set_page_config(
    page_title="Revenue Recovery Engine",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Plain-language reference text (used across tabs)
# ---------------------------------------------------------------------------

ACTION_MEANING = {
    "RETRY_IMMEDIATE": "Charge the card again right now.",
    "RETRY_6H": "Schedule another charge attempt in 6 hours.",
    "RETRY_24H": "Schedule another charge attempt in 24 hours.",
    "SEND_WHATSAPP_NUDGE": "Message the customer a 1-click link to pay again.",
    "UPDATE_CARD_LINK": "Send the customer a link to update their card details.",
    "ESCALATE_MANUAL": "Hand the case to a human operations agent.",
    "ABSTAIN": "Do nothing: not safe or not worth trying.",
}

FAILURE_MEANING = {
    "BANK_DOWNTIME": "The customer's bank was offline or overloaded.",
    "INSUFFICIENT_FUNDS": "Not enough money in the account.",
    "EXPIRED_CARD": "The saved card has expired.",
    "AUTHENTICATION_FAILED": "The OTP / 2FA step failed or was abandoned.",
    "NETWORK_TIMEOUT": "The connection dropped mid-payment.",
    "CARD_LIMIT_EXCEEDED": "The card's daily or per-payment limit was hit.",
    "DO_NOT_HONOR": "The bank declined without giving a reason.",
    "INVALID_CVV": "The CVV entered was wrong.",
}

DEFAULT_ERRORS = {
    "BANK_DOWNTIME": "Issuer bank CBS node connection reset by peer (503 Service Unavailable)",
    "INSUFFICIENT_FUNDS": "Declined by issuing bank: Balance insufficient for debit transaction (Code: 51)",
    "EXPIRED_CARD": "Card validation failure: Token validity past expiration date (Code: 54)",
    "AUTHENTICATION_FAILED": "3DS authentication failed: OTP not entered within validity window",
    "NETWORK_TIMEOUT": "Gateway timeout while awaiting issuer response (504)",
    "CARD_LIMIT_EXCEEDED": "Transaction exceeds card daily spend limit (Code: 61)",
    "DO_NOT_HONOR": "Do not honor (Code: 05)",
    "INVALID_CVV": "CVV2 verification failed (Code: N7)",
}

LOCK_STATUS_MEANING = {
    "PENDING": "Locked and being processed (or stuck after a crash).",
    "EXECUTED": "An action ran, but the payment was not recovered.",
    "COMPLETED": "An action ran and the payment was recovered.",
    "REJECTED_MAX_ATTEMPTS": "Refused: too many earlier attempts.",
    "REJECTED_COST": "Refused: the action would cost more than the payment.",
}

# Ready-made scenarios for the single-payment simulator.
PRESETS = {
    "Custom (fill in your own)": None,
    "🏦 Bank outage (SBI is down)": dict(bank="SBI", code="BANK_DOWNTIME", amount=2499.0, retry=0),
    "💳 Expired card": dict(bank="ICICI", code="EXPIRED_CARD", amount=1499.0, retry=0),
    "💸 Not enough balance": dict(bank="HDFC", code="INSUFFICIENT_FUNDS", amount=8999.0, retry=0),
    "🔐 OTP abandoned": dict(bank="AXIS", code="AUTHENTICATION_FAILED", amount=950.0, retry=0),
    "🛑 4th attempt (retry limit)": dict(bank="KOTAK", code="INSUFFICIENT_FUNDS", amount=750.0, retry=3),
    "🪙 ₹1 payment (cost check)": dict(bank="SBI", code="BANK_DOWNTIME", amount=1.0, retry=0),
    "❓ Unrecognised error (low confidence)": dict(bank="HDFC", code="INVALID_CVV", amount=3200.0, retry=0),
}

BANKS = ["SBI", "HDFC", "ICICI", "AXIS", "KOTAK"]
CODES = list(FAILURE_MEANING)

# ---------------------------------------------------------------------------
# Backend objects
# ---------------------------------------------------------------------------

STATE_DB_PATH = Path("data/state.db")
DATASET = Path("data/synthetic_events.jsonl")
state_store = StateStore(db_path=STATE_DB_PATH)
agent = RecoveryDiagnosticAgent()
policy_engine = PolicyGuardrailEngine(state_store=state_store)
LLM_ON = agent.client is not None
PLOT_CONFIG = {"displayModeBar": False}


@st.cache_data(show_spinner="Running the evaluation (this takes a few seconds)…")
def get_evaluation(seeds: int, perturb: float) -> dict:
    return compute_evaluation(seeds=seeds, perturb=perturb)


def load_execution_data() -> pd.DataFrame:
    logs = state_store.get_execution_logs(limit=1000)
    rows = []
    for log in logs:
        res, prop = log["execution_result"], log["diagnosis_proposal"]
        rows.append({
            "Event ID": log["event_id"],
            "Transaction ID": log["transaction_id"],
            "Failure Code": log["failure_code"],
            "Amount (₹)": log["amount"],
            "AI Suggested": prop.get("recommended_action", "N/A"),
            "Confidence": prop.get("confidence_score", 0.0),
            "Final Action": res.get("executed_action", "N/A"),
            "Approved": bool(res.get("approved")),
            "Recovered": bool(res.get("recovery_successful")),
            "Recovered Amount (₹)": res.get("recovered_amount", 0.0),
            "Action Cost (₹)": res.get("execution_cost", 0.0),
            "Guardrail Flags": res.get("guardrail_flags", []),
            "Reason": res.get("reason", ""),
            "Time (UTC)": log["created_at"][:19].replace("T", " "),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Guardrail checklist: turns the engine's flags into a readable step list
# ---------------------------------------------------------------------------

def guardrail_checklist(event: FailedTransaction, proposal, result) -> pd.DataFrame:
    flags = set(result.guardrail_flags)
    rows, stopped = [], False

    def add(check, status, detail):
        rows.append({"Check": check, "Result": status, "What happened": detail})

    if "IDEMPOTENCY_DUPLICATE_BLOCKED" in flags:
        reason = result.audit_log.get("violation", "")
        add("1. No double processing", "⛔ Blocked",
            {"DUPLICATE_EVENT_ID": "This exact event was already handled.",
             "DUPLICATE_ATTEMPT": "This payment attempt was already handled under another event ID.",
             "ALREADY_RECOVERED": "This payment was already recovered.",
             "ATTEMPT_IN_FLIGHT": "An earlier attempt for this payment is still running."}.get(reason, reason))
        stopped = True
    else:
        add("1. No double processing", "✅ Passed", "First time this payment attempt is seen; lock taken.")

    def later(check, blocked_flag, blocked_text, ok_text, changed=False):
        nonlocal stopped
        if stopped:
            add(check, "⏭️ Not reached", "An earlier check already stopped this payment.")
        elif blocked_flag in flags:
            add(check, "🔁 Changed" if changed else "⛔ Blocked", blocked_text)
            stopped = stopped or not changed
        else:
            add(check, "✅ Passed", ok_text)

    later(f"2. At most {MAX_RETRY_ATTEMPTS} earlier attempts", "MAX_ATTEMPTS_EXCEEDED",
          f"Already tried {event.retry_count} times. Trying again risks bank penalties.",
          f"{event.retry_count} earlier attempt(s), under the limit.")
    later("3. Action must cost less than the payment", "COST_SAFETY_ABORT",
          f"Action costs ₹{proposal.action_cost:.2f} but the payment is only ₹{event.amount:,.2f}.",
          f"Action costs ₹{proposal.action_cost:.2f}; payment is ₹{event.amount:,.2f}.")
    later(f"4. AI must be at least {CONFIDENCE_THRESHOLD:.0%} confident", "LOW_CONFIDENCE_FALLBACK",
          f"AI was only {proposal.confidence_score:.0%} confident, so a safe default was used instead.",
          f"AI was {proposal.confidence_score:.0%} confident.", changed=True)
    later("5. No instant retry while bank is down", "BANK_DOWN_OVERRIDE",
          "Instant retry swapped for a 6-hour retry because the bank is down.",
          "Not needed for this decision.", changed=True)
    later("6. Never retry an expired card", "EXPIRED_CARD_OVERRIDE",
          "Retry swapped for a card-update link: retrying an expired card cannot work.",
          "Not needed for this decision.", changed=True)
    return pd.DataFrame(rows)


def run_pipeline(event: FailedTransaction) -> dict:
    bank = check_bank_health(event.issuer_bank)
    proposal = agent.diagnose(event)
    source = agent.last_source
    result = policy_engine.evaluate_and_execute(event, proposal)
    return dict(event=event, bank=bank, proposal=proposal, source=source, result=result)


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown("### 🛡️ Revenue Recovery Engine")
    st.caption("When a payment fails, decide the best way to recover it, and never act unsafely.")

    st.markdown("**Decision maker**")
    if LLM_ON:
        st.success("🧠 Gemini connected. The AI proposes, the guardrails check.", icon="✅")
    else:
        st.info("📏 No API key found, so the rule-based fallback is making decisions. "
                "Set `GEMINI_API_KEY` to use the LLM.", icon="ℹ️")

    st.markdown("**Safety rules (always applied)**")
    st.markdown(
        f"- 🔒 Never act twice on the same payment attempt\n"
        f"- 🛑 Stop after {MAX_RETRY_ATTEMPTS} earlier attempts\n"
        f"- 💰 Action must cost less than the payment\n"
        f"- 🎯 AI must be ≥ {CONFIDENCE_THRESHOLD:.0%} confident, or use a safe default\n"
        f"- 🏦 No instant retry while the bank is down\n"
        f"- 💳 Never retry an expired card"
    )

    st.divider()
    st.markdown("**Database**")
    db_size = STATE_DB_PATH.stat().st_size if STATE_DB_PATH.exists() else 0
    st.caption(f"`{STATE_DB_PATH}` · {db_size / 1024:.1f} KB")
    if st.button("🧹 Clear database", width="stretch",
                 help="Deletes all locks and logs, so every event can be processed again."):
        state_store.clear_database()
        st.session_state.pop("sim", None)
        st.toast("Database cleared.")
        st.rerun()

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------

st.title("🛡️ AI Revenue Recovery Engine")
st.markdown(
    "A payment failed. Should we **retry it**, **message the customer**, or **leave it**? "
    "This engine lets an AI suggest the action, then checks it against fixed safety rules before anything happens."
)
st.caption("New here? Start with **📖 How it works**, then try a payment in **⚡ Try one payment**.")

tab_how, tab_eval, tab_sim, tab_batch, tab_live, tab_banks, tab_audit = st.tabs([
    "📖 How it works",
    "📈 Evaluation",
    "⚡ Try one payment",
    "🚀 Batch run",
    "📊 Live results",
    "🏦 Bank health",
    "🗄️ Audit trail",
])

# ===========================================================================
# TAB: HOW IT WORKS
# ===========================================================================
with tab_how:
    st.subheader("What happens to a failed payment")
    c1, c2, c3 = st.columns(3)
    with c1, st.container(border=True):
        st.markdown("#### 1 · Diagnose")
        st.markdown(
            "The **AI agent** reads the error message and checks whether the customer's bank is healthy. "
            "It suggests one action and says how confident it is.\n\n"
            "*Without an API key, a rule-based version does this step.*"
        )
    with c2, st.container(border=True):
        st.markdown("#### 2 · Check")
        st.markdown(
            "The **guardrails** are plain Python rules with no AI. They can **block** the suggestion "
            "(duplicate, too many attempts, too expensive) or **swap** it for a safer one "
            "(low confidence, bank down, expired card)."
        )
    with c3, st.container(border=True):
        st.markdown("#### 3 · Act & record")
        st.markdown(
            "The approved action is sent: a retry is scheduled, or a WhatsApp message goes out. "
            "Every decision is saved to the **audit log**, and a lock makes sure it never runs twice."
        )

    st.graphviz_chart(
        """
        digraph {
          rankdir=LR; bgcolor="transparent";
          node [shape=box, style="rounded,filled", fillcolor="#eef4fc", color="#9dc8f7", fontname="Helvetica", fontsize=11];
          edge [color="#888888", fontname="Helvetica", fontsize=9];
          E [label="Failed payment\\n(error + bank + amount)"];
          B [label="Bank health\\ncheck"];
          A [label="AI agent\\nsuggests action"];
          G [label="Guardrails\\n(6 fixed rules)", fillcolor="#fff4e0", color="#f2a600"];
          X [label="Do it\\n(retry / message)"];
          N [label="Do nothing\\n(blocked)", fillcolor="#fdecec", color="#ec4647"];
          L [label="Audit log\\n+ lock", shape=cylinder];
          E -> B -> A -> G;
          G -> X [label="approved / swapped"];
          G -> N [label="blocked"];
          X -> L; N -> L;
        }
        """,
        width="stretch",
    )

    st.subheader("Reference")
    r1, r2 = st.columns(2)
    with r1:
        with st.expander("🎬 What each action means and costs", expanded=True):
            st.dataframe(
                pd.DataFrame([
                    {"Action": a, "What it does": ACTION_MEANING[a], "Cost (₹, assumed)": ACTION_COST[ActionType(a)]}
                    for a in ACTION_MEANING
                ]),
                hide_index=True, width="stretch",
                column_config={"Cost (₹, assumed)": st.column_config.NumberColumn(format="₹%.2f")},
            )
        with st.expander("❗ What each failure type means"):
            st.dataframe(
                pd.DataFrame([{"Failure code": k, "Meaning": v} for k, v in FAILURE_MEANING.items()]),
                hide_index=True, width="stretch",
            )
    with r2:
        with st.expander("🧪 What's real and what's simulated", expanded=True):
            st.markdown(
                "| Part | Status |\n|---|---|\n"
                "| Guardrail rules, locks, audit log | ✅ Real code, really runs |\n"
                "| AI diagnosis | ✅ Real Gemini call *if* an API key is set; otherwise rules |\n"
                "| Bank health data | 🟡 Fixed mock values (SBI is always down) |\n"
                "| Retries and WhatsApp messages | 🟡 Mocked, nothing is actually sent |\n"
                "| Whether a recovery succeeds | 🟡 Drawn from an **assumption table**, not real data |\n"
                "| The 26 test payments | 🟡 Hand-written synthetic data |\n"
            )
        with st.expander("📚 Glossary"):
            st.markdown(
                "- **Idempotency / lock**: a record that stops the same payment attempt from being acted on twice.\n"
                "- **Retry count**: how many times this payment has already been tried.\n"
                "- **Confidence**: how sure the AI says it is (0–100%).\n"
                "- **Baseline**: a simple strategy to compare against. If the engine can't beat it, it isn't adding value.\n"
                "- **Net recovered**: money recovered minus the cost of the actions taken.\n"
                "- **95% range**: across many simulated runs, 95% of results fell inside this range.\n"
                "- **Lift**: the engine's result minus a baseline's result, on the same simulated luck."
            )

    with st.expander("📋 The assumption table: chance each action recovers each failure type"):
        st.caption(
            "These are **hand-set guesses**, not measurements (see `src/outcome_model.py`). "
            "Every strategy is scored with this same table. Longer bar = more likely to work."
        )
        table = pd.DataFrame({code: {a.value: p for a, p in row.items()} for code, row in SUCCESS_PROB.items()}).T
        table = table[[c for c in ACTION_MEANING if c in table.columns]]
        st.dataframe(
            table, width="stretch",
            column_config={c: st.column_config.ProgressColumn(c, format="percent", min_value=0, max_value=1)
                           for c in table.columns},
        )
        st.caption(
            "Adjustments: instant retries are multiplied by 0.1 while the bank is DOWN (0.6 if DEGRADED). "
            "Each earlier failed attempt multiplies the chance by 0.85."
        )

# ===========================================================================
# TAB: EVALUATION
# ===========================================================================
with tab_eval:
    st.subheader("Does the engine actually beat simple strategies?")
    st.markdown(
        "We run all 25 test payments through three strategies and simulate the outcome **many times**. "
        "Every strategy gets the **same luck** in each run, so differences come only from the decisions."
    )

    ctl1, ctl2, _ = st.columns([1, 1, 1])
    with ctl1:
        seeds = st.select_slider("Number of simulated runs", options=[200, 500, 1000, 2000], value=1000,
                                 help="More runs = smoother results, slower.")
    with ctl2:
        perturb = st.select_slider(
            "Doubt in the assumptions", options=[0.0, 0.05, 0.10, 0.15, 0.20, 0.30], value=0.0,
            format_func=lambda v: "None" if v == 0 else f"±{v:.2f}",
            help="Each run randomly shifts every success chance by up to this much. "
                 "If the conclusion survives, it doesn't depend on exact guesses.",
        )

    ev = get_evaluation(seeds, perturb)
    res, at_risk = ev["results"], ev["at_risk"]
    rate = {n: 100 * np.mean(res[n]["recovered"]) / at_risk for n in charts.STRATEGY_ORDER}
    win = {b: 100 * np.mean(np.array(ev["lifts"][b]) > 0) for b in ev["lifts"]}
    lo24, hi24 = np.percentile(ev["lifts"]["fixed_24h"], [2.5, 97.5])

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("At-risk revenue", f"₹{at_risk:,.0f}", f"{ev['n_unique']} payments", delta_color="off")
    m2.metric("AI engine recovers", f"{rate['ai_engine']:.1f}%",
              f"{rate['ai_engine'] - rate['fixed_24h']:+.1f} pts vs retry-after-24h")
    m3.metric("Retry after 24h", f"{rate['fixed_24h']:.1f}%", "simple baseline", delta_color="off")
    m4.metric("Blind retry (now)", f"{rate['blind_retry']:.1f}%", "naive baseline", delta_color="off")

    verdict = (
        f"Under these assumptions the engine recovers **{rate['ai_engine']:.0f}%** of at-risk money, "
        f"against **{rate['fixed_24h']:.0f}%** for *retry after 24h* and **{rate['blind_retry']:.0f}%** for *blind retry*. "
        f"It beats blind retry in **{win['blind_retry']:.0f}%** of runs and retry-after-24h in **{win['fixed_24h']:.0f}%**."
    )
    if lo24 < 0 < hi24:
        st.warning(
            verdict + f"\n\n**The lead over retry-after-24h is not certain:** in {100 - win['fixed_24h']:.0f}% "
            "of runs the simple rule did as well or better.", icon="⚖️"
        )
    else:
        st.success(verdict, icon="✅")

    with st.container(border=True):
        st.markdown("##### Net recovered revenue per strategy")
        st.caption("Dot = average across runs. Line = the range 95% of runs fell into. Further right is better; "
                   "overlapping lines mean the strategies are hard to tell apart.")
        st.plotly_chart(charts.strategy_ranges(ev), width="stretch", config=PLOT_CONFIG)

    with st.container(border=True):
        st.markdown("##### How much better is the engine, run by run?")
        st.caption("Each bar counts runs. **Blue (right of the line)** = engine recovered more. "
                   "**Red (left)** = the baseline recovered more.")
        st.plotly_chart(charts.lift_histograms(ev), width="stretch", config=PLOT_CONFIG)

    g1, g2 = st.columns([3, 2])
    with g1, st.container(border=True):
        st.markdown("##### Where does the engine win or lose?")
        st.caption("Expected share of money recovered, by failure type. Longer = better. "
                   "Failure types are ordered by how much money is at risk (most at the top).")
        st.plotly_chart(charts.recovery_by_code(ev), width="stretch", config=PLOT_CONFIG)
    with g2, st.container(border=True):
        st.markdown("##### Where the money is")
        biggest = max(ev["events"], key=lambda r: r["amount"])
        st.caption(f"One payment ({biggest['event_id']}, ₹{biggest['amount']:,.0f}) is "
                   f"{100 * biggest['amount'] / at_risk:.0f}% of all at-risk money, so results swing a lot on it.")
        st.plotly_chart(charts.at_risk_by_code(ev), width="stretch", config=PLOT_CONFIG)

    with st.container(border=True):
        st.markdown("##### What the engine decided for each failure type")
        st.caption("Number of payments. Read across a row to see which actions the engine chose for that failure type.")
        st.plotly_chart(charts.decision_matrix(ev["events"]), width="stretch", config=PLOT_CONFIG)

    st.markdown("##### Safety checks")
    s1, s2, s3 = st.columns(3)
    with s1, st.container(border=True):
        ok = ev["dup_executed"] == 0
        st.markdown(f"{'✅ **Pass**' if ok else '❌ **Fail**'} · Repeated event blocked")
        st.caption(f"The dataset contains a repeated event. {ev['dup_blocked']} blocked, {ev['dup_executed']} executed.")
    with s2, st.container(border=True):
        ok = ev["replay_executed"] == 0
        st.markdown(f"{'✅ **Pass**' if ok else '❌ **Fail**'} · Full replay did nothing")
        st.caption(f"All {ev['n_rows']} events sent a second time: {ev['replay_executed']} ran again.")
    with s3, st.container(border=True):
        ok = ev["same_tx_blocked"]
        st.markdown(f"{'✅ **Pass**' if ok else '❌ **Fail**'} · Same payment, new event ID blocked")
        st.caption("A redelivered failure with a different event ID must not trigger a second action.")

    with st.expander("🔢 Table view: every payment, every strategy"):
        df_ev = pd.DataFrame(ev["events"])
        st.dataframe(
            df_ev[["event_id", "failure_code", "issuer_bank", "bank_status", "amount", "retry_count", "decided_by",
                   "ai_engine_action", "ai_engine_p", "fixed_24h_p", "blind_retry_p"]],
            hide_index=True, width="stretch",
            column_config={
                "amount": st.column_config.NumberColumn("Amount", format="₹%.0f"),
                "ai_engine_action": "Engine action",
                "ai_engine_p": st.column_config.ProgressColumn("Engine chance", format="percent", min_value=0, max_value=1),
                "fixed_24h_p": st.column_config.ProgressColumn("24h retry chance", format="percent", min_value=0, max_value=1),
                "blind_retry_p": st.column_config.ProgressColumn("Blind retry chance", format="percent", min_value=0, max_value=1),
            },
        )
        summary = pd.DataFrame([{
            "Strategy": charts.STRATEGY_LABELS[n],
            "Recovery rate": f"{rate[n]:.1f}%",
            "Avg net recovered": f"₹{np.mean(res[n]['net']):,.0f}",
            "95% range": f"₹{np.percentile(res[n]['net'], 2.5):,.0f} – ₹{np.percentile(res[n]['net'], 97.5):,.0f}",
            "Avg action cost": f"₹{np.mean(res[n]['cost']):,.2f}",
        } for n in charts.STRATEGY_ORDER])
        st.dataframe(summary, hide_index=True, width="stretch")

    src = ", ".join(f"{k}: {v}" for k, v in ev["sources"].items())
    st.caption(f"Decisions made by → {src}. Success chances come from the assumption table "
               "(see 📖 How it works), not real payment data. Same numbers as `python evaluate.py`.")

# ===========================================================================
# TAB: TRY ONE PAYMENT
# ===========================================================================

def apply_preset():
    p = PRESETS[st.session_state["preset"]]
    if p:
        st.session_state.update(
            f_bank=p["bank"], f_code=p["code"], f_amount=p["amount"], f_retry=p["retry"],
            f_error=DEFAULT_ERRORS[p["code"]],
        )


st.session_state.setdefault("f_bank", "SBI")
st.session_state.setdefault("f_code", "BANK_DOWNTIME")
st.session_state.setdefault("f_amount", 2499.0)
st.session_state.setdefault("f_retry", 0)
st.session_state.setdefault("f_error", DEFAULT_ERRORS["BANK_DOWNTIME"])

with tab_sim:
    st.subheader("Follow one failed payment through the engine")
    st.markdown("Pick a scenario (or fill in your own) and run it. Each step below explains what happened and why.")

    left, right = st.columns([2, 3], gap="large")
    with left:
        st.selectbox("Start from a scenario", list(PRESETS), key="preset", on_change=apply_preset)
        with st.form("sim_form", border=True):
            a, b = st.columns(2)
            a.selectbox("Customer's bank", BANKS, key="f_bank")
            b.selectbox("Failure code", CODES, key="f_code",
                        help="\n".join(f"- **{k}**: {v}" for k, v in FAILURE_MEANING.items()))
            a.number_input("Amount (₹)", min_value=1.0, max_value=500000.0, step=100.0, key="f_amount")
            b.number_input("Earlier attempts", min_value=0, max_value=10, step=1, key="f_retry",
                           help=f"How many times this payment was already retried. "
                                f"{MAX_RETRY_ATTEMPTS} or more is blocked.")
            st.selectbox("Customer tier", [t.value for t in CustomerTier], key="f_tier")
            st.text_area("Raw error message from the bank", key="f_error", height=80)
            submitted = st.form_submit_button("⚡ Run this payment", type="primary", width="stretch")

        if submitted:
            uid = uuid.uuid4().hex[:8]
            event = FailedTransaction(
                event_id=f"evt_sim_{uid}", transaction_id=f"pay_sim_{uid}", customer_id="cust_sim",
                customer_tier=CustomerTier(st.session_state["f_tier"]),
                amount=float(st.session_state["f_amount"]), failure_code=st.session_state["f_code"],
                raw_error_message=st.session_state["f_error"], issuer_bank=st.session_state["f_bank"],
                retry_count=int(st.session_state["f_retry"]), timestamp=datetime.now(timezone.utc).isoformat(),
            )
            st.session_state["sim"] = run_pipeline(event)
            st.session_state["sim_note"] = None

        if "sim" in st.session_state:
            st.markdown("**Test the duplicate protection**")
            last = st.session_state["sim"]["event"]
            if st.button("🔁 Send the same event again", width="stretch",
                         help="Same event ID: as if the gateway delivered the webhook twice."):
                st.session_state["sim"] = run_pipeline(last)
                st.session_state["sim_note"] = "Replayed the **same event**. The lock should block it."
            if st.button("🔁 Same payment, new event ID", width="stretch",
                         help="Same payment and attempt number, different event ID."):
                st.session_state["sim"] = run_pipeline(
                    last.model_copy(update={"event_id": f"evt_sim_{uuid.uuid4().hex[:8]}"}))
                st.session_state["sim_note"] = "Sent the **same payment under a new event ID**. It should still be blocked."

    with right:
        sim = st.session_state.get("sim")
        if not sim:
            st.info("👈 Choose a scenario and press **Run this payment**. The step-by-step trace appears here.")
        else:
            event, bank, proposal, result = sim["event"], sim["bank"], sim["proposal"], sim["result"]
            if st.session_state.get("sim_note"):
                st.info(st.session_state["sim_note"], icon="🔁")

            # ---- Step 1
            with st.container(border=True):
                status = bank["status"]
                icon = {"HEALTHY": "✅", "DEGRADED": "⚠️", "DOWN": "⛔"}.get(status, "❔")
                st.markdown(f"**Step 1 · Check the bank** → {icon} {event.issuer_bank} is **{status}**")
                st.caption(
                    f"Latency {bank['avg_latency_ms']} ms · uptime {bank['uptime_pct']}%"
                    + (f" · incident: {bank['active_incident']}" if bank.get("active_incident") else "")
                    + ". " + {"DOWN": "An instant retry would almost certainly fail right now.",
                              "DEGRADED": "Instant retries are less likely to work right now.",
                              "HEALTHY": "The bank isn't the problem, so look at the error itself."}.get(status, "")
                )

            # ---- Step 2
            with st.container(border=True):
                who = "🧠 Gemini" if sim["source"] == "llm" else "📏 Rule-based fallback"
                st.markdown(f"**Step 2 · Diagnose** ({who}) → suggests `{proposal.recommended_action.value}`")
                st.markdown(f"*{ACTION_MEANING[proposal.recommended_action.value]}*")
                st.markdown(f"**Likely cause:** {proposal.root_cause}")
                st.markdown(f"**Why this action:** {proposal.reasoning}")
                conf = proposal.confidence_score
                st.progress(conf, text=f"Confidence {conf:.0%} (needs {CONFIDENCE_THRESHOLD:.0%} to be used as-is)")

            # ---- Step 3
            with st.container(border=True):
                st.markdown("**Step 3 · Guardrails** check the suggestion")
                for _, row in guardrail_checklist(event, proposal, result).iterrows():
                    st.markdown(f"{row['Result']} · **{row['Check']}**  \n"
                                f"<span style='opacity:0.75'>{row['What happened']}</span>",
                                unsafe_allow_html=True)

            # ---- Step 4
            with st.container(border=True):
                final = result.executed_action.value
                changed = final != proposal.recommended_action.value
                st.markdown(
                    f"**Step 4 · Final decision** → `{final}`"
                    + (" *(changed by the guardrails)*" if changed else "")
                )
                st.markdown(f"*{ACTION_MEANING[final]}*")
                p = success_probability(result.executed_action, event.failure_code, bank["status"], event.retry_count)
                blocked = "IDEMPOTENCY_DUPLICATE_BLOCKED" in result.guardrail_flags
                if blocked:
                    st.warning("Nothing was done. This payment attempt was already handled.", icon="🔒")
                elif final == "ABSTAIN":
                    st.warning(f"No action taken. {result.reason}", icon="✋")
                elif result.recovery_successful:
                    st.success(f"Simulated outcome: **recovered ₹{result.recovered_amount:,.2f}** "
                               f"(this action had a {p:.0%} chance).", icon="✅")
                else:
                    st.error(f"Simulated outcome: **not recovered** (this action had a {p:.0%} chance).", icon="❌")

                if not blocked:
                    probs = {a.value: success_probability(a, event.failure_code, bank["status"], event.retry_count)
                             for a in ActionType if a != ActionType.ABSTAIN}
                    st.caption("How the alternatives compare for this payment (from the assumption table):")
                    st.plotly_chart(charts.action_probabilities(probs, final), width="stretch", config=PLOT_CONFIG)

            with st.expander("📦 Full audit record (JSON)"):
                st.json(result.model_dump(mode="json"))

# ===========================================================================
# TAB: BATCH RUN
# ===========================================================================
with tab_batch:
    st.subheader("Run all test payments through the engine")
    st.markdown(
        "This sends every event in `data/synthetic_events.jsonl` through the real pipeline and **saves** the "
        "results to the database, which feeds **📊 Live results** and **🗄️ Audit trail**. "
        "Events already in the database are **blocked by the lock**: that's the duplicate protection working."
    )
    b1, b2 = st.columns([1, 2], gap="large")
    with b1:
        fresh = st.checkbox("Clear the database first", value=True,
                            help="Untick to see every event get blocked as a duplicate.")
        if st.button("▶️ Run all events", type="primary", width="stretch"):
            if fresh:
                state_store.clear_database()
            events = [FailedTransaction(**json.loads(l)) for l in open(DATASET, encoding="utf-8") if l.strip()]
            bar = st.progress(0.0)
            counts = {"executed": 0, "blocked": 0, "recovered": 0}
            for i, e in enumerate(events):
                r = run_pipeline(e)["result"]
                if "IDEMPOTENCY_DUPLICATE_BLOCKED" in r.guardrail_flags:
                    counts["blocked"] += 1
                else:
                    counts["executed"] += 1
                    counts["recovered"] += int(r.recovery_successful)
                bar.progress((i + 1) / len(events), text=f"{i + 1}/{len(events)} · {e.event_id}")
            st.session_state["batch_summary"] = counts | {"total": len(events)}
            st.rerun()

        if "batch_summary" in st.session_state:
            s = st.session_state["batch_summary"]
            st.success(
                f"Done. {s['total']} events: **{s['executed']} processed**, **{s['blocked']} blocked as duplicates**, "
                f"{s['recovered']} recovered in this simulated run.", icon="✅"
            )
            st.caption("This is **one** random outcome. The 📈 Evaluation tab averages over many runs.")
    with b2:
        df_ds = pd.DataFrame([json.loads(l) for l in open(DATASET, encoding="utf-8") if l.strip()])
        dup = df_ds["event_id"].duplicated(keep=False)
        st.markdown(f"**Dataset:** {len(df_ds)} events · {dup.sum() // 2} repeated event (to test duplicates)")
        st.dataframe(
            df_ds[["event_id", "issuer_bank", "failure_code", "amount", "retry_count"]].assign(
                note=np.where(dup, "🔁 repeated", "")),
            hide_index=True, width="stretch", height=320,
            column_config={"amount": st.column_config.NumberColumn("amount", format="₹%.0f")},
        )

# ===========================================================================
# TAB: LIVE RESULTS (from the database)
# ===========================================================================
with tab_live:
    st.subheader("What the engine has done so far")
    st.caption("Everything processed and saved in the database: batch runs plus single payments you tried.")
    df = load_execution_data()
    if df.empty:
        st.info("Nothing here yet. Go to **🚀 Batch run** and press **Run all events**.", icon="💡")
    else:
        total = df["Amount (₹)"].sum()
        recovered = df["Recovered Amount (₹)"].sum()
        changed = (df["AI Suggested"] != df["Final Action"]).sum()
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Payments processed", len(df))
        k2.metric("Recovered", f"₹{recovered:,.0f}", f"{100 * recovered / total:.1f}% of ₹{total:,.0f}", delta_color="off")
        k3.metric("Total action cost", f"₹{df['Action Cost (₹)'].sum():,.2f}")
        k4.metric("Guardrails changed the AI", f"{changed} times", f"of {len(df)} decisions", delta_color="off")
        st.caption("These come from **one** random draw per payment, so they differ from the averages in 📈 Evaluation.")

        l1, l2 = st.columns([3, 2])
        with l1, st.container(border=True):
            st.markdown("##### Recovered vs not recovered, by failure type")
            st.plotly_chart(charts.outcomes_by_code(df), width="stretch", config=PLOT_CONFIG)
        with l2, st.container(border=True):
            st.markdown("##### Actions taken")
            vc = df["Final Action"].value_counts()
            st.plotly_chart(charts.count_bars(list(vc.index), list(vc.values), "Payments"), width="stretch", config=PLOT_CONFIG)

        with st.container(border=True):
            st.markdown("##### When the guardrails stepped in")
            st.caption("Payments where the final action differs from what the AI suggested, or that were refused.")
            mask = (df["AI Suggested"] != df["Final Action"]) | (~df["Approved"])
            if mask.any():
                st.dataframe(df.loc[mask, ["Event ID", "Failure Code", "AI Suggested", "Final Action", "Reason"]],
                             hide_index=True, width="stretch")
            else:
                st.caption("None. Every AI suggestion passed unchanged.")

        with st.expander("📋 All decisions"):
            st.dataframe(
                df.drop(columns=["Guardrail Flags"]), hide_index=True, width="stretch",
                column_config={
                    "Amount (₹)": st.column_config.NumberColumn(format="₹%.0f"),
                    "Recovered Amount (₹)": st.column_config.NumberColumn(format="₹%.0f"),
                    "Confidence": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1),
                },
            )

# ===========================================================================
# TAB: BANK HEALTH
# ===========================================================================
with tab_banks:
    st.subheader("Issuer bank health")
    st.markdown(
        "Before deciding, the engine checks the customer's bank. **If it's down, retrying right now is pointless.** "
        "The guardrails swap an instant retry for a 6-hour one, and the outcome model makes instant retries much "
        "less likely to work."
    )
    st.caption("🟡 These values are a fixed mock (`MOCK_BANK_REGISTRY` in `src/tools.py`), not live data.")
    h1, h2 = st.columns([3, 2], gap="large")
    with h1, st.container(border=True):
        st.markdown("##### Average latency (slower = more trouble)")
        st.plotly_chart(charts.bank_latency(MOCK_BANK_REGISTRY), width="stretch", config=PLOT_CONFIG)
    with h2:
        st.dataframe(
            pd.DataFrame([
                {"Bank": b, "Status": d["status"], "Uptime": d["uptime_pct"] / 100,
                 "Back in (min)": d["estimated_recovery_minutes"], "Incident": d["active_incident"] or "-"}
                for b, d in MOCK_BANK_REGISTRY.items()
            ]),
            hide_index=True, width="stretch",
            column_config={"Uptime": st.column_config.NumberColumn(format="percent")},
        )

# ===========================================================================
# TAB: AUDIT TRAIL
# ===========================================================================
with tab_audit:
    st.subheader("Locks and audit log")
    st.markdown(
        "Every payment attempt takes a **lock** before anything runs. A second request for the same event, or the "
        "same payment at the same attempt number, finds the lock and is refused. That's what prevents double charges."
    )
    locks = state_store.get_all_locks()
    if not locks:
        st.info("No locks yet. Run some payments first.", icon="🔒")
    else:
        df_locks = pd.DataFrame(locks)
        a1, a2 = st.columns([2, 3], gap="large")
        with a1:
            vc = df_locks["status"].value_counts()
            st.dataframe(
                pd.DataFrame({"Status": vc.index, "Count": vc.values,
                              "Meaning": [LOCK_STATUS_MEANING.get(s, "") for s in vc.index]}),
                hide_index=True, width="stretch",
            )
        with a2:
            st.dataframe(df_locks, hide_index=True, width="stretch", height=320)

    df = load_execution_data()
    if not df.empty:
        with st.expander("📜 Audit log: every decision with its reason"):
            st.dataframe(df[["Time (UTC)", "Event ID", "Failure Code", "AI Suggested", "Final Action", "Reason"]],
                         hide_index=True, width="stretch")
