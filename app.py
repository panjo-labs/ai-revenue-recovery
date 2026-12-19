"""
AI Revenue Recovery Orchestration Engine - Streamlit Web Console
Track 03: AI Revenue Recovery (Razorpay AI Buildathon)

Run with:  python -m streamlit run app.py
Theme: .streamlit/config.toml · custom blocks: src/ui.py · charts: src/charts.py
"""

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from evaluate import DATASET as CURATED_DATASET, LARGE_DATASET, compute_evaluation, describe_breakeven
from src import charts, ui
from src.agent import RecoveryDiagnosticAgent
from src.charts import action_label, fail_label
from src.outcome_model import ACTION_COST, SUCCESS_PROB, success_probability
from src.policy import CONFIDENCE_THRESHOLD, MAX_RETRY_ATTEMPTS, PolicyGuardrailEngine
from src.schema import ActionType, CustomerTier, FailedTransaction
from src.storage import StateStore
from src.tools import MOCK_BANK_REGISTRY, check_bank_health

st.set_page_config(
    page_title="Revenue Recovery Engine",
    page_icon=":material/shield:",
    layout="wide",
    initial_sidebar_state="expanded",
)
ui.inject_css()

# ---------------------------------------------------------------------------
# Plain-language reference text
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
    "EXPIRED": "Abandoned for over 15 minutes (likely a crash), so it no longer blocks the payment.",
}

PRESETS = {
    "Custom": None,
    "Bank outage (SBI is down)": dict(bank="SBI", code="BANK_DOWNTIME", amount=2499.0, retry=0),
    "Expired card": dict(bank="ICICI", code="EXPIRED_CARD", amount=1499.0, retry=0),
    "Not enough balance": dict(bank="HDFC", code="INSUFFICIENT_FUNDS", amount=8999.0, retry=0),
    "OTP abandoned": dict(bank="AXIS", code="AUTHENTICATION_FAILED", amount=950.0, retry=0),
    "4th attempt (retry limit)": dict(bank="KOTAK", code="INSUFFICIENT_FUNDS", amount=750.0, retry=3),
    "₹1 payment (cost check)": dict(bank="SBI", code="BANK_DOWNTIME", amount=1.0, retry=0),
    "Unrecognised error (low confidence)": dict(bank="HDFC", code="INVALID_CVV", amount=3200.0, retry=0),
}

BANKS = ["SBI", "HDFC", "ICICI", "AXIS", "KOTAK"]
CODES = list(FAILURE_MEANING)
PLOT_CONFIG = {"displayModeBar": False}
BLOCKED = "IDEMPOTENCY_DUPLICATE_BLOCKED"

# ---------------------------------------------------------------------------
# Backend
# ---------------------------------------------------------------------------

STATE_DB_PATH = Path("data/state.db")
DATASET = Path("data/synthetic_events.jsonl")
state_store = StateStore(db_path=STATE_DB_PATH)
agent = RecoveryDiagnosticAgent()
policy_engine = PolicyGuardrailEngine(state_store=state_store)
LLM_ON = agent.client is not None


@st.cache_data(show_spinner="Running the evaluation…")
def get_evaluation(seeds: int, perturb: float, dataset: str) -> dict:
    return compute_evaluation(seeds=seeds, perturb=perturb, dataset=Path(dataset))


LLM_REPORT = Path("reports/llm_comparison.json")
DATASETS = {
    "Generated · 500 payments": LARGE_DATASET.as_posix(),
    "Curated · 26 payments": CURATED_DATASET.as_posix(),
}


def load_execution_data() -> pd.DataFrame:
    rows = []
    for log in state_store.get_execution_logs(limit=1000):
        res, prop = log["execution_result"], log["diagnosis_proposal"]
        rows.append({
            "Event ID": log["event_id"],
            "Transaction ID": log["transaction_id"],
            "Failure": fail_label(log["failure_code"]),
            "Failure Code": log["failure_code"],
            "Amount (₹)": log["amount"],
            "AI suggested": action_label(prop.get("recommended_action", "")),
            "Confidence": prop.get("confidence_score", 0.0),
            "Final action": action_label(res.get("executed_action", "")),
            "Approved": bool(res.get("approved")),
            "Recovered": bool(res.get("recovery_successful")),
            "Recovered Amount (₹)": res.get("recovered_amount", 0.0),
            "Action Cost (₹)": res.get("execution_cost", 0.0),
            "Reason": res.get("reason", ""),
            "Time (UTC)": log["created_at"][:19].replace("T", " "),
        })
    return pd.DataFrame(rows)


def guardrail_rows(event: FailedTransaction, proposal, result) -> list:
    """Turn the engine's flags into (kind, check, explanation) rows for ui.checklist."""
    flags = set(result.guardrail_flags)
    rows, stopped = [], False

    if BLOCKED in flags:
        reason = result.audit_log.get("violation", "")
        rows.append(("block", "No double processing", {
            "DUPLICATE_EVENT_ID": "This exact event was already handled.",
            "DUPLICATE_ATTEMPT": "This payment attempt was already handled under another event ID.",
            "ALREADY_RECOVERED": "This payment was already recovered.",
            "ATTEMPT_IN_FLIGHT": "An earlier attempt for this payment is still running.",
        }.get(reason, reason)))
        stopped = True
    else:
        rows.append(("ok", "No double processing", "First time this payment attempt is seen. Lock taken."))

    def later(check, flag, hit_text, ok_text, swaps=False):
        nonlocal stopped
        if stopped:
            rows.append(("skip", check, "An earlier check already stopped this payment."))
        elif flag in flags:
            rows.append(("swap" if swaps else "block", check, hit_text))
            stopped = stopped or not swaps
        else:
            rows.append(("ok", check, ok_text))

    later(f"At most {MAX_RETRY_ATTEMPTS} earlier attempts", "MAX_ATTEMPTS_EXCEEDED",
          f"Already tried {event.retry_count} times. Trying again risks bank penalties.",
          f"{event.retry_count} earlier attempt(s), under the limit.")
    later("Action costs less than the payment", "COST_SAFETY_ABORT",
          f"Action costs ₹{proposal.action_cost:.2f} but the payment is only ₹{event.amount:,.2f}.",
          f"Action costs ₹{proposal.action_cost:.2f}; payment is ₹{event.amount:,.2f}.")
    later(f"AI at least {CONFIDENCE_THRESHOLD:.0%} confident", "LOW_CONFIDENCE_FALLBACK",
          f"AI was only {proposal.confidence_score:.0%} confident, so a safe default was used.",
          f"AI was {proposal.confidence_score:.0%} confident.", swaps=True)
    later("No instant retry while bank is down", "BANK_DOWN_OVERRIDE",
          "Instant retry swapped for a 6-hour retry because the bank is down.",
          "Not needed for this decision.", swaps=True)
    later("Never retry an expired card", "EXPIRED_CARD_OVERRIDE",
          "Retry swapped for a card-update link. Retrying an expired card cannot work.",
          "Not needed for this decision.", swaps=True)
    return rows


def run_pipeline(event: FailedTransaction) -> dict:
    bank = check_bank_health(event.issuer_bank)
    proposal = agent.diagnose(event)
    source = agent.last_source
    result = policy_engine.evaluate_and_execute(event, proposal)
    return dict(event=event, bank=bank, proposal=proposal, source=source, result=result)


def chart_card(title: str, caption: str, fig) -> None:
    with st.container(border=True):
        st.markdown(f"**{title}**")
        st.caption(caption)
        st.plotly_chart(fig, width="stretch", config=PLOT_CONFIG)


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown("### :material/shield: Revenue Recovery")
    st.caption("Recover failed payments with the right action, and never act unsafely.")

    st.markdown("**Decision maker**")
    if LLM_ON:
        st.badge("Gemini 2.5 Flash", icon=":material/neurology:", color="green")
        st.caption("The AI proposes; the guardrails check.")
    else:
        st.badge("Rule-based fallback", icon=":material/rule:", color="orange")
        st.caption("No `GEMINI_API_KEY` found, so fixed rules make the suggestions.")

    st.markdown("**Guardrails (always on)**")
    st.markdown(
        f"1. Never act twice on one payment attempt\n"
        f"2. Stop after {MAX_RETRY_ATTEMPTS} earlier attempts\n"
        f"3. Action must cost less than the payment\n"
        f"4. AI ≥ {CONFIDENCE_THRESHOLD:.0%} confident, else safe default\n"
        f"5. No instant retry while bank is down\n"
        f"6. Never retry an expired card"
    )

    st.divider()
    db_size = STATE_DB_PATH.stat().st_size if STATE_DB_PATH.exists() else 0
    st.caption(f"Database · `{STATE_DB_PATH.as_posix()}` · {db_size / 1024:.0f} KB")
    if st.button("Clear database", icon=":material/delete_sweep:", width="stretch",
                 help="Deletes all locks and logs so every event can be processed again."):
        state_store.clear_database()
        st.session_state.pop("sim", None)
        st.session_state.pop("batch_summary", None)
        st.toast("Database cleared.", icon=":material/check:")
        st.rerun()

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------

ui.hero(
    "Track 03 · Razorpay AI Buildathon",
    "AI Revenue Recovery Engine",
    "A payment failed. Should we <b>retry it</b>, <b>message the customer</b>, or <b>leave it</b>? "
    "An AI suggests the action; six fixed safety rules check it before anything happens.",
    [
        ("Gemini decisions" if LLM_ON else "Rule-based decisions", "#0aac23" if LLM_ON else "#f2a600"),
        ("6 guardrails active", ui.ACCENT),
        ("26 curated + 500 generated payments", "#9aa3af"),
        ("Outcomes simulated", "#9aa3af"),
    ],
)

tab_how, tab_eval, tab_sim, tab_batch, tab_live, tab_banks, tab_audit = st.tabs([
    ":material/menu_book: How it works",
    ":material/insights: Evaluation",
    ":material/bolt: Try a payment",
    ":material/playlist_play: Batch run",
    ":material/monitoring: Live results",
    ":material/account_balance: Bank health",
    ":material/receipt_long: Audit trail",
])

# ===========================================================================
# HOW IT WORKS
# ===========================================================================
with tab_how:
    ui.section("What happens to a failed payment",
               "Every failed payment goes through the same three stages. Only the first uses AI.")
    ui.step_cards([
        ("Diagnose",
         "The <b>AI agent</b> reads the error and checks the customer's bank, then suggests one action "
         "with a confidence score.",
         "Without an API key, a rule-based version does this."),
        ("Check",
         "Six <b>guardrails</b>, plain Python with no AI, can <b>block</b> the suggestion "
         "or <b>swap</b> it for a safer one.",
         "Duplicates, retry limit, cost, confidence, bank down, expired card."),
        ("Act & record",
         "The approved action is sent and the decision is written to the <b>audit log</b>. "
         "A lock makes sure it never runs twice.",
         "Retries and messages are mocked in this demo."),
    ])
    st.write("")
    ui.flow([
        ("Failed payment", "error · bank · amount", False),
        ("Bank check", "healthy, degraded or down", False),
        ("AI suggests", "action + confidence", False),
        ("Guardrails", "approve, swap or block", True),
        ("Act", "retry or message", False),
        ("Lock + audit log", "never twice, always recorded", False),
    ])

    st.write("")
    ui.section("Reference")
    r1, r2 = st.columns(2, gap="medium")
    with r1:
        with st.expander("Actions: what they do and cost", icon=":material/touch_app:", expanded=True):
            st.dataframe(
                pd.DataFrame([{"Action": action_label(a), "What it does": ACTION_MEANING[a],
                               "Cost": ACTION_COST[ActionType(a)]} for a in ACTION_MEANING]),
                hide_index=True, width="stretch",
                column_config={"Cost": st.column_config.NumberColumn("Cost (assumed)", format="₹%.2f")},
            )
        with st.expander("Failure types", icon=":material/error:"):
            st.dataframe(
                pd.DataFrame([{"Failure": fail_label(k), "Code": k, "Meaning": v} for k, v in FAILURE_MEANING.items()]),
                hide_index=True, width="stretch",
            )
    with r2:
        with st.expander("What's real and what's simulated", icon=":material/science:", expanded=True):
            st.markdown(
                "| Part | Status |\n|---|---|\n"
                "| Guardrails, locks, audit log | :green-badge[Real] code that runs |\n"
                "| AI diagnosis | :green-badge[Real] Gemini call *if* a key is set, otherwise rules |\n"
                "| Bank health | :orange-badge[Mock] fixed values, SBI is always down |\n"
                "| Retries and WhatsApp messages | :orange-badge[Mock] nothing is sent |\n"
                "| Whether recovery succeeds | :orange-badge[Assumed] from the table below |\n"
                "| Test payments | :orange-badge[Synthetic] 26 hand-written + 500 generated (`data/DATASET.md`) |\n"
            )
        with st.expander("Glossary", icon=":material/dictionary:"):
            st.markdown(
                "- **Lock / idempotency**: stops the same payment attempt from being acted on twice.\n"
                "- **Retry count**: how many times this payment was already tried.\n"
                "- **Confidence**: how sure the AI says it is (0–100%).\n"
                "- **Baseline**: a simple strategy to compare against.\n"
                "- **Net recovered**: money recovered minus the cost of the actions.\n"
                "- **95% range**: across many simulated runs, 95% of results fell inside it.\n"
                "- **Lift**: engine result minus a baseline's result, on the same simulated luck."
            )

    with st.expander("Assumption table: chance each action recovers each failure type", icon=":material/table:"):
        st.caption("Hand-set guesses, not measurements (`src/outcome_model.py`). "
                   "Every strategy is scored with this same table.")
        table = pd.DataFrame({fail_label(code): {action_label(a.value): p for a, p in row.items()}
                              for code, row in SUCCESS_PROB.items()}).T
        table = table[[action_label(c) for c in ACTION_MEANING if action_label(c) in table.columns]]
        st.dataframe(
            table, width="stretch",
            column_config={c: st.column_config.ProgressColumn(c, format="percent", min_value=0, max_value=1)
                           for c in table.columns},
        )
        st.caption("Adjustments: instant retries ×0.1 while the bank is down (×0.6 if degraded). "
                   "Each earlier failed attempt ×0.85.")

# ===========================================================================
# EVALUATION
# ===========================================================================
with tab_eval:
    ui.section(
        "Does the engine beat simple strategies?",
        "Every test payment is run through three strategies, and the outcome is simulated many times. "
        "Every strategy gets the <b>same luck</b> in each run, so differences come only from the decisions.",
    )

    with st.container(border=True):
        c0, c1, c2 = st.columns([1.1, 1, 1], gap="large", vertical_alignment="center")
        ds_label = c0.selectbox("Dataset", list(DATASETS),
                                help="Generated: 500 payments from a documented, seeded generator (data/DATASET.md). "
                                     "Curated: 26 hand-written examples.")
        seeds = c1.select_slider("Simulated runs", options=[200, 500, 1000, 2000], value=1000)
        perturb = c2.select_slider(
            "Doubt in the assumptions", options=[0.0, 0.05, 0.10, 0.15, 0.20, 0.30], value=0.0,
            format_func=lambda v: "None" if v == 0 else f"±{v:.2f}",
            help="Each run shifts every success chance by up to this much. "
                 "If the conclusion survives, it doesn't hinge on exact guesses.",
        )
        st.caption("Same numbers as `python evaluate.py --dataset …`. More runs give smoother results; "
                   "more doubt tests how fragile the conclusion is.")

    ev = get_evaluation(seeds, perturb, DATASETS[ds_label])
    res, at_risk = ev["results"], ev["at_risk"]
    rate = {n: 100 * np.mean(res[n]["recovered"]) / at_risk for n in charts.STRATEGY_ORDER}
    win = {b: 100 * np.mean(np.array(ev["lifts"][b]) > 0) for b in ev["lifts"]}
    lo24, hi24 = np.percentile(ev["lifts"]["fixed_24h"], [2.5, 97.5])

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("At-risk revenue", f"₹{at_risk:,.0f}", f"{ev['n_unique']} payment attempts", delta_color="off", delta_arrow="off", border=True)
    m2.metric("AI engine", f"{rate['ai_engine']:.1f}%",
              f"{rate['ai_engine'] - rate['fixed_24h']:+.1f} pts vs 24h retry", border=True)
    m3.metric("Retry after 24h", f"{rate['fixed_24h']:.1f}%", "simple baseline", delta_color="off", delta_arrow="off", border=True)
    m4.metric("Blind retry", f"{rate['blind_retry']:.1f}%", "naive baseline", delta_color="off", delta_arrow="off", border=True)

    verdict = (
        f"The engine recovers **{rate['ai_engine']:.0f}%** of at-risk money, against "
        f"**{rate['fixed_24h']:.0f}%** for retry-after-24h and **{rate['blind_retry']:.0f}%** for blind retry. "
        f"It beats blind retry in **{win['blind_retry']:.0f}%** of runs and retry-after-24h in "
        f"**{win['fixed_24h']:.0f}%**."
    )
    if lo24 < 0 < hi24:
        st.warning(verdict + f" The lead over retry-after-24h is **not certain**: in "
                   f"{100 - win['fixed_24h']:.0f}% of runs the simple rule did as well or better.",
                   icon=":material/balance:")
    else:
        st.success(verdict, icon=":material/check_circle:")

    chart_card("Net recovered revenue per strategy",
               "Dot = average across runs · line = range 95% of runs fell into. Further right is better.",
               charts.strategy_ranges(ev))
    chart_card("Run-by-run: how much better is the engine?",
               "Each bar counts runs. Blue (right of the line): engine recovered more. Red: the baseline did.",
               charts.lift_histograms(ev))

    g1, g2 = st.columns([3, 2], gap="medium")
    with g1:
        chart_card("Where the engine wins and loses",
                   "Expected share of money recovered, by failure type. Most money at risk at the top.",
                   charts.recovery_by_code(ev))
    with g2:
        biggest = max(ev["events"], key=lambda r: r["amount"])
        share = 100 * biggest["amount"] / at_risk
        chart_card("Where the money is",
                   f"The largest payment ({biggest['event_id']}) is {share:.1f}% of all at-risk money"
                   + (", so results swing a lot on it." if share > 10 else "."),
                   charts.at_risk_by_code(ev))

    chart_card("What the engine chose for each failure type",
               "Number of payments. Read across a row to see the actions chosen.",
               charts.decision_matrix(ev["events"]))

    # ---- Break-even
    ui.section(
        "How wrong can the assumptions be?",
        "The success chances are guesses, so the honest question is how far off they can be before the "
        "engine stops winning. These are exact expected values, not simulations.",
    )
    be1, be2 = st.columns([3, 2], gap="medium")
    with be1:
        chart_card("If contacting customers works less often than assumed",
                   "Each line is a strategy's expected net revenue. Left = WhatsApp nudges and card links work "
                   "less often than the table says. Where the blue line drops below another, that baseline wins.",
                   charts.breakeven_curve(ev))
    with be2:
        for base, label in (("fixed_24h", "vs retry after 24h"), ("blind_retry", "vs blind retry")):
            contact, retry = describe_breakeven(ev["breakeven"][base])
            with st.container(border=True):
                st.markdown(f"**{label}**")
                st.markdown(f"- {contact.capitalize()}.\n- {retry.capitalize()}.")
        st.caption("Customer contact = WhatsApp nudge, card-update link, escalation. Retries = now, 6h, 24h.")

    # ---- Gemini vs rules
    ui.section(
        "Gemini vs rules",
        "Both decision-makers on the same payments: how often Gemini gives a usable answer, how often it agrees "
        "with the rules, how often the guardrails overrule it, and how fast it is.",
    )
    if LLM_REPORT.exists():
        rep_llm = json.loads(LLM_REPORT.read_text(encoding="utf-8"))
        st.caption(f"Model `{rep_llm['model']}` · {rep_llm['n']} payment attempts from `{rep_llm.get('dataset', '')}` · "
                   f"generated {rep_llm.get('generated_at', '')}")
        g = rep_llm["guardrails"]["gemini"]
        overruled = g.get("swapped", 0) + g.get("blocked", 0)
        q1, q2, q3, q4 = st.columns(4)
        q1.metric("Valid answers", f"{rep_llm['valid_rate']}%", f"{rep_llm['valid']}/{rep_llm['n']}",
                  delta_color="off", delta_arrow="off", border=True)
        q2.metric("Agrees with rules", f"{rep_llm['agreement_rate']}%", "of valid answers",
                  delta_color="off", delta_arrow="off", border=True)
        q3.metric("Overruled by guardrails", overruled, f"of {rep_llm['valid']} valid answers",
                  delta_color="off", delta_arrow="off", border=True)
        q4.metric("Median latency", f"{rep_llm['latency_ms']['p50']:,.0f} ms", f"p95 {rep_llm['latency_ms']['p95']:,.0f} ms",
                  delta_color="off", delta_arrow="off", border=True)
        rr = rep_llm["recovery_rate"]
        st.info(f"Recovery under the same assumption table: Gemini engine **{rr['llm_engine']}%**, rules engine "
                f"**{rr['rules_engine']}%**, retry after 24h {rr['fixed_24h']}%, blind retry {rr['blind_retry']}%. "
                f"Gemini beats the rules in **{rep_llm['gemini_better_in_pct_of_runs']}%** of runs.",
                icon=":material/neurology:")
        d1, d2 = st.columns(2, gap="medium")
        with d1:
            st.markdown("**Where they disagree**")
            st.dataframe(pd.DataFrame([{"Rules chose": action_label(d["rules"]), "Gemini chose": action_label(d["gemini"]),
                                        "Payments": d["count"]} for d in rep_llm["disagreements"]]),
                         hide_index=True, width="stretch")
        with d2:
            st.markdown("**What the guardrails did**")
            kinds = ["unchanged", "swapped", "blocked", "fallback_to_rules"]
            st.dataframe(pd.DataFrame([{"Outcome": k.replace("_", " ").capitalize(),
                                        "Rules": rep_llm["guardrails"]["rules"].get(k, 0),
                                        "Gemini": rep_llm["guardrails"]["gemini"].get(k, 0)} for k in kinds]),
                         hide_index=True, width="stretch")
        with st.expander("Every payment: rules vs Gemini", icon=":material/table_rows:"):
            st.dataframe(pd.DataFrame(rep_llm["rows"]), hide_index=True, width="stretch")
    else:
        with st.container(border=True):
            st.markdown("**No Gemini comparison yet**")
            st.caption("Run it once in your own terminal with your API key set (never commit the key). "
                       "The report is saved to `reports/llm_comparison.json` and shown here.")
            st.code('$env:GEMINI_API_KEY = "your-key"   # PowerShell; use export on macOS/Linux\n'
                    "python compare_llm.py", language="powershell")

    ui.section("Safety checks", "Duplicate protection, tested by sending events through the real guardrails.")
    s1, s2, s3 = st.columns(3)
    checks = [
        (s1, ev["dup_executed"] == 0, "Repeated event blocked",
         f"Repeated deliveries in the dataset: {ev['dup_blocked']} blocked, {ev['dup_executed']} executed."),
        (s2, ev["replay_executed"] == 0, "Full replay does nothing",
         f"All {ev['n_rows']} events sent again: {ev['replay_executed']} ran a second time."),
        (s3, ev["same_tx_blocked"], "Same payment, new event ID",
         "A redelivered failure with a different event ID must not trigger a second action."),
    ]
    for col, ok, title, text in checks:
        with col, st.container(border=True):
            st.badge("Pass" if ok else "Fail", icon=":material/check:" if ok else ":material/close:",
                     color="green" if ok else "red")
            st.markdown(f"**{title}**")
            st.caption(text)

    with st.expander("Table view: every payment, every strategy", icon=":material/table_rows:"):
        df_ev = pd.DataFrame(ev["events"])
        df_ev["failure"] = df_ev["failure_code"].map(fail_label)
        df_ev["engine_action"] = df_ev["ai_engine_action"].map(action_label)
        st.dataframe(
            df_ev[["event_id", "failure", "issuer_bank", "bank_status", "amount", "retry_count", "decided_by",
                   "engine_action", "ai_engine_p", "fixed_24h_p", "blind_retry_p"]],
            hide_index=True, width="stretch",
            column_config={
                "event_id": "Event", "failure": "Failure", "issuer_bank": "Bank", "bank_status": "Bank status",
                "retry_count": "Earlier tries", "decided_by": "Decided by", "engine_action": "Engine action",
                "amount": st.column_config.NumberColumn("Amount", format="₹%.0f"),
                "ai_engine_p": st.column_config.ProgressColumn("Engine chance", format="percent", min_value=0, max_value=1),
                "fixed_24h_p": st.column_config.ProgressColumn("24h retry chance", format="percent", min_value=0, max_value=1),
                "blind_retry_p": st.column_config.ProgressColumn("Blind retry chance", format="percent", min_value=0, max_value=1),
            },
        )
        st.dataframe(pd.DataFrame([{
            "Strategy": charts.STRATEGY_LABELS[n],
            "Recovery rate": f"{rate[n]:.1f}%",
            "Avg net recovered": f"₹{np.mean(res[n]['net']):,.0f}",
            "95% range": f"₹{np.percentile(res[n]['net'], 2.5):,.0f} – ₹{np.percentile(res[n]['net'], 97.5):,.0f}",
            "Avg action cost": f"₹{np.mean(res[n]['cost']):,.2f}",
        } for n in charts.STRATEGY_ORDER]), hide_index=True, width="stretch")

    src = ", ".join(f"{k}: {v}" for k, v in ev["sources"].items())
    st.caption(f"Decisions made by {src}. Success chances come from the assumption table, not real payment data.")

# ===========================================================================
# TRY A PAYMENT
# ===========================================================================

def apply_preset():
    p = PRESETS[st.session_state["preset"]]
    if p:
        st.session_state.update(f_bank=p["bank"], f_code=p["code"], f_amount=p["amount"],
                                f_retry=p["retry"], f_error=DEFAULT_ERRORS[p["code"]])


for key, val in dict(f_bank="SBI", f_code="BANK_DOWNTIME", f_amount=2499.0, f_retry=0,
                     f_error=DEFAULT_ERRORS["BANK_DOWNTIME"]).items():
    st.session_state.setdefault(key, val)

with tab_sim:
    ui.section("Follow one failed payment through the engine",
               "Pick a scenario or fill in your own, then run it. Each step explains what happened and why.")

    left, right = st.columns([2, 3], gap="large")
    with left:
        st.selectbox("Scenario", list(PRESETS), key="preset", on_change=apply_preset)
        with st.form("sim_form", border=True):
            a, b = st.columns(2)
            a.selectbox("Customer's bank", BANKS, key="f_bank")
            b.selectbox("Failure", CODES, key="f_code", format_func=fail_label)
            a.number_input("Amount (₹)", min_value=1.0, max_value=500000.0, step=100.0, key="f_amount")
            b.number_input("Earlier attempts", min_value=0, max_value=10, step=1, key="f_retry",
                           help=f"{MAX_RETRY_ATTEMPTS} or more is blocked by the retry limit.")
            st.selectbox("Customer tier", [t.value for t in CustomerTier], key="f_tier",
                         format_func=str.capitalize)
            st.text_area("Raw error message from the bank", key="f_error", height=80)
            submitted = st.form_submit_button("Run this payment", type="primary", icon=":material/bolt:",
                                              width="stretch")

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
            with st.container(border=True):
                st.markdown("**Test the duplicate protection**")
                st.caption("Send the last payment again and watch the lock block it.")
                last = st.session_state["sim"]["event"]
                if st.button("Same event again", icon=":material/replay:", width="stretch",
                             help="Same event ID: the gateway delivered the webhook twice."):
                    st.session_state["sim"] = run_pipeline(last)
                    st.session_state["sim_note"] = "Replayed the same event. The lock should block it."
                if st.button("Same payment, new event ID", icon=":material/content_copy:", width="stretch",
                             help="Same payment and attempt number, different event ID."):
                    st.session_state["sim"] = run_pipeline(
                        last.model_copy(update={"event_id": f"evt_sim_{uuid.uuid4().hex[:8]}"}))
                    st.session_state["sim_note"] = "Sent the same payment under a new event ID. It should still be blocked."

    with right:
        sim = st.session_state.get("sim")
        if not sim:
            with st.container(border=True):
                st.markdown("**Nothing run yet**")
                st.caption("Choose a scenario on the left and press **Run this payment**. "
                           "The step-by-step trace appears here.")
        else:
            event, bank, proposal, result = sim["event"], sim["bank"], sim["proposal"], sim["result"]
            if st.session_state.get("sim_note"):
                st.info(st.session_state["sim_note"], icon=":material/replay:")

            with st.container(border=True):
                status = bank["status"]
                ui.step_label(1, f"Check the bank: {event.issuer_bank} is {status.lower()}")
                st.caption(
                    f"Latency {bank['avg_latency_ms']} ms · uptime {bank['uptime_pct']}%"
                    + (f" · {bank['active_incident']}" if bank.get("active_incident") else "") + ". "
                    + {"DOWN": "An instant retry would almost certainly fail right now.",
                       "DEGRADED": "Instant retries are less likely to work right now.",
                       "HEALTHY": "The bank isn't the problem, so the error itself matters."}.get(status, "")
                )

            with st.container(border=True):
                who = "Gemini" if sim["source"] == "llm" else "rule-based fallback"
                ui.step_label(2, f"Diagnose: suggests {action_label(proposal.recommended_action.value)}")
                st.caption(f"Decided by the {who}. {ACTION_MEANING[proposal.recommended_action.value]}")
                st.markdown(f"**Likely cause.** {proposal.root_cause}\n\n**Why.** {proposal.reasoning}")
                st.progress(proposal.confidence_score,
                            text=f"Confidence {proposal.confidence_score:.0%} · needs {CONFIDENCE_THRESHOLD:.0%}")

            with st.container(border=True):
                ui.step_label(3, "Guardrails check the suggestion")
                ui.checklist(guardrail_rows(event, proposal, result))

            with st.container(border=True):
                final = result.executed_action.value
                changed = final != proposal.recommended_action.value
                ui.step_label(4, f"Decision: {action_label(final)}" + (" (changed by guardrails)" if changed else ""))
                st.caption(ACTION_MEANING[final])
                p = success_probability(result.executed_action, event.failure_code, bank["status"], event.retry_count)
                blocked = BLOCKED in result.guardrail_flags
                if blocked:
                    st.warning("Nothing was done. This payment attempt was already handled.", icon=":material/lock:")
                elif final == "ABSTAIN":
                    st.warning(f"No action taken. {result.reason}", icon=":material/do_not_disturb_on:")
                elif result.recovery_successful:
                    st.success(f"Simulated outcome: **recovered ₹{result.recovered_amount:,.2f}** "
                               f"(this action had a {p:.0%} chance).", icon=":material/check_circle:")
                else:
                    st.error(f"Simulated outcome: **not recovered** (this action had a {p:.0%} chance).",
                             icon=":material/cancel:")
                if not blocked:
                    probs = {x.value: success_probability(x, event.failure_code, bank["status"], event.retry_count)
                             for x in ActionType if x != ActionType.ABSTAIN}
                    st.caption("How every alternative compares for this payment (assumption table):")
                    st.plotly_chart(charts.action_probabilities(probs, final), width="stretch", config=PLOT_CONFIG)

            with st.expander("Full audit record (JSON)", icon=":material/data_object:"):
                st.json(result.model_dump(mode="json"))

# ===========================================================================
# BATCH RUN
# ===========================================================================
with tab_batch:
    ui.section(
        "Run every test payment through the engine",
        "Sends each event in <code>data/synthetic_events.jsonl</code> through the real pipeline and saves the "
        "results, which feed <b>Live results</b> and <b>Audit trail</b>. Events already in the database are "
        "blocked by the lock: that's the duplicate protection working.",
    )
    b1, b2 = st.columns([1, 2], gap="large")
    with b1:
        with st.container(border=True):
            fresh = st.toggle("Clear the database first", value=True,
                              help="Turn off to see every event blocked as a duplicate.")
            if st.button("Run all events", type="primary", icon=":material/play_arrow:", width="stretch"):
                if fresh:
                    state_store.clear_database()
                events = [FailedTransaction(**json.loads(l)) for l in open(DATASET, encoding="utf-8") if l.strip()]
                bar = st.progress(0.0)
                counts = {"executed": 0, "blocked": 0, "recovered": 0}
                for i, e in enumerate(events):
                    r = run_pipeline(e)["result"]
                    if BLOCKED in r.guardrail_flags:
                        counts["blocked"] += 1
                    else:
                        counts["executed"] += 1
                        counts["recovered"] += int(r.recovery_successful)
                    bar.progress((i + 1) / len(events), text=f"{i + 1}/{len(events)} · {e.event_id}")
                st.session_state["batch_summary"] = counts | {"total": len(events)}
                st.rerun()

        if "batch_summary" in st.session_state:
            s = st.session_state["batch_summary"]
            x1, x2, x3 = st.columns(3)
            x1.metric("Processed", s["executed"], border=True)
            x2.metric("Blocked", s["blocked"], border=True)
            x3.metric("Recovered", s["recovered"], border=True)
            st.caption("One random draw. The Evaluation tab averages over many runs.")
    with b2:
        df_ds = pd.DataFrame([json.loads(l) for l in open(DATASET, encoding="utf-8") if l.strip()])
        dup = df_ds["event_id"].duplicated(keep=False)
        st.caption(f"{len(df_ds)} events · one event appears twice on purpose, to test duplicate blocking")
        st.dataframe(
            df_ds.assign(failure=df_ds["failure_code"].map(fail_label),
                         note=np.where(dup, "Repeated", ""))[
                ["event_id", "issuer_bank", "failure", "amount", "retry_count", "note"]],
            hide_index=True, width="stretch", height=360,
            column_config={"event_id": "Event", "issuer_bank": "Bank", "failure": "Failure",
                           "retry_count": "Earlier tries", "note": "Note",
                           "amount": st.column_config.NumberColumn("Amount", format="₹%.0f")},
        )

# ===========================================================================
# LIVE RESULTS
# ===========================================================================
with tab_live:
    ui.section("What the engine has done so far",
               "Everything saved in the database: batch runs plus single payments you tried.")
    df = load_execution_data()
    if df.empty:
        with st.container(border=True):
            st.markdown("**No results yet**")
            st.caption("Open **Batch run** and press **Run all events**.")
    else:
        total, recovered = df["Amount (₹)"].sum(), df["Recovered Amount (₹)"].sum()
        changed = (df["AI suggested"] != df["Final action"]).sum()
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Payments processed", len(df), border=True)
        k2.metric("Recovered", f"₹{recovered:,.0f}", f"{100 * recovered / total:.1f}% of ₹{total:,.0f}",
                  delta_color="off", delta_arrow="off", border=True)
        k3.metric("Action cost", f"₹{df['Action Cost (₹)'].sum():,.2f}", border=True)
        k4.metric("Guardrail overrides", int(changed), f"of {len(df)} decisions", delta_color="off", delta_arrow="off", border=True)
        st.caption("One random draw per payment, so these differ from the averages in Evaluation.")

        l1, l2 = st.columns([3, 2], gap="medium")
        with l1:
            chart_card("Recovered vs not, by failure type", "Amount in ₹ from the saved runs.",
                       charts.outcomes_by_code(df))
        with l2:
            vc = df["Final action"].value_counts()
            chart_card("Actions taken", "Number of payments per final action.",
                       charts.count_bars(list(vc.index), list(vc.values), "Payments"))

        with st.container(border=True):
            st.markdown("**When the guardrails stepped in**")
            st.caption("The final action differs from the AI's suggestion, or the payment was refused.")
            mask = (df["AI suggested"] != df["Final action"]) | (~df["Approved"])
            if mask.any():
                st.dataframe(df.loc[mask, ["Event ID", "Failure", "AI suggested", "Final action", "Reason"]],
                             hide_index=True, width="stretch")
            else:
                st.caption("None. Every AI suggestion passed unchanged.")

        with st.expander("All decisions", icon=":material/table_rows:"):
            st.dataframe(
                df.drop(columns=["Failure Code"]), hide_index=True, width="stretch",
                column_config={
                    "Amount (₹)": st.column_config.NumberColumn(format="₹%.0f"),
                    "Recovered Amount (₹)": st.column_config.NumberColumn(format="₹%.0f"),
                    "Confidence": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1),
                },
            )

# ===========================================================================
# BANK HEALTH
# ===========================================================================
with tab_banks:
    ui.section(
        "Issuer bank health",
        "Before deciding, the engine checks the customer's bank. If it's down, retrying right now is pointless: "
        "the guardrails swap an instant retry for a 6-hour one.",
    )
    cols = st.columns(len(MOCK_BANK_REGISTRY))
    colors = {"HEALTHY": "green", "DEGRADED": "orange", "DOWN": "red"}
    for col, (code, d) in zip(cols, MOCK_BANK_REGISTRY.items()):
        with col, st.container(border=True):
            st.markdown(f"**{code}**")
            st.badge(d["status"].capitalize(), color=colors.get(d["status"], "gray"))
            st.caption(f"{d['avg_latency_ms']} ms · {d['uptime_pct']}% uptime"
                       + (f"\n\n{d['active_incident']}" if d["active_incident"] else ""))
    chart_card("Average latency", "Slower usually means trouble. Colour and label show status.",
               charts.bank_latency(MOCK_BANK_REGISTRY))
    st.caption("Fixed mock values (`MOCK_BANK_REGISTRY` in `src/tools.py`), not live data.")

# ===========================================================================
# AUDIT TRAIL
# ===========================================================================
with tab_audit:
    ui.section(
        "Locks and audit log",
        "Every payment attempt takes a lock before anything runs. A second request for the same event, or the "
        "same payment at the same attempt number, finds the lock and is refused. That prevents double charges.",
    )
    locks = state_store.get_all_locks()
    if not locks:
        with st.container(border=True):
            st.markdown("**No locks yet**")
            st.caption("Run some payments first.")
    else:
        df_locks = pd.DataFrame(locks)
        a1, a2 = st.columns([2, 3], gap="large")
        with a1:
            vc = df_locks["status"].value_counts()
            st.dataframe(pd.DataFrame({"Status": vc.index, "Count": vc.values,
                                       "Meaning": [LOCK_STATUS_MEANING.get(s, "") for s in vc.index]}),
                         hide_index=True, width="stretch")
        with a2:
            st.dataframe(df_locks, hide_index=True, width="stretch", height=320,
                         column_config={"event_id": "Event", "transaction_id": "Payment",
                                        "retry_count": "Attempt", "status": "Status",
                                        "locked_at": "Locked at", "updated_at": "Updated"})

    df = load_execution_data()
    if not df.empty:
        with st.expander("Audit log: every decision with its reason", icon=":material/receipt_long:"):
            st.dataframe(df[["Time (UTC)", "Event ID", "Failure", "AI suggested", "Final action", "Reason"]],
                         hide_index=True, width="stretch")
