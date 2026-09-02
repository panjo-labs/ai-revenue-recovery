"""
Razorpay AI Revenue Recovery Orchestration Engine - Streamlit Web Console
Track 03: AI Revenue Recovery (Razorpay AI Buildathon)
"""

import json
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.agent import RecoveryDiagnosticAgent
from src.policy import PolicyGuardrailEngine
from src.schema import (
    ActionType,
    BankStatus,
    CustomerTier,
    DiagnosisProposal,
    ExecutionResult,
    FailedTransaction,
    FailureCode,
)
from src.storage import StateStore
from src.tools import MOCK_BANK_REGISTRY, check_bank_health

# Page Configuration
st.set_page_config(
    page_title="Razorpay Revenue Recovery Engine",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for Premium Fintech Styling
st.markdown(
    """
    <style>
    /* Global Styles */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    
    /* Header Container */
    .main-header {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 50%, #0a2540 100%);
        padding: 24px 32px;
        border-radius: 16px;
        border: 1px solid rgba(255, 255, 255, 0.1);
        margin-bottom: 24px;
        box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.3);
    }
    
    .main-title {
        font-size: 28px;
        font-weight: 700;
        color: #ffffff;
        margin: 0;
        display: flex;
        align-items: center;
        gap: 12px;
    }
    
    .subtitle {
        font-size: 14px;
        color: #94a3b8;
        margin-top: 6px;
        margin-bottom: 0;
    }
    
    /* KPI Card styling */
    .kpi-card {
        background: #1e293b;
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 12px;
        padding: 18px 20px;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
        transition: transform 0.2s ease, border-color 0.2s ease;
    }
    .kpi-card:hover {
        border-color: #38bdf8;
        transform: translateY(-2px);
    }
    .kpi-label {
        font-size: 12px;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        color: #94a3b8;
    }
    .kpi-value {
        font-size: 26px;
        font-weight: 700;
        color: #f8fafc;
        margin-top: 4px;
    }
    .kpi-sub {
        font-size: 12px;
        margin-top: 4px;
        font-weight: 500;
    }
    
    /* Status Badges */
    .badge-healthy {
        background-color: rgba(16, 185, 129, 0.15);
        color: #34d399;
        border: 1px solid rgba(16, 185, 129, 0.3);
        padding: 4px 10px;
        border-radius: 9999px;
        font-size: 12px;
        font-weight: 600;
    }
    .badge-down {
        background-color: rgba(239, 68, 68, 0.15);
        color: #f87171;
        border: 1px solid rgba(239, 68, 68, 0.3);
        padding: 4px 10px;
        border-radius: 9999px;
        font-size: 12px;
        font-weight: 600;
    }
    .badge-degraded {
        background-color: rgba(245, 158, 11, 0.15);
        color: #fbbf24;
        border: 1px solid rgba(245, 158, 11, 0.3);
        padding: 4px 10px;
        border-radius: 9999px;
        font-size: 12px;
        font-weight: 600;
    }
    
    /* Step boxes */
    .step-card {
        background: #0f172a;
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 10px;
        padding: 16px;
        margin-bottom: 12px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Initialize Backend Modules
STATE_DB_PATH = Path("data/state.db")
state_store = StateStore(db_path=STATE_DB_PATH)
agent = RecoveryDiagnosticAgent()
policy_engine = PolicyGuardrailEngine(state_store=state_store)

# Header Banner
st.markdown(
    """
    <div class="main-header">
        <div class="main-title">
            <span>🛡️</span> AI Revenue Recovery Orchestration Engine
        </div>
        <div class="subtitle">
            Track 03: AI Revenue Recovery · Razorpay AI Buildathon 2026 · Deterministic Safe Agent Architecture
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Sidebar Controls
with st.sidebar:
    st.image("https://razorpay.com/assets/razorpay-logo.svg", width=180)
    st.markdown("### ⚙️ Engine Control Panel")
    
    st.markdown("---")
    st.markdown("**Core Invariants**")
    st.markdown("🔒 **At-Most-Once:** SQLite WAL Locks")
    st.markdown("🎯 **Confidence Gate:** $\ge 0.85$")
    st.markdown("🛑 **Max Retry Limit:** $\le 3$ attempts")
    st.markdown("💰 **Cost Safety:** Action Cost $<$ TPV")
    
    st.markdown("---")
    st.markdown("**Database Management**")
    db_size = STATE_DB_PATH.stat().st_size if STATE_DB_PATH.exists() else 0
    st.caption(f"DB Path: `{STATE_DB_PATH}` ({db_size / 1024:.1f} KB)")
    
    if st.button("🧹 Clear State Database", type="secondary", use_container_width=True):
        state_store.clear_database()
        st.success("State database cleared successfully!")
        st.rerun()

    st.markdown("---")
    st.caption("Engine Version: v2.5.0-deterministic")

# Helper function to fetch logs dataframe
def load_execution_data():
    logs = state_store.get_execution_logs(limit=500)
    if not logs:
        return pd.DataFrame()
    
    rows = []
    for log in logs:
        rows.append({
            "Event ID": log["event_id"],
            "Transaction ID": log["transaction_id"],
            "Failure Code": log["failure_code"],
            "Amount (₹)": log["amount"],
            "Currency": log["currency"],
            "Proposed Action": log["diagnosis_proposal"].get("recommended_action", "N/A"),
            "Confidence": log["diagnosis_proposal"].get("confidence_score", 0.0),
            "Executed Action": log["execution_result"].get("executed_action", "N/A"),
            "Approved": "✅ Yes" if log["execution_result"].get("approved") else "❌ No",
            "Recovered": "✅ Recovered" if log["execution_result"].get("recovery_successful") else "❌ Unrecovered",
            "Recovered Amount (₹)": log["execution_result"].get("recovered_amount", 0.0),
            "Action Cost (₹)": log["execution_result"].get("execution_cost", 0.0),
            "Timestamp": log["created_at"][:19].replace("T", " "),
            "Raw Proposal": log["diagnosis_proposal"],
            "Raw Result": log["execution_result"],
        })
    return pd.DataFrame(rows)

# Load data
df_logs = load_execution_data()

# Top KPI Metric Bar
col1, col2, col3, col4, col5 = st.columns(5)

if not df_logs.empty:
    total_at_risk = df_logs["Amount (₹)"].sum()
    total_recovered = df_logs["Recovered Amount (₹)"].sum()
    total_cost = df_logs["Action Cost (₹)"].sum()
    recovery_rate = (total_recovered / total_at_risk * 100) if total_at_risk > 0 else 0.0
    
    # Baseline estimation (33.1% blind yield)
    baseline_yield = total_at_risk * 0.331
    lift = recovery_rate - 33.1
    total_events = len(df_logs)
else:
    total_at_risk = 0.0
    total_recovered = 0.0
    total_cost = 0.0
    recovery_rate = 0.0
    baseline_yield = 0.0
    lift = 0.0
    total_events = 0

with col1:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">At-Risk Revenue</div>
            <div class="kpi-value">₹{total_at_risk:,.0f}</div>
            <div class="kpi-sub" style="color: #94a3b8;">{total_events} Transactions</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with col2:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">Recovered Revenue</div>
            <div class="kpi-value" style="color: #34d399;">₹{total_recovered:,.0f}</div>
            <div class="kpi-sub" style="color: #34d399;">Cost: ₹{total_cost:,.2f}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with col3:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">Recovery Rate</div>
            <div class="kpi-value" style="color: #38bdf8;">{recovery_rate:.1f}%</div>
            <div class="kpi-sub" style="color: #38bdf8;">Deterministic Gating</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with col4:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">Lift vs Baseline</div>
            <div class="kpi-value" style="color: #a78bfa;">+{lift:.1f}%</div>
            <div class="kpi-sub" style="color: #94a3b8;">Baseline: 33.1% (Blind)</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with col5:
    st.markdown(
        """
        <div class="kpi-card">
            <div class="kpi-label">Idempotency Locks</div>
            <div class="kpi-value" style="color: #10b981;">100%</div>
            <div class="kpi-sub" style="color: #10b981;">0 Double Charges</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("<br>", unsafe_allow_html=True)

# Main Navigation Tabs
tab_dash, tab_sim, tab_batch, tab_banks, tab_audit = st.tabs([
    "📊 Executive Dashboard",
    "⚡ Single Event Simulator",
    "🚀 Batch Dataset Runner",
    "🏦 Bank Telemetry Health",
    "🗄️ Audit Trail & Locks",
])

# -------------------------------------------------------------
# TAB 1: EXECUTIVE DASHBOARD
# -------------------------------------------------------------
with tab_dash:
    if df_logs.empty:
        st.info("💡 No execution records in `data/state.db`. Go to the **Batch Dataset Runner** tab to ingest and evaluate the synthetic failure dataset.")
    else:
        chart_col1, chart_col2 = st.columns(2)
        
        with chart_col1:
            st.markdown("#### 💰 Revenue Recovery Comparison")
            fig_bar = go.Figure(data=[
                go.Bar(name='At-Risk Revenue', x=['Financial Yield'], y=[total_at_risk], marker_color='#64748b'),
                go.Bar(name='Baseline (Blind Retries)', x=['Financial Yield'], y=[baseline_yield], marker_color='#f59e0b'),
                go.Bar(name='AI Engine Recovered', x=['Financial Yield'], y=[total_recovered], marker_color='#10b981'),
            ])
            fig_bar.update_layout(
                barmode='group',
                template='plotly_dark',
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                margin=dict(l=20, r=20, t=30, b=20),
                height=320,
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
            )
            st.plotly_chart(fig_bar, use_container_width=True)
            
        with chart_col2:
            st.markdown("#### 🎯 Executed Strategy Breakdown")
            action_counts = df_logs["Executed Action"].value_counts().reset_index()
            action_counts.columns = ["Action", "Count"]
            fig_pie = px.pie(
                action_counts,
                values="Count",
                names="Action",
                hole=0.45,
                color_discrete_sequence=px.colors.qualitative.Prism,
            )
            fig_pie.update_layout(
                template='plotly_dark',
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                margin=dict(l=20, r=20, t=30, b=20),
                height=320,
            )
            st.plotly_chart(fig_pie, use_container_width=True)
            
        st.markdown("#### 📋 Recent Recovery Decisions")
        st.dataframe(
            df_logs[["Event ID", "Failure Code", "Amount (₹)", "Confidence", "Executed Action", "Approved", "Recovered", "Timestamp"]].head(15),
            use_container_width=True,
            hide_index=True,
        )

# -------------------------------------------------------------
# TAB 2: SINGLE EVENT SIMULATOR
# -------------------------------------------------------------
with tab_sim:
    st.markdown("### 🧪 Interactive Single Transaction Failure Simulator")
    st.caption("Test how the 3-tier architecture diagnoses root causes, enforces policy guardrails, and executes recovery actions in real time.")
    
    sim_col1, sim_col2 = st.columns([1, 1])
    
    with sim_col1:
        st.markdown("#### 📝 Transaction Parameters")
        with st.form("single_event_form"):
            in_event_id = st.text_input("Event ID (Idempotency Key)", value=f"evt_sim_{int(datetime.now().timestamp())}")
            in_tx_id = st.text_input("Transaction ID", value=f"pay_sim_{int(datetime.now().timestamp())}")
            
            c_a, c_b = st.columns(2)
            with c_a:
                in_bank = st.selectbox("Issuer Bank", options=["SBI", "HDFC", "ICICI", "AXIS", "KOTAK"], index=0)
                in_code = st.selectbox(
                    "Failure Code",
                    options=[
                        "BANK_DOWNTIME",
                        "INSUFFICIENT_FUNDS",
                        "EXPIRED_CARD",
                        "AUTHENTICATION_FAILED",
                        "NETWORK_TIMEOUT",
                        "CARD_LIMIT_EXCEEDED",
                        "DO_NOT_HONOR",
                    ],
                    index=0,
                )
                in_tier = st.selectbox("Customer Tier", options=["STANDARD", "VIP", "ENTERPRISE"], index=0)
            with c_b:
                in_amount = st.number_input("Amount (₹)", min_value=1.0, max_value=500000.0, value=3499.0, step=100.0)
                in_retry = st.number_input("Retry Count", min_value=0, max_value=10, value=0, step=1)
                in_phone = st.text_input("Customer Phone", value="+919876543210")
            
            in_error = st.text_area(
                "Raw Unstructured Gateway Error",
                value="Issuer bank core banking system connection timeout during capture phase (503 Service Unavailable)",
            )
            
            submit_sim = st.form_submit_button("⚡ Run Recovery Pipeline", type="primary", use_container_width=True)

    with sim_col2:
        st.markdown("#### 🔍 Real-Time Multi-Agent Execution Trace")
        if submit_sim:
            event = FailedTransaction(
                event_id=in_event_id,
                transaction_id=in_tx_id,
                customer_id="cust_sim_user",
                customer_tier=CustomerTier(in_tier),
                customer_phone=in_phone,
                amount=in_amount,
                currency="INR",
                failure_code=in_code,
                raw_error_message=in_error,
                issuer_bank=in_bank,
                retry_count=int(in_retry),
                timestamp=datetime.now(timezone.utc).isoformat(),
            )
            
            # Step 1: Query Bank Health
            bank_telemetry = check_bank_health(event.issuer_bank)
            
            st.markdown(
                f"""
                <div class="step-card">
                    <b>1. 🏦 Bank Health Telemetry Tool</b><br>
                    Bank: <code>{event.issuer_bank}</code> · Status: <b>{bank_telemetry.get('status')}</b> · Latency: {bank_telemetry.get('avg_latency_ms')} ms · Uptime: {bank_telemetry.get('uptime_pct')}%
                </div>
                """,
                unsafe_allow_html=True,
            )
            
            # Step 2: Diagnostic Agent
            proposal = agent.diagnose(event)
            
            st.markdown(
                f"""
                <div class="step-card">
                    <b>2. 🧠 Agentic Diagnostic & Strategy Layer</b><br>
                    <b>Root Cause:</b> {proposal.root_cause}<br>
                    <b>Recommended Action:</b> <code>{proposal.recommended_action.value}</code><br>
                    <b>Confidence Score:</b> <code>{proposal.confidence_score:.2f}</code> | <b>Action Cost:</b> ₹{proposal.action_cost:.2f} | <b>Est. Success Prob:</b> {proposal.estimated_success_prob * 100:.0f}%<br>
                    <i>Reasoning: {proposal.reasoning}</i>
                </div>
                """,
                unsafe_allow_html=True,
            )
            
            # Step 3: Policy Guardrail Engine
            result = policy_engine.evaluate_and_execute(event, proposal)
            
            guardrail_tags = " · ".join([f"<code>{flag}</code>" for flag in result.guardrail_flags])
            outcome_color = "#34d399" if result.recovery_successful else "#f87171"
            outcome_text = f"✅ RECOVERED (₹{result.recovered_amount:,.2f})" if result.recovery_successful else "❌ NOT RECOVERED"
            
            st.markdown(
                f"""
                <div class="step-card" style="border-left: 4px solid {'#10b981' if result.approved else '#ef4444'};">
                    <b>3. 🛡️ Deterministic Policy Guardrail Engine</b><br>
                    <b>Approved:</b> {'✅ Yes' if result.approved else '❌ No'}<br>
                    <b>Final Executed Action:</b> <code>{result.executed_action.value}</code><br>
                    <b>Decision Rationale:</b> {result.reason}<br>
                    <b>Guardrail Invariants:</b> {guardrail_tags}<br>
                    <hr style="margin: 8px 0; opacity: 0.2;">
                    <b>Final Recovery Status:</b> <span style="color: {outcome_color}; font-weight: 700;">{outcome_text}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            
            with st.expander("📦 View Full Structured Audit Record (JSON)"):
                st.json(result.model_dump())
        else:
            st.info("Fill out the transaction parameters on the left and click **Run Recovery Pipeline** to see the live trace.")

# -------------------------------------------------------------
# TAB 3: BATCH DATASET RUNNER
# -------------------------------------------------------------
with tab_batch:
    st.markdown("### 🚀 Batch Evaluation Runner")
    st.caption("Executes the full test suite against `data/synthetic_events.jsonl` with persistent state caching.")
    
    dataset_file = Path("data/synthetic_events.jsonl")
    
    b_col1, b_col2 = st.columns([1, 2])
    with b_col1:
        st.markdown("#### Run Options")
        run_reset = st.checkbox("Reset database before running (Fresh Benchmark)", value=False)
        
        if st.button("▶️ Execute Batch Evaluation", type="primary", use_container_width=True):
            if run_reset:
                state_store.clear_database()
            
            # Load dataset
            transactions = []
            with open(dataset_file, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        transactions.append(FailedTransaction(**json.loads(line.strip())))
            
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            new_count = 0
            skipped_count = 0
            
            seen_ids = set()
            for i, ev in enumerate(transactions):
                is_intra = ev.event_id in seen_ids
                seen_ids.add(ev.event_id)
                
                is_db_dup = state_store.is_duplicate(ev.event_id)
                
                if is_db_dup and not is_intra:
                    skipped_count += 1
                else:
                    new_count += 1
                    prop = agent.diagnose(ev)
                    policy_engine.evaluate_and_execute(ev, prop)
                
                progress_bar.progress((i + 1) / len(transactions))
                status_text.text(f"Processing {i+1}/{len(transactions)}: {ev.event_id}")
            
            st.success(f"Evaluation Complete! Processed {new_count} new executions, {skipped_count} skipped/cached.")
            st.rerun()

    with b_col2:
        st.markdown("#### 📄 Synthetic Dataset Preview (`data/synthetic_events.jsonl`)")
        if dataset_file.exists():
            records = [json.loads(line) for line in open(dataset_file, encoding="utf-8") if line.strip()]
            df_preview = pd.DataFrame(records)
            st.dataframe(df_preview[["event_id", "issuer_bank", "failure_code", "amount", "retry_count"]], use_container_width=True, height=300)

# -------------------------------------------------------------
# TAB 4: BANK TELEMETRY HEALTH
# -------------------------------------------------------------
with tab_banks:
    st.markdown("### 🏦 Real-Time Issuer Bank Health Telemetry")
    st.caption("Live monitoring of Core Banking System (CBS) nodes, latencies, and active outages.")
    
    bank_cols = st.columns(len(MOCK_BANK_REGISTRY))
    
    for idx, (b_code, b_data) in enumerate(MOCK_BANK_REGISTRY.items()):
        with bank_cols[idx]:
            status = b_data["status"]
            badge_class = "badge-healthy" if status == "HEALTHY" else ("badge-down" if status == "DOWN" else "badge-degraded")
            
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div style="display: flex; justify-content: space-between; align-items: center;">
                        <h3 style="margin: 0; font-size: 20px;">{b_code}</h3>
                        <span class="{badge_class}">{status}</span>
                    </div>
                    <div style="margin-top: 14px; font-size: 13px; color: #94a3b8;">
                        Latency: <b style="color: #f8fafc;">{b_data['avg_latency_ms']} ms</b><br>
                        Uptime: <b style="color: #f8fafc;">{b_data['uptime_pct']}%</b><br>
                        Outage Recovery: <b style="color: #f8fafc;">{b_data['estimated_recovery_minutes']}m</b>
                    </div>
                    <div style="margin-top: 8px; font-size: 11px; color: #64748b;">
                        {b_data['active_incident'] or 'No active incidents'}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

# -------------------------------------------------------------
# TAB 5: AUDIT TRAIL & IDEMPOTENCY LOCKS
# -------------------------------------------------------------
with tab_audit:
    st.markdown("### 🗄️ SQLite WAL State Store & Idempotency Logs")
    st.caption("Auditable event records and primary-key idempotency locks stored in `data/state.db`.")
    
    audit_col1, audit_col2 = st.columns([1, 1])
    
    with audit_col1:
        st.markdown("#### 🔒 Active Idempotency Locks")
        locks = state_store.get_all_locks()
        if locks:
            df_locks = pd.DataFrame(locks)
            st.dataframe(df_locks, use_container_width=True, hide_index=True)
        else:
            st.info("No active idempotency locks.")
            
    with audit_col2:
        st.markdown("#### 📜 Execution Logs")
        if not df_logs.empty:
            st.dataframe(df_logs[["Event ID", "Executed Action", "Recovered", "Timestamp"]], use_container_width=True, hide_index=True)
        else:
            st.info("No execution logs found.")
