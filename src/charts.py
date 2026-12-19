"""
Plotly chart builders for the Streamlit console.

Colour rules used throughout (so the same colour always means the same thing):
  - Each strategy has one fixed colour on every chart (STRATEGY_COLORS).
  - Good/bad outcomes use the status colours, always next to a text label.
  - Single-series charts use a neutral grey, or blue-for-chosen / grey-for-rest.
  - Magnitude (counts) uses one blue ramp, light to dark.
The three strategy colours were checked with a colour-blindness validator
(all pairs pass); two are low-contrast on white, so every chart also has
labels or a table view.
"""

from typing import Dict, List

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

STRATEGY_COLORS = {"ai_engine": "#257de0", "blind_retry": "#f47230", "fixed_24h": "#00b894"}
STRATEGY_LABELS = {"ai_engine": "AI engine", "blind_retry": "Blind retry (now)", "fixed_24h": "Retry after 24h"}
STRATEGY_ORDER = ["ai_engine", "fixed_24h", "blind_retry"]

GOOD = "#0aac23"
CRITICAL = "#dc3c3d"
NEUTRAL = "#a3a3a3"
HIGHLIGHT = "#257de0"
POSITIVE = "#257de0"  # diverging: engine ahead
NEGATIVE = "#ec4647"  # diverging: baseline ahead
BLUE_RAMP = [[0.0, "#cce3fd"], [0.5, "#519ced"], [1.0, "#0e3d7e"]]
GRID = "rgba(128,128,128,0.16)"
AXIS = "rgba(128,128,128,0.35)"
FONT = "Inter, -apple-system, Segoe UI, sans-serif"

# Human-readable names, so charts never show raw codes like EXPIRED_CARD.
FAILURE_LABELS = {
    "BANK_DOWNTIME": "Bank down",
    "NETWORK_TIMEOUT": "Network timeout",
    "INSUFFICIENT_FUNDS": "Low balance",
    "EXPIRED_CARD": "Expired card",
    "AUTHENTICATION_FAILED": "OTP / 2FA failed",
    "CARD_LIMIT_EXCEEDED": "Card limit hit",
    "DO_NOT_HONOR": "Bank declined",
    "INVALID_CVV": "Wrong CVV",
}
ACTION_LABELS = {
    "RETRY_IMMEDIATE": "Retry now",
    "RETRY_6H": "Retry in 6h",
    "RETRY_24H": "Retry in 24h",
    "SEND_WHATSAPP_NUDGE": "WhatsApp nudge",
    "UPDATE_CARD_LINK": "Card update link",
    "ESCALATE_MANUAL": "Escalate to human",
    "ABSTAIN": "No action",
}


def fail_label(code: str) -> str:
    return FAILURE_LABELS.get(code, code.replace("_", " ").capitalize())


def action_label(code: str) -> str:
    return ACTION_LABELS.get(code, code.replace("_", " ").capitalize())


def _layout(fig: go.Figure, height: int = 340, **kw) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=12, r=24, t=36, b=4),
        font=dict(family=FONT, size=12),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0,
                    font=dict(size=12), title_text=""),
        hoverlabel=dict(namelength=-1, font=dict(family=FONT, size=12)),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        **kw,
    )
    fig.update_xaxes(showgrid=True, gridwidth=1, gridcolor=GRID, zeroline=False,
                     showline=False, ticks="", title_font=dict(size=12), title_standoff=10)
    fig.update_yaxes(showgrid=False, zeroline=False, showline=False, ticks="",
                     title_font=dict(size=12), ticksuffix="  ", automargin=True)
    return fig


def _inr(v: float) -> str:
    return f"₹{v:,.0f}"


# ---------------------------------------------------------------------------
# Evaluation charts
# ---------------------------------------------------------------------------

def strategy_ranges(ev: Dict) -> go.Figure:
    """Mean net recovered revenue per strategy, with the 95% range across runs."""
    fig = go.Figure()
    for name in reversed(STRATEGY_ORDER):  # top-to-bottom = engine first
        net = np.array(ev["results"][name]["net"])
        lo, mean, hi = np.percentile(net, 2.5), net.mean(), np.percentile(net, 97.5)
        label = STRATEGY_LABELS[name]
        fig.add_trace(go.Scatter(
            x=[lo, hi], y=[label, label], mode="lines",
            line=dict(color=STRATEGY_COLORS[name], width=2), showlegend=False, hoverinfo="skip",
        ))
        fig.add_trace(go.Scatter(
            x=[mean], y=[label], mode="markers+text", name=label,
            marker=dict(color=STRATEGY_COLORS[name], size=13, line=dict(width=2, color="white")),
            text=[_inr(mean)], textposition="top center", showlegend=False,
            hovertemplate=(f"<b>{label}</b><br>Average: {_inr(mean)}<br>"
                           f"95% of runs between {_inr(lo)} and {_inr(hi)}<extra></extra>"),
        ))
    fig.update_xaxes(title="Net recovered revenue (₹), after action costs", tickprefix="₹", tickformat=",.0f")
    fig.update_yaxes(range=[-0.5, 2.75])  # headroom so the top dot's label isn't clipped
    return _layout(fig, height=270)


def lift_histograms(ev: Dict) -> go.Figure:
    """How often, and by how much, the engine beats each baseline (one panel per baseline)."""
    baselines = ["fixed_24h", "blind_retry"]
    wins = {b: 100 * (np.array(ev["lifts"][b]) > 0).mean() for b in baselines}
    fig = make_subplots(
        rows=1, cols=2, shared_yaxes=True, horizontal_spacing=0.06,
        subplot_titles=[f"vs {STRATEGY_LABELS[b]}: engine better in {wins[b]:.0f}% of runs" for b in baselines],
    )
    for col, b in enumerate(baselines, start=1):
        diffs = np.array(ev["lifts"][b])
        counts, edges = np.histogram(diffs, bins=30)
        centers = (edges[:-1] + edges[1:]) / 2
        colors = [POSITIVE if c > 0 else NEGATIVE for c in centers]
        fig.add_trace(go.Bar(
            x=centers, y=counts, marker_color=colors, showlegend=False,
            customdata=np.stack([edges[:-1], edges[1:]], axis=1),
            hovertemplate="Engine ahead by ₹%{customdata[0]:,.0f} to ₹%{customdata[1]:,.0f}"
                          "<br>%{y} runs<extra></extra>",
        ), row=1, col=col)
        fig.add_vline(x=0, line_width=1, line_color=AXIS, row=1, col=col)
        fig.update_xaxes(title_text="Engine minus baseline (₹)", tickprefix="₹", tickformat=",.0f", row=1, col=col)
    fig.update_yaxes(title_text="Number of runs", row=1, col=1)
    fig.update_layout(bargap=0.08)
    fig.update_annotations(font=dict(size=13, family=FONT))
    return _layout(fig, height=320)


def recovery_by_code(ev: Dict) -> go.Figure:
    """Expected recovery rate per failure type, for each strategy."""
    at_risk: Dict[str, float] = {}
    for r in ev["events"]:
        at_risk[r["failure_code"]] = at_risk.get(r["failure_code"], 0) + r["amount"]
    codes = sorted(ev["by_code"], key=lambda c: at_risk[c])  # biggest money at top
    fig = go.Figure()
    for name in reversed(STRATEGY_ORDER):
        vals = [ev["by_code"][c][name] for c in codes]
        fig.add_trace(go.Bar(
            y=[fail_label(c) for c in codes], x=vals, orientation="h", name=STRATEGY_LABELS[name],
            marker_color=STRATEGY_COLORS[name],
            hovertemplate="%{y}<br>" + STRATEGY_LABELS[name] + ": %{x:.0f}% expected<extra></extra>",
        ))
    fig.update_layout(barmode="group", bargap=0.25, bargroupgap=0.1)
    fig.update_xaxes(title="Expected share of money recovered", ticksuffix="%", range=[0, 100])
    fig.update_layout(legend=dict(traceorder="reversed"))
    return _layout(fig, height=440)


def at_risk_by_code(ev: Dict) -> go.Figure:
    """Where the money is: at-risk revenue by failure type."""
    totals: Dict[str, float] = {}
    counts: Dict[str, int] = {}
    for r in ev["events"]:
        totals[r["failure_code"]] = totals.get(r["failure_code"], 0) + r["amount"]
        counts[r["failure_code"]] = counts.get(r["failure_code"], 0) + 1
    codes = sorted(totals, key=totals.get)
    fig = go.Figure(go.Bar(
        y=[fail_label(c) for c in codes], x=[totals[c] for c in codes], orientation="h", marker_color=NEUTRAL,
        text=[_inr(totals[c]) for c in codes], textposition="outside", cliponaxis=False,
        customdata=[counts[c] for c in codes],
        hovertemplate="%{y}<br>%{x:,.0f} ₹ at risk across %{customdata} payments<extra></extra>",
    ))
    fig.update_xaxes(title="At-risk revenue (₹)", tickprefix="₹", tickformat=",.0f",
                     range=[0, max(totals.values()) * 1.25])
    return _layout(fig, height=360)


def decision_matrix(events: List[Dict], action_key: str = "ai_engine_action") -> go.Figure:
    """Count of engine decisions: failure type (rows) x action taken (columns)."""
    codes = sorted({r["failure_code"] for r in events})
    actions = sorted({r[action_key] for r in events})
    z = [[sum(1 for r in events if r["failure_code"] == c and r[action_key] == a) for a in actions] for c in codes]
    text = [[str(v) if v else "" for v in row] for row in z]
    # Empty cells are left blank (None), so "no payments" never looks like a small count.
    z = [[v if v else None for v in row] for row in z]
    fig = go.Figure(go.Heatmap(
        z=z, x=[action_label(a) for a in actions], y=[fail_label(c) for c in codes],
        colorscale=BLUE_RAMP, zmin=0, showscale=False, hoverongaps=False,
        text=text, texttemplate="%{text}", xgap=2, ygap=2,
        hovertemplate="%{y} → %{x}<br>%{z} payments<extra></extra>",
        textfont=dict(size=13),
    ))
    fig.update_xaxes(showgrid=False, tickangle=0, side="top")
    fig.update_yaxes(showgrid=False, autorange="reversed")
    return _layout(fig, height=360)


# ---------------------------------------------------------------------------
# Single-payment chart
# ---------------------------------------------------------------------------

def action_probabilities(probs: Dict[str, float], chosen: str) -> go.Figure:
    """Chance each possible action would recover THIS payment; the chosen one is highlighted."""
    items = sorted(probs.items(), key=lambda kv: kv[1])
    fig = go.Figure(go.Bar(
        y=[action_label(k) for k, _ in items], x=[v * 100 for _, v in items], orientation="h",
        marker_color=[HIGHLIGHT if k == chosen else NEUTRAL for k, _ in items],
        text=[f"{v * 100:.0f}%" + ("  ← chosen" if k == chosen else "") for k, v in items],
        textposition="outside", cliponaxis=False,
        hovertemplate="%{y}: %{x:.0f}% chance of recovery<extra></extra>",
    ))
    fig.update_xaxes(title="Chance of recovery (from the assumption table)", ticksuffix="%", range=[0, 115])
    return _layout(fig, height=300)


# ---------------------------------------------------------------------------
# Live-results charts (from the state database)
# ---------------------------------------------------------------------------

def outcomes_by_code(df) -> go.Figure:
    """Recovered vs not-recovered money per failure type in the logged runs."""
    g = df.groupby("Failure Code").agg(
        recovered=("Recovered Amount (₹)", "sum"), total=("Amount (₹)", "sum")
    )
    g["lost"] = g["total"] - g["recovered"]
    g = g.sort_values("total")
    g.index = [fail_label(c) for c in g.index]
    fig = go.Figure()
    fig.add_trace(go.Bar(
        y=g.index, x=g["recovered"], orientation="h", name="Recovered", marker_color=GOOD,
        hovertemplate="%{y}<br>Recovered: ₹%{x:,.0f}<extra></extra>",
    ))
    fig.add_trace(go.Bar(
        y=g.index, x=g["lost"], orientation="h", name="Not recovered", marker_color=CRITICAL,
        hovertemplate="%{y}<br>Not recovered: ₹%{x:,.0f}<extra></extra>",
    ))
    fig.update_layout(barmode="stack", bargap=0.3)
    fig.update_xaxes(title="Amount (₹)", tickprefix="₹", tickformat=",.0f")
    return _layout(fig, height=360)


def count_bars(labels: List[str], counts: List[int], x_title: str) -> go.Figure:
    """Simple single-series horizontal bar chart of counts, largest at top."""
    pairs = sorted(zip(labels, counts), key=lambda p: p[1])
    fig = go.Figure(go.Bar(
        y=[p[0] for p in pairs], x=[p[1] for p in pairs], orientation="h", marker_color=NEUTRAL,
        text=[p[1] for p in pairs], textposition="outside", cliponaxis=False,
        hovertemplate="%{y}: %{x}<extra></extra>",
    ))
    fig.update_xaxes(title=x_title, range=[0, max(counts) * 1.2 if counts else 1], dtick=1 if max(counts or [0]) < 12 else None)
    return _layout(fig, height=max(220, 44 * len(pairs) + 80))


def bank_latency(registry: Dict[str, Dict]) -> go.Figure:
    """Average latency per bank, coloured by health status (status is also written in the label)."""
    status_color = {"HEALTHY": GOOD, "DEGRADED": "#fbb315", "DOWN": CRITICAL}
    banks = sorted(registry, key=lambda b: registry[b]["avg_latency_ms"])
    fig = go.Figure(go.Bar(
        y=[f"{b} · {registry[b]['status'].capitalize()}" for b in banks],
        x=[registry[b]["avg_latency_ms"] for b in banks], orientation="h",
        marker_color=[status_color.get(registry[b]["status"], NEUTRAL) for b in banks],
        text=[f"{registry[b]['avg_latency_ms']} ms" for b in banks], textposition="outside", cliponaxis=False,
        hovertemplate="%{y}<br>%{x} ms average latency<extra></extra>",
    ))
    fig.update_xaxes(title="Average latency (ms)", range=[0, max(r["avg_latency_ms"] for r in registry.values()) * 1.2])
    return _layout(fig, height=300)


def breakeven_curve(ev: Dict) -> go.Figure:
    """Expected net revenue as customer-contact actions work less often than assumed."""
    b = ev["breakeven"]
    x = [m * 100 for m in b["contact_grid"]]
    fig = go.Figure()
    for name in reversed(STRATEGY_ORDER):
        y = b["contact_curves"][name]
        fig.add_trace(go.Scatter(
            x=x, y=y, mode="lines", name=STRATEGY_LABELS[name],
            line=dict(color=STRATEGY_COLORS[name], width=2),
            hovertemplate=STRATEGY_LABELS[name] + ": ₹%{y:,.0f} expected<br>contact works %{x:.0f}% as often as assumed<extra></extra>",
        ))
    m = b["fixed_24h"]["contact_min_share"]
    if m:
        fig.add_vline(x=m * 100, line_width=1, line_color=AXIS)
        fig.add_annotation(x=m * 100, y=0.97, yref="paper", yanchor="top", xanchor="right", xshift=-6,
                           showarrow=False, text=f"Break-even vs retry after 24h: {m:.0%}", font=dict(size=12))
    fig.update_xaxes(title="How often customer contact works, vs assumed (100% = as assumed)",
                     ticksuffix="%", range=[0, 100])
    fig.update_yaxes(title="Expected net recovered (₹)", tickprefix="₹", tickformat=",.0f",
                     showgrid=True, gridcolor=GRID)
    fig.update_layout(legend=dict(traceorder="reversed"))
    return _layout(fig, height=340)
