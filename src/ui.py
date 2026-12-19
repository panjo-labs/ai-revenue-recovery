"""
Small HTML/CSS building blocks for the Streamlit console.

Base colours, fonts and radius come from .streamlit/config.toml. The custom
pieces below only use the accent blue plus translucent greys and inherited
text colour, so they look right in both the light and the dark theme.
"""

import html
from typing import Iterable, List, Tuple

import streamlit as st

ACCENT = "#2370cd"

CSS = """
<style>
/* Page width and spacing */
[data-testid="stMainBlockContainer"], .block-container {
  max-width: 1200px; padding-top: 2.25rem; padding-bottom: 4rem;
}
[data-testid="stSidebarContent"] { padding-top: 0.5rem; }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] li,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { font-size: 0.87rem; line-height: 1.5; }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] li { margin-bottom: 2px; }
h1, h2, h3, h4 { letter-spacing: -0.015em; }

/* Tabs: quieter labels, accent only on the active one */
[data-baseweb="tab-list"] { gap: 4px; border-bottom: 1px solid rgba(128,128,128,0.2); }
[data-baseweb="tab"] { padding: 10px 12px; font-weight: 500; opacity: 0.72; }
[data-baseweb="tab"][aria-selected="true"] { opacity: 1; }

/* Metrics */
[data-testid="stMetricLabel"] p { font-size: 0.8rem; text-transform: uppercase;
  letter-spacing: 0.05em; font-weight: 600; opacity: 0.7; }

/* Custom blocks */
.rr-eyebrow { font-size: 0.75rem; font-weight: 600; letter-spacing: 0.09em;
  text-transform: uppercase; color: #2370cd; margin-bottom: 6px; }
.rr-title { font-size: 2rem; font-weight: 700; letter-spacing: -0.025em;
  line-height: 1.15; margin: 0 0 8px; }
.rr-sub { font-size: 1.02rem; line-height: 1.6; opacity: 0.74; max-width: 780px; margin: 0; }
.rr-pills { display: flex; flex-wrap: wrap; gap: 8px; margin: 16px 0 6px; }
.rr-pill { display: inline-flex; align-items: center; gap: 7px; font-size: 0.8rem;
  font-weight: 500; padding: 4px 11px; border-radius: 999px;
  border: 1px solid rgba(128,128,128,0.26); }
.rr-dot { width: 7px; height: 7px; border-radius: 50%; display: inline-block; }

.rr-section { margin: 6px 0 2px; }
.rr-section h3 { font-size: 1.2rem; font-weight: 650; margin: 0 0 4px; }
.rr-section p { margin: 0; font-size: 0.93rem; opacity: 0.7; line-height: 1.55; }

.rr-grid { display: grid; gap: 14px; }
.rr-grid-3 { grid-template-columns: repeat(3, minmax(0, 1fr)); }
.rr-grid-4 { grid-template-columns: repeat(4, minmax(0, 1fr)); }
@media (max-width: 900px) { .rr-grid-3, .rr-grid-4 { grid-template-columns: 1fr; } }

.rr-card { border: 1px solid rgba(128,128,128,0.22); border-radius: 12px;
  padding: 18px; height: 100%; box-sizing: border-box; }
.rr-num { width: 28px; height: 28px; border-radius: 8px; display: grid; place-items: center;
  font-size: 0.85rem; font-weight: 700; color: #2370cd; background: rgba(37,125,224,0.12); }
.rr-card h4 { font-size: 1rem; font-weight: 650; margin: 12px 0 6px; padding: 0; }
.rr-card p { font-size: 0.9rem; line-height: 1.55; opacity: 0.76; margin: 0; }
.rr-card .rr-foot { margin-top: 10px; font-size: 0.8rem; opacity: 0.6; }

.rr-flow { display: flex; align-items: stretch; gap: 0; margin: 4px 0 8px; flex-wrap: wrap; }
.rr-node { flex: 1 1 0; min-width: 120px; border: 1px solid rgba(128,128,128,0.22);
  border-radius: 10px; padding: 10px 12px; font-size: 0.85rem; line-height: 1.35; }
.rr-node b { display: block; font-weight: 600; margin-bottom: 2px; }
.rr-node span { opacity: 0.68; font-size: 0.78rem; }
.rr-node.accent { border-color: rgba(37,125,224,0.55); background: rgba(37,125,224,0.07); }
.rr-arrow { display: grid; place-items: center; padding: 0 6px; opacity: 0.45; font-size: 1rem; }

.rr-step { font-size: 0.72rem; font-weight: 600; letter-spacing: 0.08em;
  text-transform: uppercase; opacity: 0.6; margin-bottom: 2px; }
.rr-check { display: grid; grid-template-columns: 112px 1fr; gap: 10px; padding: 9px 0;
  border-top: 1px solid rgba(128,128,128,0.16); font-size: 0.9rem; }
.rr-check:first-of-type { border-top: none; }
.rr-check .what { opacity: 0.72; font-size: 0.84rem; margin-top: 2px; }
.rr-tag { display: inline-block; font-size: 0.75rem; font-weight: 600; padding: 2px 9px;
  border-radius: 999px; white-space: nowrap; }
.rr-tag.ok { color: #0a8a1f; background: rgba(10,172,35,0.12); }
.rr-tag.block { color: #c62f30; background: rgba(220,60,61,0.12); }
.rr-tag.swap { color: #b86e00; background: rgba(242,166,0,0.16); }
.rr-tag.skip { opacity: 0.7; background: rgba(128,128,128,0.14); }
</style>
"""


def inject_css() -> None:
    st.html(CSS)


def _e(text: str) -> str:
    return html.escape(str(text))


def hero(eyebrow: str, title: str, subtitle: str, pills: Iterable[Tuple[str, str]]) -> None:
    """Page header. `pills` is a list of (label, dot colour)."""
    pill_html = "".join(
        f'<span class="rr-pill"><span class="rr-dot" style="background:{c}"></span>{_e(t)}</span>'
        for t, c in pills
    )
    st.html(
        f'<div class="rr-eyebrow">{_e(eyebrow)}</div>'
        f'<div class="rr-title">{_e(title)}</div>'
        f'<p class="rr-sub">{subtitle}</p>'
        f'<div class="rr-pills">{pill_html}</div>'
    )


def section(title: str, text: str = "") -> None:
    st.html(f'<div class="rr-section"><h3>{_e(title)}</h3>' + (f"<p>{text}</p>" if text else "") + "</div>")


def step_cards(cards: List[Tuple[str, str, str]]) -> None:
    """Equal-height numbered cards: (title, body html, footnote)."""
    items = "".join(
        f'<div class="rr-card"><div class="rr-num">{i}</div><h4>{_e(t)}</h4><p>{body}</p>'
        + (f'<div class="rr-foot">{_e(foot)}</div>' if foot else "")
        + "</div>"
        for i, (t, body, foot) in enumerate(cards, start=1)
    )
    st.html(f'<div class="rr-grid rr-grid-{len(cards)}">{items}</div>')


def flow(nodes: List[Tuple[str, str, bool]]) -> None:
    """Horizontal pipeline strip: (title, detail, highlighted)."""
    parts = []
    for i, (t, d, accent) in enumerate(nodes):
        if i:
            parts.append('<div class="rr-arrow">→</div>')
        parts.append(f'<div class="rr-node{" accent" if accent else ""}"><b>{_e(t)}</b><span>{_e(d)}</span></div>')
    st.html(f'<div class="rr-flow">{"".join(parts)}</div>')


def step_label(n: int, title: str) -> None:
    st.html(f'<div class="rr-step">Step {n}</div>')
    st.markdown(f"**{title}**")


TAG = {"ok": "Passed", "block": "Blocked", "swap": "Changed", "skip": "Not reached"}


def checklist(rows: List[Tuple[str, str, str]]) -> None:
    """Guardrail rows: (kind in TAG, check name, explanation)."""
    st.html("".join(
        f'<div class="rr-check"><div><span class="rr-tag {k}">{TAG[k]}</span></div>'
        f'<div><b>{_e(name)}</b><div class="what">{_e(what)}</div></div></div>'
        for k, name, what in rows
    ))
