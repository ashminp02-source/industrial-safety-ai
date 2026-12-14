"""Design system for the SafetyAI control-room dashboard.

Dark control-room theme. Chart colours follow a validated palette: one series hue for
data, reserved status colours (good / warning / serious / critical) that always come
with an icon and a text label, and hairline, recessive chart chrome.
"""

from __future__ import annotations

import html

import streamlit as st

# ---- tokens -------------------------------------------------------------------------
PAGE = "#0f1113"
SURFACE = "#191919"        # cards and chart surface (palette validated against it)
SURFACE_2 = "#212225"
BORDER = "rgba(255,255,255,0.10)"
INK = "#efefef"
INK_2 = "#9c9c9c"
GRID = "#303030"
AXIS = "#474747"
SERIES_1 = "#338ced"       # the one data hue
ACCENT = SERIES_1

STATUS = {                 # reserved: never used for a data series
    "good": ("#0aac23", "●"),
    "warning": ("#fbb315", "▲"),
    "serious": ("#f18a59", "◆"),
    "critical": ("#dc3c3d", "■"),
}
LEVEL_STATUS = {"OK": "good", "WARNING": "warning", "CRITICAL": "critical"}
FONT = 'system-ui, -apple-system, "Segoe UI", Roboto, sans-serif'

CSS = f"""
<style>
:root {{ color-scheme: dark; }}
html, body, [class*="css"], .stApp {{ font-family: {FONT}; }}
.stApp {{ background: {PAGE}; }}
header[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1400px; }}
section[data-testid="stSidebar"] {{ background: #131416; border-right: 1px solid {BORDER}; }}
section[data-testid="stSidebar"] .block-container {{ padding-top: 1.2rem; }}

/* page header */
.sa-header {{ display:flex; align-items:flex-end; justify-content:space-between;
  border-bottom:1px solid {BORDER}; padding-bottom:14px; margin-bottom:22px; }}
.sa-header h1 {{ font-size:1.55rem; font-weight:650; margin:0; color:{INK};
  letter-spacing:-0.01em; }}
.sa-header p {{ margin:4px 0 0; color:{INK_2}; font-size:0.92rem; }}
.sa-eyebrow {{ color:{INK_2}; font-size:0.72rem; letter-spacing:0.08em;
  text-transform:uppercase; font-weight:600; }}

/* brand block in sidebar */
.sa-brand {{ display:flex; gap:10px; align-items:center; margin-bottom:18px; }}
.sa-logo {{ width:34px; height:34px; border-radius:8px; background:{SURFACE_2};
  border:1px solid {BORDER}; display:flex; align-items:center; justify-content:center;
  font-size:18px; }}
.sa-brand b {{ color:{INK}; font-size:1.02rem; display:block; }}
.sa-brand span {{ color:{INK_2}; font-size:0.78rem; }}

/* cards */
.sa-card {{ background:{SURFACE}; border:1px solid {BORDER}; border-radius:12px;
  padding:16px 18px; height:100%; }}
.sa-card h3 {{ margin:0 0 2px; font-size:0.98rem; font-weight:600; color:{INK}; }}
.sa-card .sa-sub {{ color:{INK_2}; font-size:0.82rem; margin-bottom:10px; }}
.sa-kpi-label {{ color:{INK_2}; font-size:0.8rem; font-weight:500; }}
.sa-kpi-value {{ color:{INK}; font-size:1.9rem; font-weight:650; line-height:1.15;
  margin-top:6px; }}
.sa-kpi-note {{ color:{INK_2}; font-size:0.78rem; margin-top:6px; }}

/* status badge: icon + label, text stays in text ink */
.sa-badge {{ display:inline-flex; align-items:center; gap:7px; padding:4px 10px;
  border-radius:999px; background:{SURFACE_2}; border:1px solid {BORDER};
  color:{INK}; font-size:0.8rem; font-weight:600; }}
.sa-badge i {{ font-style:normal; font-size:0.75rem; }}

.sa-list {{ margin:6px 0 0; padding-left:0; list-style:none; }}
.sa-list li {{ color:{INK}; font-size:0.88rem; padding:7px 0;
  border-top:1px solid {BORDER}; }}
.sa-list li:first-child {{ border-top:none; }}
.sa-empty {{ border:1px dashed {BORDER}; border-radius:12px; padding:28px;
  color:{INK_2}; text-align:center; }}
.sa-empty code {{ color:{INK}; }}

/* status banner: one plain-language sentence about the site */
.sa-banner {{ display:flex; gap:16px; align-items:center; background:{SURFACE};
  border:1px solid {BORDER}; border-left-width:4px; border-radius:12px;
  padding:16px 20px; margin-bottom:18px; }}
.sa-banner .sa-icon {{ font-size:1.3rem; width:28px; text-align:center; }}
.sa-banner b {{ color:{INK}; font-size:1.08rem; display:block; }}
.sa-banner span {{ color:{INK_2}; font-size:0.9rem; }}

/* risk meter */
.sa-meter {{ height:10px; border-radius:999px; background:{SURFACE_2};
  border:1px solid {BORDER}; overflow:hidden; margin:10px 0 4px; }}
.sa-meter div {{ height:100%; border-radius:999px; }}
.sa-scale {{ display:flex; justify-content:space-between; color:{INK_2}; font-size:0.72rem; }}

/* chips and checklist rows */
.sa-chip {{ display:inline-block; padding:3px 10px; margin:0 6px 6px 0; border-radius:999px;
  background:{SURFACE_2}; border:1px solid {BORDER}; color:{INK}; font-size:0.82rem; }}
.sa-row {{ display:flex; flex-wrap:wrap; gap:6px 14px; align-items:center; padding:10px 0;
  border-top:1px solid {BORDER}; color:{INK}; font-size:0.9rem; }}
.sa-row:first-of-type {{ border-top:none; }}
.sa-row b {{ min-width:86px; }}
.sa-step {{ display:flex; gap:10px; align-items:center; margin:22px 0 10px; }}
.sa-step i {{ font-style:normal; width:24px; height:24px; border-radius:50%;
  background:{ACCENT}; color:#fff; font-size:0.8rem; font-weight:700;
  display:flex; align-items:center; justify-content:center; }}
.sa-step b {{ color:{INK}; font-size:1.02rem; font-weight:600; }}
.sa-hint {{ color:{INK_2}; font-size:0.85rem; margin:-4px 0 10px; }}

/* quick-action links */
a[data-testid="stPageLink-NavLink"] {{ background:{SURFACE}; border:1px solid {BORDER};
  border-radius:12px; padding:14px 16px; }}
a[data-testid="stPageLink-NavLink"]:hover {{ border-color:{ACCENT}; }}

/* streamlit widgets */
div[data-testid="stMetric"] {{ background:{SURFACE}; border:1px solid {BORDER};
  border-radius:12px; padding:14px 16px; }}
div[data-testid="stDataFrame"] {{ border:1px solid {BORDER}; border-radius:10px; }}
.stDownloadButton button, .stButton button {{ border-radius:8px; }}
div[data-testid="stFileUploader"] section {{ background:{SURFACE}; border-color:{BORDER}; }}
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def page_header(eyebrow: str, title: str, subtitle: str = "") -> None:
    st.markdown(
        f'<div class="sa-header"><div><div class="sa-eyebrow">{html.escape(eyebrow)}</div>'
        f'<h1>{html.escape(title)}</h1><p>{html.escape(subtitle)}</p></div></div>',
        unsafe_allow_html=True)


def badge(status: str, label: str) -> str:
    color, icon = STATUS[status]
    return (f'<span class="sa-badge"><i style="color:{color}">{icon}</i>'
            f'{html.escape(label)}</span>')


def kpi(label: str, value: str, note: str = "", status: str | None = None,
        status_label: str = "") -> None:
    extra = f'<div style="margin-top:10px">{badge(status, status_label)}</div>' if status else ""
    note_html = f'<div class="sa-kpi-note">{html.escape(note)}</div>' if note else ""
    st.markdown(
        f'<div class="sa-card"><div class="sa-kpi-label">{html.escape(label)}</div>'
        f'<div class="sa-kpi-value">{html.escape(value)}</div>{note_html}{extra}</div>',
        unsafe_allow_html=True)


def card(title: str, subtitle: str = "", body_html: str = "") -> None:
    sub = f'<div class="sa-sub">{html.escape(subtitle)}</div>' if subtitle else ""
    st.markdown(f'<div class="sa-card"><h3>{html.escape(title)}</h3>{sub}{body_html}</div>',
                unsafe_allow_html=True)


def section(title: str, subtitle: str = "") -> None:
    sub = f'<div class="sa-sub">{html.escape(subtitle)}</div>' if subtitle else ""
    st.markdown(f'<div style="margin:26px 0 10px"><h3 style="margin:0;font-size:1.05rem;'
                f'color:{INK};font-weight:600">{html.escape(title)}</h3>{sub}</div>',
                unsafe_allow_html=True)


def bullet_list(items: list[str]) -> str:
    return '<ul class="sa-list">' + "".join(f"<li>{html.escape(i)}</li>" for i in items) + "</ul>"


def empty_state(message_html: str) -> None:
    st.markdown(f'<div class="sa-empty">{message_html}</div>', unsafe_allow_html=True)


def banner(status: str, title: str, text: str = "") -> None:
    color, icon = STATUS[status]
    st.markdown(
        f'<div class="sa-banner" style="border-left-color:{color}">'
        f'<div class="sa-icon" style="color:{color}">{icon}</div><div>'
        f'<b>{html.escape(title)}</b><span>{html.escape(text)}</span></div></div>',
        unsafe_allow_html=True)


def meter_html(value: float, status: str, left: str = "Low", right: str = "High") -> str:
    color, _ = STATUS[status]
    pct = max(2.0, min(100.0, value * 100))
    return (f'<div class="sa-meter"><div style="width:{pct:.0f}%;background:{color}"></div>'
            f'</div><div class="sa-scale"><span>{html.escape(left)}</span>'
            f'<span>{html.escape(right)}</span></div>')


def chips_html(items: list[str]) -> str:
    return "".join(f'<span class="sa-chip">{html.escape(i)}</span>' for i in items)


def check_item(state: str, label: str) -> str:
    """One checklist entry. state: ok | bad | unknown. Icon + words, never colour alone."""
    status, icon = {"ok": ("good", "✓"), "bad": ("critical", "✕"),
                    "unknown": ("warning", "?")}[state]
    color, _ = STATUS[status]
    return (f'<span><i style="font-style:normal;color:{color};font-weight:700">{icon}</i> '
            f'{html.escape(label)}</span>')


def step(number: int, title: str, hint: str = "") -> None:
    hint_html = f'<div class="sa-hint">{html.escape(hint)}</div>' if hint else ""
    st.markdown(f'<div class="sa-step"><i>{number}</i><b>{html.escape(title)}</b></div>'
                f'{hint_html}', unsafe_allow_html=True)


def style_fig(fig, height: int = 300, legend: bool = False):
    """Apply the chart chrome: hairline grid, recessive axes, system font, tooltips."""
    fig.update_layout(
        height=height, margin=dict(l=8, r=12, t=8, b=8),
        paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
        font=dict(family=FONT, color=INK_2, size=12),
        hoverlabel=dict(bgcolor=SURFACE_2, bordercolor=AXIS, font=dict(color=INK, family=FONT)),
        showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, font=dict(color=INK_2),
                    bgcolor="rgba(0,0,0,0)"),
        bargap=0.25,
    )
    fig.update_xaxes(gridcolor=GRID, linecolor=AXIS, zeroline=False, showline=True,
                     tickfont=dict(color=INK_2), title_font=dict(color=INK_2))
    fig.update_yaxes(gridcolor=GRID, linecolor=AXIS, zeroline=False, showline=False,
                     tickfont=dict(color=INK_2), title_font=dict(color=INK_2))
    return fig


PLOTLY_CONFIG = {"displayModeBar": False, "responsive": True}
