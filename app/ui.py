"""Design system for the SafetyAI dashboard.

Light enterprise theme in Streamlit's own typeface: navy navigation, white cards on a
cool grey page, one accent blue.
Chart colours follow a validated palette (``#257de0`` on white passes every check): one
series hue for data, and reserved status colours (good / warning / serious / critical)
that always come with an icon and a text label, never colour alone.
"""

from __future__ import annotations

import html

import pandas as pd
import streamlit as st

# ---- tokens ---------------------------------------------------------------------------
PAGE = "#f4f6f9"
SURFACE = "#ffffff"  # cards and chart surface (palette validated against it)
SURFACE_2 = "#f1f4f8"
BORDER = "#e3e8ef"
INK = "#1b2333"
INK_2 = "#5f6b7a"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
SERIES_1 = "#257de0"  # the one data hue
ACCENT = SERIES_1
ACCENT_TINT = "#e9f2fd"
NAVY = "#0c1a2e"

STATUS = {  # reserved: never used for a data series
    "good": ("#0aac23", "●"),
    "warning": ("#fbb315", "▲"),
    "serious": ("#f18a59", "◆"),
    "critical": ("#dc3c3d", "■"),
}
STATUS_TINT = {"good": "#e9f7ec", "warning": "#fff6df", "serious": "#fdeee6", "critical": "#fdeced"}
STATUS_TEXT = {"good": "#006c10", "warning": "#8a5a00", "serious": "#a2461b", "critical": "#b42324"}
LEVEL_STATUS = {"OK": "good", "WARNING": "warning", "CRITICAL": "critical"}
FONT = '"Source Sans", "Source Sans Pro", "Segoe UI", system-ui, sans-serif'

# Line icons (24x24, stroke). Each status gets its own shape, so state never relies on
# colour alone.
ICONS = {
    "alert": '<path d="m21.7 18-8-14a2 2 0 0 0-3.4 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.7-3"/>'
    '<path d="M12 9v4"/><path d="M12 17h.01"/>',
    "shield": '<path d="M20 13c0 5-3.5 7.5-7.7 9a1 1 0 0 1-.6 0C7.5 20.5 4 18 4 13V6a1 1 0 0 '
    '1 1-1c2 0 4.5-1.2 6.2-2.7a1.2 1.2 0 0 1 1.6 0C14.5 3.8 17 5 19 5a1 1 0 0 1 1 1z"/>',
    "check": '<circle cx="12" cy="12" r="10"/><path d="m8.5 12 2.5 2.5 4.5-5"/>',
    "stop": '<path d="M7.9 2h8.2L22 7.9v8.2L16.1 22H7.9L2 16.1V7.9z"/><path d="M12 8v4"/>'
    '<path d="M12 16h.01"/>',
    "activity": '<path d="M22 12h-4l-3 9L9 3l-3 9H2"/>',
    "camera": '<path d="M14.5 4h-5L7 7H4a2 2 0 0 0-2 2v9a2 2 0 0 0 2 2h16a2 2 0 0 0 2-2V9a2 '
    '2 0 0 0-2-2h-3z"/><circle cx="12" cy="13" r="3"/>',
    "video": '<path d="m16 13 5.2 3.5a.5.5 0 0 0 .8-.4V7.9a.5.5 0 0 0-.8-.4L16 10.5"/>'
    '<rect x="2" y="6" width="14" height="12" rx="2"/>',
    "users": '<path d="M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/>'
    '<path d="M22 21v-2a4 4 0 0 0-3-3.9"/><path d="M16 3.1a4 4 0 0 1 0 7.8"/>',
    "gauge": '<path d="m12 14 4-4"/><path d="M3.3 19a10 10 0 1 1 17.4 0"/>',
    "clock": '<circle cx="12" cy="12" r="10"/><path d="M12 6v6l4 2"/>',
    "target": '<circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/>'
    '<circle cx="12" cy="12" r="2"/>',
    "chart": '<path d="M3 3v18h18"/><path d="M18 17V9"/><path d="M13 17V5"/><path d="M8 17v-3"/>',
    "wrench": '<path d="M14.7 6.3a1 1 0 0 0 0 1.4l1.6 1.6a1 1 0 0 0 1.4 0l3.8-3.8a6 6 0 0 1-7.9 '
    '7.9l-6.9 6.9a2.1 2.1 0 0 1-3-3l6.9-6.9a6 6 0 0 1 7.9-7.9z"/>',
    "layers": '<path d="m12 2 10 5-10 5L2 7z"/><path d="m2 17 10 5 10-5"/><path d="m2 12 10 5 '
    '10-5"/>',
}
STATUS_ICON = {"good": "check", "warning": "alert", "serious": "alert", "critical": "stop"}


def icon(name: str, color: str = "currentColor", size: int = 18) -> str:
    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" '
        f'stroke="{color}" stroke-width="2" stroke-linecap="round" '
        f'stroke-linejoin="round" aria-hidden="true">{ICONS[name]}</svg>'
    )


CSS = f"""
<style>
.stApp {{ background: {PAGE}; }}
header[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ padding-top: 1.2rem; padding-bottom: 3rem; max-width: 1360px; }}

/* navy navigation */
section[data-testid="stSidebar"] {{ background: {NAVY}; }}
section[data-testid="stSidebar"] p, section[data-testid="stSidebar"] span {{ color: #d6deea; }}
section[data-testid="stSidebar"] [data-testid="stNavSectionHeader"] {{ color: #7f90a8;
  text-transform: uppercase; font-size: .7rem; letter-spacing: .08em; font-weight: 600; }}
section[data-testid="stSidebar"] [data-testid="stSidebarNavLink"] {{ border-radius: 8px; }}
section[data-testid="stSidebar"] [data-testid="stSidebarNavLink"][aria-current="page"] {{
  background: rgba(37,125,224,.18); box-shadow: inset 3px 0 0 {ACCENT}; }}
.sa-side-title {{ color:#7f90a8 !important; font-size:.7rem; letter-spacing:.08em;
  text-transform:uppercase; font-weight:600; margin:6px 0 8px; }}
.sa-side-row {{ display:flex; align-items:center; gap:8px; font-size:.84rem; padding:5px 0; }}
.sa-side-row i {{ font-style:normal; font-size:.7rem; }}

/* app bar */
.sa-appbar {{ display:flex; justify-content:space-between; align-items:center; gap:16px;
  background:{SURFACE}; border:1px solid {BORDER}; border-radius:12px; padding:18px 22px;
  margin-bottom:18px; box-shadow:0 1px 2px rgba(16,24,40,.04); }}
.sa-crumb {{ color:{INK_2}; font-size:.78rem; font-weight:500; }}
.sa-crumb b {{ color:{ACCENT}; font-weight:600; }}
.sa-appbar h1 {{ font-size:1.5rem; font-weight:700; color:{INK}; margin:2px 0 2px;
  padding:0; letter-spacing:-.015em; }}
.sa-appbar p {{ margin:0; color:{INK_2}; font-size:.9rem; }}
.sa-meta {{ display:flex; gap:8px; flex-wrap:wrap; justify-content:flex-end; }}
.sa-pill {{ display:inline-flex; align-items:center; gap:6px; padding:6px 11px;
  border-radius:999px; background:{SURFACE_2}; border:1px solid {BORDER}; color:{INK};
  font-size:.8rem; font-weight:500; white-space:nowrap; }}

/* cards */
.sa-card {{ background:{SURFACE}; border:1px solid {BORDER}; border-radius:12px;
  padding:16px 18px; height:100%; box-shadow:0 1px 2px rgba(16,24,40,.04); }}
.sa-card h3 {{ margin:0 0 2px; font-size:.95rem; font-weight:600; color:{INK}; padding:0; }}
.sa-card .sa-sub {{ color:{INK_2}; font-size:.8rem; margin-bottom:8px; }}
.sa-kpi {{ display:flex; gap:14px; align-items:flex-start; }}
.sa-kpi-icon {{ width:40px; height:40px; flex:0 0 40px; border-radius:10px;
  background:{ACCENT_TINT}; color:{ACCENT}; display:flex; align-items:center;
  justify-content:center; }}
.sa-kpi-label {{ color:{INK_2}; font-size:.8rem; font-weight:500; }}
.sa-kpi-value {{ color:{INK}; font-size:1.75rem; font-weight:700; line-height:1.15;
  margin-top:2px; letter-spacing:-.02em; }}
.sa-kpi-note {{ color:{INK_2}; font-size:.78rem; margin-top:4px; }}

/* status badge: icon + label */
.sa-badge {{ display:inline-flex; align-items:center; gap:6px; padding:3px 10px;
  border-radius:999px; font-size:.76rem; font-weight:600; }}
.sa-badge i {{ font-style:normal; font-size:.7rem; }}

/* banner */
.sa-banner {{ display:flex; gap:14px; align-items:center; border-radius:12px;
  padding:14px 18px; margin-bottom:16px; border:1px solid transparent; }}
.sa-banner .sa-bicon {{ width:38px; height:38px; flex:0 0 38px; border-radius:50%;
  display:flex; align-items:center; justify-content:center; background:#fff; }}
.sa-banner b {{ color:{INK}; font-size:1rem; display:block; font-weight:650; }}
.sa-banner span {{ color:{INK}; opacity:.8; font-size:.88rem; }}

.sa-section {{ display:flex; align-items:baseline; justify-content:space-between;
  margin:22px 0 10px; }}
.sa-section h3 {{ margin:0; padding:0; font-size:1.02rem; color:{INK}; font-weight:650; }}
.sa-section .sa-sub {{ color:{INK_2}; font-size:.82rem; }}

.sa-list {{ margin:4px 0 0; padding-left:0; list-style:none; }}
.sa-list li {{ color:{INK}; font-size:.88rem; padding:8px 0 8px 18px; position:relative;
  border-top:1px solid {BORDER}; }}
.sa-list li:first-child {{ border-top:none; }}
.sa-list li:before {{ content:""; position:absolute; left:2px; top:15px; width:6px;
  height:6px; border-radius:50%; background:{ACCENT}; }}
.sa-empty {{ background:{SURFACE}; border:1px dashed #cdd5df; border-radius:12px;
  padding:26px; color:{INK_2}; text-align:center; }}

/* chips, checklist rows, steps */
.sa-chip {{ display:inline-block; padding:3px 10px; margin:0 6px 6px 0; border-radius:999px;
  background:{ACCENT_TINT}; color:#1757ac; font-size:.8rem; font-weight:600; }}
.sa-row {{ display:flex; flex-wrap:wrap; gap:6px 14px; align-items:center; padding:10px 0;
  border-top:1px solid {BORDER}; color:{INK}; font-size:.88rem; }}
.sa-row:first-of-type {{ border-top:none; }}
.sa-row b {{ min-width:80px; }}
.sa-step {{ display:flex; gap:10px; align-items:center; margin:18px 0 8px; }}
.sa-step i {{ font-style:normal; width:26px; height:26px; border-radius:50%;
  background:{ACCENT}; color:#fff; font-size:.8rem; font-weight:700;
  display:flex; align-items:center; justify-content:center; }}
.sa-step b {{ color:{INK}; font-size:1rem; font-weight:650; }}
.sa-hint {{ color:{INK_2}; font-size:.84rem; margin:-2px 0 10px 36px; }}

/* quick-action links */
a[data-testid="stPageLink-NavLink"] {{ background:{SURFACE}; border:1px solid {BORDER};
  border-radius:12px; padding:14px 16px; box-shadow:0 1px 2px rgba(16,24,40,.04); }}
a[data-testid="stPageLink-NavLink"]:hover {{ border-color:{ACCENT}; background:{SURFACE}; }}
a[data-testid="stPageLink-NavLink"] p {{ font-weight:600; }}

/* widgets */
div[data-testid="stVerticalBlockBorderWrapper"] {{ background:{SURFACE}; }}
div[data-testid="stExpander"] details {{ background:{SURFACE}; border-radius:12px; }}
div[data-testid="stDataFrame"] {{ border-radius:10px; }}
.stTabs [data-baseweb="tab-list"] {{ gap:4px; }}
.stTabs [data-baseweb="tab"] {{ padding:8px 14px; border-radius:8px 8px 0 0; }}
.stTabs [aria-selected="true"] p {{ font-weight:650; }}
div[data-testid="stFileUploader"] section {{ background:{SURFACE}; }}
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def page_header(crumb: str, title: str, subtitle: str = "") -> None:
    now = pd.Timestamp.now(tz="UTC")
    meta = (
        f'<span class="sa-pill">{icon("clock", INK_2, 14)}{now:%a %d %b %Y}</span>'
        f'<span class="sa-pill">{icon("activity", INK_2, 14)}Updated '
        f"{now:%H:%M} UTC</span>"
    )
    st.markdown(
        f'<div class="sa-appbar"><div><div class="sa-crumb">SafetyAI / '
        f"<b>{html.escape(crumb)}</b></div><h1>{html.escape(title)}</h1>"
        f'<p>{html.escape(subtitle)}</p></div><div class="sa-meta">{meta}</div></div>',
        unsafe_allow_html=True,
    )


def badge(status: str, label: str) -> str:
    color, glyph = STATUS[status]
    return (
        f'<span class="sa-badge" style="background:{STATUS_TINT[status]};'
        f'color:{STATUS_TEXT[status]}"><i style="color:{color}">{glyph}</i>'
        f"{html.escape(label)}</span>"
    )


def kpi(
    label: str,
    value: str,
    note: str = "",
    status: str | None = None,
    status_label: str = "",
    icon_name: str | None = None,
) -> None:
    extra = f'<div style="margin-top:8px">{badge(status, status_label)}</div>' if status else ""
    note_html = f'<div class="sa-kpi-note">{html.escape(note)}</div>' if note else ""
    ic = f'<div class="sa-kpi-icon">{icon(icon_name, ACCENT, 20)}</div>' if icon_name else ""
    st.markdown(
        f'<div class="sa-card"><div class="sa-kpi">{ic}<div>'
        f'<div class="sa-kpi-label">{html.escape(label)}</div>'
        f'<div class="sa-kpi-value">{html.escape(value)}</div>{note_html}{extra}'
        f"</div></div></div>",
        unsafe_allow_html=True,
    )


def card(title: str, subtitle: str = "", body_html: str = "") -> None:
    sub = f'<div class="sa-sub">{html.escape(subtitle)}</div>' if subtitle else ""
    st.markdown(
        f'<div class="sa-card"><h3>{html.escape(title)}</h3>{sub}{body_html}</div>',
        unsafe_allow_html=True,
    )


def section(title: str, subtitle: str = "") -> None:
    sub = f'<span class="sa-sub">{html.escape(subtitle)}</span>' if subtitle else ""
    st.markdown(
        f'<div class="sa-section"><h3>{html.escape(title)}</h3>{sub}</div>', unsafe_allow_html=True
    )


def bullet_list(items: list[str]) -> str:
    return '<ul class="sa-list">' + "".join(f"<li>{html.escape(i)}</li>" for i in items) + "</ul>"


def empty_state(message_html: str) -> None:
    st.markdown(f'<div class="sa-empty">{message_html}</div>', unsafe_allow_html=True)


def banner(status: str, title: str, text: str = "") -> None:
    color, _ = STATUS[status]
    st.markdown(
        f'<div class="sa-banner" style="background:{STATUS_TINT[status]};'
        f'border-color:{color}55"><div class="sa-bicon">'
        f"{icon(STATUS_ICON[status], color, 20)}</div><div>"
        f"<b>{html.escape(title)}</b><span>{html.escape(text)}</span></div></div>",
        unsafe_allow_html=True,
    )


def chips_html(items: list[str]) -> str:
    return "".join(f'<span class="sa-chip">{html.escape(i)}</span>' for i in items)


def check_item(state: str, label: str) -> str:
    """One checklist entry. state: ok | bad | unknown. Icon + words, never colour alone."""
    status, glyph = {"ok": ("good", "✓"), "bad": ("critical", "✕"), "unknown": ("warning", "?")}[
        state
    ]
    return (
        f'<span style="display:inline-flex;gap:5px;align-items:center">'
        f'<i style="font-style:normal;color:{STATUS_TEXT[status]};font-weight:700">'
        f"{glyph}</i>{html.escape(label)}</span>"
    )


def step(number: int, title: str, hint: str = "") -> None:
    hint_html = f'<div class="sa-hint">{html.escape(hint)}</div>' if hint else ""
    st.markdown(
        f'<div class="sa-step"><i>{number}</i><b>{html.escape(title)}</b></div>{hint_html}',
        unsafe_allow_html=True,
    )


def sidebar_status(rows: list[tuple[str, bool]]) -> None:
    body = "".join(
        f'<div class="sa-side-row"><i style="color:{STATUS["good" if ok else "warning"][0]}">'
        f"{STATUS['good' if ok else 'warning'][1]}</i>{html.escape(name)} · "
        f"{'ready' if ok else 'missing'}</div>"
        for name, ok in rows
    )
    st.sidebar.markdown(
        f'<div class="sa-side-title">System status</div>{body}', unsafe_allow_html=True
    )


def style_fig(fig, height: int = 300, legend: bool = False):
    """Chart chrome: white surface, hairline grid, recessive axes, system font."""
    fig.update_layout(
        height=height,
        margin=dict(l=8, r=12, t=8, b=8),
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        font=dict(family=FONT, color=INK_2, size=12),
        hoverlabel=dict(bgcolor=SURFACE, bordercolor=BORDER, font=dict(color=INK, family=FONT)),
        showlegend=legend,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            x=0,
            font=dict(color=INK_2),
            bgcolor="rgba(0,0,0,0)",
        ),
        bargap=0.3,
    )
    fig.update_xaxes(
        gridcolor=GRID,
        linecolor=AXIS,
        zeroline=False,
        showline=True,
        tickfont=dict(color=INK_2),
        title_font=dict(color=INK_2),
    )
    fig.update_yaxes(
        gridcolor=GRID,
        linecolor=AXIS,
        zeroline=False,
        showline=False,
        tickfont=dict(color=INK_2),
        title_font=dict(color=INK_2),
    )
    return fig


def risk_gauge(value: float, threshold: float, status: str):
    """Failure-risk gauge: status-coloured bar (shipped with a text verdict), alarm marker."""
    import plotly.graph_objects as go

    color, _ = STATUS[status]
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=value * 100,
            number=dict(suffix="%", font=dict(size=40, color=INK, family=FONT), valueformat=".0f"),
            gauge=dict(
                axis=dict(
                    range=[0, 100],
                    ticksuffix="%",
                    tickcolor=AXIS,
                    tickwidth=1,
                    tickfont=dict(color=INK_2, size=11),
                    dtick=25,
                ),
                bar=dict(color=color, thickness=0.32),
                bgcolor=SURFACE_2,
                borderwidth=0,
                threshold=dict(
                    line=dict(color=INK, width=3), thickness=0.85, value=threshold * 100
                ),
            ),
        )
    )
    fig.update_layout(
        height=250,
        margin=dict(l=40, r=40, t=40, b=16),
        paper_bgcolor=SURFACE,
        font=dict(family=FONT),
    )
    return fig


PLOTLY_CONFIG = {"displayModeBar": False, "responsive": True}
