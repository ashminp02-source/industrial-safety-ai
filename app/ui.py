# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 ashminp02
"""Design system for the SafetyAI dashboard.

Two themes, dark (default) and light, chosen by the user. Streamlit's own light/dark
switch styles the widgets; every custom element here uses CSS variables written with
``light-dark()``, so cards, badges and banners follow the active theme instantly.

Charts use one series hue, ``#2f86eb``, validated against both the white and the dark
card surface (all palette checks pass in both modes). Status colours (good / warning /
serious / critical) are reserved and always come with an icon and a text label.
"""

from __future__ import annotations

import html
import json

import pandas as pd
import streamlit as st

# ---- tokens (CSS variables for HTML; fixed values for Plotly) --------------------------
INK = "var(--sa-ink)"
INK_2 = "var(--sa-ink2)"
SERIES_1 = "#2f86eb"  # the one data hue, valid on light and dark surfaces
CHART_INK = "#7b8799"  # tick labels / annotations, readable on both surfaces
CHART_GRID = "rgba(123,135,153,0.18)"
CHART_AXIS = "rgba(123,135,153,0.45)"
FONT = '"Source Sans", "Source Sans Pro", "Segoe UI", system-ui, sans-serif'

STATUS = {  # reserved: never used for a data series
    "good": ("#0aac23", "●"),
    "warning": ("#fbb315", "▲"),
    "serious": ("#f18a59", "◆"),
    "critical": ("#dc3c3d", "■"),
}
LEVEL_STATUS = {"OK": "good", "WARNING": "warning", "CRITICAL": "critical"}

# Line icons (24x24, stroke). Each status has its own shape, so state never relies on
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


CSS = """
<style>
.stApp {
  --sa-page: light-dark(#f4f6f9, #0a1120);
  --sa-surface: light-dark(#ffffff, #111a2b);
  --sa-surface2: light-dark(#f1f4f8, #17233a);
  --sa-border: light-dark(#e3e8ef, rgba(148,163,184,.16));
  --sa-ink: light-dark(#1b2333, #e7ecf4);
  --sa-ink2: light-dark(#5f6b7a, #94a3b8);
  --sa-accent: light-dark(#257de0, #4c9bf5);
  --sa-accent-tint: light-dark(#e9f2fd, rgba(47,134,235,.16));
  --sa-accent-ink: light-dark(#1757ac, #8cc0fa);
  --sa-shadow: light-dark(0 1px 2px rgba(16,24,40,.05), 0 1px 0 rgba(255,255,255,.03) inset);
  --sa-hero: light-dark(linear-gradient(135deg,#ffffff 0%,#eef5ff 100%),
                        linear-gradient(135deg,#111a2b 0%,#0f2340 100%));
}
.stApp { background: var(--sa-page); }
header[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 1.2rem; padding-bottom: 3rem; max-width: 1360px; }

/* navigation (navy in both themes) */
section[data-testid="stSidebar"] p, section[data-testid="stSidebar"] span { color: #d6deea; }
section[data-testid="stSidebar"] [data-testid="stNavSectionHeader"] { color: #7f90a8;
  text-transform: uppercase; font-size: .7rem; letter-spacing: .08em; font-weight: 600; }
section[data-testid="stSidebar"] [data-testid="stSidebarNavLink"] { border-radius: 8px; }
section[data-testid="stSidebar"] [data-testid="stSidebarNavLink"][aria-current="page"] {
  background: rgba(47,134,235,.20); box-shadow: inset 3px 0 0 #2f86eb; }
.sa-side-title { color:#7f90a8 !important; font-size:.7rem; letter-spacing:.08em;
  text-transform:uppercase; font-weight:600; margin:6px 0 8px; }
.sa-side-row { display:flex; align-items:center; gap:8px; font-size:.84rem; padding:4px 0; }
.sa-side-row i { font-style:normal; font-size:.7rem; }

/* theme buttons: the active one is highlighted from the page's colour scheme. The values
   are registered colours, so they are computed on .stApp (whose scheme follows the theme)
   and inherited by the sidebar (which is navy in both themes). */
@property --sa-on-dark { syntax: "<color>"; inherits: true; initial-value: transparent; }
@property --sa-on-light { syntax: "<color>"; inherits: true; initial-value: transparent; }
@property --sa-on-dark-edge { syntax: "<color>"; inherits: true; initial-value: #24324a; }
@property --sa-on-light-edge { syntax: "<color>"; inherits: true; initial-value: #24324a; }
.stApp { --sa-on-dark: light-dark(transparent, rgba(47,134,235,.24));
  --sa-on-light: light-dark(rgba(47,134,235,.24), transparent);
  --sa-on-dark-edge: light-dark(#24324a, #2f86eb);
  --sa-on-light-edge: light-dark(#2f86eb, #24324a); }
.st-key-sa_theme_dark button { background:var(--sa-on-dark);
  border:1px solid var(--sa-on-dark-edge); }
.st-key-sa_theme_light button { background:var(--sa-on-light);
  border:1px solid var(--sa-on-light-edge); }

/* app bar */
.sa-appbar { display:flex; justify-content:space-between; align-items:center; gap:16px;
  background:var(--sa-hero); border:1px solid var(--sa-border); border-radius:14px;
  padding:20px 24px; margin-bottom:18px; box-shadow:var(--sa-shadow); }
.sa-crumb { color:var(--sa-ink2); font-size:.78rem; font-weight:500; }
.sa-crumb b { color:var(--sa-accent); font-weight:600; }
.sa-appbar h1 { font-size:1.55rem; font-weight:700; color:var(--sa-ink); margin:2px 0;
  padding:0; letter-spacing:-.015em; }
.sa-appbar p { margin:0; color:var(--sa-ink2); font-size:.9rem; }
.sa-meta { display:flex; gap:8px; flex-wrap:wrap; justify-content:flex-end; }
.sa-pill { display:inline-flex; align-items:center; gap:6px; padding:6px 11px;
  border-radius:999px; background:var(--sa-surface2); border:1px solid var(--sa-border);
  color:var(--sa-ink); font-size:.8rem; font-weight:500; white-space:nowrap; }
.sa-pill svg { color: var(--sa-ink2); }

/* cards */
.sa-card { background:var(--sa-surface); border:1px solid var(--sa-border);
  border-radius:12px; padding:16px 18px; height:100%; box-shadow:var(--sa-shadow);
  transition:border-color .15s ease; }
.sa-card:hover { border-color: light-dark(#c9d6e6, rgba(148,163,184,.32)); }
.sa-card h3 { margin:0 0 2px; font-size:.95rem; font-weight:600; color:var(--sa-ink);
  padding:0; }
.sa-card .sa-sub { color:var(--sa-ink2); font-size:.8rem; margin-bottom:8px; }
.sa-kpi { display:flex; gap:14px; align-items:flex-start; }
.sa-kpi-icon { width:40px; height:40px; flex:0 0 40px; border-radius:10px;
  background:var(--sa-accent-tint); color:var(--sa-accent); display:flex;
  align-items:center; justify-content:center; }
.sa-kpi-label { color:var(--sa-ink2); font-size:.8rem; font-weight:500; }
.sa-kpi-value { color:var(--sa-ink); font-size:1.75rem; font-weight:700; line-height:1.15;
  margin-top:2px; letter-spacing:-.02em; }
.sa-kpi-note { color:var(--sa-ink2); font-size:.78rem; margin-top:4px; }

/* status tones: tinted background, readable text, the status colour on the icon */
.sa-tone-good { --sa-tone:#0aac23; background:light-dark(#e9f7ec, rgba(10,172,35,.13));
  color:light-dark(#006c10, #74dc83); }
.sa-tone-warning { --sa-tone:#fbb315; background:light-dark(#fff6df, rgba(251,179,21,.13));
  color:light-dark(#8a5a00, #fcd06a); }
.sa-tone-serious { --sa-tone:#f18a59; background:light-dark(#fdeee6, rgba(241,138,89,.14));
  color:light-dark(#a2461b, #f7b393); }
.sa-tone-critical { --sa-tone:#dc3c3d; background:light-dark(#fdeced, rgba(220,60,61,.15));
  color:light-dark(#b42324, #f59a9b); }
.sa-badge { display:inline-flex; align-items:center; gap:6px; padding:3px 10px;
  border-radius:999px; font-size:.76rem; font-weight:600; }
.sa-badge i { font-style:normal; font-size:.7rem; color:var(--sa-tone); }

/* banner */
.sa-banner { display:flex; gap:14px; align-items:center; border-radius:12px;
  padding:14px 18px; margin-bottom:16px;
  border:1px solid color-mix(in srgb, var(--sa-tone) 35%, transparent); }
.sa-banner .sa-bicon { width:38px; height:38px; flex:0 0 38px; border-radius:50%;
  display:flex; align-items:center; justify-content:center; color:var(--sa-tone);
  background:var(--sa-surface); }
.sa-banner b { color:var(--sa-ink); font-size:1rem; display:block; font-weight:650; }
.sa-banner span { color:var(--sa-ink); opacity:.82; font-size:.88rem; }

.sa-section { display:flex; align-items:baseline; justify-content:space-between;
  margin:22px 0 10px; }
.sa-section h3 { margin:0; padding:0; font-size:1.02rem; color:var(--sa-ink);
  font-weight:650; }
.sa-section .sa-sub { color:var(--sa-ink2); font-size:.82rem; }

.sa-list { margin:4px 0 0; padding-left:0; list-style:none; }
.sa-list li { color:var(--sa-ink); font-size:.88rem; padding:8px 0 8px 18px;
  position:relative; border-top:1px solid var(--sa-border); }
.sa-list li:first-child { border-top:none; }
.sa-list li:before { content:""; position:absolute; left:2px; top:15px; width:6px;
  height:6px; border-radius:50%; background:var(--sa-accent); }
.sa-empty { background:var(--sa-surface); border:1px dashed var(--sa-border);
  border-radius:12px; padding:26px; color:var(--sa-ink2); text-align:center; }

/* chips, checklist rows, steps */
.sa-chip { display:inline-block; padding:3px 10px; margin:0 6px 6px 0; border-radius:999px;
  background:var(--sa-accent-tint); color:var(--sa-accent-ink); font-size:.8rem;
  font-weight:600; }
.sa-muted { color: var(--sa-ink2); }
.sa-row { display:flex; flex-wrap:wrap; gap:6px 14px; align-items:center; padding:10px 0;
  border-top:1px solid var(--sa-border); color:var(--sa-ink); font-size:.88rem; }
.sa-row:first-of-type { border-top:none; }
.sa-row b { min-width:80px; }
.sa-check { display:inline-flex; gap:5px; align-items:center; }
.sa-check i { font-style:normal; font-weight:700; background:none !important; }
.sa-step { display:flex; gap:10px; align-items:center; margin:18px 0 8px; }
.sa-step i { font-style:normal; width:26px; height:26px; border-radius:50%;
  background:var(--sa-accent); color:#fff; font-size:.8rem; font-weight:700;
  display:flex; align-items:center; justify-content:center; }
.sa-step b { color:var(--sa-ink); font-size:1rem; font-weight:650; }
.sa-hint { color:var(--sa-ink2); font-size:.84rem; margin:-2px 0 10px 36px; }

/* help page */
.sa-guide { display:grid; grid-template-columns:repeat(auto-fit,minmax(240px,1fr)); gap:14px; }
.sa-guide .sa-card h3 { display:flex; gap:8px; align-items:center; }
.sa-guide .sa-card h3 svg { color: var(--sa-accent); margin-right:8px; vertical-align:-3px; }
.sa-guide .sa-card h3 .sa-num { margin-right:8px; }
.sa-guide .sa-card p { color:var(--sa-ink2); font-size:.86rem; margin:6px 0 0; }
.sa-num { display:inline-flex; width:22px; height:22px; border-radius:50%;
  background:var(--sa-accent); color:#fff !important; font-size:.75rem; font-weight:700;
  align-items:center; justify-content:center; flex:0 0 22px; }

/* quick-action links */
.stMain a[data-testid="stPageLink-NavLink"] { background:var(--sa-surface);
  border:1px solid var(--sa-border); border-radius:12px; padding:14px 16px;
  box-shadow:var(--sa-shadow); }
.stMain a[data-testid="stPageLink-NavLink"]:hover { border-color:var(--sa-accent);
  background:var(--sa-surface); }
.stMain a[data-testid="stPageLink-NavLink"] p { font-weight:600; }

/* widgets */
.stMain div[data-testid="stVerticalBlockBorderWrapper"] { background:var(--sa-surface);
  border-color: var(--sa-border); }
div[data-testid="stExpander"] details { background:var(--sa-surface); border-radius:12px; }
div[data-testid="stDataFrame"] { border-radius:10px; }
.stTabs [data-baseweb="tab-list"] { gap:4px; }
.stTabs [data-baseweb="tab"] { padding:8px 14px; }
.stTabs [aria-selected="true"] p { font-weight:650; }
div[data-testid="stFileUploader"] section { background:var(--sa-surface); }
.st-key-sa_theme_script, .st-key-sa_cookie_script, .st-key-sa_demo_cookie { display:none; }
/* Narrow screens: KPI cards and quick actions wrap to 2 per row instead of squeezing. */
.stMain [data-testid="stHorizontalBlock"]:has(.sa-kpi),
.stMain [data-testid="stHorizontalBlock"]:has([data-testid="stPageLink"]) {
  flex-wrap: wrap; row-gap: 1rem; }
.stMain [data-testid="stHorizontalBlock"]:has(.sa-kpi) > [data-testid="stColumn"],
.stMain [data-testid="stHorizontalBlock"]:has([data-testid="stPageLink"])
  > [data-testid="stColumn"] {
  min-width: 230px; flex: 1 1 230px; }
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def page_header(crumb: str, title: str, subtitle: str = "") -> None:
    now = pd.Timestamp.now(tz="UTC")
    meta = (
        f'<span class="sa-pill">{icon("clock", "currentColor", 14)}{now:%a %d %b %Y}</span>'
        f'<span class="sa-pill">{icon("activity", "currentColor", 14)}Updated '
        f"{now:%H:%M} UTC</span>"
    )
    st.markdown(
        f'<div class="sa-appbar"><div><div class="sa-crumb">SafetyAI / '
        f"<b>{html.escape(crumb)}</b></div><h1>{html.escape(title)}</h1>"
        f'<p>{html.escape(subtitle)}</p></div><div class="sa-meta">{meta}</div></div>',
        unsafe_allow_html=True,
    )


def badge(status: str, label: str) -> str:
    _, glyph = STATUS[status]
    return f'<span class="sa-badge sa-tone-{status}"><i>{glyph}</i>{html.escape(label)}</span>'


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
    ic = ""
    if icon_name:
        ic = f'<div class="sa-kpi-icon">{icon(icon_name, "currentColor", 20)}</div>'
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
        f'<div class="sa-section"><h3>{html.escape(title)}</h3>{sub}</div>',
        unsafe_allow_html=True,
    )


def bullet_list(items: list[str]) -> str:
    return '<ul class="sa-list">' + "".join(f"<li>{html.escape(i)}</li>" for i in items) + "</ul>"


def empty_state(message_html: str) -> None:
    st.markdown(f'<div class="sa-empty">{message_html}</div>', unsafe_allow_html=True)


def banner(status: str, title: str, text: str = "") -> None:
    st.markdown(
        f'<div class="sa-banner sa-tone-{status}"><div class="sa-bicon">'
        f"{icon(STATUS_ICON[status], 'currentColor', 20)}</div><div>"
        f"<b>{html.escape(title)}</b><span>{html.escape(text)}</span></div></div>",
        unsafe_allow_html=True,
    )


def guide_cards(items: list[tuple[str, str, str]]) -> None:
    """Grid of cards: (icon name or step number, title, text)."""
    cards = []
    for ic, title, text in items:
        head = f'<span class="sa-num">{ic}</span>' if ic.isdigit() else icon(ic, "currentColor")
        cards.append(
            f'<div class="sa-card"><h3>{head}{html.escape(title)}</h3>'
            f"<p>{html.escape(text)}</p></div>"
        )
    st.markdown(f'<div class="sa-guide">{"".join(cards)}</div>', unsafe_allow_html=True)


def chips_html(items: list[str]) -> str:
    return "".join(f'<span class="sa-chip">{html.escape(i)}</span>' for i in items)


def check_item(state: str, label: str) -> str:
    """One checklist entry. state: ok | bad | unknown. Icon + words, never colour alone."""
    status, glyph = {"ok": ("good", "✓"), "bad": ("critical", "✕"), "unknown": ("warning", "?")}[
        state
    ]
    return (
        f'<span class="sa-check"><i class="sa-tone-{status}">{glyph}</i>{html.escape(label)}</span>'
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


# ---- theme switch ----------------------------------------------------------------------
THEMES = ("Dark", "Light")


def _apply_theme_js(name: str | None) -> str:
    """Script that picks a theme in Streamlit's own main menu (the official switch).

    ``name`` set: the user just chose it; remember it in the browser and apply it.
    ``name`` None: apply the remembered choice, or Dark for a first-time visitor.
    """
    return f"""
<script>
(function() {{
  const doc = window.parent.document, ls = window.parent.localStorage, KEY = "safetyai-theme";
  const chosen = {json.dumps(name)};
  if (chosen) ls.setItem(KEY, chosen);
  const want = chosen || ls.getItem(KEY) || "Dark";
  const pick = (label, menu) => {{
    const el = [...doc.querySelectorAll('[data-testid="stMainMenuList"] *')].find(e =>
      [...e.childNodes].some(n => n.nodeType === 3 && n.textContent.trim() === label));
    if (!el) {{ menu.click(); return false; }}
    (el.closest('button,[role="radio"],[role="menuitem"],[role="option"],li') || el).click();
    return true;
  }};
  let tries = 0;
  const run = () => {{
    const app = doc.querySelector(".stApp");
    const menu = doc.querySelector('[data-testid="stMainMenu"] button');
    if (!app || !menu) {{ if (tries++ < 40) setTimeout(run, 150); return; }}
    if (getComputedStyle(app).colorScheme === want.toLowerCase()) return;
    menu.click();
    setTimeout(() => {{
      if (!pick(want, menu)) {{ if (tries++ < 40) setTimeout(run, 300); return; }}
      setTimeout(() => doc.dispatchEvent(new KeyboardEvent("keydown",
        {{ key: "Escape", code: "Escape", keyCode: 27, bubbles: true }})), 200);
      setTimeout(() => menu.blur(), 300);
    }}, 150);
  }};
  run();
}})();
</script>"""


def run_script(script: str, key: str = "sa_theme_script") -> None:
    """Run a small trusted script of our own in a hidden frame (st.iframe, or components)."""
    with st.container(key=key):  # hidden by CSS; the script still runs
        if hasattr(st, "iframe"):
            st.iframe(script, height=1)
        else:  # older Streamlit
            import streamlit.components.v1 as components

            components.html(script, height=0)


def set_cookie_script(name: str, value: str, days: int = 365) -> str:
    return (
        "<script>window.parent.document.cookie = "
        f"{json.dumps(f'{name}={value}; path=/; max-age={days * 86400}; SameSite=Lax')};"
        "</script>"
    )


def theme_switch() -> None:
    """Dark / Light buttons in the sidebar. Dark is the default for first-time visitors;
    a user's choice is remembered in their browser. The active button is highlighted by
    CSS from the page's colour scheme, so it is always right without a rerun."""

    def _choose(name: str) -> None:
        st.session_state["sa_theme_pending"] = name

    st.sidebar.markdown('<div class="sa-side-title">Appearance</div>', unsafe_allow_html=True)
    c1, c2 = st.sidebar.columns(2)
    c1.button(
        "Dark",
        key="sa_theme_dark",
        icon=":material/dark_mode:",
        on_click=_choose,
        args=("Dark",),
        width="stretch",
    )
    c2.button(
        "Light",
        key="sa_theme_light",
        icon=":material/light_mode:",
        on_click=_choose,
        args=("Light",),
        width="stretch",
    )
    pending = st.session_state.pop("sa_theme_pending", None)
    with st.sidebar:
        if pending:
            run_script(_apply_theme_js(pending))
        elif "sa_theme_init" not in st.session_state:
            st.session_state["sa_theme_init"] = True
            run_script(_apply_theme_js(None))


# ---- charts ------------------------------------------------------------------------------
def style_fig(fig, height: int = 300, legend: bool = False):
    """Chart chrome: transparent surface (follows the theme), hairline grid, quiet axes."""
    fig.update_layout(
        height=height,
        margin=dict(l=8, r=12, t=8, b=8),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT, size=12),
        showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, bgcolor="rgba(0,0,0,0)"),
        bargap=0.3,
    )
    fig.update_xaxes(gridcolor=CHART_GRID, linecolor=CHART_AXIS, zeroline=False, showline=True)
    fig.update_yaxes(gridcolor=CHART_GRID, linecolor=CHART_AXIS, zeroline=False, showline=False)
    return fig


def risk_gauge(value: float, threshold: float, status: str):
    """Failure-risk gauge: status-coloured bar (shipped with a text verdict), alarm marker."""
    import plotly.graph_objects as go

    color, _ = STATUS[status]
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=value * 100,
            number=dict(suffix="%", font=dict(size=40, family=FONT), valueformat=".0f"),
            gauge=dict(
                axis=dict(
                    range=[0, 100],
                    ticksuffix="%",
                    tickcolor=CHART_AXIS,
                    tickwidth=1,
                    tickfont=dict(color=CHART_INK, size=11),
                    dtick=25,
                ),
                bar=dict(color=color, thickness=0.32),
                bgcolor=CHART_GRID,
                borderwidth=0,
                steps=[dict(range=[threshold * 100, 100], color="rgba(220,60,61,0.22)")],
                threshold=dict(
                    line=dict(color="#dc3c3d", width=3), thickness=1, value=threshold * 100
                ),
            ),
        )
    )
    fig.update_layout(
        height=250,
        margin=dict(l=40, r=40, t=40, b=16),
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT),
    )
    return fig


PLOTLY_CONFIG = {"displayModeBar": False, "responsive": True}
