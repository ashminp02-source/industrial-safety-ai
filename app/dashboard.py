# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 ashminp02
"""SafetyAI control-room dashboard.  Run: ``python -m streamlit run app/dashboard.py``"""

from __future__ import annotations

import json
import os
import re
import secrets
import shutil
import tempfile
import time
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import ui

from safetyai import __version__
from safetyai.config import MAINTENANCE_MODEL_PATH, PPE_WEIGHTS_PATH, REPORTS_DIR, ROOT
from safetyai.events import DEFAULT_DB, Incident, IncidentStore
from safetyai.maintenance.data import simulate_ai4i
from safetyai.uploads import (
    MAX_VIDEO_BYTES,
    UploadError,
    check_size,
    clean_name,
    decode_image,
    read_csv_limited,
)
from safetyai.vision.compliance import describe_issue

APP_DIR = Path(__file__).resolve().parent
ASSETS = APP_DIR / "assets"
SAMPLES = {
    "Warehouse": APP_DIR.parent / "docs" / "images" / "demo_warehouse.jpg",
    "Forklift area": APP_DIR.parent / "docs" / "images" / "demo_forklift.jpg",
}
SNAPSHOT_DIR = REPORTS_DIR / "snapshots"
# Public demo (e.g. Hugging Face): each visitor gets a private, temporary incident log.
# Streamlit Community Cloud runs apps from /mount/src, so a public deployment is always a demo.
ON_STREAMLIT_CLOUD = Path("/mount/src").is_dir()
DEMO = ON_STREAMLIT_CLOUD or os.environ.get("SAFETYAI_DEMO", "").strip().lower() in {
    "1",
    "true",
    "yes",
}
DEMO_TTL_S = 3 * 3600
if DEMO:  # visitors see a short error message; full details go to the server log only
    st.set_option("client.showErrorDetails", "type")
# Public demo limits, so one visitor cannot slow the shared server down for everyone.
DEMO_VIDEO_BYTES = 50 * 1024 * 1024
DEMO_VIDEO_FRAMES = 1800  # about one minute at 30 frames per second

st.set_page_config(
    page_title="SafetyAI",
    page_icon=str(ASSETS / "icon.svg"),
    layout="wide",
    initial_sidebar_state="expanded",
)
ui.inject_css()

try:
    import plotly.graph_objects as go
except ImportError:  # pragma: no cover - shown in the UI
    st.error(
        "Charts need Plotly. Install it with `conda install -y plotly` "
        "(or `python -m pip install plotly`) and reload."
    )
    st.stop()


# ---- plain-language names ------------------------------------------------------------
ZONE_NAMES = {
    "construction": "Construction site",
    "welding_bay": "Welding bay",
    "warehouse": "Warehouse",
}
CLASS_NAMES = {"Person": "Person", "forklift": "Forklift"}
ACTIONS = {
    "Tool wear failure": "Replace the cutting tool.",
    "Heat dissipation failure": "Check cooling and ventilation; avoid running slowly "
    "when the machine is hot.",
    "Power failure": "Bring speed and load back into the normal range.",
    "Overstrain failure": "Reduce the load (torque) or change the worn tool.",
    "Random failure": "Do a general inspection of the machine.",
}


FEATURE_NAMES = {
    "rpm": "Spindle speed",
    "temp_diff_k": "Machine minus room temperature",
    "strain_minnm": "Tool strain (wear × load)",
    "power_w": "Power",
    "tool_wear_min": "Tool usage time",
    "torque_nm": "Load (torque)",
    "process_temp_k": "Machine temperature",
    "air_temp_k": "Room temperature",
    "type_code": "Product quality",
}
METRIC_NAMES = {
    "accuracy": "Accuracy",
    "balanced_accuracy": "Balanced accuracy",
    "roc_auc": "ROC-AUC",
    "pr_auc": "PR-AUC",
    "recall": "Failures caught (recall)",
    "precision": "Alarms correct (precision)",
}


def zone_name(zone: str) -> str:
    return ZONE_NAMES.get(zone, zone.replace("_", " ").capitalize())


def class_name(label: str) -> str:
    if label in CLASS_NAMES:
        return CLASS_NAMES[label]
    if label.startswith("no_"):
        return "No " + label[3:]
    return label.capitalize()


def to_k(celsius: float) -> float:
    return celsius + 273.15


# ---- data access ----------------------------------------------------------------------
@st.cache_resource(show_spinner="Setting up the demo: downloading and training the AI models…")
def first_run_setup() -> None:
    """Public demo only: get the models on the server's first start (runs once per server).

    The PPE weights come from the GitHub release; the machine model is trained on AI4I 2020
    (or on simulated data if the UCI website cannot be reached)."""
    from safetyai.config import ensure_dirs

    ensure_dirs()
    if not PPE_WEIGHTS_PATH.exists():
        try:
            from safetyai.vision.download import download

            download()
        except Exception as e:  # the PPE page then shows how to fix it
            print(f"PPE weights download failed: {e}")
    if not MAINTENANCE_MODEL_PATH.exists():
        from safetyai.maintenance.data import load_dataset
        from safetyai.maintenance.train import train

        try:
            df, source = load_dataset("uci"), "uci"
        except Exception as e:
            print(f"UCI download failed ({e}); training on simulated data")
            df, source = load_dataset("simulated"), "simulated"
        train(df, source=source)


@st.cache_resource(show_spinner="Loading machine model…")
def load_predictor():
    from safetyai.maintenance.predict import MaintenancePredictor

    return MaintenancePredictor() if MAINTENANCE_MODEL_PATH.exists() else None


@st.cache_resource(show_spinner="Starting the PPE camera model (first time takes ~20 s)…")
def load_detector():
    from safetyai.vision.detect import PPEDetector

    return PPEDetector()


def get_detector():
    """Detector, or a plain-language reason (and a fix) why it is unavailable."""
    if not PPE_WEIGHTS_PATH.exists():
        return None, (
            "The trained PPE model is not on this computer yet.",
            "python -m safetyai.vision.download",
        )
    try:
        return load_detector(), None
    except ImportError as e:
        return None, (
            f"The camera libraries are not installed ({e.name or e}).",
            "conda install -y -c pytorch -c conda-forge pytorch torchvision ultralytics",
        )
    except OSError as e:  # e.g. a DLL blocked by Windows Application Control
        return None, (
            f"Windows blocked the camera libraries: {e}",
            "conda install -y -c pytorch -c conda-forge pytorch torchvision ultralytics",
        )


def _prune_demo_dirs() -> None:
    """Delete demo folders of visitors who left more than DEMO_TTL_S ago."""
    for d in Path(tempfile.gettempdir()).glob("safetyai-demo-*"):
        try:
            if time.time() - d.stat().st_mtime > DEMO_TTL_S:
                shutil.rmtree(d, ignore_errors=True)
        except OSError:
            pass


def demo_id() -> str:
    """Random private id of this visitor, kept in a cookie so a page reload keeps their log."""
    cid = st.context.cookies.get("safetyai_demo", "")
    if re.fullmatch(r"[0-9a-f]{32}", cid):
        st.session_state["demo_id"] = cid
    elif "demo_id" not in st.session_state:
        st.session_state["demo_id"] = secrets.token_hex(16)
        st.session_state["demo_cookie"] = True
    return st.session_state["demo_id"]


def incident_paths() -> tuple[Path, Path]:
    """Incident database and snapshot folder. In demo mode they are private to this visitor."""
    if not DEMO:
        return DEFAULT_DB, SNAPSHOT_DIR
    d = Path(tempfile.gettempdir()) / f"safetyai-demo-{demo_id()}"
    if not d.exists():
        _prune_demo_dirs()
        d.mkdir(parents=True, exist_ok=True)
    os.utime(d)  # keep it alive while the visitor is active
    return d / "incidents.db", d / "snapshots"


def incidents() -> pd.DataFrame:
    df = IncidentStore(incident_paths()[0]).frame()
    if not df.empty:
        df["type"] = df["issue"].map(describe_issue).str.capitalize()
        df["date"] = df["ts_utc"].dt.date
    return df


def read_report(name: str) -> dict | None:
    p = REPORTS_DIR / name
    return json.loads(p.read_text()) if p.exists() else None


def maintenance_report() -> dict | None:
    return read_report("maintenance_metrics_uci.json") or read_report(
        "maintenance_metrics_simulated.json"
    )


@st.cache_data(show_spinner=False)
def todays_shift(day: int) -> pd.DataFrame:
    return simulate_ai4i(n=400, seed=day)


def plural(n: int, word: str) -> str:
    return f"{n} {word}{'' if n == 1 else 's'}"


# ---- charts ---------------------------------------------------------------------------
def bar_by_day(df: pd.DataFrame, days: int):
    end = pd.Timestamp.now(tz="UTC").normalize()
    idx = pd.date_range(end - timedelta(days=days - 1), end, freq="D").date
    counts = df.groupby("date").size().reindex(idx, fill_value=0)
    fig = go.Figure(
        go.Bar(
            x=[pd.Timestamp(d) for d in counts.index],
            y=counts.values,
            marker_color=ui.SERIES_1,
            hovertemplate="%{x|%a %d %b}<br><b>%{y} incidents</b><extra></extra>",
        )
    )
    fig.update_yaxes(rangemode="tozero", dtick=max(1, int(counts.max() // 4) or 1))
    return ui.style_fig(fig, 260)


def hbar(values: pd.Series, fmt: str, height_per_bar: int = 34, xmax: float | None = None):
    s = values.sort_values()
    fig = go.Figure(
        go.Bar(
            x=s.values,
            y=s.index,
            orientation="h",
            marker_color=ui.SERIES_1,
            text=[format(v, fmt) for v in s.values],
            textposition="outside",
            textfont=dict(color=ui.CHART_INK),
            cliponaxis=False,
            hovertemplate="%{y}<br><b>%{x:" + fmt + "}</b><extra></extra>",
        )
    )
    fig.update_xaxes(
        range=[0, (xmax or float(s.max()) or 1) * 1.15],
        showgrid=False,
        showticklabels=False,
        showline=False,
    )
    fig.update_yaxes(tickfont=dict(color=ui.CHART_INK))
    return ui.style_fig(fig, max(160, height_per_bar * len(s) + 40))


def shift_chart(shift: pd.DataFrame, threshold: float):
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=shift["UDI"],
            y=shift["risk"],
            mode="lines",
            name="Failure risk",
            line=dict(color=ui.SERIES_1, width=2),
            hovertemplate="Reading %{x}<br>Risk <b>%{y:.0%}</b><extra></extra>",
        )
    )
    failed = shift[shift["Machine failure"] == 1]
    color, _ = ui.STATUS["critical"]
    fig.add_trace(
        go.Scatter(
            x=failed["UDI"],
            y=failed["risk"],
            mode="markers",
            name="Really failed",
            marker=dict(symbol="x", size=9, color=color),
            hovertemplate="Reading %{x}<br>Really failed · risk %{y:.0%}<extra></extra>",
        )
    )
    fig.add_hline(
        y=threshold,
        line=dict(color=ui.CHART_INK, width=1, dash="dash"),
        annotation_text=f"Alarm level {threshold:.0%}",
        annotation_position="top right",
        annotation_font=dict(color=ui.CHART_INK),
    )
    fig.update_yaxes(range=[0, 1.08], tickformat=".0%")
    fig.update_xaxes(title_text="Reading number")
    return ui.style_fig(fig, 320, legend=True)


def show(fig) -> None:
    st.plotly_chart(fig, width="stretch", config=ui.PLOTLY_CONFIG)


def fix_box(problem: str, command: str) -> None:
    ui.banner("warning", "This page is not available on this computer yet", problem)
    st.markdown(
        "Open **Anaconda Prompt** in the project folder, run this, then restart the dashboard:"
    )
    st.code(command, language="bash")


# ---- pages ----------------------------------------------------------------------------
def page_overview() -> None:
    now = pd.Timestamp.now(tz="UTC")
    ui.page_header(
        "Monitor", "Site overview", f"{now:%A %d %B %Y} · what needs attention right now"
    )
    df = incidents()
    predictor = load_predictor()
    today = now.normalize()
    n_today = int((df["ts_utc"] >= today).sum()) if not df.empty else 0
    n7 = int((df["ts_utc"] >= today - timedelta(days=6)).sum()) if not df.empty else 0
    at_risk = None
    if predictor:
        shift = todays_shift(int(now.day_of_year))
        at_risk = int((predictor.predict_frame(shift) >= predictor.threshold).sum())

    if n_today:
        ui.banner(
            "critical",
            f"{plural(n_today, 'safety incident')} today",
            "Workers were seen without required PPE. Review the evidence photos "
            "on the Safety incidents page.",
        )
    elif at_risk:
        ui.banner(
            "warning",
            f"No safety incidents today · {plural(at_risk, 'machine reading')} need inspection",
            "Open Machine health to see which ones and why.",
        )
    else:
        ui.banner("good", "All clear", "No safety incidents today and no machine needs inspection.")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        ui.kpi(
            "Safety incidents today",
            str(n_today),
            "Workers missing PPE or in danger zones",
            "good" if n_today == 0 else "critical",
            "None" if n_today == 0 else "Review now",
            icon_name="shield",
        )
    with c2:
        ui.kpi(
            "Safety incidents this week",
            str(n7),
            plural(df["camera"].nunique() if not df.empty else 0, "camera") + " reporting",
            icon_name="chart",
        )
    with c3:
        if at_risk is None:
            ui.kpi("Machines to inspect", "—", "Machine model not trained yet", icon_name="gauge")
        else:
            ui.kpi(
                "Machines to inspect",
                str(at_risk),
                "Demo shift: 400 simulated readings",
                "good" if at_risk == 0 else "warning",
                "All healthy" if at_risk == 0 else "Inspect",
                icon_name="gauge",
            )
    with c4:
        top = df["type"].mode().iat[0] if not df.empty else "None yet"
        ui.kpi("Most common problem", top, "Across all recorded incidents", icon_name="alert")

    ui.section("What would you like to do?")
    a1, a2, a3 = st.columns(3)
    with a1:
        st.page_link(
            PAGES["ppe"],
            label="Check a site photo or video",
            icon=":material/photo_camera:",
            width="stretch",
        )
        st.caption("Find workers without a helmet, vest or boots.")
    with a2:
        st.page_link(
            PAGES["machine"],
            label="Check a machine",
            icon=":material/precision_manufacturing:",
            width="stretch",
        )
        st.caption("Enter sensor readings and get a failure risk.")
    with a3:
        st.page_link(
            PAGES["incidents"],
            label="Review safety incidents",
            icon=":material/report:",
            width="stretch",
        )
        st.caption("Evidence photos, filters and a CSV report.")

    if df.empty:
        ui.section("Recent incidents")
        ui.empty_state(
            "No incidents recorded yet.<br>When you save a photo or video check, or a live camera "
            "finds a worker without the required PPE, it appears here with the photo as evidence."
        )
        with st.expander("For IT: connect a live camera"):
            st.markdown(
                "Run the monitor on a webcam (`0`) or an RTSP camera URL. Confirmed "
                "violations are saved here automatically."
            )
            st.code(
                "python -m safetyai.vision.monitor --source 0 --camera gate-1 --show",
                language="bash",
            )
        return

    left, right = st.columns([3, 2])
    with left:
        ui.section("Incidents per day", "Last 14 days, all cameras")
        show(bar_by_day(df, 14))
    with right:
        ui.section("Latest evidence", "Most recent incident")
        snaps = df.dropna(subset=["snapshot"])
        snaps = snaps[snaps["snapshot"].map(lambda p: Path(p).exists())]
        if snaps.empty:
            ui.empty_state("Evidence photos of incidents appear here.")
        else:
            row = snaps.iloc[0]
            st.image(row["snapshot"], width="stretch")
            st.caption(
                f"{row['ts_utc']:%d %b %Y, %H:%M} UTC · {row['camera']} · "
                f"Worker {row['person_id']} · {row['type']}"
            )


def page_incidents() -> None:
    ui.page_header(
        "Monitor",
        "Safety incidents",
        "Every confirmed violation with an evidence photo, for audits and reports",
    )
    df = incidents()
    if df.empty:
        ui.banner(
            "good",
            "No incidents recorded yet",
            "Incidents are saved when a video check or a live camera confirms that a "
            "worker is missing PPE.",
        )
        st.page_link(PAGES["ppe"], label="Go to PPE check", icon=":material/photo_camera:")
        return

    with st.container(border=True):
        f1, f2, f3 = st.columns([2, 2, 1.4])
        cams = f1.multiselect(
            "Camera", sorted(df["camera"].unique()), default=sorted(df["camera"].unique())
        )
        types = f2.multiselect(
            "Problem", sorted(df["type"].unique()), default=sorted(df["type"].unique())
        )
        period = f3.selectbox(
            "Time period", ["Today", "Last 7 days", "Last 30 days", "All time"], index=2
        )
    days = {"Today": 1, "Last 7 days": 7, "Last 30 days": 30}.get(period)
    view = df[df["camera"].isin(cams) & df["type"].isin(types)]
    if days:
        view = view[
            view["ts_utc"] >= pd.Timestamp.now(tz="UTC").normalize() - timedelta(days=days - 1)
        ]

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        ui.kpi("Incidents", str(len(view)), period, icon_name="alert")
    with c2:
        ui.kpi(
            "Workers involved",
            str(view[["camera", "person_id"]].drop_duplicates().shape[0]),
            icon_name="users",
        )
    with c3:
        ui.kpi(
            "Cameras",
            str(view["camera"].nunique()),
            "With at least one incident",
            icon_name="video",
        )
    with c4:
        ui.kpi(
            "Helmet problems",
            str(int(view["issue"].str.endswith("helmet").sum())),
            "Missing or not visible",
            icon_name="shield",
        )

    if view.empty:
        ui.empty_state("No incidents match these filters.")
        return

    left, right = st.columns([3, 2])
    with left:
        ui.section("Incidents per day")
        show(bar_by_day(view, min(days or 30, 30) if days != 1 else 7))
    with right:
        ui.section("By problem")
        show(hbar(view["type"].value_counts(), "d", 46))

    snaps = view.dropna(subset=["snapshot"])
    snaps = snaps[snaps["snapshot"].map(lambda p: Path(p).exists())].head(6)
    if not snaps.empty:
        ui.section("Evidence photos", "Newest first")
        cols = st.columns(3)
        for i, (_, row) in enumerate(snaps.iterrows()):
            with cols[i % 3]:
                st.image(row["snapshot"], width="stretch")
                st.caption(f"{row['ts_utc']:%d %b, %H:%M} · {row['camera']} · {row['type']}")

    ui.section("All records", "Newest first")
    table = pd.DataFrame(
        {
            "Time (UTC)": view["ts_utc"].dt.strftime("%d %b %Y, %H:%M"),
            "Camera": view["camera"],
            "Area": view["zone"].map(zone_name),
            "Worker": view["person_id"],
            "Problem": view["type"],
        }
    )
    st.dataframe(table, width="stretch", hide_index=True)
    st.download_button(
        "Download report (CSV)",
        view.drop(columns=["date"]).to_csv(index=False),
        "safety_incidents.csv",
        "text/csv",
        icon=":material/download:",
    )


# ---- machine health -------------------------------------------------------------------
PRESETS = {  # temperatures in °C
    "Normal": ("M", 25.0, 35.5, 1500, 40.0, 60),
    "Overheating": ("L", 29.0, 36.5, 1300, 50.0, 100),
    "Worn tool": ("L", 25.0, 35.5, 1400, 58.0, 215),
    "Overloaded": ("M", 25.0, 35.5, 1250, 72.0, 80),
}
FIELDS = ("m_q", "m_air", "m_proc", "m_rpm", "m_torque", "m_wear")


def apply_preset(name: str) -> None:
    for key, value in zip(FIELDS, PRESETS[name]):
        st.session_state[key] = value


def verdict(level: str, has_reasons: bool) -> tuple[str, str, str]:
    if level == "CRITICAL":
        return (
            "critical",
            "Stop and inspect",
            "High chance of failure. Stop the machine and inspect it before continuing.",
        )
    if level == "WARNING":
        return (
            "warning",
            "Inspect soon",
            "Failure risk is rising. Plan an inspection in this shift.",
        )
    if has_reasons:
        return (
            "warning",
            "Keep watching",
            "Failure risk is low, but some readings are outside normal limits.",
        )
    return ("good", "Safe to run", "All readings are normal.")


def page_machine() -> None:
    ui.page_header(
        "Check",
        "Machine health",
        "Spot machines that are about to fail, before they break or hurt someone",
    )
    predictor = load_predictor()
    if predictor is None:
        fix_box(
            "The machine model has not been trained yet.",
            "python -m safetyai.maintenance.train --source uci",
        )
        return

    tab_one, tab_shift, tab_csv = st.tabs(
        ["Check one machine", "Shift overview", "Upload readings (CSV)"]
    )
    with tab_one:
        check_one_machine(predictor)
    with tab_shift:
        shift_overview(predictor)
    with tab_csv:
        score_csv(predictor)


def check_one_machine(predictor) -> None:
    from safetyai.maintenance.predict import SensorReading

    if "m_q" not in st.session_state:
        apply_preset("Normal")
    left, right = st.columns([1, 1.15], gap="large")
    with left, st.container(border=True):
        st.markdown("**Try an example**")
        cols = st.columns(2) * 2
        for col, name in zip(cols, PRESETS):
            col.button(name, on_click=apply_preset, args=(name,), width="stretch")
        st.markdown("**Or enter the current readings**")
        q = st.selectbox(
            "Product quality",
            ["L", "M", "H"],
            key="m_q",
            format_func={"L": "Low (L)", "M": "Medium (M)", "H": "High (H)"}.get,
            help="Quality class of the part being produced.",
        )
        air = st.slider("Room (air) temperature, °C", 22.0, 32.0, step=0.1, key="m_air")
        proc = st.slider(
            "Machine temperature, °C",
            32.0,
            41.0,
            step=0.1,
            key="m_proc",
            help="Temperature of the machining process.",
        )
        rpm = st.slider("Spindle speed, rpm", 1150, 2900, step=10, key="m_rpm")
        torque = st.slider("Load (torque), Nm", 3.0, 77.0, step=0.5, key="m_torque")
        wear = st.slider(
            "Tool used for, minutes",
            0,
            255,
            step=1,
            key="m_wear",
            help="Minutes since the cutting tool was last changed.",
        )

    a = predictor.assess(SensorReading(q, to_k(air), to_k(proc), rpm, torque, wear))
    status, title, text = verdict(a.alert_level, bool(a.reasons))
    with right:
        ui.banner(status, title, text)
        with st.container(border=True):
            st.markdown("**Failure risk**")
            show(ui.risk_gauge(a.failure_probability, predictor.threshold, status))
            st.caption(f"Red zone = alarm: flagged at {predictor.threshold:.0%} risk or more.")
        why = a.reasons or ["All readings are inside normal operating limits."]
        if a.likely_failure_modes:
            why = [f"Likely problem: {m.lower()}" for m in a.likely_failure_modes] + why
        todo = [ACTIONS.get(m, "Inspect the machine.") for m in a.likely_failure_modes]
        if not todo:
            todo = (
                ["Keep the machine running and check again later."]
                if status == "good"
                else ["Bring the readings above back to normal, or plan a check."]
            )
        ui.card("Why", "", ui.bullet_list(why))
        st.markdown("")
        ui.card("What to do", "", ui.bullet_list(todo))


def shift_overview(predictor) -> None:
    st.caption(
        "Demo data: sensor readings simulated with the published AI4I 2020 rules. "
        "Connected to a plant, these would be your machines' live readings."
    )
    c1, c2 = st.columns([3, 1])
    n = c1.slider("Readings in the shift", 100, 1000, 400, 50)
    st.session_state.setdefault("shift_seed", 7)
    c2.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
    if c2.button("Simulate another shift", icon=":material/refresh:", width="stretch"):
        st.session_state.shift_seed += 1
    shift = simulate_ai4i(n=n, seed=int(st.session_state.shift_seed))
    scored = predictor.assess_frame(shift)
    shift["risk"] = scored["failure_probability"]
    flagged = scored[scored["failure_probability"] >= predictor.threshold]
    caught = int(flagged["Machine failure"].sum())
    total = int(shift["Machine failure"].sum())

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        ui.kpi("Readings checked", str(n), icon_name="activity")
    with k2:
        ui.kpi(
            "Flagged for inspection",
            str(len(flagged)),
            "",
            "good" if flagged.empty else "warning",
            "All healthy" if flagged.empty else "Inspect",
            icon_name="wrench",
        )
    with k3:
        ui.kpi(
            "Real failures caught",
            f"{caught} of {total}",
            f"{caught / total:.0%} caught in advance" if total else "No failures",
            icon_name="target",
        )
    with k4:
        ui.kpi(
            "False alarms",
            str(len(flagged) - caught),
            "Flagged but did not fail",
            icon_name="alert",
        )

    ui.section("Inspect these first", "Highest risk at the top")
    if flagged.empty:
        ui.empty_state("No machine needs inspection in this shift.")
    else:
        top = flagged.sort_values("failure_probability", ascending=False)
        why = top["likely_failure_modes"].where(top["likely_failure_modes"] != "", top["reasons"])
        st.dataframe(
            pd.DataFrame(
                {
                    "Reading": top["UDI"],
                    "Machine": top["Product ID"],
                    "Failure risk": top["failure_probability"],
                    "Likely problem": why.replace("", "Unusual combination of readings"),
                    "Did it really fail?": top["Machine failure"].map({1: "Yes", 0: "No"}),
                }
            ),
            hide_index=True,
            width="stretch",
            column_config={
                "Failure risk": st.column_config.ProgressColumn(
                    "Failure risk", format="percent", min_value=0, max_value=1
                )
            },
        )
    with st.expander("Show the risk of every reading in the shift"):
        show(shift_chart(shift, predictor.threshold))


def score_csv(predictor) -> None:
    st.markdown(
        "Upload an export from your plant system (SCADA / historian) to score "
        "many readings at once."
    )
    st.caption(
        "Needed columns: Type, Air temperature [K], Process temperature [K], "
        "Rotational speed [rpm], Torque [Nm], Tool wear [min]. "
        "Download the example to see the format."
    )
    example = simulate_ai4i(n=50, seed=1).drop(
        columns=["Machine failure", "TWF", "HDF", "PWF", "OSF", "RNF"], errors="ignore"
    )
    st.download_button(
        "Download example CSV",
        example.to_csv(index=False),
        "example_readings.csv",
        "text/csv",
        icon=":material/download:",
    )
    up = st.file_uploader("Readings CSV", type=["csv"])
    if not up:
        return
    try:
        scored = predictor.assess_frame(read_csv_limited(up.getvalue()))
    except UploadError as e:
        st.error(str(e))
        return
    except (KeyError, ValueError) as e:
        st.error(f"Could not read this file. Check the column names. ({e})")
        return
    counts = scored["alert_level"].value_counts()
    k = st.columns(3)
    for col, (lvl, label) in zip(
        k, [("CRITICAL", "Stop and inspect"), ("WARNING", "Inspect soon"), ("OK", "Normal")]
    ):
        with col:
            ui.kpi(label, str(int(counts.get(lvl, 0))), "readings", ui.LEVEL_STATUS[lvl], label)
    st.dataframe(
        scored.sort_values("failure_probability", ascending=False),
        width="stretch",
        hide_index=True,
        column_config={
            "failure_probability": st.column_config.ProgressColumn(
                "Failure risk", format="percent", min_value=0, max_value=1
            )
        },
    )
    st.download_button(
        "Download results (CSV)",
        scored.to_csv(index=False),
        "scored_readings.csv",
        "text/csv",
        icon=":material/download:",
    )


# ---- PPE check ------------------------------------------------------------------------
def worker_rows(report) -> str:
    rows = []
    for p in report.people:
        items = []
        for item in report.required_ppe:
            if item in p.wearing:
                items.append(ui.check_item("ok", item))
            elif item in p.missing:
                items.append(ui.check_item("bad", f"no {item}"))
            else:
                items.append(ui.check_item("unknown", f"{item} not visible"))
        if p.near_forklift:
            items.append(ui.check_item("bad", "too close to forklift"))
        for area in p.restricted_areas:
            items.append(ui.check_item("bad", f"in restricted area {area}"))
        verdict_html = ui.badge(
            "good" if p.compliant else "critical", "OK" if p.compliant else "Problem"
        )
        rows.append(
            f'<div class="sa-row"><b>Worker {p.person_id}</b>{verdict_html}{"".join(items)}</div>'
        )
    return "".join(rows)


def save_photo_incidents(report, vis, camera: str) -> int:
    import cv2

    db, snap_dir = incident_paths()
    snap_dir.mkdir(parents=True, exist_ok=True)
    store, n = IncidentStore(db), 0
    for p in report.people:
        for code in p.issues:
            inc = Incident(camera, report.zone, p.person_id, code, describe_issue(code))
            stamp = inc.ts_utc.replace(":", "").replace("-", "")
            name = re.sub(r"[^A-Za-z0-9_-]+", "-", f"{camera}_{stamp}_p{p.person_id}_{code}")
            snap = snap_dir / f"{name}.jpg"
            cv2.imwrite(str(snap), vis)
            inc.snapshot = str(snap)
            store.add(inc)
            n += 1
    return n


def page_ppe() -> None:
    ui.page_header(
        "Check", "PPE check", "Find workers who are missing safety equipment in a photo or a video"
    )
    detector, problem = get_detector()
    if detector is None:
        fix_box(*problem)
        return
    import cv2

    ui.step(1, "Choose the work area", "Each area has its own safety rules.")
    c1, c2 = st.columns([1, 2])
    zone = c1.selectbox(
        "Work area",
        list(detector.policy.zones),
        format_func=zone_name,
        label_visibility="collapsed",
    )
    c2.markdown(
        f'<div style="padding-top:6px"><span class="sa-muted">Required here: '
        f"</span>{ui.chips_html(detector.policy.required(zone))}</div>",
        unsafe_allow_html=True,
    )

    ui.step(2, "Add a photo or a video")
    if DEMO:
        st.caption(
            ":material/lock: Public demo: your photos and saved incidents are private to your "
            "visit and are deleted after a few hours. Please do not upload photos of people "
            "without their permission."
        )
    tab_photo, tab_video = st.tabs(["Photo", "Video"])
    with tab_photo:
        up = st.file_uploader(
            "Site photo", type=["jpg", "jpeg", "png"], label_visibility="collapsed"
        )
        st.caption("No photo at hand? Try a sample:")
        s_cols = st.columns(len(SAMPLES) + 2)
        for col, (name, path) in zip(s_cols, SAMPLES.items()):
            if path.exists() and col.button(name, icon=":material/image:", width="stretch"):
                st.session_state.ppe_sample = str(path)
        img, source = None, None
        if up is not None:
            try:
                img = decode_image(up.getvalue())
                source = up.name
            except UploadError as e:
                st.error(str(e))
        elif st.session_state.get("ppe_sample"):
            img = cv2.imread(st.session_state.ppe_sample)
            source = Path(st.session_state.ppe_sample).name
        if img is not None:
            photo_result(detector, img, zone, source)

    with tab_video:
        st.caption(
            "The video is checked frame by frame. A problem is only logged when it "
            "is seen in several frames, so one bad frame does not cause an alarm."
        )
        up = st.file_uploader(
            "Site video", type=["mp4", "avi", "mov", "mkv"], label_visibility="collapsed"
        )
        if DEMO:
            st.caption("Public demo: videos up to 50 MB; the first minute is checked.")
        camera = clean_name(
            st.text_input(
                "Camera name",
                "upload-1",
                max_chars=40,
                help="Shown in the incident log, e.g. gate-1.",
            ),
            "upload-1",
        )
        if up and st.button("Check video", type="primary", icon=":material/play_arrow:"):
            from safetyai.vision.monitor import MonitorConfig, SafetyMonitor

            try:
                check_size(up.getvalue(), DEMO_VIDEO_BYTES if DEMO else MAX_VIDEO_BYTES, "video")
            except UploadError as e:
                st.error(str(e))
                return
            suffix = Path(up.name).suffix.lower()
            if suffix not in {".mp4", ".avi", ".mov", ".mkv"}:
                suffix = ".mp4"
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
                f.write(up.getvalue())
                path = f.name
            bar = st.progress(0.0, text="Checking video…")
            db, snap_dir = incident_paths()
            cfg = MonitorConfig(
                camera=camera,
                zone=zone,
                stride=2,
                confirm_frames=4,
                window=6,
                snapshot_dir=snap_dir,
                db_path=db,
            )
            try:
                stats = SafetyMonitor(detector, cfg).run(
                    path,
                    max_frames=DEMO_VIDEO_FRAMES if DEMO else None,
                    progress=lambda done, total: bar.progress(
                        min(1.0, done / total) if total else 0.0,
                        text=f"Checking video… frame {done} of {total}",
                    ),
                )
            finally:
                Path(path).unlink(missing_ok=True)
            bar.empty()
            if stats["incidents"]:
                ui.banner(
                    "critical",
                    f"{plural(stats['incidents'], 'incident')} found",
                    f"Checked {stats['frames_read']} frames. Each incident was saved "
                    "with an evidence photo.",
                )
                st.page_link(
                    PAGES["incidents"], label="Review the incidents", icon=":material/report:"
                )
            else:
                ui.banner(
                    "good",
                    "No problems found",
                    f"Checked {stats['frames_read']} frames. Everyone followed the PPE rules.",
                )


def fit_for_screen(img: np.ndarray, max_h: int = 620, max_w: int = 1400) -> np.ndarray:
    """Shrink tall (portrait) photos so the result fits on one screen."""
    import cv2

    h, w = img.shape[:2]
    scale = min(1.0, max_h / h if h > w else max_w / w)
    if scale >= 1.0:
        return img
    return cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)


def photo_result(detector, img, zone: str, source: str) -> None:
    ui.step(3, "Result", f"Photo: {source}")
    with st.spinner("Checking the photo…"):
        report, vis, _ = detector.check(img, zone)
    n = len(report.people)
    bad = sum(not p.compliant for p in report.people)
    if n == 0:
        ui.banner(
            "warning",
            "No workers found in this photo",
            "Try a photo where people are clearly visible.",
        )
    elif bad == 0:
        ui.banner(
            "good",
            f"Everyone is wearing the required PPE ({plural(n, 'worker')})",
            f"Checked against the {zone_name(zone).lower()} rules.",
        )
    else:
        ui.banner(
            "critical",
            f"{bad} of {plural(n, 'worker')} need attention",
            "See the list below. Red boxes in the photo mark the problems.",
        )
    left, right = st.columns([3, 2], gap="medium")
    left.image(fit_for_screen(vis)[:, :, ::-1], width="stretch")
    with right:
        if n:
            ui.card(
                "Workers",
                "✓ wearing  ·  ✕ missing  ·  ? not visible (hidden or out of frame; "
                "only a hidden helmet counts as a problem)",
                worker_rows(report),
            )
        if report.forklifts:
            st.caption(f"{plural(report.forklifts, 'forklift')} in the photo.")
        if bad:
            st.markdown("")
            with st.container(border=True):
                st.markdown("**Save to the incident log?**")
                camera = clean_name(
                    st.text_input("Camera / location", "photo-check", max_chars=40),
                    "photo-check",
                )
                done = st.session_state.setdefault("saved_photos", set())
                key = (source, zone, camera)
                if key in done:
                    n_saved = st.session_state.get("saved_count")
                    st.success(
                        f"Saved {plural(n_saved, 'incident')} with the photo."
                        if n_saved
                        else "Saved to the incident log."
                    )
                elif st.button("Save incidents", type="primary", icon=":material/save:"):
                    saved = save_photo_incidents(report, vis, camera)
                    done.add(key)
                    st.session_state["saved_count"] = saved
                    st.rerun()
                if key in done:
                    st.page_link(
                        PAGES["incidents"], label="Open the incident log", icon=":material/report:"
                    )


# ---- model accuracy -------------------------------------------------------------------
def page_models() -> None:
    ui.page_header(
        "About the AI",
        "How accurate is SafetyAI?",
        "All numbers are measured on data the models never saw during training",
    )
    ppe = read_report("ppe_metrics.json")
    system = read_report("ppe_system_eval.json")
    m = maintenance_report()

    ui.section("PPE camera model", "YOLO11s, tested on 200 construction-site photos")
    if ppe:
        c = st.columns(4)
        with c[0]:
            ui.kpi(
                "Detections that are correct",
                f"{ppe['precision']:.0%}",
                "Precision: when it reports an item, how often it is right",
                icon_name="check",
            )
        with c[1]:
            ui.kpi(
                "Items it finds",
                f"{ppe['recall']:.0%}",
                "Recall: share of all PPE items in the photos that it finds",
                icon_name="target",
            )
        with c[2]:
            ui.kpi(
                "Detection score",
                f"{ppe['mAP50']:.2f}",
                "mAP50, the standard object-detection score (0 to 1)",
                icon_name="chart",
            )
        with c[3]:
            if system and system.get("no_helmet_recall") is not None:
                ui.kpi(
                    "Workers without helmet caught",
                    f"{system['no_helmet_recall']:.0%}",
                    f"Out of {system['workers_without_helmet']} such workers",
                    icon_name="shield",
                )
            else:
                ui.kpi(
                    "Strictest score",
                    f"{ppe['mAP50_95']:.2f}",
                    "mAP50-95: needs very precise boxes",
                    icon_name="chart",
                )
        st.markdown("")
        with st.expander("Details: score per item and training curves"):
            left, right = st.columns([3, 2])
            with left:
                st.markdown("**Score per item** (mAP50-95, higher is better)")
                scores = pd.Series({class_name(k): v for k, v in ppe["per_class_mAP50_95"].items()})
                show(hbar(scores, ".2f", 28, xmax=1))
            with right:
                curves = ROOT / "runs" / "ppe" / "results.png"
                if curves.exists():
                    st.markdown("**Training curves** (validation loss flattens: no overfitting)")
                    st.image(str(curves), width="stretch")
    else:
        fix_box("The PPE test report is missing.", "python -m safetyai.vision.download")

    if not m:
        ui.section("Machine model")
        fix_box(
            "The machine model has not been trained yet.",
            "python -m safetyai.maintenance.train --source uci",
        )
        return
    source = "the official AI4I 2020 dataset" if m["data_source"] == "uci" else "simulated data"
    ui.section("Machine failure model", f"Gradient boosting, tested on {source}")
    t = m["test_metrics"]
    ov = m.get("overfitting_check") or {}
    c = st.columns(4)
    with c[0]:
        ui.kpi(
            "Overall accuracy",
            f"{t['accuracy']:.1%}" if "accuracy" in t else "—",
            "Readings classified correctly",
            icon_name="check",
        )
    with c[1]:
        fb = m.get("failure_breakdown_test")
        ui.kpi(
            "Physical failures caught",
            f"{fb['recall_physical_failures']:.0%}" if fb else f"{t['recall']:.0%}",
            "Heat, power and overstrain failures",
            icon_name="target",
        )
    with c[2]:
        base = m["baseline_logreg_test_metrics"]["pr_auc"]
        ui.kpi(
            "Better than a simple model",
            f"{t['pr_auc'] / base:.1f}×",
            f"PR-AUC {t['pr_auc']:.2f} vs {base:.2f}",
            icon_name="chart",
        )
    with c[3]:
        acc = ov.get("accuracy") if isinstance(ov.get("accuracy"), dict) else None
        if acc and "train" in acc and "test" in acc:
            gap = abs(acc["train"] - acc["test"])
            ok = gap < 0.02
            ui.kpi(
                "Overfitting",
                "No" if ok else "Check",
                f"Train {acc['train']:.1%} · test {acc['test']:.1%}",
                "good" if ok else "warning",
                "Passed" if ok else "Gap too large",
                icon_name="layers",
            )
        else:
            ui.kpi("ROC-AUC", f"{t['roc_auc']:.3f}", icon_name="chart")
    st.markdown("")
    with st.expander("Details: what the model looks at and its mistakes"):
        left, right = st.columns(2)
        with left:
            st.markdown("**What matters most** (drop in score when a reading is hidden)")
            imp = pd.Series(
                {
                    FEATURE_NAMES.get(k, k.replace("_", " ").capitalize()): max(v, 0)
                    for k, v in m["permutation_importance_pr_auc"].items()
                }
            )
            show(hbar(imp, ".3f", 28))
        with right:
            cm = t["confusion_matrix"]
            st.markdown("**Results on the test set**")
            st.dataframe(
                pd.DataFrame(
                    [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]],
                    index=["Did not fail", "Really failed"],
                    columns=["Model said OK", "Model raised alarm"],
                ),
                width="stretch",
            )
            if ov:
                st.markdown("**Train vs. test** (similar numbers mean no overfitting)")
                st.dataframe(
                    pd.DataFrame(ov).T.rename(index=METRIC_NAMES, columns=str.title),
                    column_config={
                        c: st.column_config.NumberColumn(format="%.3f")
                        for c in ("Train", "Test", "Gap")
                    },
                    width="stretch",
                )


# ---- help -------------------------------------------------------------------------------
QUICK_START = [
    (
        "1",
        "Check a photo",
        "Open PPE check, choose the work area and upload a site photo, or click a sample photo.",
    ),
    (
        "2",
        "Read the result",
        "Each worker gets a checklist: ✓ wearing, ✕ missing, "
        "? not visible. Red boxes in the photo mark the problems.",
    ),
    (
        "3",
        "Save and review",
        "Click Save incidents. The incident, with the photo as evidence, "
        "appears in Safety incidents and on the Overview.",
    ),
]


def page_help() -> None:
    ui.page_header(
        "Help",
        "How to use SafetyAI",
        "A short guide for first-time users. No technical knowledge needed.",
    )
    ui.banner(
        "good",
        "What SafetyAI does",
        "It checks site photos and videos for missing safety equipment (helmet, vest, "
        "boots, gloves, goggles) and warns you about machines that are likely to fail.",
    )

    ui.section("Quick start", "Your first check takes about one minute")
    ui.guide_cards(QUICK_START)
    st.markdown("")
    c1, c2 = st.columns(2)
    c1.page_link(
        PAGES["ppe"], label="Start: check a photo", icon=":material/photo_camera:", width="stretch"
    )
    c2.page_link(
        PAGES["machine"],
        label="Check a machine",
        icon=":material/precision_manufacturing:",
        width="stretch",
    )

    ui.section("The pages")
    ui.guide_cards(
        [
            (
                "chart",
                "Overview",
                "The site at a glance: today's incidents, machines to "
                "inspect, and shortcuts to the main tasks.",
            ),
            (
                "alert",
                "Safety incidents",
                "Every saved violation with its evidence photo. Filter by "
                "camera, problem and date, and download a CSV report for audits.",
            ),
            (
                "camera",
                "PPE check",
                "Check a photo, or a video frame by frame. Choose the work area "
                "first: each area has its own required equipment.",
            ),
            (
                "gauge",
                "Machine health",
                "Enter sensor readings, or click an example, to get a "
                "failure risk with the reasons and what to do. Shift overview lists the machines "
                "to inspect first.",
            ),
            (
                "check",
                "Model accuracy",
                "How well the AI performs on data it never saw in training, "
                "explained in plain words.",
            ),
            (
                "layers",
                "Appearance",
                "Switch between the Dark and Light theme at the bottom of the "
                "menu. Your choice is remembered in this browser.",
            ),
        ]
    )

    ui.section("Reading the colours")
    st.markdown(
        '<div class="sa-card">'
        + "".join(
            f'<div class="sa-row">{ui.badge(st_, label)}<span>{text}</span></div>'
            for st_, label, text in [
                ("good", "OK / Safe", "Nothing to do."),
                ("warning", "Inspect / Watch", "Check soon; something is outside normal."),
                (
                    "critical",
                    "Problem / Stop",
                    "Act now: a worker is missing PPE or a machine is likely to fail.",
                ),
            ]
        )
        + "</div>",
        unsafe_allow_html=True,
    )
    st.caption("Each status also has its own symbol (●, ▲, ■) so it never relies on colour alone.")

    ui.section("Questions")
    faq = [
        (
            'What does "? not visible" mean?',
            "The item could not be seen, for example boots hidden behind a box or a worker cut off "
            "by the edge of the photo. Only a hidden helmet is counted as a problem, because "
            "helmets are easy to see; flagging hidden boots or gloves would cause false alarms.",
        ),
        (
            "Which photos work best?",
            "Clear, well-lit photos where workers are at least a few centimetres tall on screen. "
            "Very small, blurry or heavily blocked workers can be missed, so treat the result as "
            "a safety aid, not a replacement for a supervisor.",
        ),
        (
            "Is the machine data real?",
            "The model was trained and tested on the public AI4I 2020 dataset. The Shift overview "
            "uses simulated readings for demonstration. Upload your own CSV under "
            "Machine health → Upload readings to score real data.",
        ),
        (
            "Where are photos and incidents stored?",
            (
                "In this public demo, only for your visit: other visitors cannot see them, and "
                "they are deleted a few hours after you leave."
                if DEMO
                else "Only on this computer, in the project's reports folder. Nothing is sent "
                "to the internet."
            ),
        ),
        (
            "How do I connect a live camera?",
            "Ask IT to run: python -m safetyai.vision.monitor --source <camera URL> --camera "
            "<name>. Confirmed violations then appear in Safety incidents automatically.",
        ),
    ]
    for q, a in faq:
        with st.expander(q):
            st.markdown(a)

    st.markdown("")
    if st.button("Show the welcome tour again", icon=":material/tour:"):
        st.session_state.pop("welcome_done", None)
        st.session_state["welcome_force"] = True
        st.rerun()


@st.dialog("Welcome to SafetyAI", width="large", on_dismiss=lambda: _close_welcome())
def welcome() -> None:
    st.markdown(
        "SafetyAI helps keep a site safe in two ways: it **checks photos and videos for "
        "missing safety equipment**, and it **warns you about machines that may fail**."
    )
    ui.guide_cards(QUICK_START)
    st.caption("You can open this guide any time from **Help** in the menu.")
    c1, c2, c3 = st.columns(3)
    if c1.button(
        "Try a sample photo", type="primary", icon=":material/photo_camera:", width="stretch"
    ):
        _close_welcome()
        st.session_state["ppe_sample"] = str(SAMPLES["Warehouse"])
        st.switch_page(PAGES["ppe"])
    if c2.button("Read the guide", icon=":material/menu_book:", width="stretch"):
        _close_welcome()
        st.switch_page(PAGES["help"])
    if c3.button("Close", width="stretch"):
        _close_welcome()
        st.rerun()


def _close_welcome() -> None:
    st.session_state["welcome_done"] = True
    st.session_state["welcome_cookie"] = True
    st.session_state.pop("welcome_force", None)


def maybe_welcome() -> None:
    """Show the tour once per browser (remembered with a cookie), or when asked from Help."""
    if st.session_state.pop("welcome_cookie", False):
        ui.run_script(ui.set_cookie_script("safetyai_welcome", "seen"), key="sa_cookie_script")
    seen = st.context.cookies.get("safetyai_welcome") == "seen"
    if st.session_state.get("welcome_force") or not (seen or st.session_state.get("welcome_done")):
        welcome()


def remember_demo_visitor() -> None:
    """Demo mode: store the visitor's private id in a cookie (1 day)."""
    if DEMO:
        vid = demo_id()
        if st.session_state.pop("demo_cookie", False):
            ui.run_script(ui.set_cookie_script("safetyai_demo", vid, days=1), key="sa_demo_cookie")


# ---- navigation -----------------------------------------------------------------------
PAGES = {
    "overview": st.Page(page_overview, title="Overview", icon=":material/dashboard:", default=True),
    "incidents": st.Page(
        page_incidents, title="Safety incidents", icon=":material/report:", url_path="incidents"
    ),
    "ppe": st.Page(
        page_ppe, title="PPE check", icon=":material/photo_camera:", url_path="ppe-check"
    ),
    "machine": st.Page(
        page_machine,
        title="Machine health",
        icon=":material/precision_manufacturing:",
        url_path="machine-health",
    ),
    "help": st.Page(page_help, title="How to use", icon=":material/help:", url_path="help"),
    "models": st.Page(
        page_models, title="Model accuracy", icon=":material/verified:", url_path="model-accuracy"
    ),
}
nav = st.navigation(
    {
        "Monitor": [PAGES["overview"], PAGES["incidents"]],
        "Check": [PAGES["ppe"], PAGES["machine"]],
        "About the AI": [PAGES["models"]],
        "Help": [PAGES["help"]],
    }
)

if (ASSETS / "logo.svg").exists():
    try:
        st.logo(str(ASSETS / "logo.svg"), icon_image=str(ASSETS / "icon.svg"), size="large")
    except TypeError:  # Streamlit < 1.40 has no size argument
        st.logo(str(ASSETS / "logo.svg"), icon_image=str(ASSETS / "icon.svg"))

if DEMO and not (PPE_WEIGHTS_PATH.exists() and MAINTENANCE_MODEL_PATH.exists()):
    first_run_setup()

ui.theme_switch()
with st.sidebar:
    maybe_welcome()
    remember_demo_visitor()
ui.sidebar_status(
    [
        ("Machine model", MAINTENANCE_MODEL_PATH.exists()),
        ("PPE camera model", PPE_WEIGHTS_PATH.exists()),
        ("Incident log", True),
    ]
)
st.sidebar.caption(
    f"SafetyAI v{__version__} · © 2026 ashminp02 · AGPL-3.0 license. "
    "Open data: AI4I 2020 (UCI) and Construction-PPE, both CC BY 4.0."
)

nav.run()
