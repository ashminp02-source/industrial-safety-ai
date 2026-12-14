"""SafetyAI control-room dashboard.  Run: ``python -m streamlit run app/dashboard.py``"""

from __future__ import annotations

import json
import tempfile
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import ui

from safetyai import __version__
from safetyai.config import MAINTENANCE_MODEL_PATH, PPE_WEIGHTS_PATH, REPORTS_DIR, ROOT
from safetyai.events import DEFAULT_DB, IncidentStore
from safetyai.maintenance.data import simulate_ai4i
from safetyai.vision.compliance import describe_issue

st.set_page_config(page_title="SafetyAI · Control room", page_icon="🦺", layout="wide",
                   initial_sidebar_state="expanded")
ui.inject_css()

try:
    import plotly.graph_objects as go
except ImportError:  # pragma: no cover - shown in the UI
    st.error("Charts need Plotly. Install it with `conda install -y plotly` "
             "(or `python -m pip install plotly`) and reload.")
    st.stop()


# ---- data access -------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading maintenance model…")
def load_predictor():
    from safetyai.maintenance.predict import MaintenancePredictor

    return MaintenancePredictor() if MAINTENANCE_MODEL_PATH.exists() else None


@st.cache_resource(show_spinner="Loading PPE detector (first time takes ~20 s)…")
def load_detector():
    from safetyai.vision.detect import PPEDetector

    return PPEDetector()


def get_detector():
    """Detector or a user-facing reason why it is unavailable."""
    if not PPE_WEIGHTS_PATH.exists():
        return None, ("No trained PPE model found. Download it with "
                      "<code>python -m safetyai.vision.download</code>.")
    try:
        return load_detector(), None
    except ImportError as e:
        return None, (f"The vision libraries are not installed ({e.name or e}). "
                      "Install them with <code>conda install -y -c pytorch -c conda-forge "
                      "pytorch torchvision ultralytics</code>, then restart the dashboard.")
    except OSError as e:  # e.g. a DLL blocked by Windows Application Control
        return None, f"The vision libraries could not load on this machine: {e}"


def incidents() -> pd.DataFrame:
    df = IncidentStore(DEFAULT_DB).frame()
    if not df.empty:
        df["type"] = df["issue"].map(describe_issue).str.capitalize()
        df["date"] = df["ts_utc"].dt.date
    return df


def read_report(name: str) -> dict | None:
    p = REPORTS_DIR / name
    return json.loads(p.read_text()) if p.exists() else None


def maintenance_report() -> dict | None:
    return read_report("maintenance_metrics_uci.json") or read_report(
        "maintenance_metrics_simulated.json")


# ---- charts ------------------------------------------------------------------------
def bar_by_day(df: pd.DataFrame, days: int):
    end = pd.Timestamp.now(tz="UTC").normalize()
    idx = pd.date_range(end - timedelta(days=days - 1), end, freq="D").date
    counts = df.groupby("date").size().reindex(idx, fill_value=0)
    fig = go.Figure(go.Bar(
        x=[pd.Timestamp(d) for d in counts.index], y=counts.values, marker_color=ui.SERIES_1,
        hovertemplate="%{x|%a %d %b}<br><b>%{y} incidents</b><extra></extra>"))
    fig.update_yaxes(rangemode="tozero", dtick=max(1, int(counts.max() // 4) or 1))
    return ui.style_fig(fig, 260)


def bar_by_type(df: pd.DataFrame):
    counts = df["type"].value_counts().sort_values()
    fig = go.Figure(go.Bar(
        x=counts.values, y=counts.index, orientation="h", marker_color=ui.SERIES_1,
        text=counts.values, textposition="outside", textfont=dict(color=ui.INK),
        cliponaxis=False, hovertemplate="%{y}<br><b>%{x} incidents</b><extra></extra>"))
    fig.update_xaxes(range=[0, counts.max() * 1.15], showgrid=False,
                     showticklabels=False, showline=False)
    fig.update_yaxes(tickfont=dict(color=ui.INK))
    return ui.style_fig(fig, max(180, 46 * len(counts) + 40))


def shift_chart(shift: pd.DataFrame, threshold: float):
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=shift["UDI"], y=shift["risk"], mode="lines", name="Failure risk",
        line=dict(color=ui.SERIES_1, width=2),
        hovertemplate="Reading %{x}<br>Risk <b>%{y:.0%}</b><extra></extra>"))
    failed = shift[shift["Machine failure"] == 1]
    color, _ = ui.STATUS["critical"]
    fig.add_trace(go.Scatter(
        x=failed["UDI"], y=failed["risk"], mode="markers", name="Actual failure",
        marker=dict(symbol="x", size=9, color=color, line=dict(width=2, color=ui.SURFACE)),
        hovertemplate="Reading %{x}<br>Actual failure · risk %{y:.0%}<extra></extra>"))
    fig.add_hline(y=threshold, line=dict(color=ui.INK_2, width=1, dash="dash"),
                  annotation_text=f"Alert threshold {threshold:.0%}",
                  annotation_position="top right", annotation_font=dict(color=ui.INK_2))
    fig.update_yaxes(range=[0, 1.05], tickformat=".0%")
    fig.update_xaxes(title_text="Reading in shift")
    return ui.style_fig(fig, 320, legend=True)


def hbar_scores(scores: dict[str, float], fmt: str = ".2f"):
    s = pd.Series(scores).sort_values()
    fig = go.Figure(go.Bar(
        x=s.values, y=s.index, orientation="h", marker_color=ui.SERIES_1,
        text=[format(v, fmt) for v in s.values], textposition="outside",
        textfont=dict(color=ui.INK), cliponaxis=False,
        hovertemplate="%{y}<br><b>%{x:" + fmt + "}</b><extra></extra>"))
    fig.update_xaxes(range=[0, 1.12], showgrid=False, showticklabels=False, showline=False)
    fig.update_yaxes(tickfont=dict(color=ui.INK))
    return ui.style_fig(fig, max(200, 30 * len(s) + 40))


def show(fig) -> None:
    st.plotly_chart(fig, use_container_width=True, config=ui.PLOTLY_CONFIG)


# ---- sidebar -----------------------------------------------------------------------
ui.brand(__version__)
PAGES = ["Overview", "Safety incidents", "Machine health", "PPE inspection",
         "Model performance"]
page = st.sidebar.radio("Navigation", PAGES, label_visibility="collapsed")

st.sidebar.markdown("<br>", unsafe_allow_html=True)
st.sidebar.markdown('<div class="sa-eyebrow">System status</div>', unsafe_allow_html=True)
status_rows = [
    ("Maintenance model", MAINTENANCE_MODEL_PATH.exists()),
    ("PPE detector weights", PPE_WEIGHTS_PATH.exists()),
    ("Incident database", DEFAULT_DB.exists()),
]
st.sidebar.markdown("".join(
    '<div style="margin:8px 0">'
    + ui.badge("good" if ok else "warning", f"{name} · {'ready' if ok else 'missing'}")
    + "</div>"
    for name, ok in status_rows), unsafe_allow_html=True)
st.sidebar.caption("Open data: AI4I 2020 (UCI) and Construction-PPE (Ultralytics), "
                   "both CC BY 4.0.")


# ---- pages -------------------------------------------------------------------------
def page_overview() -> None:
    ui.page_header("Control room", "Site safety overview",
                   "Live status of PPE compliance and machine health")
    df = incidents()
    predictor = load_predictor()
    today = pd.Timestamp.now(tz="UTC").normalize()

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        n_today = int((df["ts_utc"] >= today).sum()) if not df.empty else 0
        ui.kpi("Incidents today", str(n_today), "Confirmed PPE / proximity violations",
               "good" if n_today == 0 else "serious",
               "No incidents" if n_today == 0 else "Needs review")
    with c2:
        n7 = int((df["ts_utc"] >= today - timedelta(days=6)).sum()) if not df.empty else 0
        ui.kpi("Incidents · last 7 days", str(n7),
               f"{df['camera'].nunique() if not df.empty else 0} cameras reporting")
    with c3:
        if predictor:
            shift = simulate_ai4i(n=400, seed=int(pd.Timestamp.now().dayofyear))
            risk = predictor.predict_frame(shift)
            at_risk = int((risk >= predictor.threshold).sum())
            ui.kpi("Machine alerts this shift", str(at_risk), "Simulated shift of 400 readings",
                   "good" if at_risk == 0 else "warning",
                   "All healthy" if at_risk == 0 else "Inspect flagged machines")
        else:
            ui.kpi("Machine alerts this shift", "—", "Train the maintenance model first")
    with c4:
        top = df["type"].mode().iat[0] if not df.empty else "—"
        ui.kpi("Most frequent violation", top, "All recorded incidents")

    left, right = st.columns([3, 2])
    with left:
        ui.section("Incidents per day", "Last 14 days, all cameras")
        if df.empty:
            ui.empty_state("No incidents recorded yet. Analyse a site video on the "
                           "<b>PPE inspection</b> page or start a live camera:<br><br>"
                           "<code>python -m safetyai.vision.monitor --source 0 --show</code>")
        else:
            show(bar_by_day(df, 14))
    with right:
        ui.section("Latest evidence", "Most recent confirmed incident")
        snaps = df.dropna(subset=["snapshot"]) if not df.empty else df
        if not snaps.empty:
            snaps = snaps[snaps["snapshot"].map(lambda p: Path(p).exists())]
        if snaps.empty:
            ui.empty_state("Snapshots of confirmed incidents appear here.")
        else:
            row = snaps.iloc[0]
            st.image(row["snapshot"], use_container_width=True)
            st.caption(f"{row['ts_utc']:%d %b %Y %H:%M} UTC · {row['camera']} · "
                       f"Person {row['person_id']} · {row['type']}")


def page_incidents() -> None:
    ui.page_header("Safety incidents", "Incident log",
                   "Confirmed violations with evidence, for audits and daily reporting")
    df = incidents()
    if df.empty:
        ui.empty_state("No incidents recorded yet. Use the <b>PPE inspection</b> page to "
                       "analyse a video, or run the live monitor on a camera.")
        return

    f1, f2, f3 = st.columns([2, 2, 1.4])
    cams = f1.multiselect("Cameras", sorted(df["camera"].unique()),
                          default=sorted(df["camera"].unique()))
    types = f2.multiselect("Violation types", sorted(df["type"].unique()),
                           default=sorted(df["type"].unique()))
    period = f3.selectbox("Period", ["Last 7 days", "Last 30 days", "Last 90 days", "All time"],
                          index=1)
    days = {"Last 7 days": 7, "Last 30 days": 30, "Last 90 days": 90}.get(period)
    view = df[df["camera"].isin(cams) & df["type"].isin(types)]
    if days:
        view = view[view["ts_utc"] >= pd.Timestamp.now(tz="UTC").normalize()
                    - timedelta(days=days - 1)]

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        ui.kpi("Incidents", str(len(view)), period)
    with c2:
        ui.kpi("Workers involved", str(view[["camera", "person_id"]].drop_duplicates().shape[0]),
               "Unique tracked IDs per camera")
    with c3:
        ui.kpi("Cameras", str(view["camera"].nunique()), "With at least one incident")
    with c4:
        missing_helmet = int(view["issue"].str.endswith("helmet").sum())
        ui.kpi("Helmet violations", str(missing_helmet), "Missing or not visible")

    if view.empty:
        ui.empty_state("No incidents match these filters.")
        return
    left, right = st.columns([3, 2])
    with left:
        ui.section("Incidents per day")
        show(bar_by_day(view, days or 30))
    with right:
        ui.section("By violation type")
        show(bar_by_type(view))

    ui.section("Incident records", "Newest first")
    table = view[["ts_utc", "camera", "zone", "person_id", "type"]].rename(columns={
        "ts_utc": "Time (UTC)", "camera": "Camera", "zone": "Zone", "person_id": "Worker ID",
        "type": "Violation"})
    st.dataframe(table, use_container_width=True, hide_index=True)
    st.download_button("Download report (CSV)", view.drop(columns=["date"]).to_csv(index=False),
                       "safety_incidents.csv", "text/csv")

    snaps = view.dropna(subset=["snapshot"])
    snaps = snaps[snaps["snapshot"].map(lambda p: Path(p).exists())].head(6)
    if not snaps.empty:
        ui.section("Evidence", "Latest snapshots")
        cols = st.columns(3)
        for i, (_, row) in enumerate(snaps.iterrows()):
            with cols[i % 3]:
                st.image(row["snapshot"], use_container_width=True)
                st.caption(f"{row['ts_utc']:%d %b %H:%M} · {row['camera']} · {row['type']}")


def page_machine() -> None:
    ui.page_header("Predictive maintenance", "Machine health",
                   "Failure risk from temperature, speed, torque and tool wear")
    predictor = load_predictor()
    if predictor is None:
        ui.empty_state("No maintenance model yet. Train it with "
                       "<code>python -m safetyai.maintenance.train --source uci</code>.")
        return
    from safetyai.maintenance.predict import SensorReading

    left, right = st.columns([1, 2], gap="large")
    with left:
        ui.section("Check a machine", "Enter the current sensor readings")
        ptype = st.selectbox("Product quality", ["L", "M", "H"],
                             format_func={"L": "L · low", "M": "M · medium", "H": "H · high"}.get)
        air = st.slider("Air temperature (K)", 295.0, 305.0, 300.0, 0.1)
        proc = st.slider("Process temperature (K)", 305.0, 314.0, 310.0, 0.1)
        rpm = st.slider("Rotational speed (rpm)", 1150, 2900, 1500, 10)
        torque = st.slider("Torque (Nm)", 3.0, 77.0, 40.0, 0.5)
        wear = st.slider("Tool wear (min)", 0, 255, 100)
        a = predictor.assess(SensorReading(ptype, air, proc, rpm, torque, wear))
        status = ui.LEVEL_STATUS[a.alert_level]
        body = (f'<div class="sa-kpi-value">{a.failure_probability:.1%}</div>'
                f'<div style="margin:10px 0 6px">{ui.badge(status, a.alert_level.title())}</div>')
        details = []
        if a.likely_failure_modes:
            details.append("Likely failure: " + ", ".join(a.likely_failure_modes))
        details += a.reasons or ["All readings inside normal operating limits"]
        ui.card("Failure probability", "Model output for these readings",
                body + ui.bullet_list(details))

    with right:
        ui.section("Production shift monitor",
                   "Simulated readings scored live; crosses mark readings that really failed")
        c1, c2 = st.columns(2)
        n = c1.slider("Readings in shift", 100, 1000, 400, 50)
        seed = c2.number_input("Shift", 0, 10_000, 7, help="Different seed, different shift")
        shift = simulate_ai4i(n=n, seed=int(seed))
        shift["risk"] = predictor.predict_frame(shift)
        show(shift_chart(shift, predictor.threshold))
        alerts = shift[shift["risk"] >= predictor.threshold]
        caught, total = int(alerts["Machine failure"].sum()), int(shift["Machine failure"].sum())
        k1, k2, k3 = st.columns(3)
        with k1:
            ui.kpi("Alerts raised", str(len(alerts)))
        with k2:
            ui.kpi("Failures in shift", str(total))
        with k3:
            ui.kpi("Failures caught", f"{caught} / {total}",
                   f"{caught / total:.0%} recall" if total else "")

    ui.section("Score a shift export", "Upload a CSV from the plant historian / SCADA. "
               "Columns: Type, Air temperature [K], … or type, air_temp_k, process_temp_k, "
               "rpm, torque_nm, tool_wear_min")
    up = st.file_uploader("Readings CSV", type=["csv"], label_visibility="collapsed")
    if up:
        try:
            scored = predictor.assess_frame(pd.read_csv(up))
        except (KeyError, ValueError) as e:
            st.error(f"Could not score this file: {e}")
            return
        counts = scored["alert_level"].value_counts()
        k = st.columns(3)
        for col, lvl in zip(k, ("CRITICAL", "WARNING", "OK")):
            with col:
                ui.kpi(lvl.title(), str(int(counts.get(lvl, 0))), "readings",
                       ui.LEVEL_STATUS[lvl], lvl.title())
        st.dataframe(scored.sort_values("failure_probability", ascending=False),
                     use_container_width=True, hide_index=True)
        st.download_button("Download scored CSV", scored.to_csv(index=False),
                           "scored_readings.csv", "text/csv")


def page_ppe() -> None:
    ui.page_header("Computer vision", "PPE inspection",
                   "Check a site photo, or analyse a video and log confirmed incidents")
    detector, problem = get_detector()
    if detector is None:
        ui.empty_state(problem)
        return
    import cv2

    c1, c2 = st.columns([1, 2])
    zone = c1.selectbox("Zone policy", list(detector.policy.zones))
    c2.markdown(f'<div style="padding-top:30px;color:{ui.INK_2}">Required PPE: '
                f'<b style="color:{ui.INK}">{", ".join(detector.policy.required(zone))}</b></div>',
                unsafe_allow_html=True)
    tab_photo, tab_video = st.tabs(["Photo", "Video"])

    with tab_photo:
        up = st.file_uploader("Site photo", type=["jpg", "jpeg", "png"])
        if up:
            img = cv2.imdecode(np.frombuffer(up.read(), np.uint8), cv2.IMREAD_COLOR)
            report, vis, dets = detector.check(img, zone)
            left, right = st.columns([3, 1.3])
            left.image(vis[:, :, ::-1], use_container_width=True)
            with right:
                ok = report.compliance_rate == 1
                ui.kpi("Compliance", f"{report.compliance_rate:.0%}",
                       f"{len(report.people)} workers detected",
                       "good" if ok else "critical", "Compliant" if ok else "Violations found")
                st.markdown("<br>", unsafe_allow_html=True)
                ui.card("Findings", "", ui.bullet_list(report.violations or ["No violations"]))

    with tab_video:
        st.caption("Each confirmed violation is saved to the incident log with a snapshot.")
        up = st.file_uploader("Site video", type=["mp4", "avi", "mov", "mkv"])
        camera = st.text_input("Camera name", "upload-1")
        if up and st.button("Analyse video", type="primary"):
            from safetyai.vision.monitor import MonitorConfig, SafetyMonitor

            with tempfile.NamedTemporaryFile(suffix=Path(up.name).suffix, delete=False) as f:
                f.write(up.read())
                path = f.name
            bar = st.progress(0.0, text="Analysing…")
            cfg = MonitorConfig(camera=camera, zone=zone, stride=2, confirm_frames=4, window=6)
            stats = SafetyMonitor(detector, cfg).run(
                path, progress=lambda done, total: bar.progress(
                    min(1.0, done / total) if total else 0.0, text=f"Frame {done} / {total}"))
            bar.empty()
            Path(path).unlink(missing_ok=True)
            st.success(f"Processed {stats['frames_read']} frames · "
                       f"{stats['incidents']} confirmed incidents logged · "
                       f"{stats['processing_fps']} frames/s")
            if stats["incidents"]:
                st.info("Open **Safety incidents** to review them with snapshots.")


def page_models() -> None:
    ui.page_header("Model governance", "Model performance",
                   "Evaluation on held-out data, so every alert can be trusted and audited")
    m = maintenance_report()
    ppe = read_report("ppe_metrics.json")

    ui.section("PPE detector", "YOLO11s · Construction-PPE validation set (200 images)")
    if ppe:
        c = st.columns(4)
        for col, (label, key) in zip(c, [("mAP50", "mAP50"), ("mAP50-95", "mAP50_95"),
                                         ("Precision", "precision"), ("Recall", "recall")]):
            with col:
                ui.kpi(label, f"{ppe[key]:.3f}")
        left, right = st.columns([3, 2])
        with left:
            ui.section("Per-class mAP50-95")
            show(hbar_scores(ppe["per_class_mAP50_95"]))
        with right:
            curves = ROOT / "runs" / "ppe" / "results.png"
            if curves.exists():
                ui.section("Training curves", "Validation loss flattens, no overfitting")
                st.image(str(curves), use_container_width=True)
    else:
        ui.empty_state("No PPE report. Run <code>python -m safetyai.vision.download</code>.")

    source = "official AI4I 2020" if m and m["data_source"] == "uci" else "simulated"
    ui.section("Maintenance model", f"Gradient boosting · {source} data")
    if m:
        t = m["test_metrics"]
        c = st.columns(4)
        with c[0]:
            ui.kpi("Accuracy", f"{t['accuracy']:.1%}" if "accuracy" in t else "—")
        with c[1]:
            ui.kpi("ROC-AUC", f"{t['roc_auc']:.3f}")
        with c[2]:
            ui.kpi("PR-AUC", f"{t['pr_auc']:.3f}",
                   f"Baseline {m['baseline_logreg_test_metrics']['pr_auc']:.3f}")
        with c[3]:
            fb = m.get("failure_breakdown_test")
            ui.kpi("Physical failures caught",
                   f"{fb['recall_physical_failures']:.1%}" if fb else f"{t['recall']:.1%}",
                   "Heat, power, overstrain")
        left, right = st.columns(2)
        with left:
            ui.section("Feature importance", "Drop in PR-AUC when a feature is shuffled")
            imp = {k.replace("_", " "): max(v, 0) for k, v in
                   m["permutation_importance_pr_auc"].items()}
            show(hbar_scores(imp, ".3f"))
        with right:
            ov = m.get("overfitting_check")
            if ov:
                ui.section("Overfitting check", "Train vs. unseen test data")
                st.dataframe(pd.DataFrame(ov).T.rename(columns=str.title),
                             use_container_width=True)
            cm = t["confusion_matrix"]
            ui.section("Confusion matrix (test set)")
            st.dataframe(pd.DataFrame(
                [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]],
                index=["Actual: no failure", "Actual: failure"],
                columns=["Predicted: no failure", "Predicted: failure"]),
                use_container_width=True)
    else:
        ui.empty_state("No maintenance report. Run "
                       "<code>python -m safetyai.maintenance.train --source uci</code>.")


{"Overview": page_overview, "Safety incidents": page_incidents,
 "Machine health": page_machine, "PPE inspection": page_ppe,
 "Model performance": page_models}[page]()
