"""SafetyAI control-room dashboard.  Run: ``streamlit run app/dashboard.py``"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import streamlit as st

from safetyai.config import MAINTENANCE_MODEL_PATH, PPE_WEIGHTS_PATH, REPORTS_DIR
from safetyai.maintenance.data import simulate_ai4i
from safetyai.maintenance.predict import MaintenancePredictor, SensorReading

st.set_page_config(page_title="SafetyAI", page_icon="🦺", layout="wide")
st.title("SafetyAI: industrial safety monitoring")
st.caption("Open-source AI for predictive maintenance and PPE compliance. "
           "Data: AI4I 2020 (UCI, CC BY 4.0) and Construction-PPE (Ultralytics, CC BY 4.0).")

LEVEL_COLOR = {"OK": "green", "WARNING": "orange", "CRITICAL": "red"}


@st.cache_resource
def load_predictor():
    return MaintenancePredictor() if MAINTENANCE_MODEL_PATH.exists() else None


@st.cache_resource
def load_detector():
    if not PPE_WEIGHTS_PATH.exists():
        return None
    from safetyai.vision.detect import PPEDetector

    return PPEDetector()


tab_machine, tab_ppe, tab_models = st.tabs(["Machine health", "PPE compliance", "Model cards"])

with tab_machine:
    predictor = load_predictor()
    if predictor is None:
        st.warning("No maintenance model yet. Run `make train-maintenance`.")
    else:
        left, right = st.columns([1, 2])
        with left:
            st.subheader("Check one machine")
            ptype = st.selectbox("Product type", ["L", "M", "H"])
            air = st.slider("Air temperature [K]", 295.0, 305.0, 300.0, 0.1)
            proc = st.slider("Process temperature [K]", 305.0, 314.0, 310.0, 0.1)
            rpm = st.slider("Rotational speed [rpm]", 1150, 2900, 1500)
            torque = st.slider("Torque [Nm]", 3.0, 77.0, 40.0, 0.5)
            wear = st.slider("Tool wear [min]", 0, 255, 100)
            a = predictor.assess(SensorReading(ptype, air, proc, rpm, torque, wear))
            st.markdown(f"### :{LEVEL_COLOR[a.alert_level]}[{a.alert_level}]")
            st.metric("Failure probability", f"{a.failure_probability:.1%}")
            if a.likely_failure_modes:
                st.write("**Likely failure modes:** " + ", ".join(a.likely_failure_modes))
            for r in a.reasons:
                st.write("• " + r)

        with right:
            st.subheader("Simulated production shift")
            st.caption("Readings come from the AI4I-rules simulator, scored live by the model.")
            n = st.slider("Readings in shift", 100, 1000, 400, 50)
            seed = st.number_input("Shift seed", 0, 10_000, 7)
            shift = simulate_ai4i(n=n, seed=int(seed))
            shift["risk"] = predictor.predict_frame(shift)
            shift["threshold"] = predictor.threshold
            st.line_chart(shift.set_index("UDI")[["risk", "threshold"]], height=280)
            alerts = shift[shift["risk"] >= predictor.threshold]
            caught = int(alerts["Machine failure"].sum())
            total = int(shift["Machine failure"].sum())
            c1, c2, c3 = st.columns(3)
            c1.metric("Alerts raised", len(alerts))
            c2.metric("Failures in shift", total)
            c3.metric("Failures caught", f"{caught}/{total}")
            st.dataframe(alerts[["UDI", "Type", "Rotational speed [rpm]", "Torque [Nm]",
                                 "Tool wear [min]", "risk", "Machine failure"]]
                         .sort_values("risk", ascending=False).head(20),
                         use_container_width=True, hide_index=True)

with tab_ppe:
    detector = load_detector()
    if detector is None:
        st.warning("No PPE weights yet. Run `make train-ppe` (GPU recommended) and place them "
                   "at models/ppe_yolo.pt.")
    else:
        import cv2

        zone = st.selectbox("Zone policy", list(detector.policy.zones))
        st.caption("Required PPE: " + ", ".join(detector.policy.required(zone)))
        up = st.file_uploader("Upload a site photo", type=["jpg", "jpeg", "png"])
        if up:
            img = cv2.imdecode(np.frombuffer(up.read(), np.uint8), cv2.IMREAD_COLOR)
            report, vis, dets = detector.check(img, zone)
            col1, col2 = st.columns([3, 2])
            col1.image(vis[:, :, ::-1], use_container_width=True)
            with col2:
                st.metric("People", len(report.people))
                st.metric("Compliance", f"{report.compliance_rate:.0%}")
                if report.violations:
                    st.error("\n".join(f"- {v}" for v in report.violations))
                else:
                    st.success("No violations detected")
                st.dataframe(pd.DataFrame([{"label": d.label, "conf": round(d.confidence, 2)}
                                           for d in dets]), hide_index=True)

with tab_models:
    for f in sorted(REPORTS_DIR.glob("*.json")):
        with st.expander(f.name):
            st.json(json.loads(f.read_text()))
    if not any(REPORTS_DIR.glob("*.json")):
        st.info("Train the models to see their evaluation reports here.")
