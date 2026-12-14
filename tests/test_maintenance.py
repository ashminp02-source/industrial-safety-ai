# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 ashminp02
import json

import numpy as np
import pandas as pd
import pytest

from safetyai.maintenance.data import COLUMNS, simulate_ai4i, validate
from safetyai.maintenance.features import FEATURES, build_features
from safetyai.maintenance.predict import MaintenancePredictor, SensorReading, rule_based_reasons
from safetyai.maintenance.train import best_threshold, train


@pytest.fixture(scope="module")
def sim():
    return simulate_ai4i(n=4000, seed=1)


def test_simulator_schema_and_rules(sim):
    assert list(sim.columns) == COLUMNS
    validate(sim)
    assert 0.01 < sim["Machine failure"].mean() < 0.10  # rare-event problem like the real data
    power = sim["Torque [Nm]"] * sim["Rotational speed [rpm]"] * 2 * np.pi / 60
    pwf = (power < 3500) | (power > 9000)
    assert (sim.loc[pwf, "PWF"] == 1).all()
    assert (sim["Machine failure"] == sim[["TWF", "HDF", "PWF", "OSF", "RNF"]].max(axis=1)).all()


def test_simulator_is_deterministic():
    pd.testing.assert_frame_equal(simulate_ai4i(500, seed=3), simulate_ai4i(500, seed=3))


def test_features_exclude_leakage(sim):
    x = build_features(sim)
    assert list(x.columns) == FEATURES
    for leak in ["UDI", "Product ID", "Machine failure", "TWF", "HDF", "PWF", "OSF", "RNF"]:
        assert leak not in x.columns
    assert not x.isna().any().any()


def test_features_reject_bad_type():
    bad = pd.DataFrame([{"type": "X", "air_temp_k": 300, "process_temp_k": 310, "rpm": 1500,
                         "torque_nm": 40, "tool_wear_min": 10}])
    with pytest.raises(ValueError):
        build_features(bad)


def test_best_threshold_separable():
    y = np.array([0, 0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.3, 0.8, 0.9])
    assert 0.3 < best_threshold(y, p) <= 0.8


def test_rules_explain_overstrain():
    r = SensorReading("L", 300, 310, 1400, 60, 220)  # strain 13200 > 11000
    assert any("strain" in s for s in rule_based_reasons(r))


def test_train_and_predict_end_to_end(tmp_path, sim):
    model_path = tmp_path / "m.joblib"
    report = train(sim, source="simulated", out_path=model_path, reports_dir=tmp_path)
    assert report["test_metrics"]["roc_auc"] > 0.85
    assert json.loads((tmp_path / "maintenance_metrics_simulated.json").read_text())

    pred = MaintenancePredictor(model_path)
    healthy = pred.assess(SensorReading("H", 300, 310, 1500, 40, 20))
    failing = pred.assess(SensorReading("L", 300, 308.5, 1250, 70, 230))
    assert healthy.alert_level == "OK"
    assert failing.failure_probability > healthy.failure_probability
    assert failing.alert_level in {"WARNING", "CRITICAL"}


def test_batch_scoring(tmp_path, sim):
    model_path = tmp_path / "m.joblib"
    train(sim, source="simulated", out_path=model_path, reports_dir=tmp_path)
    scored = MaintenancePredictor(model_path).assess_frame(sim.head(300))
    assert len(scored) == 300
    assert set(scored["alert_level"]) <= {"OK", "WARNING", "CRITICAL"}
    assert scored["failure_probability"].between(0, 1).all()
    risky = scored.sort_values("failure_probability").iloc[-1]
    assert risky["reasons"]  # highest-risk reading comes with an explanation
