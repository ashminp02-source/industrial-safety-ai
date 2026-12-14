# SafetyAI: Open-Source AI for Industrial Safety

[![CI](https://github.com/ashminp02-source/industrial-safety-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/ashminp02-source/industrial-safety-ai/actions)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-AGPL--3.0-green)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ashminp02-source/industrial-safety-ai/blob/main/notebooks/train_ppe_colab.ipynb)

**[▶ Try the live demo](https://safetyai-demo.streamlit.app)**: upload a site photo or use a
sample, no install needed. (If the app is asleep, click "Yes, get this app back up" and wait
about a minute.)

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://safetyai-demo.streamlit.app)

| Site overview | PPE check | Machine health |
|---|---|---|
| ![Site overview](docs/images/dashboard_overview.jpg) | ![PPE check result](docs/images/dashboard_ppe.jpg) | ![Machine health check](docs/images/dashboard_machine.jpg) |

An end-to-end, fully open-source system that applies machine learning to two of the most
common causes of industrial accidents:

| Module | Problem | Approach | Open data |
|---|---|---|---|
| **PPE compliance** | Workers without a helmet, vest, boots, gloves or goggles; people too close to forklifts or inside danger zones | YOLO11 detection with ByteTrack tracking, a zone-based compliance engine and multi-frame alert confirmation | [Construction-PPE](https://docs.ultralytics.com/datasets/detect/construction-ppe/) (CC BY 4.0) |
| **Predictive maintenance** | Unexpected machine breakdowns that injure operators | Gradient-boosted classifier, with recall-weighted alert thresholds and failure-mode diagnosis | [AI4I 2020](https://archive.ics.uci.edu/dataset/601) (UCI, CC BY 4.0) |

Both modules are served by a **FastAPI** REST service and a **Streamlit** control-room
dashboard. The project is tested with **pytest**, checked by **GitHub Actions** CI and
packaged with **Docker Compose**.

![PPE compliance on a loading dock](docs/images/demo_warehouse.jpg)
*Trained model on an unseen validation image (zone policy: helmet, vest, boots). It flags the
forklift driver for no helmet without raising a "near forklift" alarm for him, flags the
workers in street clothes, and passes the worker in full PPE (#3). One error: the distant
worker #2 is flagged "helmet?" because the model didn't detect their helmet.*

## What it does on a real site

| Need on the shop floor | How SafetyAI handles it |
|---|---|
| Watch existing CCTV cameras | Reads RTSP/HTTP streams, video files or webcams; reconnects automatically when a camera drops |
| Know *who* is unsafe, not just *that* someone is | ByteTrack keeps an ID for each worker across frames |
| No alarm fatigue | An alert fires only when a violation persists across frames (default: 6 of 10), with a 60 s cooldown per worker and violation. A missing helmet alerts even when "no helmet" isn't explicitly detected; boots and gloves, which are often hidden, alert only on an explicit "no boots" or "no gloves" |
| Fewer forklift false alarms | Ground-plane check: a worker far behind a forklift isn't flagged just because their boxes overlap in the 2D image. The forklift driver is ignored |
| Different rules per area | YAML zone policies (e.g. goggles only in the welding bay) and danger-zone polygons (press, crane radius, dock edge) |
| Evidence for safety audits | Every incident goes to a database (SQLite) with time, camera, zone, worker ID and an annotated snapshot. Daily and per-type reports export to CSV |
| Tell supervisors immediately | Slack, Microsoft Teams or any webhook |
| Score machine data the plant already exports | Batch scoring of historian/SCADA CSV exports (CLI, API and dashboard upload) |
| Run on edge hardware | Export to ONNX, TensorRT (NVIDIA Jetson) or OpenVINO (Intel) |

In a test on site footage, multi-frame confirmation plus per-item alert rules cut alerts
from **36 to 2**, both correct (a worker with no helmet and no vest). Processing ran at
**11 FPS on a 4-core CPU** with the full YOLO11s model (25 FPS with YOLO11n), which is enough
for CCTV. A GPU or a TensorRT export is much faster.

```
                ┌──────────────┐   detections   ┌────────────────────┐
 CCTV / photo ─▶│ YOLO11 (PPE) │──────────────▶│ Compliance engine   │─▶ violations, event log
                └──────────────┘                │ (zone policy YAML)  │
                                                └────────────────────┘
                ┌──────────────┐  physics      ┌────────────────────┐
 PLC / sensors ▶│ Feature eng. │─ features ───▶│ HistGradientBoosting│─▶ risk, alert level,
                └──────────────┘  (power,      │ + failure-mode model│   failure mode, reasons
                                   strain, ΔT)  └────────────────────┘
                         ▲                                ▲
                         └──── FastAPI  /  Streamlit dashboard ────┘
```

## Results

### Predictive maintenance

Official AI4I 2020 data: 10,000 readings, 3.4% failures, stratified 20% test set
(2,000 readings, 68 failures). Produced by CI on every push.

| Model | Accuracy | Balanced acc. | ROC-AUC | PR-AUC | Recall | Precision | F1 |
|---|---|---|---|---|---|---|---|
| Logistic regression (baseline) | 0.960 | 0.738 | 0.936 | 0.441 | 0.50 | 0.43 | 0.46 |
| **Regularised gradient boosting** | **0.991** | **0.910** | **0.971** | **0.868** | **0.82** | **0.90** | **0.86** |

- **96.5% recall on failures with a physical cause** (heat dissipation, power, overstrain):
  55 of 57 caught, with only 6 false alarms in 2,000 readings.
- Most of the remaining misses are tool-wear and random failures. The dataset makes them
  random by design (tool wear fails at a random point in a 200–240 min window, and random
  failures are 0.1% noise), so no model can predict them from a single reading. The
  rule-based "schedule tool replacement" alert covers tool wear.
- **No overfitting:** train vs. test accuracy is 0.992 vs. 0.991, and ROC-AUC is 0.999 vs.
  0.971. Regularisation (small trees, minimum leaf size, L2 penalty, early stopping) cut the
  train/test gap without losing test accuracy. 5-fold cross-validated PR-AUC is
  0.870 ± 0.027, so results are stable across data splits.
- Failure-mode diagnosis: recall 1.00 for heat-dissipation, power and overstrain failures.
- Why not just report accuracy: only 3.4% of readings are failures, so a model that always
  predicts "no failure" already scores 96.6%. PR-AUC and recall are the honest metrics here.

### PPE detection

**Detector:** YOLO11s fine-tuned on Construction-PPE (800 training images) for 150 epochs
at 640 px on a free Colab T4 GPU. Scored on 200 unseen validation images.

| Run | mAP50 | mAP50-95 | Precision | Recall |
|---|---|---|---|---|
| CPU smoke test (YOLO11n, 5 epochs, 416 px) | 0.572 | 0.375 | 0.815 | 0.520 |
| **Full training (YOLO11s, 150 epochs, 640 px, GPU)** | **0.799** | **0.582** | **0.884** | **0.751** |

Per-class mAP50-95: Person 0.80, vest 0.75, helmet 0.69, gloves 0.67, goggles 0.66,
boots 0.62, forklift 0.61; explicit-violation classes are harder (no_boots 0.62,
no_vest 0.49, no_gloves 0.46, no_helmet 0.44, no_goggle 0.18), because they have fewer
examples and depend on small visual cues.

**Overfitting check:** validation losses fall and then flatten alongside the training
losses; they never turn upwards.

![Training curves](docs/images/training_curves.png)

**Whole-system evaluation.** mAP scores boxes; a safety officer cares whether each
*worker* gets the right decision. `python -m safetyai.vision.evaluate` runs the full
pipeline (detector + compliance rules) on the validation set and compares the helmet
decision for every labelled worker (453 workers, 173 without a helmet):

| Alert setting | Right decision | No-helmet workers caught | Alerts that are correct | False-alarm rate |
|---|---|---|---|---|
| Alert only when "no helmet" is detected | 85.2% | 62.4% | **98.2%** | **0.7%** |
| **Also alert when no helmet is seen (default)** | **86.5%** | **82.7%** | 82.2% | 11.1% |

The default favours catching unsafe workers. In live video, the multi-frame confirmation
filters out many of the single-image false alarms counted here. Sites that need near-zero
false alarms can switch to the first setting with one line in `configs/zone_policy.yaml`.
The settings were chosen on this validation set (the dataset has no separate test split),
so expect slightly lower numbers on new footage.

![Forklift and missing vest](docs/images/demo_forklift.jpg)

**Use the trained model without training:** run `python -m safetyai.vision.download`, which
fetches the [GitHub Release](https://github.com/ashminp02-source/industrial-safety-ai/releases/tag/ppe-yolo11s-v1)
and puts `ppe_yolo.pt` and `ppe_yolo.onnx` into `models/`.

## Key design decisions

- **Physics-informed features.** Mechanical power (torque × angular speed), tool strain
  (wear × torque) and the process–air temperature gap map directly to the physical failure
  mechanisms (power, overstrain and heat-dissipation failures).
- **Safety-first thresholds.** The alert threshold maximises F2, which weights recall above
  precision: a missed failure costs far more than an extra inspection. It is tuned on a
  held-out calibration split, never on the test set.
- **Leakage control.** IDs and the failure-mode flags are excluded from the features, and a
  test asserts it.
- **Explainable alerts.** Every prediction comes with plain-language reasons, such as
  "Tool strain 12,400 min·Nm near limit 11,000", plus the likely failure mode, so an
  operator knows what to act on.
- **Configurable PPE rules.** Detection and policy are separate. `configs/zone_policy.yaml`
  sets different required PPE per zone (e.g. goggles only in the welding bay), with no
  retraining.
- **Offline reproducibility.** `simulate_ai4i()` re-implements the dataset's published
  generation rules, so tests and CI run without network access.

## Quick start

```bash
git clone https://github.com/ashminp02-source/industrial-safety-ai.git
cd industrial-safety-ai
python -m venv .venv && source .venv/bin/activate
pip install -e ".[all]"
```

```bash
make train-maintenance        # downloads AI4I 2020 from UCI, trains, writes reports/
make train-ppe                # downloads Construction-PPE, fine-tunes YOLO11s (GPU recommended)
make test
make dashboard                # http://localhost:8501
make api                      # http://localhost:8000/docs
```

No GPU? Click the **Open in Colab** badge above, choose a T4 GPU, then **Run all**.

### Use it

```bash
# Live monitoring of a CCTV camera, with alerts to Slack/Teams
python -m safetyai.vision.monitor --source rtsp://user:pass@10.0.0.5/stream1 \
    --camera gate-1 --zone construction --webhook https://hooks.slack.com/services/...

# Recorded video, saving an annotated copy
python -m safetyai.vision.monitor --source shift.mp4 --camera dock-2 --save out.mp4

# Single photo
python -m safetyai.vision.detect --source site.jpg --zone welding_bay --save out.jpg

# Score a shift export of machine readings
python -m safetyai.maintenance.score --input shift.csv --output shift_scored.csv

# Export the detector for edge devices
python -m safetyai.vision.export --format onnx        # or engine (TensorRT), openvino
```

REST API (interactive docs at `/docs`):

| Endpoint | Purpose |
|---|---|
| `POST /maintenance/predict` | Risk, alert level, failure mode and reasons for one reading |
| `POST /maintenance/predict-batch` | Score an uploaded CSV |
| `POST /ppe/check?zone=...` | PPE compliance for an uploaded image |
| `GET /incidents`, `GET /incidents/summary` | Incident history for reporting / BI tools |

### Deploy on a site

```bash
export CAMERA_GATE_1_URL=rtsp://user:pass@10.0.0.5/stream1
export SAFETYAI_WEBHOOK_URL=https://hooks.slack.com/services/...   # optional
docker compose up -d     # API :8000, dashboard :8501, one monitor per camera
```

## Project structure

```
src/safetyai/
  maintenance/   data.py (download + simulator), features.py, train.py, predict.py, score.py
  vision/        compliance.py (rules engine), detect.py (image inference),
                 monitor.py (live streams, tracking, alert confirmation), train.py, export.py
  events.py      incident database + webhook alerts
  api.py         FastAPI service
app/dashboard.py Streamlit dashboard (incidents, machine health, PPE check, model cards)
configs/         zone_policy.yaml (PPE rules, danger zones, alert strictness)
notebooks/       one-click Colab GPU training
tests/           unit + end-to-end tests
docs/            data sources, Colab guide, model cards
```

## Data and licenses

All data and tools are open source; see [docs/DATA_SOURCES.md](docs/DATA_SOURCES.md).
The code is AGPL-3.0, because it builds on Ultralytics YOLO (AGPL-3.0).

## License and copyright

Copyright (C) 2026 ashminp02. SafetyAI is free software under the
[GNU Affero General Public License v3.0](LICENSE): you may use, study, share and change it,
but if you share it, or run a changed version as a website or service, you must keep this
copyright notice and publish your full source code under the same license. See
[NOTICE](NOTICE) for third-party components and data.

Security problems: please report them privately, as described in [SECURITY.md](SECURITY.md).

## Limitations and next steps

- AI4I 2020 is a synthetic dataset modelled on real milling machines. Before deploying on
  a real line, validate on site data (e.g. NASA C-MAPSS turbofan data for RUL estimation).
- Construction-PPE has about 1,000 images. Adding SH17 or the Hard Hat Workers dataset would
  improve robustness to lighting, camera angle and occlusion.
- Worker IDs come from the tracker and are per camera; they don't identify people. That is
  deliberate, for privacy. Check local rules (e.g. GDPR, works councils) before deploying
  video analytics.
- Planned: a fall-detection model (pose estimation), cross-camera worker re-identification,
  and an NLP module that classifies OSHA incident reports.
