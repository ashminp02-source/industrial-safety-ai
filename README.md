# SafetyAI: Open-Source AI for Industrial Safety

[![CI](https://github.com/ashminp02-source/industrial-safety-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/ashminp02-source/industrial-safety-ai/actions)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-AGPL--3.0-green)

An end-to-end, fully open-source system that applies machine learning to two of the most
common causes of industrial accidents:

| Module | Problem | Approach | Open data |
|---|---|---|---|
| **PPE compliance** | Workers without a helmet, vest, boots, gloves or goggles; people too close to forklifts | YOLO11 object detection with a zone-based compliance engine | [Construction-PPE](https://docs.ultralytics.com/datasets/detect/construction-ppe/) (CC BY 4.0) |
| **Predictive maintenance** | Unexpected machine breakdowns that injure operators | Gradient-boosted classifier, with recall-weighted alert thresholds and failure-mode diagnosis | [AI4I 2020](https://archive.ics.uci.edu/dataset/601) (UCI, CC BY 4.0) |

Both modules are served by a **FastAPI** REST service and a **Streamlit** control-room
dashboard. The project is tested with **pytest**, checked by **GitHub Actions** CI and
packaged with **Docker**.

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

| Model | ROC-AUC | PR-AUC | Recall | Precision | F1 |
|---|---|---|---|---|---|
| Logistic regression (baseline) | 0.936 | 0.441 | 0.50 | 0.43 | 0.46 |
| **HistGradientBoosting + engineered features** | **0.980** | **0.902** | **0.84** | **0.84** | **0.84** |

- The model catches **57 of 68 failures** with only 11 false alarms, against 34 caught and 46
  false alarms for the baseline.
- 5-fold cross-validated PR-AUC: **0.887 ± 0.018**.
- Failure-mode diagnosis: F1 = 1.00 for heat-dissipation, power and overstrain failures.
  Tool-wear failures (F1 = 0) are random within the 200–240 min replacement window by
  design, so the model can't predict them; the rule-based "schedule tool replacement"
  alert covers this case.
- Most important features (permutation importance): rotational speed, temperature
  difference, and the engineered tool strain and power features.

### PPE detection

Construction-PPE, 200 validation images, YOLO11n.

| Run | mAP50 | mAP50-95 | Precision | Recall |
|---|---|---|---|---|
| CPU smoke test (5 epochs, 416 px) | 0.572 | 0.375 | 0.815 | 0.520 |
| Full training (100 epochs, 640 px, GPU) | _run [Colab guide](docs/train_on_colab.md)_ | | | |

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
make train-ppe                # downloads Construction-PPE, fine-tunes YOLO11n (GPU recommended)
make test
make dashboard                # http://localhost:8501
make api                      # http://localhost:8000/docs
```

No GPU? Train the detector for free on Google Colab: see [docs/train_on_colab.md](docs/train_on_colab.md).

### Use it

```bash
# PPE check on a photo, video or webcam (violations logged to CSV)
python -m safetyai.vision.detect --source site.jpg --zone welding_bay --save out.jpg
python -m safetyai.vision.detect --source cctv.mp4 --events reports/events.csv --save out.mp4

# REST API
curl -X POST localhost:8000/maintenance/predict -H 'Content-Type: application/json' \
  -d '{"type":"L","air_temp_k":300,"process_temp_k":308.5,"rpm":1250,"torque_nm":70,"tool_wear_min":230}'
curl -X POST "localhost:8000/ppe/check?zone=construction" -F file=@site.jpg
```

## Project structure

```
src/safetyai/
  maintenance/   data.py (download + simulator), features.py, train.py, predict.py
  vision/        compliance.py (rules engine), detect.py (YOLO inference), train.py
  api.py         FastAPI service
app/dashboard.py Streamlit dashboard
configs/         zone_policy.yaml
tests/           unit + end-to-end tests
docs/            data sources, Colab guide, model cards
```

## Data and licenses

All data and tools are open source; see [docs/DATA_SOURCES.md](docs/DATA_SOURCES.md).
The code is AGPL-3.0, because it builds on Ultralytics YOLO (AGPL-3.0).

## Limitations and next steps

- AI4I 2020 is a synthetic dataset modelled on real milling machines. Before deploying on
  a real line, validate on site data (e.g. NASA C-MAPSS turbofan data for RUL estimation).
- Construction-PPE has about 1,000 images. Adding SH17 or the Hard Hat Workers dataset would
  improve robustness to lighting, camera angle and occlusion.
- Planned: multi-object tracking (ByteTrack) for per-worker events across frames, danger-zone
  polygons, and an NLP module that classifies OSHA incident reports.
