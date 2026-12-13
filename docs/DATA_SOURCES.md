# Data sources

Everything this project uses is openly licensed. Nothing proprietary or company-internal is
needed to reproduce any result.

## AI4I 2020 Predictive Maintenance Dataset

- **Source:** UCI Machine Learning Repository, https://archive.ics.uci.edu/dataset/601
- **Citation:** Matzka, S. (2020). *Explainable Artificial Intelligence for Predictive
  Maintenance Applications.* Third International Conference on Artificial Intelligence for
  Industries (AI4I 2020). DOI: 10.24432/C5HS5C
- **License:** CC BY 4.0
- **Content:** 10,000 machine readings: product type (L/M/H), air and process temperature,
  rotational speed, torque and tool wear. Labels: machine failure plus five failure modes
  (tool wear, heat dissipation, power, overstrain and random failure).
- **How it is fetched:** `safetyai.maintenance.data.download_ai4i()` downloads it from UCI
  into `data/`.

## Construction-PPE

- **Source:** Ultralytics, https://docs.ultralytics.com/datasets/detect/construction-ppe/
- **License:** CC BY 4.0
- **Content:** about 1,000 construction-site images (800 train / 200 val), 12 classes:
  `helmet, gloves, vest, boots, goggles, Person, no_helmet, no_goggle, no_gloves, no_boots,
  forklift, no_vest`.
- **How it is fetched:** downloaded automatically by Ultralytics on the first
  `python -m safetyai.vision.train`.

## Pretrained weights

- YOLO11s COCO checkpoint (`yolo11s.pt`; `yolo11n.pt` for the quick CPU test), from Ultralytics GitHub releases, AGPL-3.0.

## Useful open datasets for extending the project

| Dataset | Use | License |
|---|---|---|
| SH17 (17 PPE classes, about 8k images) | Larger PPE detector | Check the license in its GitHub repo before use |
| Hard Hat Workers (Roboflow Universe) | Helmet detection | Check the license on its Roboflow page |
| NASA C-MAPSS turbofan degradation | Remaining-useful-life regression | Public domain (US Gov) |
| OSHA Severe Injury Reports | NLP incident classification | Public domain (US Gov) |
