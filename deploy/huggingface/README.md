---
title: SafetyAI
emoji: 🦺
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
license: agpl-3.0
short_description: PPE detection and machine-failure prediction for site safety
---

# SafetyAI: industrial safety demo

Upload a site photo to find workers missing a helmet, vest or boots, or enter machine
readings to get a failure risk with the reasons and what to do.

- PPE camera model: YOLO11s trained on Construction-PPE (mAP50 0.80)
- Machine failure model: gradient boosting on AI4I 2020 (accuracy 99.1%)

Code, training notebooks and documentation:
https://github.com/ashminp02-source/industrial-safety-ai

This is a public demo: what you upload is private to your visit and deleted after a few
hours. Data: AI4I 2020 (UCI) and Construction-PPE, both CC BY 4.0.
