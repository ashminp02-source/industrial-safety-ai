# Train the PPE detector on a free Colab GPU

**Easiest:** open [the ready-made notebook](https://colab.research.google.com/github/ashminp02-source/industrial-safety-ai/blob/main/notebooks/train_ppe_colab.ipynb), choose **Runtime → Change runtime type → T4 GPU**, then **Runtime → Run all**.

Manual steps:

1. Open https://colab.research.google.com, create a notebook, then choose
   **Runtime → Change runtime type → T4 GPU**.
2. Run these cells:

```python
!git clone https://github.com/ashminp02-source/industrial-safety-ai.git
%cd industrial-safety-ai
!pip install -q -e ".[vision]"
```

```python
!python -m safetyai.vision.train --imgsz 640 --batch 16 --device 0
```

This fine-tunes YOLO11s for up to 150 epochs. Early stopping ends training when validation
mAP stops improving for 30 epochs, which prevents overfitting. It takes about 45 to 75 minutes
on a T4 and saves:

- `models/ppe_yolo.pt`: the trained weights
- `reports/ppe_metrics.json`: mAP, precision, recall and per-class scores
- `runs/ppe/`: training curves, confusion matrix and sample predictions (good for the README)

3. Download the outputs:

```python
from google.colab import files
!zip -r ppe_outputs.zip models/ppe_yolo.pt reports/ppe_metrics.json runs/ppe/*.png runs/ppe/*.jpg
files.download("ppe_outputs.zip")
```

Copy `ppe_yolo.pt` to `models/` locally. To share the weights, attach them to a GitHub
Release rather than committing them to git.
