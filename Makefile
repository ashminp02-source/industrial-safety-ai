.PHONY: install test lint train-maintenance train-maintenance-sim train-ppe download-ppe evaluate-ppe api dashboard docker

install:
	pip install -e ".[all]"

test:
	pytest -q

lint:
	ruff check src tests app

# Official AI4I 2020 data from UCI (downloaded to data/)
train-maintenance:
	python -m safetyai.maintenance.train --source uci

# Offline: simulator that follows the published AI4I generation rules
train-maintenance-sim:
	python -m safetyai.maintenance.train --source simulated

# Construction-PPE dataset auto-downloads. Use a GPU (free Colab T4 is enough).
train-ppe:
	python -m safetyai.vision.train --imgsz 640

# Trained YOLO11s PPE weights from the GitHub Release (no GPU needed)
download-ppe:
	mkdir -p models
	curl -L -o models/ppe_yolo.pt https://github.com/ashminp02-source/industrial-safety-ai/releases/download/ppe-yolo11s-v1/ppe_yolo.pt

# Whole-system helmet decision accuracy on the validation set
evaluate-ppe:
	python -m safetyai.vision.evaluate

api:
	uvicorn safetyai.api:app --reload

dashboard:
	streamlit run app/dashboard.py

docker:
	docker build -t safetyai .
