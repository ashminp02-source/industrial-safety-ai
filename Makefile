.PHONY: install test lint train-maintenance train-maintenance-sim train-ppe api dashboard docker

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
	python -m safetyai.vision.train --epochs 100 --imgsz 640

api:
	uvicorn safetyai.api:app --reload

dashboard:
	streamlit run app/dashboard.py

docker:
	docker build -t safetyai .
