# Docker image for a Hugging Face Space (Docker Spaces need a paid plan) or any Docker host.
# The Space holds only this file and README.md: the code is cloned from GitHub at build
# time, the PPE weights come from the GitHub release and the machine model is trained on
# AI4I 2020. To update the demo after a push to GitHub: Space settings -> Factory rebuild.
FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends git libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Hugging Face runs the container as user 1000.
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH \
    SAFETYAI_HOME=/home/user/app SAFETYAI_DEMO=1 \
    YOLO_CONFIG_DIR=/home/user/.config/Ultralytics PYTHONUNBUFFERED=1

ARG REPO=https://github.com/ashminp02-source/industrial-safety-ai.git
ARG REF=main
RUN git clone --depth 1 --branch "$REF" "$REPO" "$SAFETYAI_HOME"
WORKDIR $SAFETYAI_HOME

RUN pip install --no-cache-dir --user --extra-index-url https://download.pytorch.org/whl/cpu \
    -e ".[vision,dashboard]"

# Models are built into the image, so the demo starts ready to use.
RUN python -m safetyai.vision.download \
    && (python -m safetyai.maintenance.train --source uci \
        || python -m safetyai.maintenance.train --source simulated)

EXPOSE 7860
CMD ["python", "-m", "streamlit", "run", "app/dashboard.py", \
     "--server.address=0.0.0.0", "--server.port=7860", "--server.headless=true", \
     "--server.maxUploadSize=50", "--server.enableXsrfProtection=false"]
