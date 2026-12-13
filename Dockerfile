FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
COPY configs ./configs
COPY app ./app
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu \
    -e ".[vision,api,dashboard]"

# Mount trained artifacts: docker run -v $PWD/models:/app/models -v $PWD/reports:/app/reports
VOLUME ["/app/models", "/app/reports"]
EXPOSE 8000 8501

# API by default; for the dashboard:  docker run -p 8501:8501 safetyai streamlit run app/dashboard.py
CMD ["uvicorn", "safetyai.api:app", "--host", "0.0.0.0", "--port", "8000"]
