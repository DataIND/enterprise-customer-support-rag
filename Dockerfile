FROM python:3.11-slim-bookworm

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=4 \
    HF_HOME=/opt/docling/hf \
    TORCH_HOME=/opt/docling/torch \
    DOCLING_ARTIFACTS_PATH=/opt/docling/models

# Docling's PDF pipeline imports OpenCV and ONNX. Slim images omit those libraries.
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY app ./app
COPY alembic ./alembic
COPY alembic.ini ./

# CPU torch first so Docling does not pull a CUDA wheel. Headless OpenCV avoids libGL
# mismatches. Model weights are baked in so PDF conversion does not download on first use.
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch \
    && pip install --no-cache-dir -e . \
    && TV="$(python -c 'import importlib.metadata as m; print(m.version("torchvision"))')" \
    && pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
        --force-reinstall --no-deps "torchvision==${TV}" \
    && (pip uninstall -y opencv-python opencv-python-headless || true) \
    && pip install --no-cache-dir opencv-python-headless \
    && mkdir -p /opt/docling/models \
    && docling-tools models download --output-dir /opt/docling/models

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
