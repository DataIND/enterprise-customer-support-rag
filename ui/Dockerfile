# Small image for the Streamlit UI. It talks to the API over HTTP, so it needs neither
# the app package nor its heavy dependencies (Docling, torch).
FROM python:3.11-slim-bookworm

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    RAG_API_URL=http://api:8000

COPY ui/requirements.txt ui/requirements.txt
RUN pip install --no-cache-dir -r ui/requirements.txt \
    && useradd --create-home --uid 10001 streamlit

COPY ui ./ui

USER streamlit
EXPOSE 8501

HEALTHCHECK --interval=10s --timeout=3s --retries=6 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"

# `python -m` puts /app on sys.path, so `import ui.client` works.
CMD ["python", "-m", "streamlit", "run", "ui/streamlit_app.py", \
     "--server.address=0.0.0.0", "--server.port=8501", \
     "--server.headless=true", "--browser.gatherUsageStats=false"]
