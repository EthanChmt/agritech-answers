# Image du front Streamlit : aucune logique de ML, il interroge l'API par le réseau (variable API_URL).
# Build depuis la racine du dépôt : docker build -f frontend/Dockerfile -t agritech-front .
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    API_URL=http://api:8000

WORKDIR /app

COPY frontend/requirements.txt requirements.txt
RUN pip install -r requirements.txt

COPY frontend/ .

RUN useradd --create-home --uid 10001 app
USER app

EXPOSE 8501

HEALTHCHECK --interval=15s --timeout=5s --start-period=15s --retries=3 \
    CMD ["python", "-c", "import urllib.request as u; u.urlopen('http://localhost:8501/_stcore/health', timeout=3)"]

CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true"]