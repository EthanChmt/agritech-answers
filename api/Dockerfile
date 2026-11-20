# Image de l'API : uniquement le code. Le modèle n'est PAS dans l'image, il est monté sur /models au démarrage.
# Build depuis la racine du dépôt : docker build -f api/Dockerfile -t agritech-api .
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MODEL_PATH=/models/final_model.joblib

WORKDIR /app

# Dépendances d'abord : cette couche n'est reconstruite que si requirements.txt change
COPY api/requirements.txt api/requirements.txt
RUN pip install -r api/requirements.txt

COPY api/ api/

# Utilisateur sans privilèges
RUN useradd --create-home --uid 10001 app
USER app

EXPOSE 8000

# Sain seulement si l'API répond ET que le modèle est chargé
HEALTHCHECK --interval=15s --timeout=5s --start-period=15s --retries=3 \
    CMD ["python", "-c", "import json, sys, urllib.request as u; sys.exit(0 if json.load(u.urlopen('http://localhost:8000/health', timeout=3))['model_loaded'] else 1)"]

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]