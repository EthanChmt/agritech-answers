# Agritech Answers : prédiction et recommandation de rendement agricole

[![CI/CD](https://github.com/EthanChmt/agritech-answers/actions/workflows/ci_cd.yaml/badge.svg)](https://github.com/EthanChmt/agritech-answers/actions/workflows/ci_cd.yaml)

Application web pour aider les agriculteurs à estimer le rendement de leur parcelle (en tonnes par hectare) et à comparer les cultures.
Une API FastAPI sert un modèle de Machine Learning, et une interface Streamlit l'interroge.

## Ce que fait l'application

- **Prédiction** : l'utilisateur choisit une culture et décrit sa parcelle (pluie, température, engrais, irrigation…). Il obtient un rendement estimé avec une fourchette d'incertitude.
- **Recommandation** : l'utilisateur ne décrit que sa parcelle. L'application simule le rendement de chacune des 6 cultures et les classe.

> **Limite à connaître.** Dans le jeu de données utilisé, la culture n'a aucun effet mesurable sur le rendement : l'écart prédit entre la meilleure et la moins bonne culture (≈ 0,01 t/ha) est très inférieur à l'erreur du modèle (≈ 0,5 t/ha). Le classement ne permet donc pas de désigner une culture optimale, et l'API le signale (`uncertainty_warning`). Ce qui change réellement le rendement : la pluie, l'engrais et l'irrigation.

## Architecture

```mermaid
flowchart LR
    subgraph Entraînement
        D[(CSV brut)] --> T[src/train.py<br/>Optuna + MLflow]
        T --> R[(Registry MLflow<br/>alias champion)]
        T --> M[models/<br/>final_model.joblib<br/>+ métadonnées]
    end
    subgraph Docker Compose
        M -. volume lecture seule .-> A[API FastAPI<br/>:8000]
        F[Front Streamlit<br/>:8501] -- HTTP --> A
    end
    U((Agriculteur)) --> F
```

Deux images séparées : l'image de l'API contient uniquement le code, **le modèle n'est pas copié dedans**. Il est chargé au démarrage depuis `/models`. Changer de champion ne demande donc pas de reconstruire l'image, seulement de remplacer le fichier exporté et de redémarrer l'API.

## Structure du dépôt

```
api/            API FastAPI (main.py, schemas.py), Dockerfile, requirements
frontend/       Interface Streamlit (app.py), Dockerfile, requirements
src/            Pipeline d'entraînement : données, prétraitement, évaluation, MLflow, export
notebooks/      01 EDA et analyse, 02 baselines, 03 optimisation Optuna
tests/          Tests pytest (API, intégration, src)
models/         Export du modèle champion (joblib + JSON), quelques Ko
.github/        Workflow CI/CD
docker-compose.yml
```

## Démarrage rapide (Docker)

Prérequis : Docker Desktop.

```bash
git clone https://github.com/EthanChmt/agritech-answers.git
cd agritech-answers
docker compose up --build
```

- Interface : http://localhost:8501
- API et documentation interactive : http://localhost:8000/docs

Exemple d'appel à l'API :

```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" \
  -d '{"rainfall_mm": 600, "temperature_celsius": 27, "fertilizer_used": true, "irrigation_used": true, "crop": "Wheat"}'
```

## Développement local (sans Docker)

Prérequis : [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run uvicorn api.main:app --port 8000      # terminal 1, depuis la racine
cd frontend && uv run streamlit run app.py   # terminal 2
```

## Réentraîner le modèle

1. Placer le CSV brut dans `data/raw/Agriculture_Crop_Yield/crop_yield.csv` (les données ne sont pas versionnées).
2. Lancer l'entraînement :
   ```bash
   uv run python -m src.train
   ```
   Il optimise Ridge et HistGradientBoosting avec Optuna (validation croisée), journalise tout dans MLflow, enregistre le champion dans le registry (`models:/crop-yield-regressor@champion`) et **exporte** `models/final_model.joblib` et `models/final_model_metadata.json`.
3. Consulter les expériences : `uv run mlflow ui --backend-store-uri sqlite:///mlflow.db` puis http://localhost:5000.
4. Versionner le nouvel export (`git add models/`) pour que l'API le charge.

Reproductibilité : seed fixé à 42, même découpage 80/20 partout (`src/data.py`). Le fichier joblib est un pickle : il doit être rechargé avec la **même version de scikit-learn** (1.9.1, figée dans `api/requirements.txt`). L'API compare la version enregistrée dans les métadonnées et affiche un avertissement en cas d'écart.

## Tests

```bash
uv run pytest
uv run ruff check .
```

Les tests couvrent la validation des entrées de l'API, les endpoints `/predict` et `/recommend`, l'avertissement d'incertitude, le cas « modèle absent » (503), le prétraitement, le découpage, les métriques, la règle de sélection du modèle et l'export.

## CI/CD (GitHub Actions)

Fichier : `.github/workflows/ci_cd.yaml`.

| Job | Rôle | Quand |
|---|---|---|
| `test` | Installe les dépendances figées (`uv sync --frozen`), lance ruff puis pytest | Push sur `main` ou `feature/**`, Pull Request vers `main` |
| `build` | Construit les deux images, démarre l'ensemble avec `docker compose up --wait`, vérifie `/health`, `/predict` et le front | Après `test` |
| `deploy` | Publie les images sur Docker Hub (tags `latest` et SHA du commit) | Après `build`, **uniquement sur `main`** |

Un job ne démarre que si le précédent est vert : si pytest échoue, le run passe au rouge, GitHub envoie un e-mail et rien n'est construit ni publié.

Secrets à créer dans *Settings > Secrets and variables > Actions* : `DOCKERHUB_USERNAME` et `DOCKERHUB_TOKEN` (jeton d'accès Docker Hub). Aucun secret n'est écrit dans le dépôt.

## Choix techniques

- **Modèle** : Ridge retenu (R² ≈ 0,91, RMSE ≈ 0,50 t/ha). Il est aussi performant que le gradient boosting et plus simple à interpréter. Le plafond vient du bruit des données.
- **Pas de fusion des deux jeux de données** : ils n'ont aucune clé commune (le premier n'a ni pays ni année). Le second sert de validation externe des ordres de grandeur.
- **Rentabilité** : non calculable, le jeu de données ne contient ni prix ni coûts.