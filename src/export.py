"""Export du modèle champion : un fichier joblib + un JSON de métadonnées, chargés par l'API au démarrage."""

import json
import platform
from datetime import UTC, datetime
from pathlib import Path

import joblib
import sklearn

from src.config import EXPORT_DIR, METADATA_FILENAME, MODEL_FILENAME


def export_champion(pipe, metadata: dict, directory: Path = EXPORT_DIR) -> tuple[Path, Path]:
    """Écrit `final_model.joblib` et `final_model_metadata.json` dans `directory`.

    Les versions de scikit-learn et de Python sont ajoutées aux métadonnées : un fichier joblib est un pickle,
    il doit être rechargé avec la même version de scikit-learn (l'API vérifie et prévient en cas d'écart).
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    model_path = directory / MODEL_FILENAME
    metadata_path = directory / METADATA_FILENAME

    joblib.dump(pipe, model_path)
    full_metadata = {
        **metadata,
        "sklearn_version": sklearn.__version__,
        "python_version": platform.python_version(),
        "exported_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    metadata_path.write_text(json.dumps(full_metadata, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    return model_path, metadata_path