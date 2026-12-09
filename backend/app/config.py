"""Configuración central del servicio de IA.

Todos los registros (datos de entrenamiento, predicciones, cargas y modelos
entrenados) se guardan en la base de datos. El servicio no escribe archivos.
"""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent          # backend/
FRONTEND_DIR = BASE_DIR.parent / "frontend"

# SQLite por defecto; para PostgreSQL:
#   DATABASE_URL=postgresql+psycopg2://usuario:clave@localhost:5432/shipping_delay
DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{BASE_DIR / 'shipping_delay.db'}")

# Umbrales de calidad (CRISP-ML(Q)): un modelo solo se activa si los cumple.
QUALITY_THRESHOLDS = {
    "roc_auc": float(os.getenv("MIN_ROC_AUC", 0.70)),
    "accuracy": float(os.getenv("MIN_ACCURACY", 0.65)),
    "f1": float(os.getenv("MIN_F1", 0.60)),
}

MIN_TRAINING_ROWS = 500          # registros con resultado real necesarios para entrenar
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
RANDOM_STATE = 42


def utcnow():
    """Fecha/hora UTC (naive) para columnas TIMESTAMP."""
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).replace(tzinfo=None)
