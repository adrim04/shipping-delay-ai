"""Lógica de negocio: carga de CSV, registro de modelos, predicción, resultado real y entrenamiento.

Todo se lee y se escribe en la base de datos; el servicio no usa archivos.
"""
import json
import threading

import pandas as pd
from sqlalchemy import func
from sqlalchemy.orm import Session

from app import models
from app.config import MIN_TRAINING_ROWS, QUALITY_THRESHOLDS, utcnow
from app.ml import pipeline as ml

_lock = threading.Lock()
_cache: dict = {"version": None, "pipeline": None}

# nombre de columna en la BD -> nombre en el dataset original
DB_TO_DATASET = {
    "warehouse_block": "Warehouse_block", "mode_of_shipment": "Mode_of_Shipment",
    "customer_care_calls": "Customer_care_calls", "customer_rating": "Customer_rating",
    "cost_of_the_product": "Cost_of_the_Product", "prior_purchases": "Prior_purchases",
    "product_importance": "Product_importance", "gender": "Gender",
    "discount_offered": "Discount_offered", "weight_in_gms": "Weight_in_gms",
}
DATASET_TO_DB = {v: k for k, v in DB_TO_DATASET.items()}
FEATURE_COLS = list(DB_TO_DATASET)
MAX_INVALID_DETAIL = 100


def label(cls):
    return None if cls is None else ml.LABELS[int(cls)]


# ------------------------------------------------------------ serialización
def model_to_dict(m: models.ModelVersion) -> dict:
    return {
        "id": m.id, "version": m.version, "algorithm": m.algorithm, "status": m.status,
        "hyperparameters": json.loads(m.hyperparameters or "{}"),
        "records_used": m.records_used, "train_rows": m.train_rows, "test_rows": m.test_rows,
        "accuracy": m.accuracy, "precision": m.precision, "recall": m.recall,
        "f1_score": m.f1_score, "roc_auc": m.roc_auc, "cv_roc_auc": m.cv_roc_auc,
        "confusion_matrix": json.loads(m.confusion_matrix or "{}"),
        "feature_importance": json.loads(m.feature_importance or "[]"),
        "comparison": json.loads(m.comparison or "[]"),
        "quality_thresholds": QUALITY_THRESHOLDS,
        "quality_notes": m.quality_notes, "trained_at": m.trained_at,
    }


def shipment_to_dict(s: models.Shipment) -> dict:
    return {
        **{c: getattr(s, c) for c in ["id", "origin", "upload_id", *FEATURE_COLS, "predicted_class",
                                      "predicted_label", "probability_delay", "real_class",
                                      "real_source", "created_at"]},
        "real_label": label(s.real_class),
        "model_version": s.model_version.version if s.model_version else None,
    }


def shipment_fingerprint(data: dict, real_class: int) -> str:
    return ml.fingerprint(*(data[c] for c in FEATURE_COLS), real_class)


# ------------------------------------------------------------ resumen
def records_summary(db: Session) -> dict:
    S = models.Shipment
    total = db.query(func.count(S.id)).scalar()
    from_csv = db.query(func.count(S.id)).filter(S.origin == "CSV").scalar()
    preds = db.query(func.count(S.id)).filter(S.origin == "PREDICCION").scalar()
    preds_real = db.query(func.count(S.id)).filter(S.origin == "PREDICCION",
                                                   S.real_class.isnot(None)).scalar()
    ready = db.query(func.count(S.id)).filter(S.real_class.isnot(None)).scalar()
    return {"total": total, "from_csv": from_csv, "predictions": preds,
            "predictions_with_real": preds_real, "training_ready": ready,
            "min_training_rows": MIN_TRAINING_ROWS}


# ------------------------------------------------------------ carga de CSV
def load_csv(db: Session, content: bytes, filename: str) -> dict:
    """Valida fila por fila y registra solo las filas nuevas.

    - Inválida: no se carga, se cuenta y se informa el motivo.
    - Duplicada (ya existe en la BD o se repite en el mismo archivo): no se carga, se cuenta.
    - Nueva: se registra en la tabla shipments.
    """
    df = ml.read_csv_bytes(content)              # error de archivo completo -> DatasetValidationError
    valid, invalid = ml.validate_rows(df)

    existing = {fp for (fp,) in db.query(models.Shipment.fingerprint)
                .filter(models.Shipment.fingerprint.isnot(None))}
    seen, new_rows, duplicates = set(), [], 0
    for row in valid:
        data = {DATASET_TO_DB[k]: v for k, v in row.items() if k in DATASET_TO_DB}
        real = row[ml.TARGET]
        fp = shipment_fingerprint(data, real)
        if fp in existing or fp in seen:
            duplicates += 1
            continue
        seen.add(fp)
        new_rows.append({**data, "real_class": real, "fingerprint": fp})

    upload = models.Upload(filename=filename, rows_sent=len(df), rows_loaded=len(new_rows),
                           rows_duplicate=duplicates, rows_invalid=len(invalid),
                           invalid_detail=json.dumps(invalid[:MAX_INVALID_DETAIL], ensure_ascii=False))
    db.add(upload)
    db.flush()                                   # obtiene upload.id
    now = utcnow()
    db.bulk_insert_mappings(models.Shipment, [
        {**r, "origin": "CSV", "upload_id": upload.id, "real_source": "CSV", "created_at": now}
        for r in new_rows])
    db.commit()
    db.refresh(upload)
    return upload_to_dict(db, upload)


def upload_message(u: models.Upload) -> str:
    def filas(n):
        return f"{n} fila{'s' if n != 1 else ''}"
    return (f"Se enviaron {filas(u.rows_sent)} para carga: se cargaron {filas(u.rows_loaded)} exitosamente, "
            f"{filas(u.rows_duplicate)} no fueron cargadas por duplicidad y "
            f"{u.rows_invalid} {'eran inválidas' if u.rows_invalid != 1 else 'era inválida'}.")


def upload_to_dict(db: Session, u: models.Upload) -> dict:
    return {"id": u.id, "filename": u.filename, "rows_sent": u.rows_sent,
            "rows_loaded": u.rows_loaded, "rows_duplicate": u.rows_duplicate,
            "rows_invalid": u.rows_invalid, "message": upload_message(u),
            "invalid_rows": json.loads(u.invalid_detail or "[]"),
            "total_records": db.query(func.count(models.Shipment.id)).scalar(),
            "uploaded_at": u.uploaded_at}


# ------------------------------------------------------------ modelos
def get_active_model(db: Session) -> models.ModelVersion | None:
    return (db.query(models.ModelVersion).filter_by(status="ACTIVO")
            .order_by(models.ModelVersion.id.desc()).first())


def _get_pipeline(mv: models.ModelVersion):
    if _cache["version"] != mv.version:
        _cache["pipeline"] = ml.model_from_bytes(mv.model_blob)   # el modelo se lee desde la BD
        _cache["version"] = mv.version
    return _cache["pipeline"]


def training_dataframe(db: Session) -> pd.DataFrame:
    """Todos los envíos con resultado real (CSV + predicciones confirmadas por el usuario)."""
    S = models.Shipment
    rows = db.query(*[getattr(S, c) for c in FEATURE_COLS], S.real_class) \
        .filter(S.real_class.isnot(None)).all()
    df = pd.DataFrame(rows, columns=[DB_TO_DATASET[c] for c in FEATURE_COLS] + [ml.TARGET])
    return df


class NotEnoughData(ValueError):
    pass


def train_new_version(db: Session, algorithm: str = "auto"):
    """Entrena con los registros de la BD, evalúa y aplica la compuerta de calidad.

    Devuelve (modelo, aprobado, mensaje, registros_usados).
    """
    with _lock:
        df = training_dataframe(db)
        if len(df) < MIN_TRAINING_ROWS:
            raise NotEnoughData(
                f"Hay {len(df)} registros con resultado real en la base de datos; se necesitan al menos "
                f"{MIN_TRAINING_ROWS}. Carga un archivo CSV primero.")
        if df[ml.TARGET].nunique() < 2:
            raise NotEnoughData("Los registros solo tienen una clase; se necesitan envíos a tiempo y con retraso.")
        result = ml.train_and_select(df, only=algorithm)
        ok, failures = ml.passes_quality_gate(result.metrics)
        version = f"v{utcnow():%Y%m%d-%H%M%S-%f}"[:-3]

        mv = models.ModelVersion(
            version=version, algorithm=result.algorithm,
            hyperparameters=json.dumps(result.params), records_used=len(df),
            train_rows=result.train_rows, test_rows=result.test_rows,
            accuracy=result.metrics["accuracy"], precision=result.metrics["precision"],
            recall=result.metrics["recall"], f1_score=result.metrics["f1"],
            roc_auc=result.metrics["roc_auc"], cv_roc_auc=result.metrics["cv_roc_auc"],
            confusion_matrix=json.dumps(result.metrics["confusion_matrix"]),
            feature_importance=json.dumps(ml.feature_importance(result.pipeline)),
            comparison=json.dumps(result.comparison),
            model_blob=ml.model_to_bytes(result.pipeline),
            status="ACTIVO" if ok else "RECHAZADO",
            quality_notes="Supera todos los umbrales de calidad" if ok
            else "No supera: " + "; ".join(failures))
        if ok:
            db.query(models.ModelVersion).filter_by(status="ACTIVO").update({"status": "INACTIVO"})
        db.add(mv)
        db.commit()
        db.refresh(mv)
        msg = (f"Modelo {version} ({result.algorithm}) entrenado con {len(df)} registros y activado."
               if ok else
               f"Modelo {version} rechazado por la compuerta de calidad: {', '.join(failures)}. "
               "Se mantiene el modelo anterior.")
        return mv, ok, msg, len(df)


# ------------------------------------------------------------ predicción y resultado real
def predict(db: Session, data: dict) -> tuple[models.Shipment, models.ModelVersion]:
    mv = get_active_model(db)
    if mv is None:
        raise RuntimeError("Todavía no hay un modelo entrenado. Carga un CSV y entrena el modelo.")
    real = data.pop("real_class", None)
    row = pd.DataFrame([{DB_TO_DATASET[c]: data[c] for c in FEATURE_COLS}])[ml.FEATURES]
    proba = float(_get_pipeline(mv).predict_proba(row)[0, 1])
    cls = int(proba >= 0.5)
    s = models.Shipment(origin="PREDICCION", model_version_id=mv.id, **data,
                        predicted_class=cls, predicted_label=ml.LABELS[cls],
                        probability_delay=round(proba, 4))
    if real is not None:
        _set_real(s, real)
    db.add(s)
    db.commit()
    db.refresh(s)
    return s, mv


def _set_real(s: models.Shipment, real: int) -> None:
    s.real_class = int(real)
    s.real_source = "USUARIO"
    s.real_updated_at = utcnow()
    s.fingerprint = shipment_fingerprint({c: getattr(s, c) for c in FEATURE_COLS}, real)


def set_real_result(db: Session, s: models.Shipment, real: int) -> models.Shipment:
    _set_real(s, real)
    db.commit()
    db.refresh(s)
    return s
