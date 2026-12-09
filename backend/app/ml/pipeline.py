"""
Pipeline de Machine Learning siguiendo CRISP-ML(Q).

Fases cubiertas en este módulo:
  2. Ingeniería de datos   -> read_csv_bytes(), validate_rows(), fingerprint()
  3. Ingeniería del modelo -> build_candidates(), train_and_select()
  4. Evaluación del modelo -> evaluate(), passes_quality_gate()
"""
from __future__ import annotations

import io
from dataclasses import dataclass, field

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from app.config import QUALITY_THRESHOLDS, RANDOM_STATE

TARGET = "Reached.on.Time_Y.N"
CATEGORICAL = ["Warehouse_block", "Mode_of_Shipment", "Product_importance", "Gender"]
NUMERIC = ["Customer_care_calls", "Customer_rating", "Cost_of_the_Product",
           "Prior_purchases", "Discount_offered", "Weight_in_gms"]
FEATURES = CATEGORICAL + NUMERIC

ALLOWED_VALUES = {
    "Warehouse_block": {"A", "B", "C", "D", "F"},
    "Mode_of_Shipment": {"Flight", "Ship", "Road"},
    "Product_importance": {"low", "medium", "high"},
    "Gender": {"F", "M"},
}
NUMERIC_RANGES = {   # rangos razonables (dominio), más amplios que los observados
    "Customer_care_calls": (0, 20),
    "Customer_rating": (1, 5),
    "Cost_of_the_Product": (1, 2000),
    "Prior_purchases": (0, 50),
    "Discount_offered": (0, 100),
    "Weight_in_gms": (1, 20000),
}

# En el dataset original: 1 = el envío NO llegó a tiempo, 0 = llegó a tiempo.
LABELS = {0: "A tiempo", 1: "Con retraso"}


class DatasetValidationError(ValueError):
    """El archivo completo no se puede procesar (no es CSV, faltan columnas, está vacío)."""


# ---------------------------------------------------------------- datos
INT_COLUMNS = {"Customer_care_calls", "Customer_rating", "Prior_purchases"}


def read_csv_bytes(content: bytes) -> pd.DataFrame:
    """Lee el CSV como texto (sin convertir tipos) para poder validar cada fila tal como vino."""
    if not content.strip():
        raise DatasetValidationError("El archivo está vacío.")
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = content.decode("latin-1")
    try:
        df = pd.read_csv(io.StringIO(text), sep=None, engine="python", dtype=str,
                         keep_default_na=False)
    except Exception as e:
        raise DatasetValidationError(f"No se pudo leer el CSV: {e}") from e
    df.columns = [str(c).strip() for c in df.columns]
    missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing:
        raise DatasetValidationError(f"Faltan columnas obligatorias: {missing}")
    if df.empty:
        raise DatasetValidationError("El archivo no tiene filas de datos.")
    return df


def validate_rows(df: pd.DataFrame) -> tuple[list[dict], list[dict]]:
    """Valida fila por fila.

    Devuelve (filas_validas, filas_invalidas). Cada fila válida es un dict con los nombres
    de columna de la base de datos y su número de línea del CSV; cada inválida trae el
    número de línea y el motivo.
    """
    valid, invalid = [], []
    for i, raw in enumerate(df[FEATURES + [TARGET]].to_dict("records")):
        line = i + 2                      # +1 por el encabezado, +1 porque las líneas empiezan en 1
        reasons, row = [], {}
        for col in CATEGORICAL:
            v = str(raw[col]).strip()
            if v == "":
                reasons.append(f"{col} vacío")
            elif v not in ALLOWED_VALUES[col]:
                reasons.append(f"{col}='{v}' no permitido")
            row[col] = v
        for col in NUMERIC:
            v = str(raw[col]).strip()
            try:
                num = float(v)
                if num != num:            # NaN
                    raise ValueError
            except ValueError:
                reasons.append(f"{col}='{v}' no es numérico" if v else f"{col} vacío")
                continue
            lo, hi = NUMERIC_RANGES[col]
            if col in INT_COLUMNS and not num.is_integer():
                reasons.append(f"{col}={v} debe ser entero")
            elif not lo <= num <= hi:
                reasons.append(f"{col}={v} fuera de rango [{lo}, {hi}]")
            row[col] = int(num) if col in INT_COLUMNS and num.is_integer() else num
        t = str(raw[TARGET]).strip()
        if t not in {"0", "1", "0.0", "1.0"}:
            reasons.append(f"{TARGET}='{t}' debe ser 0 o 1")
        else:
            row[TARGET] = int(float(t))
        if reasons:
            invalid.append({"line": line, "reason": "; ".join(reasons)})
        else:
            valid.append({"line": line, **row})
    return valid, invalid


def fingerprint(warehouse_block, mode_of_shipment, customer_care_calls, customer_rating,
                cost_of_the_product, prior_purchases, product_importance, gender,
                discount_offered, weight_in_gms, real_class) -> str:
    """Huella de una fila: los 10 datos del envío + el resultado real.

    Dos filas con la misma huella son duplicadas. La columna ID del CSV no se usa.
    """
    return "|".join([
        warehouse_block, mode_of_shipment, str(int(customer_care_calls)), str(int(customer_rating)),
        f"{float(cost_of_the_product):g}", str(int(prior_purchases)), product_importance, gender,
        f"{float(discount_offered):g}", f"{float(weight_in_gms):g}", str(int(real_class)),
    ])


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Los datos ya llegan validados desde la base; solo se asegura el tipo del objetivo."""
    df = df[FEATURES + [TARGET]].dropna().copy()
    df[TARGET] = df[TARGET].astype(int)
    return df


# ---------------------------------------------------------------- modelo
def _preprocessor() -> ColumnTransformer:
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ("num", StandardScaler(), NUMERIC),
    ])


def build_candidates() -> dict:
    """Modelos candidatos con su espacio de hiperparámetros."""
    return {
        "LogisticRegression": (
            LogisticRegression(max_iter=2000),
            {"clf__C": [0.1, 1.0, 10.0]},
        ),
        "RandomForest": (
            RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
            {"clf__n_estimators": [200], "clf__max_depth": [6, 8, 10],
             "clf__min_samples_leaf": [5, 10]},
        ),
        "GradientBoosting": (
            GradientBoostingClassifier(random_state=RANDOM_STATE),
            {"clf__n_estimators": [100, 150], "clf__max_depth": [2, 3],
             "clf__learning_rate": [0.05, 0.1]},
        ),
    }


@dataclass
class TrainingResult:
    pipeline: Pipeline
    algorithm: str
    params: dict
    metrics: dict
    comparison: list = field(default_factory=list)
    train_rows: int = 0
    test_rows: int = 0


def evaluate(pipeline: Pipeline, X: pd.DataFrame, y: pd.Series) -> dict:
    pred = pipeline.predict(X)
    proba = pipeline.predict_proba(X)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "accuracy": round(float(accuracy_score(y, pred)), 4),
        "precision": round(float(precision_score(y, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y, pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y, pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y, proba)), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def feature_importance(pipeline: Pipeline) -> list[dict]:
    pre = pipeline.named_steps["pre"]
    clf = pipeline.named_steps["clf"]
    names = pre.get_feature_names_out()
    if hasattr(clf, "feature_importances_"):
        values = clf.feature_importances_
    elif hasattr(clf, "coef_"):
        values = np.abs(clf.coef_[0])
    else:
        return []
    names = [n.replace("cat__", "").replace("num__", "") for n in names]
    ranked = sorted(zip(names, values), key=lambda t: t[1], reverse=True)
    return [{"feature": n, "importance": round(float(v), 4)} for n, v in ranked]


def train_and_select(df: pd.DataFrame, only: str | None = None) -> TrainingResult:
    """Entrena candidatos con validación cruzada y elige el de mejor ROC-AUC."""
    df = clean_dataset(df)
    X, y = df[FEATURES], df[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    candidates = build_candidates()
    if only and only != "auto":
        if only not in candidates:
            raise ValueError(f"Algoritmo desconocido: {only}")
        candidates = {only: candidates[only]}

    best, comparison = None, []
    for name, (estimator, grid) in candidates.items():
        pipe = Pipeline([("pre", _preprocessor()), ("clf", estimator)])
        search = GridSearchCV(pipe, grid, scoring="roc_auc", cv=cv, n_jobs=-1)
        search.fit(X_tr, y_tr)
        test_metrics = evaluate(search.best_estimator_, X_te, y_te)
        row = {"algorithm": name, "cv_roc_auc": round(float(search.best_score_), 4),
               "params": {k.replace("clf__", ""): v for k, v in search.best_params_.items()},
               **{k: v for k, v in test_metrics.items() if k != "confusion_matrix"}}
        comparison.append(row)
        if best is None or search.best_score_ > best[1].best_score_:
            best = (name, search, test_metrics)

    name, search, test_metrics = best
    test_metrics["cv_roc_auc"] = round(float(search.best_score_), 4)
    return TrainingResult(
        pipeline=search.best_estimator_, algorithm=name,
        params={k.replace("clf__", ""): v for k, v in search.best_params_.items()},
        metrics=test_metrics, comparison=comparison,
        train_rows=len(X_tr), test_rows=len(X_te))


def passes_quality_gate(metrics: dict) -> tuple[bool, list[str]]:
    failures = [f"{k}={metrics[k]} < {v}" for k, v in QUALITY_THRESHOLDS.items()
                if metrics.get(k, 0) < v]
    return (not failures, failures)


def model_to_bytes(pipeline: Pipeline) -> bytes:
    """Serializa el modelo para guardarlo en la base de datos (no en archivos)."""
    buf = io.BytesIO()
    joblib.dump(pipeline, buf)
    return buf.getvalue()


def model_from_bytes(blob: bytes) -> Pipeline:
    return joblib.load(io.BytesIO(blob))
