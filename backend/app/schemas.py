from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


class ShipmentInput(BaseModel):
    """Datos de un envío para predecir si llegará con retraso."""
    warehouse_block: Literal["A", "B", "C", "D", "F"] = Field(..., description="Bloque del almacén")
    mode_of_shipment: Literal["Flight", "Ship", "Road"] = Field(..., description="Modo de envío")
    customer_care_calls: int = Field(..., ge=0, le=20, description="Llamadas a atención al cliente")
    customer_rating: int = Field(..., ge=1, le=5, description="Calificación del cliente (1-5)")
    cost_of_the_product: float = Field(..., ge=1, le=2000, description="Costo del producto (USD)")
    prior_purchases: int = Field(..., ge=0, le=50, description="Compras previas del cliente")
    product_importance: Literal["low", "medium", "high"] = Field(..., description="Importancia del producto")
    gender: Literal["F", "M"] = Field(..., description="Género del cliente")
    discount_offered: float = Field(..., ge=0, le=100, description="Descuento ofrecido (%)")
    weight_in_gms: float = Field(..., ge=1, le=20000, description="Peso en gramos")
    real_class: Optional[Literal[0, 1]] = Field(
        None, description="RESULTADO REAL si ya se conoce (0 = a tiempo, 1 = con retraso). Opcional.")

    model_config = ConfigDict(json_schema_extra={"example": {
        "warehouse_block": "F", "mode_of_shipment": "Ship", "customer_care_calls": 4,
        "customer_rating": 3, "cost_of_the_product": 210, "prior_purchases": 3,
        "product_importance": "medium", "gender": "F", "discount_offered": 45,
        "weight_in_gms": 1500, "real_class": None}})


class RealResultIn(BaseModel):
    real_class: Literal[0, 1] = Field(..., description="RESULTADO REAL: 0 = a tiempo, 1 = con retraso")


class PredictionResult(BaseModel):
    id: int
    predicted_class: int = Field(..., description="RESULTADO DE PREDICCIÓN (IA): 0 = a tiempo, 1 = con retraso")
    predicted_label: str
    probability_delay: float = Field(..., description="Probabilidad de retraso (0-1)")
    real_class: Optional[int] = Field(None, description="RESULTADO REAL ingresado por el usuario")
    real_label: Optional[str] = None
    model_version: str
    created_at: datetime


class ShipmentRecord(BaseModel):
    """Una fila de la tabla shipments: datos del envío + resultado IA + resultado real."""
    model_config = ConfigDict(from_attributes=True)
    id: int
    origin: str = Field(..., description="CSV (cargado desde archivo) o PREDICCION (hecho en el sistema)")
    upload_id: Optional[int]
    warehouse_block: str
    mode_of_shipment: str
    customer_care_calls: int
    customer_rating: int
    cost_of_the_product: float
    prior_purchases: int
    product_importance: str
    gender: str
    discount_offered: float
    weight_in_gms: float
    predicted_class: Optional[int]
    predicted_label: Optional[str]
    probability_delay: Optional[float]
    real_class: Optional[int]
    real_label: Optional[str]
    real_source: Optional[str]
    model_version: Optional[str]
    created_at: datetime


class ShipmentPage(BaseModel):
    total: int
    limit: int
    offset: int
    items: list[ShipmentRecord]


class RecordsSummary(BaseModel):
    total: int = Field(..., description="Filas totales en la tabla shipments")
    from_csv: int
    predictions: int
    predictions_with_real: int
    training_ready: int = Field(..., description="Filas con resultado real (sirven para entrenar)")
    min_training_rows: int


class InvalidRow(BaseModel):
    line: int = Field(..., description="Número de línea en el CSV (la 1 es el encabezado)")
    reason: str


class UploadResult(BaseModel):
    id: int
    filename: str
    rows_sent: int
    rows_loaded: int
    rows_duplicate: int
    rows_invalid: int
    message: str
    invalid_rows: list[InvalidRow] = Field(..., description="Detalle de filas inválidas (máx. 100)")
    total_records: int = Field(..., description="Filas en la base de datos después de la carga")
    uploaded_at: datetime


class ModelMetrics(BaseModel):
    id: int
    version: str
    algorithm: str
    status: str
    hyperparameters: dict
    records_used: int
    train_rows: Optional[int]
    test_rows: Optional[int]
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    roc_auc: float
    cv_roc_auc: Optional[float]
    confusion_matrix: dict
    feature_importance: list
    comparison: list
    quality_thresholds: dict
    quality_notes: Optional[str]
    trained_at: datetime


class RetrainRequestIn(BaseModel):
    algorithm: Literal["auto", "LogisticRegression", "RandomForest", "GradientBoosting"] = "auto"


class RetrainResponse(BaseModel):
    request_id: int
    status: str = Field(..., description="COMPLETADO (modelo activado) o RECHAZADO (no superó el umbral de calidad)")
    message: str
    records_used: int
    new_model: Optional[ModelMetrics]
    previous_model_version: Optional[str]


class HealthResponse(BaseModel):
    status: str
    active_model: Optional[str]
    total_records: int
