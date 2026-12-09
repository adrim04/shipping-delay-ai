"""Modelo de datos (ORM). Ver backend/db/schema.sql y docs/diagrama_bd.png.

Todo se guarda en la base de datos: los envíos (cargados por CSV o predichos),
las cargas con sus conteos, los modelos entrenados (como binario) y los reentrenamientos.
"""
from sqlalchemy import Column, DateTime, Float, ForeignKey, Integer, LargeBinary, String, Text
from sqlalchemy.orm import relationship

from app.config import utcnow
from app.database import Base


class Upload(Base):
    """Cada carga de un archivo CSV desde la interfaz, con el resultado de la validación."""
    __tablename__ = "uploads"

    id = Column(Integer, primary_key=True, index=True)
    filename = Column(String(255), nullable=False)
    rows_sent = Column(Integer, nullable=False)
    rows_loaded = Column(Integer, nullable=False)
    rows_duplicate = Column(Integer, nullable=False)
    rows_invalid = Column(Integer, nullable=False)
    invalid_detail = Column(Text)            # JSON: [{"line": 5, "reason": "..."}] (máx. 100)
    uploaded_at = Column(DateTime, default=utcnow, nullable=False)

    shipments = relationship("Shipment", back_populates="upload")


class Shipment(Base):
    """Un envío. Tiene dos columnas de resultado:

    - predicted_class: RESULTADO DE PREDICCIÓN, lo genera la IA.
    - real_class:      RESULTADO REAL, viene en el CSV o lo ingresa el usuario.

    Las filas con resultado real son los datos de entrenamiento.
    """
    __tablename__ = "shipments"

    id = Column(Integer, primary_key=True, index=True)
    origin = Column(String(12), nullable=False, index=True)        # CSV | PREDICCION
    upload_id = Column(Integer, ForeignKey("uploads.id"))
    model_version_id = Column(Integer, ForeignKey("model_versions.id"))

    warehouse_block = Column(String(1), nullable=False)
    mode_of_shipment = Column(String(10), nullable=False)
    customer_care_calls = Column(Integer, nullable=False)
    customer_rating = Column(Integer, nullable=False)
    cost_of_the_product = Column(Float, nullable=False)
    prior_purchases = Column(Integer, nullable=False)
    product_importance = Column(String(10), nullable=False)
    gender = Column(String(1), nullable=False)
    discount_offered = Column(Float, nullable=False)
    weight_in_gms = Column(Float, nullable=False)

    predicted_class = Column(Integer)                # IA: 0 a tiempo, 1 con retraso
    predicted_label = Column(String(20))
    probability_delay = Column(Float)
    real_class = Column(Integer)                     # REAL: 0 a tiempo, 1 con retraso
    real_source = Column(String(10))                 # CSV | USUARIO
    fingerprint = Column(String(200), index=True)    # para detectar duplicados (solo con resultado real)

    created_at = Column(DateTime, default=utcnow, nullable=False, index=True)
    real_updated_at = Column(DateTime)

    upload = relationship("Upload", back_populates="shipments")
    model_version = relationship("ModelVersion", back_populates="predictions")


class ModelVersion(Base):
    __tablename__ = "model_versions"

    id = Column(Integer, primary_key=True, index=True)
    version = Column(String(50), unique=True, nullable=False)
    algorithm = Column(String(100), nullable=False)
    hyperparameters = Column(Text)          # JSON
    records_used = Column(Integer, nullable=False)
    train_rows = Column(Integer)
    test_rows = Column(Integer)
    accuracy = Column(Float)
    precision = Column(Float)
    recall = Column(Float)
    f1_score = Column(Float)
    roc_auc = Column(Float)
    cv_roc_auc = Column(Float)
    confusion_matrix = Column(Text)         # JSON {"tn":..,"fp":..,"fn":..,"tp":..}
    feature_importance = Column(Text)       # JSON
    comparison = Column(Text)               # JSON: resultado de todos los candidatos
    model_blob = Column(LargeBinary, nullable=False)   # modelo serializado (joblib) dentro de la BD
    status = Column(String(20), nullable=False)        # ACTIVO | INACTIVO | RECHAZADO
    quality_notes = Column(Text)
    trained_at = Column(DateTime, default=utcnow, nullable=False)

    predictions = relationship("Shipment", back_populates="model_version")


class RetrainRequest(Base):
    __tablename__ = "retrain_requests"

    id = Column(Integer, primary_key=True, index=True)
    algorithm = Column(String(100), nullable=False, default="auto")
    records_used = Column(Integer)
    status = Column(String(20), nullable=False)   # EN_PROCESO | COMPLETADO | RECHAZADO | ERROR
    resulting_model_id = Column(Integer, ForeignKey("model_versions.id"))
    message = Column(Text)
    requested_at = Column(DateTime, default=utcnow, nullable=False)
    finished_at = Column(DateTime)
