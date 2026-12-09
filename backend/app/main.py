"""
Servicio de IA – Predicción de retrasos en envíos de e-commerce.
Ejecutar:  uvicorn app.main:app --reload --port 8001   (desde la carpeta backend/)
Swagger UI: http://localhost:8001/docs   |   OpenAPI: http://localhost:8001/openapi.json

La base de datos empieza vacía: el primer entrenamiento se hace cargando un CSV desde la interfaz.
"""
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy.orm import Session

from app import models, schemas, services
from app.config import FRONTEND_DIR, MAX_UPLOAD_BYTES, utcnow
from app.database import Base, engine, get_db
from app.ml.pipeline import DatasetValidationError

API = "/api/v1"


@asynccontextmanager
async def lifespan(_: FastAPI):
    Base.metadata.create_all(bind=engine)     # solo crea las tablas; no carga datos ni entrena
    yield


tags = [
    {"name": "Carga de datos", "description": "Enviar CSV: se valida fila por fila y se registran solo las nuevas."},
    {"name": "Registros", "description": "Filas guardadas en la base de datos (cargadas por CSV o predichas)."},
    {"name": "Predicción", "description": "Predecir un envío y registrar su resultado real."},
    {"name": "Historial", "description": "Predicciones anteriores con resultado IA y resultado real."},
    {"name": "Métricas", "description": "Rendimiento del modelo activo y versiones anteriores."},
    {"name": "Entrenamiento", "description": "Entrenar o reentrenar el modelo con los registros de la base de datos."},
    {"name": "Sistema", "description": "Estado del servicio."},
]

app = FastAPI(
    title="Shipping Delay AI – API",
    version="2.0.0",
    description=(
        "API REST que expone un modelo de **clasificación supervisada** para predecir si un envío de "
        "e-commerce llegará **a tiempo (0)** o **con retraso (1)** (dataset *E-Commerce Shipping Data*, Kaggle).\n\n"
        "- La base de datos empieza **vacía**: el primer entrenamiento se hace cargando un CSV.\n"
        "- **Todos los registros se guardan en la base de datos** (datos, predicciones y modelos), no en archivos.\n"
        "- Cada carga se valida **fila por fila**: las inválidas y las duplicadas no se cargan, pero se cuentan.\n"
        "- Cada predicción guarda dos resultados: el de la **IA** y el **real**, que ingresa el usuario.\n"
        "- El ciclo de vida del modelo sigue **CRISP-ML(Q)**: cada entrenamiento pasa una compuerta de calidad."),
    openapi_tags=tags,
    lifespan=lifespan,
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


# ------------------------------------------------------------------ sistema
@app.get(f"{API}/health", response_model=schemas.HealthResponse, tags=["Sistema"],
         summary="Estado del servicio")
def health(db: Session = Depends(get_db)):
    mv = services.get_active_model(db)
    return {"status": "ok", "active_model": mv.version if mv else None,
            "total_records": services.records_summary(db)["total"]}


# ------------------------------------------------------------------ carga de datos
@app.post(f"{API}/uploads", response_model=schemas.UploadResult, status_code=201,
          tags=["Carga de datos"], summary="Cargar un archivo CSV (validación fila por fila)",
          responses={422: {"description": "El archivo no es un CSV válido o le faltan columnas"}})
async def upload_csv(file: UploadFile = File(..., description="CSV con las columnas del dataset original"),
                     db: Session = Depends(get_db)):
    if not (file.filename or "").lower().endswith(".csv"):
        raise HTTPException(422, "El archivo debe ser .csv")
    content = await file.read()
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "El archivo supera el tamaño máximo de 20 MB")
    try:
        return services.load_csv(db, content, file.filename)
    except DatasetValidationError as e:
        raise HTTPException(422, str(e))


@app.get(f"{API}/uploads", response_model=list[schemas.UploadResult], tags=["Carga de datos"],
         summary="Listar las cargas realizadas y sus conteos")
def list_uploads(db: Session = Depends(get_db)):
    rows = db.query(models.Upload).order_by(models.Upload.id.desc()).all()
    return [services.upload_to_dict(db, u) for u in rows]


# ------------------------------------------------------------------ registros
@app.get(f"{API}/records/summary", response_model=schemas.RecordsSummary, tags=["Registros"],
         summary="Cuántas filas hay en la base de datos")
def records_summary(db: Session = Depends(get_db)):
    return services.records_summary(db)


@app.get(f"{API}/records", response_model=schemas.ShipmentPage, tags=["Registros"],
         summary="Filas de la base de datos (CSV y predicciones)")
def list_records(limit: int = Query(20, ge=1, le=500), offset: int = Query(0, ge=0),
                 origin: str | None = Query(None, pattern="^(CSV|PREDICCION)$", description="CSV o PREDICCION"),
                 upload_id: int | None = Query(None, description="Filas de una carga"),
                 db: Session = Depends(get_db)):
    q = db.query(models.Shipment)
    if origin:
        q = q.filter(models.Shipment.origin == origin)
    if upload_id is not None:
        q = q.filter(models.Shipment.upload_id == upload_id)
    total = q.count()
    rows = q.order_by(models.Shipment.id.desc()).offset(offset).limit(limit).all()
    return {"total": total, "limit": limit, "offset": offset,
            "items": [services.shipment_to_dict(s) for s in rows]}


# ------------------------------------------------------------------ predicción
@app.post(f"{API}/predictions", response_model=schemas.PredictionResult, status_code=201,
          tags=["Predicción"], summary="Predecir si un envío llegará con retraso",
          responses={503: {"description": "Todavía no hay un modelo entrenado"}})
def create_prediction(payload: schemas.ShipmentInput, db: Session = Depends(get_db)):
    try:
        s, mv = services.predict(db, payload.model_dump())
    except RuntimeError as e:
        raise HTTPException(503, str(e))
    return {"id": s.id, "predicted_class": s.predicted_class, "predicted_label": s.predicted_label,
            "probability_delay": s.probability_delay, "real_class": s.real_class,
            "real_label": services.label(s.real_class), "model_version": mv.version,
            "created_at": s.created_at}


def _get_prediction(db: Session, prediction_id: int) -> models.Shipment:
    s = db.get(models.Shipment, prediction_id)
    if not s or s.origin != "PREDICCION":
        raise HTTPException(404, "Predicción no encontrada")
    return s


@app.patch(f"{API}/predictions/{{prediction_id}}", response_model=schemas.ShipmentRecord,
           tags=["Predicción"], summary="Registrar el RESULTADO REAL de una predicción",
           responses={404: {"description": "Predicción no encontrada"}})
def set_real_result(prediction_id: int, body: schemas.RealResultIn, db: Session = Depends(get_db)):
    s = _get_prediction(db, prediction_id)
    return services.shipment_to_dict(services.set_real_result(db, s, body.real_class))


# ------------------------------------------------------------------ historial
@app.get(f"{API}/predictions", response_model=schemas.ShipmentPage, tags=["Historial"],
         summary="Historial de predicciones (datos, resultado IA y resultado real)",
         responses={404: {"description": "Versión de modelo no encontrada"}})
def list_predictions(limit: int = Query(20, ge=1, le=500), offset: int = Query(0, ge=0),
                     predicted_class: int | None = Query(None, ge=0, le=1, description="Filtrar por resultado IA"),
                     has_real: bool | None = Query(None, description="true: con resultado real; false: sin él"),
                     model_version: str | None = Query(None, description="Filtrar por versión del modelo"),
                     db: Session = Depends(get_db)):
    S = models.Shipment
    q = db.query(S).filter(S.origin == "PREDICCION")
    if predicted_class is not None:
        q = q.filter(S.predicted_class == predicted_class)
    if has_real is not None:
        q = q.filter(S.real_class.isnot(None) if has_real else S.real_class.is_(None))
    if model_version is not None:
        mv = db.query(models.ModelVersion).filter_by(version=model_version).first()
        if not mv:
            raise HTTPException(404, f"Versión de modelo no encontrada: {model_version}")
        q = q.filter(S.model_version_id == mv.id)
    total = q.count()
    rows = q.order_by(S.id.desc()).offset(offset).limit(limit).all()
    return {"total": total, "limit": limit, "offset": offset,
            "items": [services.shipment_to_dict(s) for s in rows]}


@app.get(f"{API}/predictions/{{prediction_id}}", response_model=schemas.ShipmentRecord,
         tags=["Historial"], summary="Detalle de una predicción",
         responses={404: {"description": "Predicción no encontrada"}})
def get_prediction(prediction_id: int, db: Session = Depends(get_db)):
    return services.shipment_to_dict(_get_prediction(db, prediction_id))


# ------------------------------------------------------------------ métricas
@app.get(f"{API}/metrics", response_model=schemas.ModelMetrics, tags=["Métricas"],
         summary="Métricas de rendimiento del modelo activo",
         responses={404: {"description": "Todavía no hay un modelo activo"}})
def get_metrics(db: Session = Depends(get_db)):
    mv = services.get_active_model(db)
    if not mv:
        raise HTTPException(404, "Todavía no hay un modelo entrenado")
    return services.model_to_dict(mv)


@app.get(f"{API}/models", response_model=list[schemas.ModelMetrics], tags=["Métricas"],
         summary="Todas las versiones del modelo (activas, inactivas y rechazadas)")
def list_models(db: Session = Depends(get_db)):
    rows = db.query(models.ModelVersion).order_by(models.ModelVersion.id.desc()).all()
    return [services.model_to_dict(m) for m in rows]


# ------------------------------------------------------------------ entrenamiento
@app.post(f"{API}/retrain", response_model=schemas.RetrainResponse, tags=["Entrenamiento"],
          summary="Entrenar o reentrenar el modelo con todos los registros de la base de datos",
          responses={409: {"description": "No hay suficientes registros con resultado real"}})
def retrain(body: schemas.RetrainRequestIn | None = None, db: Session = Depends(get_db)):
    body = body or schemas.RetrainRequestIn()
    previous = services.get_active_model(db)
    prev_version = previous.version if previous else None

    req = models.RetrainRequest(algorithm=body.algorithm, status="EN_PROCESO")
    db.add(req)
    db.commit()
    try:
        mv, ok, msg, used = services.train_new_version(db, body.algorithm)
    except services.NotEnoughData as e:
        req.status, req.message, req.finished_at = "ERROR", str(e), utcnow()
        db.commit()
        raise HTTPException(409, str(e))
    except Exception as e:
        db.rollback()
        req.status, req.message, req.finished_at = "ERROR", str(e), utcnow()
        db.commit()
        raise HTTPException(500, f"Error al entrenar: {e}")
    req.status = "COMPLETADO" if ok else "RECHAZADO"
    req.resulting_model_id, req.message, req.records_used, req.finished_at = mv.id, msg, used, utcnow()
    db.commit()
    return {"request_id": req.id, "status": req.status, "message": msg, "records_used": used,
            "new_model": services.model_to_dict(mv), "previous_model_version": prev_version}


# ------------------------------------------------------------------ cliente web
if FRONTEND_DIR.exists():
    app.mount("/app", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")

    @app.get("/", include_in_schema=False)
    def root():
        return RedirectResponse("/app/")
