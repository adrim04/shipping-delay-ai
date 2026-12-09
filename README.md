# Shipping Delay AI 🚚

Servicio de IA que predice si un envío de e-commerce **llegará con retraso**, entrenado con el dataset
[E-Commerce Shipping Data](https://www.kaggle.com/datasets/prachi13/customer-analytics) (Kaggle) y
siguiendo la metodología **CRISP-ML(Q)**.

| Componente | Tecnología |
|---|---|
| Modelo | scikit-learn (Gradient Boosting / Random Forest / Regresión Logística, selección automática) |
| API REST | FastAPI + Swagger (OpenAPI 3) |
| Base de datos | SQLite (por defecto) o PostgreSQL vía SQLAlchemy |
| Cliente web | HTML + CSS + JavaScript (sin frameworks) |
| Calidad | pytest, ruff, GitHub Actions, revisión de PR con IA (CodeRabbit / Copilot) |

## Tipo de problema
**Clasificación binaria supervisada.** Variable objetivo `Reached.on.Time_Y.N`:
`0` = llegó a tiempo · `1` = **no** llegó a tiempo (retraso).

## Cambios del proyecto final (v2)
- **La base de datos empieza vacía.** El primer entrenamiento se hace cargando un CSV desde la interfaz.
- **Todos los registros se guardan en la base de datos, no en archivos:** filas cargadas, predicciones,
  cargas con sus conteos y los modelos entrenados (como binario en `model_versions.model_blob`).
- **Cada carga se valida fila por fila:**
  - *Inválida* (categoría no permitida, número fuera de rango, vacío, objetivo distinto de 0/1): no se carga, se cuenta y se informa el motivo.
  - *Duplicada* (mismos 10 datos y mismo resultado real que una fila de la base o del mismo archivo): no se carga, se cuenta.
  - *Nueva:* se registra en la tabla `shipments`.
  - Mensaje: *"Se enviaron 200 filas para carga: se cargaron 120 filas exitosamente, 30 filas no fueron cargadas por duplicidad y 50 eran inválidas."*
- **Cada predicción guarda dos resultados:** `predicted_class` (RESULTADO DE PREDICCIÓN, lo genera la IA) y
  `real_class` (RESULTADO REAL, lo ingresa el usuario al predecir o después). Las predicciones con resultado real también se usan para reentrenar.

### Archivos para la demo (`backend/data/`)
| Archivo | Filas | Resultado esperado |
|---|---|---|
| `carga_1_inicial_5000.csv` | 5.000 | 5.000 cargadas → primer entrenamiento |
| `carga_2_200filas.csv` | 200 | 120 cargadas, 30 duplicadas, 50 inválidas → la base queda con 5.120. Reentrenar aquí da un modelo que **no** pasa la compuerta (RECHAZADO): se mantiene el anterior |
| `carga_3_resto_5829.csv` | 5.829 | 5.829 cargadas → la base queda con 10.949; reentrenar da un modelo APROBADO |
| `Train.csv` | 10.999 | Dataset completo de Kaggle (opcional) |

## Resultado del modelo (primer entrenamiento con `carga_1_inicial_5000.csv`)
Entrenado con 5.000 registros (4.000 entrenamiento / 1.000 prueba). Algoritmo elegido: Gradient Boosting.

| Métrica | Valor | Umbral de calidad |
|---|---|---|
| ROC-AUC | 0.733 | ≥ 0.70 ✅ |
| Accuracy | 0.666 | ≥ 0.65 ✅ |
| F1 | 0.683 | ≥ 0.60 ✅ |
| Precision (retraso) | 0.800 | — |
| Recall (retraso) | 0.596 | — |

## Estructura
```
backend/
  app/            main.py (API) · services.py · models.py (ORM) · schemas.py · ml/pipeline.py
  scripts/        train.py (CRISP-ML(Q) con EDA y figuras) · export_openapi.py
  db/schema.sql   script de creación de la base de datos
  data/           CSV para cargar desde la interfaz: carga_1 (5.000), carga_2 (200), carga_3 (5.829), Train.csv
  tests/          pruebas de integración de la API
frontend/         cliente web (index.html, app.js, styles.css)
docs/             evidencia_revision_ia/ (capturas del PR revisado por CodeRabbit)
                  openapi.yaml/json · swagger.html · diagrama_bd.png/.mmd · cronograma_gantt.png
                  crisp_ml/ (figuras y reportes del entrenamiento) · capturas/
```

## Cómo ejecutar
```bash
cd backend
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m scripts.train          # (opcional) EDA + entrenamiento con reporte por fases
uvicorn app.main:app --reload
```
- Cliente web: http://localhost:8000/  
- Swagger UI: http://localhost:8000/docs · ReDoc: http://localhost:8000/redoc  
- La primera vez, el servicio crea la base de datos **vacía** (`backend/shipping_delay.db`). Entra a
  *Carga de datos y entrenamiento*, carga `carga_1_inicial_5000.csv` y presiona **Entrenar primer modelo**.
- Para empezar de cero: detén el servidor y borra `backend/shipping_delay.db`.

Para usar PostgreSQL: `export DATABASE_URL=postgresql+psycopg2://usuario:clave@localhost:5432/shipping_ai`
(y `pip install psycopg2-binary`).

## Endpoints (`/api/v1`)
| Método | Ruta | Requisito |
|---|---|---|
| POST | `/uploads` · GET `/uploads` | e) Enviar el archivo de entrenamiento (validación fila por fila) |
| GET | `/records/summary` · `/records` | Filas guardadas en la base de datos |
| POST | `/predictions` | a) Enviar datos y obtener la predicción (resultado real opcional) |
| PATCH | `/predictions/{id}` | Registrar el resultado real de una predicción |
| GET | `/predictions` · `/predictions/{id}` | b) Historial: datos, resultado IA y resultado real |
| GET | `/metrics` · `/models` | c) Métricas del modelo activo y de todas las versiones |
| POST | `/retrain` | d) Entrenar / reentrenar con todos los registros de la base |
| GET | `/health` | Estado del servicio |

Ejemplo:
```bash
curl -X POST http://localhost:8000/api/v1/predictions -H "Content-Type: application/json" -d '{
  "warehouse_block":"F","mode_of_shipment":"Ship","customer_care_calls":4,"customer_rating":3,
  "cost_of_the_product":210,"prior_purchases":3,"product_importance":"medium","gender":"F",
  "discount_offered":45,"weight_in_gms":1500}'
```

## Pruebas
```bash
cd backend && ruff check . && pytest -q
```
