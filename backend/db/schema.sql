-- =====================================================================
-- Shipping Delay AI – Script de creación de la base de datos (v2, proyecto final)
-- Compatible con SQLite 3 y PostgreSQL 13+ (ver notas al final).
--
-- * La base de datos empieza VACÍA: el primer entrenamiento se hace cargando un CSV.
-- * TODOS los registros se guardan aquí (datos, predicciones, cargas y modelos).
--   El servicio no guarda archivos.
-- La aplicación también crea estas tablas al iniciar (SQLAlchemy create_all).
-- =====================================================================

DROP TABLE IF EXISTS retrain_requests;
DROP TABLE IF EXISTS shipments;
DROP TABLE IF EXISTS model_versions;
DROP TABLE IF EXISTS uploads;

-- ---------------------------------------------------------------------
-- Cada carga de CSV desde la interfaz y el resultado de su validación
-- ---------------------------------------------------------------------
CREATE TABLE uploads (
    id             INTEGER PRIMARY KEY,             -- PostgreSQL: SERIAL PRIMARY KEY
    filename       VARCHAR(255) NOT NULL,
    rows_sent      INTEGER      NOT NULL,           -- filas enviadas en el archivo
    rows_loaded    INTEGER      NOT NULL,           -- filas nuevas registradas
    rows_duplicate INTEGER      NOT NULL,           -- no cargadas: ya existían
    rows_invalid   INTEGER      NOT NULL,           -- no cargadas: datos inválidos
    invalid_detail TEXT,                            -- JSON [{"line": 5, "reason": "..."}]
    uploaded_at    TIMESTAMP    NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CHECK (rows_sent = rows_loaded + rows_duplicate + rows_invalid)
);

-- ---------------------------------------------------------------------
-- Versiones del modelo. El modelo entrenado se guarda como binario (BLOB)
-- ---------------------------------------------------------------------
CREATE TABLE model_versions (
    id                 INTEGER PRIMARY KEY,         -- PostgreSQL: SERIAL PRIMARY KEY
    version            VARCHAR(50)  NOT NULL UNIQUE,
    algorithm          VARCHAR(100) NOT NULL,
    hyperparameters    TEXT,                        -- JSON
    records_used       INTEGER      NOT NULL,       -- filas con resultado real usadas
    train_rows         INTEGER,
    test_rows          INTEGER,
    accuracy           REAL,                        -- PostgreSQL: DOUBLE PRECISION
    "precision"        REAL,
    recall             REAL,
    f1_score           REAL,
    roc_auc            REAL,
    cv_roc_auc         REAL,
    confusion_matrix   TEXT,                        -- JSON {"tn","fp","fn","tp"}
    feature_importance TEXT,                        -- JSON
    comparison         TEXT,                        -- JSON (todos los candidatos)
    model_blob         BLOB         NOT NULL,       -- PostgreSQL: BYTEA
    status             VARCHAR(20)  NOT NULL
                       CHECK (status IN ('ACTIVO','INACTIVO','RECHAZADO')),
    quality_notes      TEXT,
    trained_at         TIMESTAMP    NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX ix_model_versions_status ON model_versions(status);

-- ---------------------------------------------------------------------
-- Envíos: datos de entrenamiento (CSV) y predicciones, en una sola tabla.
-- Dos columnas de resultado:
--   predicted_class = RESULTADO DE PREDICCIÓN (lo genera la IA)
--   real_class      = RESULTADO REAL (viene del CSV o lo ingresa el usuario)
-- ---------------------------------------------------------------------
CREATE TABLE shipments (
    id                  INTEGER PRIMARY KEY,        -- PostgreSQL: SERIAL PRIMARY KEY
    origin              VARCHAR(12) NOT NULL CHECK (origin IN ('CSV','PREDICCION')),
    upload_id           INTEGER REFERENCES uploads(id),
    model_version_id    INTEGER REFERENCES model_versions(id),
    warehouse_block     VARCHAR(1)  NOT NULL CHECK (warehouse_block IN ('A','B','C','D','F')),
    mode_of_shipment    VARCHAR(10) NOT NULL CHECK (mode_of_shipment IN ('Flight','Ship','Road')),
    customer_care_calls INTEGER     NOT NULL CHECK (customer_care_calls BETWEEN 0 AND 20),
    customer_rating     INTEGER     NOT NULL CHECK (customer_rating BETWEEN 1 AND 5),
    cost_of_the_product REAL        NOT NULL CHECK (cost_of_the_product BETWEEN 1 AND 2000),
    prior_purchases     INTEGER     NOT NULL CHECK (prior_purchases BETWEEN 0 AND 50),
    product_importance  VARCHAR(10) NOT NULL CHECK (product_importance IN ('low','medium','high')),
    gender              VARCHAR(1)  NOT NULL CHECK (gender IN ('F','M')),
    discount_offered    REAL        NOT NULL CHECK (discount_offered BETWEEN 0 AND 100),
    weight_in_gms       REAL        NOT NULL CHECK (weight_in_gms BETWEEN 1 AND 20000),
    predicted_class     INTEGER CHECK (predicted_class IN (0,1)),
    predicted_label     VARCHAR(20),
    probability_delay   REAL CHECK (probability_delay BETWEEN 0 AND 1),
    real_class          INTEGER CHECK (real_class IN (0,1)),
    real_source         VARCHAR(10) CHECK (real_source IN ('CSV','USUARIO')),
    fingerprint         VARCHAR(200),               -- datos + resultado real: detecta duplicados
    created_at          TIMESTAMP   NOT NULL DEFAULT CURRENT_TIMESTAMP,
    real_updated_at     TIMESTAMP
);
CREATE INDEX ix_shipments_origin ON shipments(origin);
CREATE INDEX ix_shipments_fingerprint ON shipments(fingerprint);
CREATE INDEX ix_shipments_created_at ON shipments(created_at);

-- ---------------------------------------------------------------------
-- Solicitudes de entrenamiento / reentrenamiento
-- ---------------------------------------------------------------------
CREATE TABLE retrain_requests (
    id                 INTEGER PRIMARY KEY,         -- PostgreSQL: SERIAL PRIMARY KEY
    algorithm          VARCHAR(100) NOT NULL DEFAULT 'auto',
    records_used       INTEGER,
    status             VARCHAR(20)  NOT NULL
                       CHECK (status IN ('EN_PROCESO','COMPLETADO','RECHAZADO','ERROR')),
    resulting_model_id INTEGER REFERENCES model_versions(id),
    message            TEXT,
    requested_at       TIMESTAMP    NOT NULL DEFAULT CURRENT_TIMESTAMP,
    finished_at        TIMESTAMP
);

-- Notas:
--  * SQLite:     sqlite3 shipping_delay.db < db/schema.sql
--  * PostgreSQL: "INTEGER PRIMARY KEY" -> "SERIAL PRIMARY KEY", "REAL" -> "DOUBLE PRECISION",
--                "BLOB" -> "BYTEA"; luego  psql -d shipping_delay -f db/schema.sql
--                y DATABASE_URL=postgresql+psycopg2://user:pass@host/shipping_delay
