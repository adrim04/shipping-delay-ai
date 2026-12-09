"""Pruebas de integración de la API (pytest).

Recorren el flujo del proyecto final: BD vacía -> primer CSV -> primer entrenamiento ->
segunda carga con inválidas/duplicadas/nuevas -> predicción con resultado real -> reentrenamiento.
"""
import os
import tempfile
from pathlib import Path

os.environ["DATABASE_URL"] = f"sqlite:///{tempfile.mkdtemp()}/test.db"

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402

API = "/api/v1"
DATA = Path(__file__).resolve().parents[1] / "data"
SAMPLE = {"warehouse_block": "F", "mode_of_shipment": "Ship", "customer_care_calls": 4,
          "customer_rating": 3, "cost_of_the_product": 210, "prior_purchases": 3,
          "product_importance": "medium", "gender": "F", "discount_offered": 45,
          "weight_in_gms": 1500}


def upload(client, name):
    with open(DATA / name, "rb") as f:
        return client.post(f"{API}/uploads", files={"file": (name, f, "text/csv")})


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_01_db_starts_empty(client):
    h = client.get(f"{API}/health").json()
    assert h["active_model"] is None and h["total_records"] == 0
    assert client.get(f"{API}/metrics").status_code == 404
    assert client.post(f"{API}/predictions", json=SAMPLE).status_code == 503
    assert client.post(f"{API}/retrain", json={}).status_code == 409   # no hay datos


def test_02_rejects_bad_file(client):
    r = client.post(f"{API}/uploads", files={"file": ("x.csv", b"a,b\n1,2\n", "text/csv")})
    assert r.status_code == 422 and "Faltan columnas" in r.json()["detail"]
    r = client.post(f"{API}/uploads", files={"file": ("x.txt", b"hola", "text/plain")})
    assert r.status_code == 422


def test_03_first_upload_and_training(client):
    r = upload(client, "carga_1_inicial_5000.csv")
    assert r.status_code == 201
    body = r.json()
    assert (body["rows_sent"], body["rows_loaded"], body["rows_duplicate"], body["rows_invalid"]) == (5000, 5000, 0, 0)
    assert body["total_records"] == 5000
    r = client.post(f"{API}/retrain", json={"algorithm": "GradientBoosting"})
    assert r.status_code == 200 and r.json()["status"] == "COMPLETADO"
    assert r.json()["records_used"] == 5000
    assert client.get(f"{API}/health").json()["active_model"]


def test_04_second_upload_counts_exactly(client):
    """Ejemplo del docente: 5000 + 200 enviadas (50 inválidas, 30 duplicadas, 120 nuevas) = 5120."""
    body = upload(client, "carga_2_200filas.csv").json()
    assert (body["rows_sent"], body["rows_loaded"], body["rows_duplicate"], body["rows_invalid"]) == (200, 120, 30, 50)
    assert body["total_records"] == 5120
    assert body["message"] == ("Se enviaron 200 filas para carga: se cargaron 120 filas exitosamente, "
                               "30 filas no fueron cargadas por duplicidad y 50 eran inválidas.")
    assert len(body["invalid_rows"]) == 50 and body["invalid_rows"][0]["reason"]
    # volver a cargar el mismo archivo: todo lo válido ya existe
    again = upload(client, "carga_2_200filas.csv").json()
    assert (again["rows_loaded"], again["rows_duplicate"], again["rows_invalid"]) == (0, 150, 50)
    assert again["total_records"] == 5120
    assert client.get(f"{API}/records/summary").json()["total"] == 5120


def test_05_prediction_with_real_result(client):
    r = client.post(f"{API}/predictions", json=SAMPLE)
    assert r.status_code == 201
    p = r.json()
    assert p["predicted_class"] in (0, 1) and p["real_class"] is None
    # el usuario ingresa el resultado real
    r = client.patch(f"{API}/predictions/{p['id']}", json={"real_class": 1})
    assert r.status_code == 200 and r.json()["real_class"] == 1 and r.json()["real_source"] == "USUARIO"
    # también se puede enviar el resultado real junto con la predicción
    r = client.post(f"{API}/predictions", json={**SAMPLE, "discount_offered": 3, "real_class": 0}).json()
    assert r["real_class"] == 0
    s = client.get(f"{API}/records/summary").json()
    assert s["total"] == 5122 and s["predictions"] == 2 and s["predictions_with_real"] == 2
    assert s["training_ready"] == 5122


def test_06_history_filters(client):
    h = client.get(f"{API}/predictions", params={"has_real": "true"}).json()
    assert h["total"] == 2 and all(i["real_class"] is not None for i in h["items"])
    version = h["items"][0]["model_version"]
    assert client.get(f"{API}/predictions", params={"model_version": version}).json()["total"] == 2
    assert client.get(f"{API}/predictions", params={"model_version": "v-no"}).status_code == 404
    assert client.get(f"{API}/predictions/{h['items'][0]['id']}").status_code == 200
    first_csv = client.get(f"{API}/records", params={"origin": "CSV", "limit": 1}).json()["items"][0]
    assert client.get(f"{API}/predictions/{first_csv['id']}").status_code == 404


def test_07_validation_errors(client):
    assert client.post(f"{API}/predictions", json={**SAMPLE, "mode_of_shipment": "Train"}).status_code == 422
    assert client.patch(f"{API}/predictions/1", json={"real_class": 5}).status_code == 422


def test_08_retrain_uses_all_records(client):
    r = client.post(f"{API}/retrain", json={"algorithm": "LogisticRegression"}).json()
    assert r["records_used"] == 5122 and r["status"] in ("COMPLETADO", "RECHAZADO")
    assert len(client.get(f"{API}/models").json()) == 2
    assert len(client.get(f"{API}/uploads").json()) == 3
