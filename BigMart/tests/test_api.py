import io

import pandas as pd
import pytest
from fastapi.testclient import TestClient

import api.main as api


@pytest.fixture
def client(fitted_model_path, monkeypatch):
    monkeypatch.setattr(api, "MODEL_PATH", fitted_model_path)
    monkeypatch.setenv("RATE_LIMIT_PER_MINUTE", "1000")
    api._rate_requests.clear()
    with TestClient(api.app) as test_client:
        yield test_client


def _csv_upload(frame):
    return {"file": ("rows.csv", frame.to_csv(index=False).encode("utf-8"), "text/csv")}


def _json_rows(frame):
    json_safe = frame.astype(object).where(pd.notna(frame), None)
    return json_safe.to_dict(orient="records")


def test_health_with_model(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["ok"] is True


def test_health_without_model(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "MODEL_PATH", tmp_path / "missing.joblib")
    with TestClient(api.app) as test_client:
        response = test_client.get("/health")

    assert response.status_code == 503
    assert response.json() == {"ok": False, "error": "model_not_loaded"}


def test_schema_reports_columns_target_and_limits(client):
    response = client.get("/v1/schema")

    assert response.status_code == 200
    body = response.json()
    assert body["required"]["numeric"] == api.NUMERIC_COLUMNS
    assert body["required"]["categorical"] == api.CATEGORICAL_COLUMNS
    assert body["optional"]["passthrough_ids"] == api.ID_COLUMNS
    assert body["target"] == api.TARGET
    assert body["limits"] == {
        "max_upload_bytes": 5 * 1024 * 1024,
        "max_csv_rows": 20_000,
        "max_json_rows": 1_000,
        "rate_limit_per_minute": 1_000,
    }


def test_predict_csv_returns_attachment_and_keeps_ids(client, sample_rows):
    response = client.post("/v1/predict-csv", files=_csv_upload(sample_rows))

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/csv")
    assert "bigmart_predictions.csv" in response.headers["content-disposition"]
    output = pd.read_csv(io.BytesIO(response.content))
    assert output.columns.tolist() == [
        "Item_Identifier",
        "Outlet_Identifier",
        "Prediction",
    ]
    assert output["Item_Identifier"].tolist() == sample_rows["Item_Identifier"].tolist()
    assert len(output) == len(sample_rows)


@pytest.mark.parametrize("wrapped", [False, True])
def test_predict_json_accepts_both_body_shapes(client, sample_rows, wrapped):
    rows = _json_rows(sample_rows.assign(Item_Outlet_Sales="ignored"))
    payload = {"rows": rows} if wrapped else rows

    response = client.post("/v1/predict-json", json=payload)

    assert response.status_code == 200
    body = response.json()
    assert body["count"] == len(rows)
    assert len(body["predictions"]) == len(rows)
    assert all(isinstance(value, float) for value in body["predictions"])


def test_csv_upload_size_limit_is_enforced_while_reading(client, monkeypatch):
    monkeypatch.setenv("MAX_UPLOAD_BYTES", "8")

    response = client.post(
        "/v1/predict-csv",
        files={"file": ("large.csv", b"more than eight bytes", "text/csv")},
    )

    assert response.status_code == 413
    assert "upload too large" in response.json()["detail"]


def test_csv_upload_rejected_by_declared_length(client, monkeypatch):
    monkeypatch.setenv("MAX_UPLOAD_BYTES", "8")
    body = b"x" * (api.MULTIPART_OVERHEAD_BYTES + 1024)

    response = client.post(
        "/v1/predict-csv",
        files={"file": ("large.csv", body, "text/csv")},
    )

    assert response.status_code == 413
    assert "upload too large" in response.json()["detail"]


def test_csv_row_limit(client, sample_rows, monkeypatch):
    monkeypatch.setenv("MAX_CSV_ROWS", "1")

    response = client.post("/v1/predict-csv", files=_csv_upload(sample_rows.head(2)))

    assert response.status_code == 413
    assert "row limit exceeded" in response.json()["detail"]


def test_json_row_limit(client, sample_rows, monkeypatch):
    monkeypatch.setenv("MAX_JSON_ROWS", "1")

    response = client.post("/v1/predict-json", json=_json_rows(sample_rows.head(2)))

    assert response.status_code == 413
    assert "row limit exceeded" in response.json()["detail"]


@pytest.mark.parametrize("endpoint", ["/v1/predict-csv", "/v1/predict-json"])
def test_missing_required_columns(client, sample_rows, endpoint):
    rows = sample_rows.drop(columns=["Item_MRP", "Outlet_Size"])
    if endpoint.endswith("csv"):
        response = client.post(endpoint, files=_csv_upload(rows))
    else:
        response = client.post(endpoint, json=_json_rows(rows))

    assert response.status_code == 422
    detail = response.json()["detail"]
    assert detail["error"] == "missing_required_columns"
    assert detail["columns"] == ["Item_MRP", "Outlet_Size"]


@pytest.mark.parametrize("endpoint", ["/v1/predict-csv", "/v1/predict-json"])
def test_non_numeric_values(client, sample_rows, endpoint):
    rows = sample_rows.copy()
    rows["Item_MRP"] = rows["Item_MRP"].astype(object)
    rows.loc[rows.index[0], "Item_MRP"] = "not-a-number"
    if endpoint.endswith("csv"):
        response = client.post(endpoint, files=_csv_upload(rows))
    else:
        response = client.post(endpoint, json=_json_rows(rows))

    assert response.status_code == 422
    assert response.json()["detail"] == {
        "error": "non_numeric_values",
        "columns": ["Item_MRP"],
    }


def test_missing_numeric_values_are_allowed(client, sample_rows):
    rows = sample_rows.copy()
    rows.loc[rows.index[0], "Item_MRP"] = None

    response = client.post("/v1/predict-json", json=_json_rows(rows))

    assert response.status_code == 200


def test_empty_inputs(client):
    csv_response = client.post(
        "/v1/predict-csv", files={"file": ("empty.csv", b"", "text/csv")}
    )
    json_response = client.post("/v1/predict-json", json=[])

    assert csv_response.status_code == 400
    assert json_response.status_code == 400


@pytest.mark.parametrize(
    "content, expected_detail",
    [
        (b'"unterminated', "invalid CSV"),
        (b"\xff\xfe\x00", "CSV must be UTF-8"),
    ],
)
def test_invalid_csv_inputs(client, content, expected_detail):
    response = client.post(
        "/v1/predict-csv", files={"file": ("bad.csv", content, "text/csv")}
    )

    assert response.status_code == 400
    assert expected_detail in response.json()["detail"]


@pytest.mark.parametrize("payload", [{}, {"rows": {}}, "rows"])
def test_non_array_json_is_rejected(client, payload):
    response = client.post("/v1/predict-json", json=payload)

    assert response.status_code == 422
    assert "must be an array" in response.json()["detail"]


def test_json_rows_must_be_objects(client):
    response = client.post("/v1/predict-json", json=[1, "two"])

    assert response.status_code == 422
    assert response.json()["detail"] == "every row must be a JSON object"


@pytest.mark.parametrize("endpoint", ["/v1/predict-json", "/v1/predict-csv"])
def test_predict_returns_503_without_model(client, sample_rows, monkeypatch, endpoint):
    monkeypatch.setattr(api, "_model", None)
    if endpoint.endswith("json"):
        response = client.post(endpoint, json=_json_rows(sample_rows.head(1)))
    else:
        response = client.post(endpoint, files=_csv_upload(sample_rows.head(1)))

    assert response.status_code == 503
    assert response.json()["detail"] == "model_not_loaded"


def test_rate_limit_is_shared_by_predict_endpoints(client, sample_rows, monkeypatch):
    monkeypatch.setenv("RATE_LIMIT_PER_MINUTE", "1")
    api._rate_requests.clear()

    first = client.post("/v1/predict-json", json=_json_rows(sample_rows.head(1)))
    second = client.post("/v1/predict-csv", files=_csv_upload(sample_rows.head(1)))

    assert first.status_code == 200
    assert second.status_code == 429
    assert second.json()["detail"] == "rate_limit_exceeded"


def test_cors_never_allows_credentials(client):
    response = client.options(
        "/v1/predict-json",
        headers={
            "Origin": "http://localhost:8080",
            "Access-Control-Request-Method": "POST",
        },
    )

    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == "http://localhost:8080"
    assert "access-control-allow-credentials" not in response.headers



def test_rate_limit_table_prunes_idle_clients(monkeypatch):
    from collections import deque

    monkeypatch.setattr(api, "RATE_LIMIT_MAX_CLIENTS", 2)
    monkeypatch.setattr(api, "_rate_requests", api.defaultdict(deque))
    for ip in ["10.0.0.1", "10.0.0.2", "10.0.0.3"]:
        api._rate_requests[ip].append(-1000.0)

    assert api._allow_request("10.0.0.9")

    assert list(api._rate_requests) == ["10.0.0.9"]


def test_rate_limit_table_is_bounded_when_all_clients_are_active(monkeypatch):
    from collections import deque

    monkeypatch.setattr(api, "RATE_LIMIT_MAX_CLIENTS", 2)
    monkeypatch.setattr(api, "_rate_requests", api.defaultdict(deque))
    monkeypatch.setenv("RATE_LIMIT_PER_MINUTE", "1")
    assert api._allow_request("10.0.0.1")
    assert api._allow_request("10.0.0.2")

    # New clients share one overflow bucket instead of growing the table.
    assert api._allow_request("10.0.0.3")
    assert not api._allow_request("10.0.0.4")
    assert set(api._rate_requests) == {"10.0.0.1", "10.0.0.2", api.RATE_LIMIT_OVERFLOW_KEY}


def test_chunked_body_over_cap_is_rejected_before_parsing(client, monkeypatch):
    monkeypatch.setenv("MAX_UPLOAD_BYTES", "8")
    chunk = b"x" * 4096

    def body():
        for _ in range(8):
            yield chunk

    response = client.post(
        "/v1/predict-json",
        content=body(),
        headers={"Content-Type": "application/json"},
    )

    assert response.status_code == 413
    assert "upload too large" in response.json()["detail"]


def test_guard_errors_carry_cors_headers(client, sample_rows, monkeypatch):
    monkeypatch.setenv("RATE_LIMIT_PER_MINUTE", "1")
    api._rate_requests.clear()
    headers = {"Origin": "http://localhost:5173"}

    client.post("/v1/predict-json", json=_json_rows(sample_rows.head(1)), headers=headers)
    limited = client.post("/v1/predict-json", json=_json_rows(sample_rows.head(1)), headers=headers)

    assert limited.status_code == 429
    assert limited.headers["access-control-allow-origin"] == "http://localhost:5173"
