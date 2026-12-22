import pytest
from fastapi.testclient import TestClient

from pneumonia.api.main import create_app
from tests.conftest import png_bytes


@pytest.fixture()
def client(predictor):
    with TestClient(create_app(predictor)) as c:
        yield c


def upload(data: bytes, name="xray.png", content_type="image/png"):
    return {"file": (name, data, content_type)}


def test_home_page_is_served(client):
    r = client.get("/")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/html")
    assert "not a medical device" in r.text.lower()
    assert "default-src 'none'" in r.headers["content-security-policy"]


def test_docs_page_and_tags(client):
    assert client.get("/docs").status_code == 200
    spec = client.get("/openapi.json").json()
    assert {t["name"] for t in spec["tags"]} == {"Predict", "Service"}
    assert "/" not in spec["paths"]                     # the home page is not an API endpoint
    assert spec["paths"]["/predict"]["post"]["summary"] == "Classify a chest X-ray"


def test_favicon_is_empty_204(client):
    assert client.get("/favicon.ico").status_code == 204


def test_health_with_model(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "model_loaded": True, "architecture": "SimpleCNN"}


def test_model_info(client):
    r = client.get("/model")
    assert r.status_code == 200
    body = r.json()
    assert body["architecture"] == "SimpleCNN" and body["img_size"] == 224
    assert "not a medical device" in body["disclaimer"].lower()


def test_predict_returns_valid_prediction(client):
    r = client.post("/predict", files=upload(png_bytes()))
    assert r.status_code == 200
    body = r.json()
    assert body["prediction"] in ("Normal", "Pneumonia")
    assert 0.0 <= body["probability"] <= 1.0
    assert body["threshold"] == 0.5
    expected = "Pneumonia" if body["probability"] >= body["threshold"] else "Normal"
    assert body["prediction"] == expected
    assert "disclaimer" in body


def test_predict_is_deterministic(client):
    data = png_bytes(seed=3)
    a = client.post("/predict", files=upload(data)).json()["probability"]
    b = client.post("/predict", files=upload(data)).json()["probability"]
    assert a == pytest.approx(b)


def test_predict_accepts_grayscale_and_jpeg(client):
    import io
    from PIL import Image
    buf = io.BytesIO()
    Image.new("L", (100, 80), 128).save(buf, format="JPEG")
    r = client.post("/predict", files=upload(buf.getvalue(), "x.jpg", "image/jpeg"))
    assert r.status_code == 200


def test_explain_returns_png_with_headers(client):
    r = client.post("/explain", files=upload(png_bytes()))
    assert r.status_code == 200
    assert r.headers["content-type"] == "image/png"
    assert r.content.startswith(b"\x89PNG")
    assert r.headers["x-prediction"] in ("Normal", "Pneumonia")
    assert 0.0 <= float(r.headers["x-probability"]) <= 1.0


@pytest.mark.parametrize("endpoint", ["/predict", "/explain"])
def test_not_an_image_is_rejected(client, endpoint):
    r = client.post(endpoint, files=upload(b"this is not an image", "a.png"))
    assert r.status_code == 400


def test_empty_file_is_rejected(client):
    assert client.post("/predict", files=upload(b"")).status_code == 400


def test_missing_file_field_is_422(client):
    assert client.post("/predict").status_code == 422


def test_too_large_upload_is_rejected(predictor, monkeypatch):
    monkeypatch.setenv("PNEUMONIA_MAX_UPLOAD_MB", "0.001")      # ~1 KB
    with TestClient(create_app(predictor)) as c:
        assert c.post("/predict", files=upload(png_bytes(size=128))).status_code == 413


def test_without_a_trained_model_service_starts_but_predict_is_503(tmp_dir, monkeypatch):
    monkeypatch.setenv("PNEUMONIA_MODEL_DIR", str(tmp_dir))     # empty folder
    with TestClient(create_app()) as c:
        assert c.get("/health").json() == {"status": "ok", "model_loaded": False, "architecture": None}
        assert c.post("/predict", files=upload(png_bytes())).status_code == 503
        assert c.get("/model").status_code == 503
