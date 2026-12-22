"""
FastAPI service that classifies a chest X-ray as Normal / Pneumonia.

Settings (environment variables):
  PNEUMONIA_ARCH            model to serve                  (default: ResNet18)
  PNEUMONIA_MODEL_DIR       folder with <arch>.json + weights (default: outputs/models)
  PNEUMONIA_DEVICE          "cpu" or "cuda"                  (default: auto)
  PNEUMONIA_MAX_UPLOAD_MB   upload size limit                (default: 10)

Endpoints:
  GET  /          browser page: upload an X-ray, see the prediction and heatmap
  GET  /health    liveness + whether a model is loaded
  GET  /model     details and training metrics of the loaded model
  POST /predict   multipart image → JSON prediction
  POST /explain   multipart image → PNG with a GradCAM heatmap (prediction in the response headers)
"""
import io
import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, Response
from PIL import Image, UnidentifiedImageError

from .. import __version__
from ..inference import Predictor
from .schemas import HealthResponse, ModelInfo, PredictionResponse
from .ui import INDEX_HTML

log = logging.getLogger("pneumonia.api")

API_DESCRIPTION = """
Classifies a chest X-ray as **Normal** or **Pneumonia** and shows where the model looked.

**Try it in the browser:** the upload page is at [`/`](/). Or use **Try it out** on an endpoint below.

> **Research prototype, not a medical device.** Do not use it to diagnose or treat patients.
> Results must be reviewed by a qualified clinician.

How to read a result:
* `probability` is the model's P(pneumonia) between 0 and 1.
* `threshold` is the cut-off tuned on the validation set. At or above it, the answer is *Pneumonia*.
* The heatmap from `/explain` is **relative within each image**; it is not a probability.
"""

TAGS = [
    {"name": "Predict", "description": "Upload a chest X-ray (JPEG or PNG) and get a prediction."},
    {"name": "Service", "description": "Check that the service is running and see which model is loaded."},
]

# Content-Security-Policy for the upload page: only this origin, plus inline style/script that the page contains
PAGE_HEADERS = {
    "Content-Security-Policy": "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
                               "img-src 'self' blob:; connect-src 'self'; base-uri 'none'; form-action 'none'",
    "X-Content-Type-Options": "nosniff",
}

# X-rays are at most a few thousand pixels wide; this rejects decompression bombs early
Image.MAX_IMAGE_PIXELS = 50_000_000


def read_image(data: bytes) -> Image.Image:
    """Decode uploaded bytes into an RGB image, or raise a clean 400."""
    try:
        img = Image.open(io.BytesIO(data))
        img.load()                                   # fully decode now, so truncated files fail here
        return img.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
        raise HTTPException(status_code=400, detail="The uploaded file is not a valid image (use JPEG or PNG).")


def create_app(predictor: Predictor | None = None) -> FastAPI:
    """`predictor` can be passed in (used by tests); otherwise the model is loaded at startup."""
    arch = os.getenv("PNEUMONIA_ARCH", "ResNet18")
    model_dir = os.getenv("PNEUMONIA_MODEL_DIR", "outputs/models")
    device = os.getenv("PNEUMONIA_DEVICE") or None
    max_bytes = int(float(os.getenv("PNEUMONIA_MAX_UPLOAD_MB", "10")) * 1024 * 1024)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.predictor = predictor
        if predictor is None:
            try:
                app.state.predictor = Predictor.load(model_dir, arch, device)
            except FileNotFoundError as exc:         # start anyway: /health explains what is missing
                log.warning("%s", exc)
        yield

    app = FastAPI(title="Pneumonia detection API", version=__version__, lifespan=lifespan,
                  description=API_DESCRIPTION, openapi_tags=TAGS,
                  swagger_ui_parameters={"displayRequestDuration": True, "defaultModelsExpandDepth": -1,
                                         "tryItOutEnabled": True})

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def index():
        return HTMLResponse(INDEX_HTML, headers=PAGE_HEADERS)

    @app.get("/favicon.ico", include_in_schema=False)
    def favicon():
        return Response(status_code=204)

    def get_predictor(request: Request) -> Predictor:
        p = request.app.state.predictor
        if p is None:
            raise HTTPException(status_code=503,
                                detail=f"No trained model loaded. Train one first (python scripts/train.py "
                                       f"--arch {arch}) and check PNEUMONIA_MODEL_DIR.")
        return p

    def read_upload(file: UploadFile) -> Image.Image:
        data = file.file.read(max_bytes + 1)         # never hold more than the limit in memory
        if len(data) > max_bytes:
            raise HTTPException(status_code=413, detail=f"File too large (limit {max_bytes // 1024 // 1024} MB).")
        if not data:
            raise HTTPException(status_code=400, detail="The uploaded file is empty.")
        return read_image(data)

    @app.get("/health", response_model=HealthResponse, tags=["Service"],
             summary="Is the service up, and is a model loaded?")
    def health(request: Request):
        p = request.app.state.predictor
        return HealthResponse(status="ok", model_loaded=p is not None,
                              architecture=p.arch if p else None)

    @app.get("/model", response_model=ModelInfo, tags=["Service"],
             summary="Details and training metrics of the loaded model")
    def model_info(request: Request):
        return ModelInfo(**{k: v for k, v in get_predictor(request).meta.items()
                            if k in ModelInfo.model_fields})

    @app.post("/predict", response_model=PredictionResponse, tags=["Predict"],
              summary="Classify a chest X-ray",
              responses={400: {"description": "Not a valid image, or the file is empty"},
                         413: {"description": "File larger than the upload limit"},
                         503: {"description": "No trained model is loaded"}})
    def predict(request: Request, file: UploadFile = File(..., description="Chest X-ray (JPEG or PNG)")):
        predictor_ = get_predictor(request)
        return PredictionResponse(**predictor_.predict(read_upload(file)))

    @app.post("/explain", tags=["Predict"], summary="Heatmap of where the model looked (Grad-CAM)",
              description="Returns a PNG overlay. The prediction is in the `X-Prediction`, `X-Probability` and "
                          "`X-Threshold` response headers. Colors are relative within the image, not a probability.",
              responses={200: {"content": {"image/png": {}}},
                         400: {"description": "Not a valid image, or the file is empty"},
                         413: {"description": "File larger than the upload limit"},
                         503: {"description": "No trained model is loaded"}})
    def explain(request: Request, file: UploadFile = File(..., description="Chest X-ray (JPEG or PNG)")):
        predictor_ = get_predictor(request)
        png, result = predictor_.explain(read_upload(file))
        return Response(content=png, media_type="image/png", headers={
            "X-Prediction": result["prediction"],
            "X-Probability": f"{result['probability']:.4f}",
            "X-Threshold": f"{result['threshold']:.4f}",
        })

    return app


app = create_app()
