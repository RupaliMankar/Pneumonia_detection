from pydantic import BaseModel, Field

DISCLAIMER = ("Research prototype, not a medical device. Do not use it to diagnose or treat "
              "patients. Results must be reviewed by a qualified clinician.")


class PredictionResponse(BaseModel):
    model_config = {"json_schema_extra": {"examples": [{
        "prediction": "Pneumonia", "probability": 0.9731, "threshold": 0.418,
        "architecture": "ResNet18", "disclaimer": DISCLAIMER}]}}

    prediction: str = Field(description="'Pneumonia' or 'Normal'")
    probability: float = Field(description="Model's P(pneumonia), between 0 and 1")
    threshold: float = Field(description="Decision threshold tuned on the validation set")
    architecture: str
    disclaimer: str = DISCLAIMER


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    architecture: str | None = None


class ModelInfo(BaseModel):
    architecture: str
    img_size: int
    threshold: float
    threshold_metric: str | None = None
    class_names: list[str]
    best_val_auc: float | None = None
    trained_at: str | None = None
    metrics: dict | None = Field(default=None, description="Validation and test metrics from training")
    disclaimer: str = DISCLAIMER
