# Pneumonia Detection from Chest X-rays

A PyTorch classifier that labels a chest X-ray as **Normal** or **Pneumonia**, with a **FastAPI** service for serving it.

> **Not a medical device.** This is a learning/research project. It must not be used to diagnose or treat patients.

**Main result:** EfficientNetB0 on lung-cropped images (no class balancing) reached a test AUC of 0.973, with accuracy 0.886, precision 0.849, F1 0.916, sensitivity 0.995 and specificity 0.705 on 624 images. This model was picked by comparing test results, so these scores are slightly optimistic. It misses very few pneumonia cases but wrongly flags about 3 in 10 normal X-rays, and it still uses some clues outside the lungs.
Full results, comparisons and limitations: [OBSERVATIONS.md](OBSERVATIONS.md).

## Quickstart

Run these in the project folder (Windows PowerShell, Python 3.10 or newer). Details are in the sections below.

```powershell
# 1. Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate

# 2. Install the project
pip install -e .

# 3. Download the dataset (needs a Kaggle API token, see "Get the data")
pip install kaggle
python scripts/download_data.py

# 4. Train and evaluate (settings are in config.yaml)
python scripts/train.py --arch ResNet18

# 5. Classify one X-ray
python scripts/predict.py path\to\xray.jpeg --arch ResNet18

# 6. Start the API, then open http://127.0.0.1:8000
uvicorn pneumonia.api.main:app --host 127.0.0.1 --port 8000
```

## What's in the project

```
.
├── OBSERVATIONS.md              results, analysis and limitations
├── config.yaml                  all training / evaluation settings
├── pyproject.toml               dependencies and packaging
├── src/pneumonia/
│   ├── config.py                load config.yaml (+ command-line overrides)
│   ├── utils.py                 seeds, device, patient-ID parsing
│   ├── data.py                  transforms, patient-level split, data loaders
│   ├── models.py                SimpleCNN, ResNet18, EfficientNetB0, ViT_B16
│   ├── train.py                 two-stage training loop
│   ├── metrics.py               metrics, threshold search, bootstrap confidence intervals
│   ├── evaluate.py              evaluation on a data loader
│   ├── plots.py                 curves, confusion matrix, ROC, GradCAM grid
│   ├── explain.py               GradCAM heatmaps
│   ├── lungcrop.py              crop X-rays to the lungs (optional)
│   ├── pipeline.py              one experiment end to end, and model comparison
│   ├── inference.py             Predictor: load a trained model, classify one image
│   └── api/                     FastAPI app (main.py) and response schemas
├── scripts/
│   ├── download_data.py         fetch the Kaggle dataset
│   ├── crop_dataset.py          crop the whole dataset to the lungs (optional)
│   ├── train.py                 train one model or compare several
│   ├── shortcut_test.py         check whether a model uses clues outside the lungs
│   └── predict.py               classify one image from the command line
├── docs/images/                 plots used in OBSERVATIONS.md
├── tests/                       pytest suite
└── notebooks/                   the original Colab notebook (for reference)
```

## Models

| Model | Type | Notes |
|---|---|---|
| `SimpleCNN` | 4-block CNN, trained from scratch | Small baseline |
| `ResNet18` | Pretrained CNN (ImageNet) | Default |
| `EfficientNetB0` | Pretrained CNN (ImageNet) | Light, often strong on X-rays |
| `ViT_B16` | Pretrained Vision Transformer | 224×224 only, needs more GPU memory |

Pretrained models train in two stages: the new head first, then the last block(s) of the backbone at a lower learning rate.

## Setup

Python 3.10 or newer.

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"
```

For an NVIDIA GPU, install the matching PyTorch build first from [pytorch.org](https://pytorch.org/get-started/locally/), then run the `pip install` line. Without a GPU, training works but is slow; ViT especially.

## 1. Get the data

[Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) from Kaggle, about 2.3 GB, 5,856 images:

| Split | NORMAL | PNEUMONIA |
|---|---|---|
| train | 1,341 | 3,875 |
| val (Kaggle's, 16 images, **not used**) | 8 | 8 |
| test | 234 | 390 |

Create a Kaggle API token (Kaggle → Settings → *Create New Token*), save it as `~/.kaggle/kaggle.json`, then:

```powershell
pip install kaggle
python scripts/download_data.py
```

This creates `data/chest_xray/{train,val,test}`.

## 2. Train

```powershell
python scripts/train.py                                   # model from config.yaml (ResNet18)
python scripts/train.py --arch EfficientNetB0
python scripts/train.py --compare ResNet18 EfficientNetB0 ViT_B16
python scripts/train.py --set training.epochs=3 --set data.batch_size=32
```

`--set key=value` overrides any value in `config.yaml` for one run. Use a smaller `data.batch_size` if the GPU runs out of memory (ViT needs it most).

Everything is written under `outputs/`:

```
outputs/
├── models/
│   ├── best_<model>.pth     weights of the best epoch (by validation AUC)
│   └── <model>.json         "model card": architecture, image size, decision threshold, metrics
├── plots/<model>/           loss curve, validation metrics, threshold sweep,
│                            confusion matrix, ROC curve, GradCAM grid
├── plots/roc_comparison.png all models on one ROC plot (--compare)
├── comparison.csv           side-by-side table (--compare)
└── results.csv              one row per run
```

### Optional: train on lung-cropped images

```powershell
pip install -e ".[lungcrop]"
python scripts/crop_dataset.py
python scripts/train.py --arch EfficientNetB0 --set preprocessing.lung_crop=true --set training.weighted_sampling=false --set training.use_pos_weight=false
python scripts/shortcut_test.py --arch EfficientNetB0 --model-dir outputs/lungcrop/models --test-dir data/chest_xray_lungcrop/test
```

These models and plots are saved under `outputs/lungcrop/`. To serve one, set `PNEUMONIA_MODEL_DIR` to `outputs/lungcrop/models` and `PNEUMONIA_ARCH` to the model name. Serving a cropped model also needs the `lungcrop` install above.

```powershell
$env:PNEUMONIA_MODEL_DIR = "outputs/lungcrop/models"
$env:PNEUMONIA_ARCH = "EfficientNetB0"
uvicorn pneumonia.api.main:app --host 127.0.0.1 --port 8000
```

### How evaluation avoids fooling you

1. The **best epoch** is chosen by validation AUC.
2. The **decision threshold** is tuned on the **validation** set only.
3. That threshold is then applied unchanged to the **test** set. No threshold or epoch is chosen on test data. The recommended model in [OBSERVATIONS.md](OBSERVATIONS.md) was picked by comparing test results, so its test score is slightly optimistic.
4. The validation set is carved out of the training folder **by patient**, so the same patient never appears on both sides. (Patient IDs are read from the file names, see `utils.patient_id`.)
5. Results show sensitivity and specificity with 95% bootstrap confidence intervals, not just accuracy.

Always look at the GradCAM grid: check that the model looks at the lungs, not at corner text or markers.

## 3. Serve the model with FastAPI

Training saves the threshold next to the weights, so the API uses exactly the operating point that was evaluated.

```powershell
uvicorn pneumonia.api.main:app --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000/> for the upload page: choose a chest X-ray and it shows the prediction, the probability against the decision threshold, and a Grad-CAM heatmap. The page runs entirely on your machine and loads nothing from the internet.

Open <http://127.0.0.1:8000/docs> for interactive API documentation.

| Endpoint | What it does |
|---|---|
| `GET /` | Browser page for uploading an X-ray |
| `GET /health` | Is the service up, and is a model loaded? |
| `GET /model` | Architecture, threshold and training metrics of the loaded model |
| `POST /predict` | Upload an X-ray (field `file`) → JSON prediction |
| `POST /explain` | Upload an X-ray → PNG with a GradCAM heatmap; prediction in `X-Prediction` / `X-Probability` headers |

```powershell
curl.exe -F "file=@data/chest_xray/test/PNEUMONIA/person1_virus_6.jpeg" http://127.0.0.1:8000/predict
curl.exe -F "file=@xray.jpeg" http://127.0.0.1:8000/explain -o heatmap.png
```

Example response:

```json
{
  "prediction": "Pneumonia",
  "probability": 0.9731,
  "threshold": 0.4180,
  "architecture": "ResNet18",
  "disclaimer": "Research prototype, not a medical device. ..."
}
```

Settings are environment variables:

| Variable | Default | Meaning |
|---|---|---|
| `PNEUMONIA_ARCH` | `ResNet18` | Which trained model to serve |
| `PNEUMONIA_MODEL_DIR` | `outputs/models` | Folder with `<arch>.json` and the weights |
| `PNEUMONIA_DEVICE` | auto | `cpu` or `cuda` |
| `PNEUMONIA_MAX_UPLOAD_MB` | `10` | Upload size limit (larger files get a 413) |

If no trained model is found, the service still starts: `/health` reports `model_loaded: false` and `/predict` returns 503 with instructions.

Errors: `400` not a valid image or empty file, `413` file too large, `422` missing `file` field, `503` no model loaded.

One request at a time runs through the model (it is guarded by a lock), which is fine for a demo. For heavier traffic, run several worker processes (`uvicorn --workers N`) or add batching.

### Command line, without the server

```powershell
python scripts/predict.py path\to\xray.jpeg --arch ResNet18 --heatmap heatmap.png
```

## Tests

```powershell
pytest
```

The tests cover patient-ID parsing, metrics and threshold search, all four model builders, freezing and GradCAM (including a regression test for the old frozen-backbone crash), the API (valid and invalid uploads, size limit, missing model), and a full tiny training run that is then loaded and served. They use generated random images and untrained models, so they check that the code works, not that the model is accurate.

## Colab

Heavy training is easiest on a Colab GPU:

```python
!git clone https://github.com/RupaliMankar/Pneumonia_detection.git pneumonia && cd pneumonia && pip install -e .
# put kaggle.json in ~/.kaggle (for example copy it from Google Drive), then:
!cd pneumonia && python scripts/download_data.py && python scripts/train.py --compare ResNet18 EfficientNetB0 ViT_B16
```

Download `outputs/models/` afterwards and serve it locally.

## Known limitations

- The test set has only 624 images, so scores carry real uncertainty. Read the confidence intervals.
- The data comes from one source (pediatric patients), so results may not carry over to other hospitals, scanners or age groups.
- Patient IDs come from file names; `NORMAL2-IM-0927` and `IM-0927` count as different patients even if they are the same person.
- The API has no authentication, rate limiting or audit log. Do not expose it to the internet as it is.
- ViT is the heaviest model and often needs more data or epochs to match the CNNs.

## License

The code is released under the [MIT License](LICENSE). The chest X-ray images, including those shown in
`docs/images/`, come from Kermany et al. (2018) under CC BY 4.0 and are not covered by the MIT License.
