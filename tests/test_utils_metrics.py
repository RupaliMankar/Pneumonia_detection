import numpy as np
import pytest

from pneumonia.config import load_config
from pneumonia.metrics import binary_metrics, bootstrap_ci, find_optimal_threshold
from pneumonia.utils import patient_id


@pytest.mark.parametrize("path, expected", [
    ("train/PNEUMONIA/person1_bacteria_1.jpeg", "PNEUMONIA/person1"),
    ("train/PNEUMONIA/person1_virus_6.jpeg", "PNEUMONIA/person1"),
    ("train/PNEUMONIA/person12_bacteria_40.jpeg", "PNEUMONIA/person12"),
    ("train/NORMAL/IM-0115-0001.jpeg", "NORMAL/IM-0115"),
    ("train/NORMAL/NORMAL2-IM-0927-0001.jpeg", "NORMAL/NORMAL2-IM-0927"),
])
def test_patient_id(path, expected):
    assert patient_id(path) == expected


def test_same_patient_has_same_id_and_classes_never_collide():
    assert patient_id("a/NORMAL/IM-0115-0001.jpeg") == patient_id("a/NORMAL/IM-0115-0003.jpeg")
    assert patient_id("a/NORMAL/person1_x.jpeg") != patient_id("a/PNEUMONIA/person1_x.jpeg")


def test_binary_metrics_known_values():
    labels = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0])
    preds = np.array([1, 1, 1, 0, 0, 0, 0, 0, 1, 1])      # tp=3 fn=1 tn=4 fp=2
    m = binary_metrics(labels, preds)
    assert m["recall"] == pytest.approx(3 / 4)
    assert m["specificity"] == pytest.approx(4 / 6)
    assert m["precision"] == pytest.approx(3 / 5)
    assert m["accuracy"] == pytest.approx(7 / 10)
    assert m["youden"] == pytest.approx(3 / 4 + 4 / 6 - 1)    # sensitivity + specificity - 1


def test_threshold_search_separable_data():
    rng = np.random.default_rng(0)
    labels = np.r_[np.zeros(200), np.ones(200)].astype(int)
    probs = np.r_[rng.uniform(0.0, 0.4, 200), rng.uniform(0.6, 1.0, 200)]
    for metric in ("youden", "f1"):
        t, sweep = find_optimal_threshold(probs, labels, metric)
        assert 0.4 <= t <= 0.6, (metric, t)          # anywhere in the gap between the classes
        assert len(sweep) == 197

    # recall_priority = the HIGHEST threshold that still keeps recall >= 0.9
    t, sweep = find_optimal_threshold(probs, labels, "recall_priority", min_recall=0.9)
    assert binary_metrics(labels, (probs >= t).astype(int))["recall"] >= 0.9
    higher = sweep[sweep["threshold"] > t]
    assert (higher["recall"] < 0.9).all()


def test_recall_priority_picks_highest_threshold_meeting_target():
    labels = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    probs = np.array([0.1, 0.2, 0.3, 0.45, 0.4, 0.5, 0.6, 0.9])
    t, sweep = find_optimal_threshold(probs, labels, "recall_priority", min_recall=1.0)
    assert t == pytest.approx(0.40, abs=0.01)         # lowest positive prob: any higher loses recall


def test_unknown_metric_raises():
    with pytest.raises(ValueError):
        find_optimal_threshold(np.array([0.1, 0.9]), np.array([0, 1]), "nope")


def test_bootstrap_ci_contains_point_estimate():
    rng = np.random.default_rng(1)
    labels = rng.integers(0, 2, 300)
    probs = np.clip(labels * 0.4 + rng.uniform(0, 0.6, 300), 0, 1)
    preds = (probs >= 0.5).astype(int)
    ci = bootstrap_ci(labels, probs, preds, n=200)
    lo, hi = ci["recall"]
    assert lo <= binary_metrics(labels, preds)["recall"] <= hi


def test_config_overrides(tmp_dir):
    path = tmp_dir / "c.yaml"
    path.write_text("training:\n  epochs: 10\n  weighted_sampling: true\nmodel:\n  architecture: ResNet18\n")
    cfg = load_config(path, ["training.epochs=2", "training.weighted_sampling=false", "model.architecture=ViT_B16"])
    assert cfg.training.epochs == 2 and cfg.training.weighted_sampling is False
    assert cfg.model.architecture == "ViT_B16"
    with pytest.raises(ValueError):
        load_config(path, ["no-equals-sign"])
