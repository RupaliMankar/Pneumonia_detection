# Observations: pneumonia detection from chest X-rays

How to install, train and serve the model: see [README.md](README.md).

## Summary

- **Lung cropping** raised average specificity for every balancing method, and lowered average test AUC slightly (about 0.967 to 0.960).
- **The data balancing method made little difference.** No method was best both with and without cropping.
- **Sensitivity is very high (0.987 to 0.997) but specificity is low (0.44 to 0.71).** Many normal X-rays are flagged as pneumonia.
- **A shortcut remains.** Both tested models (ResNet18 and EfficientNetB0) still separate the classes with the lungs hidden.

## Full image and lung crop

![Full image and lung crop](docs/images/full_vs_crop.png)

- **Full image:** the model sees the whole X-ray, including shoulders, arms, belly and letters such as "R".
- **Lung crop:** a separate lung-finding network locates both lungs. The image is cut to a square around
  them (plus a 12% margin) before the model sees it, for both training and testing. If the lungs are not
  found reliably, only the black borders are trimmed.
Where the square reaches past the edge of the X-ray, it is filled with black.

## What was compared

24 training runs: 4 models x 3 balancing methods x 2 image types.
Test set: 624 images (390 pneumonia, 234 normal). The threshold was chosen on validation data (Youden).

| Folder name in `outputs/` | Balancing method | `weighted_sampling` | `use_pos_weight` |
|---|---|---|---|
| test 1 / setup 1 | weighted sampler | true | false |
| test 2 / setup2 | none | false | false |
| test 3 / set up 3 | pos_weight | false | true |

`without random_crop/` holds the runs **without lung cropping**; `lungcrop/` holds the runs with it.

## Test AUC

**Full image**

| Model | sampler | none | pos_weight |
| --- | --- | --- | --- |
| SimpleCNN | 0.952 | 0.948 | 0.949 |
| ResNet18 | 0.973 | 0.971 | 0.972 |
| EfficientNetB0 | 0.974 | 0.973 | 0.976 |
| ViT_B16 | 0.971 | 0.971 | 0.972 |
| **Average** | **0.968** | **0.966** | **0.967** |

**Lung crop**

| Model | sampler | none | pos_weight |
| --- | --- | --- | --- |
| SimpleCNN | 0.944 | 0.936 | 0.943 |
| ResNet18 | 0.961 | 0.955 | 0.957 |
| EfficientNetB0 | 0.974 | 0.973 | 0.974 |
| ViT_B16 | 0.969 | 0.969 | 0.969 |
| **Average** | **0.962** | **0.958** | **0.961** |


## Specificity (share of normal X-rays correctly called normal)

**Full image**

| Model | sampler | none | pos_weight |
| --- | --- | --- | --- |
| SimpleCNN | 0.436 | 0.509 | 0.457 |
| ResNet18 | 0.628 | 0.598 | 0.581 |
| EfficientNetB0 | 0.705 | 0.641 | 0.611 |
| ViT_B16 | 0.603 | 0.671 | 0.641 |
| **Average** | **0.593** | **0.605** | **0.573** |

**Lung crop**

| Model | sampler | none | pos_weight |
| --- | --- | --- | --- |
| SimpleCNN | 0.573 | 0.607 | 0.573 |
| ResNet18 | 0.650 | 0.684 | 0.692 |
| EfficientNetB0 | 0.521 | 0.705 | 0.692 |
| ViT_B16 | 0.671 | 0.714 | 0.650 |
| **Average** | **0.604** | **0.678** | **0.652** |


## Sensitivity (share of pneumonia X-rays found)

**Full image**

| Model | sampler | none | pos_weight |
| --- | --- | --- | --- |
| SimpleCNN | 0.995 | 0.992 | 0.992 |
| ResNet18 | 0.995 | 0.997 | 0.997 |
| EfficientNetB0 | 0.990 | 0.992 | 0.997 |
| ViT_B16 | 0.990 | 0.987 | 0.987 |

**Lung crop**

| Model | sampler | none | pos_weight |
| --- | --- | --- | --- |
| SimpleCNN | 0.990 | 0.990 | 0.990 |
| ResNet18 | 0.992 | 0.997 | 0.997 |
| EfficientNetB0 | 0.997 | 0.995 | 0.995 |
| ViT_B16 | 0.997 | 0.992 | 0.995 |


## Accuracy, precision and F1

Pneumonia is the positive class. For scale: calling every image "pneumonia" already gives
accuracy 0.625, precision 0.625 and F1 0.769, because 390 of the 624 test images are pneumonia.

### Accuracy

**Full image**

| Model | sampler | none | pos_weight |
| --- | --- | --- | --- |
| SimpleCNN | 0.785 | 0.811 | 0.792 |
| ResNet18 | 0.857 | 0.848 | 0.841 |
| EfficientNetB0 | 0.883 | 0.861 | 0.853 |
| ViT_B16 | 0.845 | 0.869 | 0.857 |

**Lung crop**

| Model | sampler | none | pos_weight |
| --- | --- | --- | --- |
| SimpleCNN | 0.833 | 0.846 | 0.833 |
| ResNet18 | 0.864 | 0.880 | 0.883 |
| EfficientNetB0 | 0.819 | 0.886 | 0.881 |
| ViT_B16 | 0.875 | 0.888 | 0.865 |


### Precision (share of "pneumonia" calls that were correct)

**Full image**

| Model | sampler | none | pos_weight |
| --- | --- | --- | --- |
| SimpleCNN | 0.746 | 0.771 | 0.753 |
| ResNet18 | 0.817 | 0.805 | 0.799 |
| EfficientNetB0 | 0.848 | 0.822 | 0.810 |
| ViT_B16 | 0.806 | 0.833 | 0.821 |

**Lung crop**

| Model | sampler | none | pos_weight |
| --- | --- | --- | --- |
| SimpleCNN | 0.794 | 0.808 | 0.794 |
| ResNet18 | 0.825 | 0.840 | 0.844 |
| EfficientNetB0 | 0.776 | 0.849 | 0.843 |
| ViT_B16 | 0.835 | 0.852 | 0.826 |


### F1 (balance of precision and sensitivity)

**Full image**

| Model | sampler | none | pos_weight |
| --- | --- | --- | --- |
| SimpleCNN | 0.853 | 0.868 | 0.856 |
| ResNet18 | 0.897 | 0.891 | 0.887 |
| EfficientNetB0 | 0.914 | 0.899 | 0.894 |
| ViT_B16 | 0.888 | 0.904 | 0.896 |

**Lung crop**

| Model | sampler | none | pos_weight |
| --- | --- | --- | --- |
| SimpleCNN | 0.881 | 0.889 | 0.881 |
| ResNet18 | 0.901 | 0.912 | 0.914 |
| EfficientNetB0 | 0.873 | 0.916 | 0.913 |
| ViT_B16 | 0.909 | 0.917 | 0.902 |


## Confusion matrices

![Confusion matrices](docs/images/confusion_matrices.png)

TN = normal called normal, FP = normal called pneumonia,
FN = pneumonia called normal, TP = pneumonia called pneumonia.

<details>
<summary>Counts for all 24 runs</summary>

**Full image**

| Model | Run | TN | FP (false alarm) | FN (missed) | TP |
|---|---|---|---|---|---|
| SimpleCNN | sampler | 102 | 132 | 2 | 388 |
| SimpleCNN | none | 119 | 115 | 3 | 387 |
| SimpleCNN | pos_weight | 107 | 127 | 3 | 387 |
| ResNet18 | sampler | 147 | 87 | 2 | 388 |
| ResNet18 | none | 140 | 94 | 1 | 389 |
| ResNet18 | pos_weight | 136 | 98 | 1 | 389 |
| EfficientNetB0 | sampler | 165 | 69 | 4 | 386 |
| EfficientNetB0 | none | 150 | 84 | 3 | 387 |
| EfficientNetB0 | pos_weight | 143 | 91 | 1 | 389 |
| ViT_B16 | sampler | 141 | 93 | 4 | 386 |
| ViT_B16 | none | 157 | 77 | 5 | 385 |
| ViT_B16 | pos_weight | 150 | 84 | 5 | 385 |

**Lung crop**

| Model | Run | TN | FP (false alarm) | FN (missed) | TP |
|---|---|---|---|---|---|
| SimpleCNN | sampler | 134 | 100 | 4 | 386 |
| SimpleCNN | none | 142 | 92 | 4 | 386 |
| SimpleCNN | pos_weight | 134 | 100 | 4 | 386 |
| ResNet18 | sampler | 152 | 82 | 3 | 387 |
| ResNet18 | none | 160 | 74 | 1 | 389 |
| ResNet18 | pos_weight | 162 | 72 | 1 | 389 |
| EfficientNetB0 | sampler | 122 | 112 | 1 | 389 |
| EfficientNetB0 | none | 165 | 69 | 2 | 388 |
| EfficientNetB0 | pos_weight | 162 | 72 | 2 | 388 |
| ViT_B16 | sampler | 157 | 77 | 1 | 389 |
| ViT_B16 | none | 167 | 67 | 3 | 387 |
| ViT_B16 | pos_weight | 152 | 82 | 2 | 388 |

</details>

## Plot: effect of lung cropping

![Specificity with and without lung cropping](docs/images/specificity.png)

## Analysis

### Models
- **EfficientNetB0** has the highest or joint highest AUC under every setting, and it barely changed with cropping.
- **ViT_B16** is close behind. **SimpleCNN** (no pretrained weights) is weakest.
- The gaps between the three pretrained models are small. Their confidence intervals (about +/- 0.013 for AUC) overlap.

### Balancing methods
- Average AUC differs by at most 0.004 between methods.
- Specificity changes more, but not in one direction. It also depends on the threshold. Example: cropped EfficientNetB0 with the sampler got threshold 0.21 and specificity 0.52; with no balancing it got 0.59 and 0.71, with almost the same AUC.

### Lung cropping
- Average specificity rose from 0.59 to 0.60 (sampler), 0.61 to 0.68 (none) and 0.57 to 0.65 (pos_weight).
- SimpleCNN and ResNet18 lost about 0.01 AUC. This may be because some shortcut information was removed, but that was not tested for every model.

### Run-to-run variation
Cropped ResNet18 with pos_weight was trained twice with the same settings:

| Run | AUC | Specificity | Threshold |
|---|---|---|---|
| first | 0.954 | 0.645 | 0.825 |
| second | 0.957 | 0.692 | 0.73 |

So a specificity difference of about 0.05 can happen by chance. Most differences between balancing methods are of this size.

### Validation and test do not agree
Validation AUC is about 0.997 to 0.999, but test AUC is 0.94 to 0.98. Validation images come from the training folder, and the test folder appears to be different. Because validation is nearly perfect, it cannot tell models apart well, and the chosen thresholds vary widely (0.065 to 0.89).

## Shortcut test (ResNet18 and EfficientNetB0)

These numbers come from `scripts/shortcut_test.py` runs; they are not saved in `outputs/`.

| What the model sees (AUC) | ResNet18, full image | ResNet18, lung crop | EfficientNetB0, lung crop |
|---|---|---|---|
| original | 0.972 | 0.954 | 0.973 |
| outer border hidden | 0.911 | 0.915 | 0.946 |
| only outer border | 0.900 | 0.789 | 0.791 |
| lungs hidden | 0.854 | 0.791 | 0.813 |
| only lungs | 0.863 | 0.883 | 0.939 |

0.5 means guessing.

- Cropping reduced ResNet18's shortcut but did not remove it.
- EfficientNetB0 keeps more of its score with only the lungs (0.939 against 0.883).
- With the lungs hidden it still reaches 0.813, so it also uses clues outside them.
- ResNet18 used pos_weight (the first run in the table above); EfficientNetB0 used no balancing.
  EfficientNetB0 was not tested on full images.
- Each cropped run skipped 1 image, and a cropped image's "border" contains more ribs and lung.

![Shortcut test results](docs/images/shortcut_test.png)

## Grad-CAM: full image and lung crop

Same six test X-rays for both (no class balancing). Colour marks the areas that push the model toward
pneumonia; gray areas matter little. p is the pneumonia probability, and each model uses its own threshold.

### EfficientNetB0

![Grad-CAM EfficientNetB0](docs/images/gradcam_EfficientNetB0.png)

### ResNet18

![Grad-CAM ResNet18](docs/images/gradcam_ResNet18.png)

- **EfficientNetB0, full image:** on 2 of the 3 pneumonia images the colour sits in corners and edges,
  not in the lungs, although the answer is correct. This points to shortcuts.
- **EfficientNetB0, lung crop:** on all 3 pneumonia images the strongest area is inside a lung.
- **ResNet18:** large areas. With the full image, one pneumonia map lights up the shoulders; after
  cropping, the pneumonia maps stay on the chest.
- On normal images both often light up edges, shoulders or black bars.
- Six images are only a hint, not proof.

X-ray images: Kermany et al., Cell 2018 (Kaggle "Chest X-Ray Images (Pneumonia)", CC BY 4.0).

## Which model to use

A reasonable choice is **EfficientNetB0 with lung cropping**, with no balancing or pos_weight.
This choice was made by looking at test results, so its test score is slightly optimistic.

## How to repeat the lung-crop experiment

```powershell
pip install -e ".[lungcrop]"
python scripts/crop_dataset.py
python scripts/train.py --compare SimpleCNN ResNet18 EfficientNetB0 ViT_B16 --set preprocessing.lung_crop=true
python scripts/shortcut_test.py --arch EfficientNetB0 --model-dir outputs/lungcrop/models --test-dir data/chest_xray_lungcrop/test
```

The balancing method is set by `weighted_sampling` and `use_pos_weight` in `config.yaml`.

## Limitations

- One dataset (children's X-rays), no test on another hospital.
- One training run per setting, except the repeat shown above.
- Shortcut tests were not run for SimpleCNN or ViT_B16.
- In the cropped training set the lung finder failed for 125 of 3875 pneumonia images but 1 of 1341 normal images.
- This is a learning project, not a medical device.

## Next steps

1. Repeat the best settings with 3 different random seeds.
2. Test on an external dataset.
