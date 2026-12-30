# Observations: pneumonia detection from chest X-rays

How to install, train and serve the model: see [README.md](README.md).

## Summary

- **Lung cropping** raised average specificity for every balancing method, and lowered average test AUC slightly (about 0.967 to 0.960).
- **The data balancing method made little difference.** No method was best both with and without cropping.
- **Sensitivity is very high (0.987 to 0.997) but specificity is low (0.44 to 0.71).** Many normal X-rays are flagged as pneumonia.
- **A shortcut remains.** Both tested models (ResNet18 and EfficientNetB0) still separate the classes with the lungs hidden.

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

| Model | Full: sampler | Full: none | Full: pos_weight | Crop: sampler | Crop: none | Crop: pos_weight |
|---|---|---|---|---|---|---|
| SimpleCNN | 0.952 | 0.948 | 0.949 | 0.944 | 0.936 | 0.943 |
| ResNet18 | 0.973 | 0.971 | 0.972 | 0.961 | 0.955 | 0.957 |
| EfficientNetB0 | 0.974 | 0.973 | 0.976 | 0.974 | 0.973 | 0.974 |
| ViT_B16 | 0.971 | 0.971 | 0.972 | 0.969 | 0.969 | 0.969 |
| **Average** | **0.968** | **0.966** | **0.967** | **0.962** | **0.958** | **0.961** |

## Specificity (share of normal X-rays correctly called normal)

| Model | Full: sampler | Full: none | Full: pos_weight | Crop: sampler | Crop: none | Crop: pos_weight |
|---|---|---|---|---|---|---|
| SimpleCNN | 0.436 | 0.509 | 0.457 | 0.573 | 0.607 | 0.573 |
| ResNet18 | 0.628 | 0.598 | 0.581 | 0.650 | 0.684 | 0.692 |
| EfficientNetB0 | 0.705 | 0.641 | 0.611 | 0.521 | 0.705 | 0.692 |
| ViT_B16 | 0.603 | 0.671 | 0.641 | 0.671 | 0.714 | 0.650 |
| **Average** | **0.593** | **0.605** | **0.573** | **0.604** | **0.678** | **0.652** |

## Sensitivity (share of pneumonia X-rays found)

| Model | Full: sampler | Full: none | Full: pos_weight | Crop: sampler | Crop: none | Crop: pos_weight |
|---|---|---|---|---|---|---|
| SimpleCNN | 0.995 | 0.992 | 0.992 | 0.990 | 0.990 | 0.990 |
| ResNet18 | 0.995 | 0.997 | 0.997 | 0.992 | 0.997 | 0.997 |
| EfficientNetB0 | 0.990 | 0.992 | 0.997 | 0.997 | 0.995 | 0.995 |
| ViT_B16 | 0.990 | 0.987 | 0.987 | 0.997 | 0.992 | 0.995 |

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

### Grad-CAM (ResNet18 with pos_weight, 6 images only)
- The maps show what pushes the model toward **pneumonia**, so maps on normal images are hard to interpret.
- On the 3 pneumonia images, attention after cropping sits more on the chest. Before cropping, 2 of them lit up mainly the upper chest and shoulders.
- The cropped images have black bars of different sizes, which could itself be a clue. This was not tested.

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

## Grad-CAM on lung-cropped images (no balancing)

| EfficientNetB0 | ResNet18 |
|:---:|:---:|
| ![Grad-CAM EfficientNetB0](docs/images/gradcam_EfficientNetB0.png) | ![Grad-CAM ResNet18](docs/images/gradcam_ResNet18.png) |

- On the 3 pneumonia images, EfficientNetB0 highlights smaller areas, mostly inside a lung. ResNet18 highlights large blobs.
- On normal images both often highlight edges, shoulders or black bars.
- Six images are only a hint, not proof. The maps show what pushes the model toward pneumonia.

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
