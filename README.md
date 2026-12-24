# Chest X-ray pneumonia detection, and what the model is really looking at

[![tests](https://github.com/SUBHAM09713/chest-xray-pneumonia/actions/workflows/tests.yml/badge.svg)](https://github.com/SUBHAM09713/chest-xray-pneumonia/actions/workflows/tests.yml)

A ResNet-18 fine-tuned on the widely used **Chest X-Ray Pneumonia** dataset (5,856 paediatric X-rays from Guangzhou Women and Children's Medical Center, via Kermany et al. 2018) reaches **ROC-AUC 0.98** on the official 624-image test set. Then come the checks most notebooks skip. They show that a good part of that score doesn't come from the lungs.

![ROC curves](assets/roc.png)

## Results (official test set, 624 X-rays, 62.5% pneumonia)

| | ROC-AUC |
|---|---|
| **ResNet-18, full image** | **0.980** |
| ResNet-18 trained and tested with the **lungs blacked out** (only the outer 15% border visible) | **0.895** |
| logistic regression on **image width and height only**, no pixels at all | **0.899** |

1. **The image's size alone gets AUC 0.90.** Normal X-rays in this dataset are much larger files (median 1638 × 1329 px) than pneumonia X-rays (1168 × 782). Every image is resized to 224 × 224 before the model sees it, but resizing can leave traces (sharpness, the size of text and borders) that a model can pick up.
2. **A model that can't see the lungs still scores 0.895.** With the centre of every image blacked out, the network learns from borders, labels and positioning. Most of what separates the classes here can be found *outside* the lungs.
3. **Grad-CAM agrees.** On average 56% of the model's attention falls on the outer border, against 51% if it looked everywhere equally, and for 44% of test images most of the attention is on the border. Both correctly classified *normal* examples below light up the **edge of the image**, not the lungs.

![Grad-CAM](assets/gradcam.png)

*"Missed" here means below the operating threshold of **0.994** (see below), which is why a missed case can still show p = 0.99.*

None of this says the model learned *nothing* about pneumonia: 0.98 is well above 0.90. It says a reported AUC on this dataset mixes medicine with acquisition shortcuts, so it **wouldn't transfer as-is** to X-rays from another hospital.

### Choosing the threshold: sensitivity first

Missing pneumonia is worse than a false alarm, so the threshold is set to catch ≥ 95% of pneumonia **on the validation set** and then used unchanged on test:

| Threshold | Sensitivity | Specificity | Missed pneumonia | False alarms |
|---|---|---|---|---|
| 0.5 (default) | 99.7% | 68.4% | 1 of 390 | 74 of 234 |
| **0.994** (95% sensitivity on validation) | 97.4% | **86.8%** | 10 of 390 | **31** of 234 |

The model is extremely confident: validation AUC is 0.999 and almost every score sits near 0 or 1. So the "95% sensitivity" threshold lands at 0.994, and the test set behaves differently from validation, which comes from the same pool as training. **The threshold shouldn't be trusted until it's checked on data from the place where the model would be used.**

### A false alarm I caught in my own leakage check

I first checked for test images duplicated in training with an 8×8 perceptual hash. It flagged **491 of 624** test images. That's not leakage: chest X-rays simply look alike at 8×8. Comparing real 32×32 thumbnails by pixel correlation:

| Best match in training | Test images |
|---|---|
| correlation ≥ 0.99 | **0** |
| ≥ 0.98 | **0** |
| ≥ 0.95 | 72 |
| typical (median) | 0.92 |

There are no copies across train and test. The hash check is kept in the code with a note on why it's wrong for X-rays.

## Setup

* **Data:** [hf-vision/chest-xray-pneumonia](https://huggingface.co/datasets/hf-vision/chest-xray-pneumonia), the official train/val/test split. The official validation set has only 16 images, so validation = those 16 + a stratified 10% of train (537), and the test set is untouched.
* **Model:** ResNet-18 with ImageNet weights, grey images repeated to 3 channels, 224 × 224. Augmentation: small shifts, brightness and contrast, **no flips**, because the heart is on the left. AdamW at 3e-4 with a one-cycle schedule, 6 epochs, mixed precision, keeping the best validation-AUC epoch. About 3 minutes on an RTX 3050 laptop GPU.
* **Lungs-hidden model:** the same training with the central 70% of each image set to black (`keep=0.15` of each side visible), at both training and test time.

```bash
pip install -r requirements.txt
python -m src.run          # downloads ~1.1 GB, trains both models, writes results/ and assets/
pytest -q                  # metrics, threshold choice, lung masking, duplicate check
```

**Not medical advice or a medical device.** This is a study of how the model behaves, not a diagnostic tool.
