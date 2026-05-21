# Vesuvius Challenge — Surface Detection

> **Competition:** [Vesuvius Challenge Surface Detection](https://www.kaggle.com/competitions/vesuvius-challenge-surface-detection) (Kaggle)
> **Result:** 🥉 **Bronze Medal** | Validation Dice Score **0.8607**
> **Author:** Haseeb Ahmad | [kaggle.com/hasib007](https://kaggle.com/hasib007)

[![Kaggle](https://img.shields.io/badge/Kaggle-Expert-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white)](https://kaggle.com/hasib007)
[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![Keras](https://img.shields.io/badge/Keras-JAX-D00000?style=for-the-badge&logo=keras&logoColor=white)](https://keras.io)
[![Dice](https://img.shields.io/badge/Dice%20Score-0.8607-brightgreen?style=for-the-badge)](https://kaggle.com/hasib007)

---

## Task

Detect **ink traces** on ancient papyrus scroll fragments using **3D volumetric CT scan** data. Each test sample is a `.tif` 3D volume; the model must output a binary voxel mask indicating ink vs. background.

---

## Architecture

```
3D TIFF Volume (D × H × W)
        │
        ▼
  Intensity Normalization
        │
        ▼
┌───────────────────────────────────────┐
│       TransUNet — SeResNeXt50         │
│   3D Encoder + Transformer Bottleneck │
│   Input: 160³ patches  |  Classes: 3  │
└───────────────────────────────────────┘
        │
        ▼
  Sliding Window Inference (Gaussian weighting)
  7× Test-Time Augmentation (flips + rotations)
        │
     ┌──┴──────────────┐
     │                 │
  Public Stream     Private Stream
  (overlap=0.42)    (overlap=0.60)
  multiclass         binary logit
  logits             (fg12 mode)
     │                 │
  argmax            sigmoid →
  labels            probability map
     │                 │
     └────────┬────────┘
              ▼
   Seeded Hysteresis Thresholding
     T_low=0.50 │ T_high=0.90
              │
   Anisotropic Binary Closing
     z_radius=3 │ xy_radius=2
              │
   Dust Removal (min_size=100)
              │
              ▼
      Binary Prediction Mask
```

---

## Key Techniques

| Technique | Detail |
|---|---|
| **Model** | TransUNet with SeResNeXt50 encoder, 3D, 160³ ROI |
| **Inference** | Sliding Window Inference with Gaussian patch weighting |
| **TTA** | 7 augmentations: 3 flips (D/H/W axes) + 3 rotations (90°/180°/270°) |
| **Dual-stream** | Public stream → argmax anchor; Private stream → probability map |
| **Binary logit** | `fg12` mode: log P(class1∪class2) − log P(class0) |
| **Post-processing** | Seeded hysteresis + anisotropic closing + dust removal |
| **Backend** | Keras 3 on JAX — PagedAttention-friendly for GPU memory |

---

## Results

| Split | Dice Score |
|---|---|
| Validation | **0.8607** 🥉 |

---

## Project Structure

```
vesuvius-surface-detection/
├── src/
│   └── inference.py          # Full inference pipeline (cleaned)
├── notebooks/
│   └── vesuvius-training-v6.ipynb   # Original Kaggle notebook
├── requirements.txt
└── README.md
```

---

## Setup

> **Note:** This code runs on Kaggle with pre-installed packages and GPU.
> For local use, install dependencies below.

```bash
git clone https://github.com/sibi-ai/vesuvius-surface-detection
cd vesuvius-surface-detection
pip install -r requirements.txt
```

Update paths in `src/inference.py`:

```python
ROOT_DIR   = "/path/to/vesuvius-challenge-surface-detection"
CFG['kaggle_model_path'] = "/path/to/vsd-model/keras/"
```

Then run:

```bash
python src/inference.py
```

---

## Dependencies

```
keras (JAX backend)
medicai          # TransUNet + SlidingWindowInference
tifffile         # 3D TIFF I/O
scipy            # morphological operations
scikit-image     # remove_small_objects
numpy
pandas
```

---

## Author

**Haseeb Ahmad** — Independent ML/NLP Researcher | Kaggle Expert
- 📊 [kaggle.com/hasib007](https://kaggle.com/hasib007)
- 🤗 [huggingface.co/sibi-ai](https://huggingface.co/sibi-ai)
- 💼 [linkedin.com/in/hasib007](https://linkedin.com/in/hasib007)
- 📧 haseb_ahmad@yahoo.com
