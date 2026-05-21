"""
Vesuvius Challenge — Surface Detection | Inference Script
=========================================================
Competition : Vesuvius Challenge Surface Detection (Kaggle)
Author      : Haseeb Ahmad (haseb_ahmad@yahoo.com)
Result      : Validation Dice Score 0.8607 — Bronze Medal 🥉
Kaggle      : https://kaggle.com/hasib007

Architecture
------------
Model       : TransUNet (encoder=SeResNeXt50) — 3D, 160³ ROI
Inference   : Sliding Window Inference (SWI) with Gaussian weighting
TTA         : 7 augmentations (flips × 3 axes + rotations × 3)
Post-proc   : Seeded hysteresis thresholding + anisotropic morphology + dust removal

Pipeline Summary
----------------
1. Load 3D TIFF volume  →  normalize intensity
2. Dual-stream SWI:
      Public  stream  (overlap=0.42) → multiclass logits → argmax labels (anchor)
      Private stream  (overlap=0.60) → binary logit (fg12 mode) → sigmoid prob
3. TTA: 7 transforms, average logits in each stream
4. Post-process:
      Seeded hysteresis  (T_low=0.50, T_high=0.90)
      Anisotropic closing (z_radius=3, xy_radius=2)
      Dust removal        (min_size=100 voxels)
5. Save prediction mask → add to submission ZIP
"""

import os
import time
import zipfile

import numpy as np
import pandas as pd
import tifffile
import scipy.ndimage as ndi
from skimage.morphology import remove_small_objects

# ── Environment setup (Kaggle JAX/Keras compatibility) ──────────────────────
os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")
os.environ["KERAS_BACKEND"] = "jax"
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "4")

import keras
from medicai.transforms import Compose, NormalizeIntensity
from medicai.models import TransUNet
from medicai.utils.inference import SlidingWindowInference


# ── Config ───────────────────────────────────────────────────────────────────

CFG = dict(
    # Paths (Kaggle environment)
    kaggle_model_path  = "/kaggle/input/vsd-model/keras/",
    weights_relpath    = "transunet/3/transunet.seresnext50.160px.comboloss.weights.h5",

    # SWI overlap settings
    overlap_public     = 0.42,   # public leaderboard stream
    overlap_base       = 0.43,   # private base stream
    overlap_hi         = 0.60,   # high-overlap (OV06) — main private stream

    # Dual-stream strategy
    OV06_MAIN_ONLY     = True,   # use OV06 only on TTA step 0, base for rest

    # TTA
    USE_TTA            = True,

    # Binary logit mode: "fg12" = log P(class1∪class2) - log P(class0)
    INK_MODE           = "fg12",

    # Hysteresis thresholds
    T_low              = 0.50,
    T_high             = 0.90,

    # Morphological post-processing
    z_radius           = 3,
    xy_radius          = 2,
    dust_min_size      = 100,

    # Warmup (JAX compile on first volume)
    DO_WARMUP          = True,
)

ROOT_DIR   = "/kaggle/input/vesuvius-challenge-surface-detection"
TEST_DIR   = f"{ROOT_DIR}/test_images"
OUTPUT_DIR = "/kaggle/working/submission_masks"
ZIP_PATH   = "/kaggle/working/submission.zip"
ROI        = (160, 160, 160)

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ── Preprocessing ─────────────────────────────────────────────────────────────

_val_pipeline = Compose([
    NormalizeIntensity(keys=["image"], nonzero=True, channel_wise=False),
])

def val_transformation(image: np.ndarray) -> np.ndarray:
    """Normalize intensity of a 3D volume."""
    return _val_pipeline({"image": image})["image"]

def load_volume(path: str) -> np.ndarray:
    """Load a .tif volume and reshape to (1, D, H, W, 1) for model input."""
    vol = tifffile.imread(path).astype(np.float32)
    return vol[None, ..., None]


# ── Numerics ──────────────────────────────────────────────────────────────────

def sigmoid_stable(x: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid avoiding overflow for large negative values."""
    x   = np.asarray(x, dtype=np.float32)
    out = np.empty_like(x)
    pos = x >= 0
    out[pos]  = 1.0 / (1.0 + np.exp(-x[pos]))
    ex        = np.exp(x[~pos])
    out[~pos] = ex / (1.0 + ex)
    return out

def logsumexp2(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Stable log-sum-exp for two arrays: log(exp(a) + exp(b))."""
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    m    = np.maximum(a, b)
    return m + np.log(np.exp(a - m) + np.exp(b - m) + 1e-12)

def binary_logit_from_multiclass_logits(
    logits_5d: np.ndarray,
    mode: str = "fg12",
) -> np.ndarray:
    """
    Collapse 3-class logits (background, ink-class1, ink-class2) to a single
    binary logit for ink detection.

    Modes
    -----
    fg12   : log P(c1∪c2) − log P(c0)  [default — best private score]
    class1 : log P(c1)    − log P(c0∪c2)
    """
    x = np.asarray(logits_5d, dtype=np.float32)[0]   # (D, H, W, 3)
    L0, L1, L2 = x[..., 0], x[..., 1], x[..., 2]
    if mode == "fg12":
        return (logsumexp2(L1, L2) - L0).astype(np.float32, copy=False)
    elif mode == "class1":
        return (L1 - logsumexp2(L0, L2)).astype(np.float32, copy=False)
    else:
        raise ValueError(f"Unknown INK_MODE: {mode!r}")


# ── Morphological post-processing ─────────────────────────────────────────────

def build_anisotropic_struct(z_radius: int, xy_radius: int) -> np.ndarray | None:
    """
    Build an anisotropic 3D structuring element for binary closing.
    Larger xy_radius than z_radius accounts for the planar nature of papyrus sheets.
    """
    z, r = int(z_radius), int(xy_radius)
    if z == 0 and r == 0:
        return None
    depth, size = 2 * z + 1, 2 * r + 1
    struct = np.zeros((depth, size, size), dtype=bool)
    cz, cy, cx = z, r, r
    for dz in range(-z, z + 1):
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                if dy * dy + dx * dx <= r * r:
                    struct[cz + dz, cy + dy, cx + dx] = True
    return struct

def seeded_hysteresis_with_topology(
    prob: np.ndarray,
    pub_fg_bool: np.ndarray,
    T_low: float        = 0.50,
    T_high: float       = 0.90,
    z_radius: int       = 3,
    xy_radius: int      = 2,
    dust_min_size: int  = 100,
) -> np.ndarray:
    """
    Two-threshold hysteresis thresholding with morphological refinement.

    Steps
    -----
    1. Seeds  : voxels with prob ≥ T_high
    2. Weak   : voxels with prob ≥ T_low OR in public-stream foreground
    3. Propagate seeds through weak region (connected components)
    4. Anisotropic binary closing to bridge small gaps
    5. Remove small isolated components (dust)
    """
    prob   = np.asarray(prob, dtype=np.float32)
    strong = prob >= float(T_high)
    weak   = (prob >= float(T_low)) | pub_fg_bool

    if not strong.any():
        return np.zeros_like(prob, dtype=np.uint8)

    struct_hyst = ndi.generate_binary_structure(3, 3)
    mask = ndi.binary_propagation(strong, mask=weak, structure=struct_hyst)

    if not mask.any():
        return np.zeros_like(prob, dtype=np.uint8)

    struct_close = build_anisotropic_struct(z_radius, xy_radius)
    if struct_close is not None:
        mask = ndi.binary_closing(mask, structure=struct_close)

    if int(dust_min_size) > 0:
        mask = remove_small_objects(mask.astype(bool), min_size=int(dust_min_size))

    return mask.astype(np.uint8)


# ── Model & Sliding Window Inference ─────────────────────────────────────────

def build_model() -> TransUNet:
    """Load TransUNet (SeResNeXt50 encoder) with pretrained weights."""
    weights_path = f"{CFG['kaggle_model_path']}/{CFG['weights_relpath']}"
    model = TransUNet(
        input_shape          = (160, 160, 160, 1),
        encoder_name         = "seresnext50",
        classifier_activation = None,   # raw logits (no softmax)
        num_classes          = 3,
    )
    model.load_weights(weights_path)
    print(f"Model loaded — {model.count_params() / 1e6:.2f}M parameters")
    return model

def build_swi(model: TransUNet, overlap: float) -> SlidingWindowInference:
    """Build a Sliding Window Inference runner with Gaussian patch weighting."""
    return SlidingWindowInference(
        model,
        num_classes  = 3,
        roi_size     = ROI,
        sw_batch_size = 1,
        mode         = "gaussian",
        overlap      = float(overlap),
    )


# ── Test-Time Augmentation ────────────────────────────────────────────────────

def iter_tta(volume: np.ndarray):
    """
    Yield 7 TTA variants of a volume with their inverse transforms.

    Transforms
    ----------
    0 : identity
    1–3 : flips along axes 1, 2, 3  (D, H, W)
    4–6 : 90°/180°/270° rotations in the H-W plane
    """
    yield volume, (lambda y: y)
    for axis in [1, 2, 3]:
        v   = np.flip(volume, axis=axis)
        inv = (lambda y, a=axis: np.flip(y, axis=a))
        yield v, inv
    for k in [1, 2, 3]:
        v   = np.rot90(volume, k=k, axes=(2, 3))
        inv = (lambda y, k=k: np.rot90(y, k=-k, axes=(2, 3)))
        yield v, inv


# ── Dual-Stream Prediction ────────────────────────────────────────────────────

def predict(
    volume: np.ndarray,
    swi_public: SlidingWindowInference,
    swi_base: SlidingWindowInference,
    swi_hi: SlidingWindowInference,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Run dual-stream inference with optional TTA.

    Returns
    -------
    pub_labels : (D, H, W) uint8 — argmax labels from public stream
    prob       : (D, H, W) float32 — ink probability from private stream
    """
    mode = CFG["INK_MODE"]

    if not CFG["USE_TTA"]:
        l_pub    = np.asarray(swi_public(volume))
        pub_labels = l_pub.argmax(-1).astype(np.uint8).squeeze()
        l_prv    = np.asarray(swi_hi(volume))
        prob     = sigmoid_stable(binary_logit_from_multiclass_logits(l_prv, mode))
        return pub_labels, prob

    logits_sum = s_sum = None
    n = 0

    for t, (v, inv) in enumerate(iter_tta(volume)):
        # Public stream: multiclass logits for argmax anchor
        l_pub       = inv(np.asarray(swi_public(v))).astype(np.float32)
        logits_sum  = l_pub if logits_sum is None else logits_sum + l_pub

        # Private stream: OV06 on TTA-0 only, base for the rest
        swi_use     = swi_hi if (CFG["OV06_MAIN_ONLY"] and t == 0) else swi_base
        l_prv       = inv(np.asarray(swi_use(v))).astype(np.float32)
        s           = binary_logit_from_multiclass_logits(l_prv, mode).astype(np.float32)
        s_sum       = s if s_sum is None else s_sum + s
        n += 1

    pub_labels = (logits_sum / n).argmax(-1).astype(np.uint8).squeeze()
    prob       = sigmoid_stable((s_sum / n).astype(np.float32))
    return pub_labels, prob


# ── Warmup (JAX compile) ──────────────────────────────────────────────────────

def warmup(volume, swi_public, swi_base, swi_hi):
    """Trigger JAX compilation on the first volume to avoid timing noise."""
    print("Warming up JAX (compiling kernels on first volume)...")
    for swi in [swi_public, swi_base, swi_hi]:
        _ = np.asarray(swi(volume))
    print("Warmup complete.")


# ── Main Inference Loop ───────────────────────────────────────────────────────

def run_inference():
    print(f"Keras backend : {keras.config.backend()} | version : {keras.version()}")
    print("Config:", {k: v for k, v in CFG.items()})

    test_df = pd.read_csv(f"{ROOT_DIR}/test.csv")
    ids     = test_df["id"].tolist()
    print(f"Test volumes  : {len(ids)}")

    model      = build_model()
    swi_public = build_swi(model, CFG["overlap_public"])
    swi_base   = build_swi(model, CFG["overlap_base"])
    swi_hi     = build_swi(model, CFG["overlap_hi"])

    t_global = time.perf_counter()

    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for i, image_id in enumerate(ids):
            t0     = time.perf_counter()
            volume = val_transformation(load_volume(f"{TEST_DIR}/{image_id}.tif"))

            if i == 0 and CFG["DO_WARMUP"]:
                warmup(volume, swi_public, swi_base, swi_hi)

            pub_labels, prob = predict(volume, swi_public, swi_base, swi_hi)

            output = seeded_hysteresis_with_topology(
                prob,
                pub_fg_bool  = (pub_labels != 0),
                T_low        = CFG["T_low"],
                T_high       = CFG["T_high"],
                z_radius     = CFG["z_radius"],
                xy_radius    = CFG["xy_radius"],
                dust_min_size = CFG["dust_min_size"],
            )

            out_path = f"{OUTPUT_DIR}/{image_id}.tif"
            tifffile.imwrite(out_path, output.astype(np.uint8))
            zf.write(out_path, arcname=f"{image_id}.tif")
            os.remove(out_path)

            dt      = time.perf_counter() - t0
            elapsed = time.perf_counter() - t_global
            print(
                f"[{i+1}/{len(ids)}] id={image_id} | "
                f"{dt/60:.2f} min | elapsed {elapsed/3600:.2f} h | "
                f"positives={int(output.sum())}"
            )

    print(f"\nSubmission saved → {ZIP_PATH}")


if __name__ == "__main__":
    run_inference()
