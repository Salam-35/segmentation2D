"""
postprocessing.py  –  AMOS Multi-Model/Fold Evaluation Pipeline
================================================================
Applies named postprocessing to raw 2D predicted masks, reconstructs
3D volumes, and computes 2D, 2.5D and 3D metrics fold-wise for every
model found under Generated_masks/.

Directory layout
─────────────────────────────────────────────────────────────────────
Predicted 2D masks  :  BASE_MASKS/{model}/{fold_N}/<vol>_z<zzzz>.png
Input 2D slices     :  BASE_DATA/{Train,Val,Test}/{fold_N}/images/
GT 2D masks         :  BASE_DATA/{Train,Val,Test}/{fold_N}/masks/<vol>_z<zzzz>.png
Ground-truth 3D vols:  BASE_3D/amos/{labelsTr,labelsTs,labelsVal}/amos_<id>.nii.gz

Slice naming convention:  {vol_stem}_z{zzzz}.png   e.g. amos_0001_z0042.png

3D RECONSTRUCTION — IMPORTANT
─────────────────────────────────────────────────────────────────────
preprocessing.py extracts each 2D slice as `img_windowed[:, :, z]`, i.e.
with shape (X, Y) where (X, Y, Z) = nii.get_fdata().shape — NO axis
transpose. Each slice is then CROPPED to an ROI bounding box
(r1:r2, c1:c2) and saved at the cropped resolution.

To reconstruct a 3D volume that is comparable to the GT NIfTI:
  1. GT volumes must be loaded with the SAME (X, Y, Z) -> (Z, X, Y)
     transpose (2, 0, 1) — NOT (2, 1, 0), which would swap X and Y
     relative to the predicted slices.
  2. Each predicted (cropped) slice must be placed back into its
     ORIGINAL (r1:r2, c1:c2) location on a full (X, Y) canvas using
     the crop box recorded in slice_metadata.json at extraction time
     — NOT resized to fill the entire frame.

slice_metadata.json (one per split/fold, written by preprocessing.py)
records, per saved slice: {volume, z_index, crop: [r1, r2, c1, c2]}.
Three such files — Train/fold_1, Val/fold_1, Test/fold_1 — together
cover all 300 AMOS volumes (crop boxes are per-volume/per-slice and
do not depend on which CV fold's predictions are being evaluated).
These are merged into a single lookup at startup.

Output
─────────────────────────────────────────────────────────────────────
  RESULTS/postprocessed/{model}/{fold}/*.png
  RESULTS/metrics_{method}_{timestamp}.csv

Usage
─────────────────────────────────────────────────────────────────────
  python postprocessing.py --method full
  python postprocessing.py --method cca --model DenseNet121
  python postprocessing.py --method full --skip_3d
  python postprocessing.py --list
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import warnings
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage
from tqdm import tqdm

warnings.filterwarnings("ignore")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────────────────
#  PATHS  (edit or override via --base_masks / --base_data / etc.)
# ──────────────────────────────────────────────────────────────────────────

BASE_MASKS = Path(r"C:/Salam/AMOS/ACCESS/Generated_mask")
BASE_DATA  = Path(r"C:/Salam/AMOS/ACCESS/Data")   # {Train,Val,Test}/{fold_N}/{images,masks}
BASE_3D    = Path(r"C:/Salam/AMOS/3D/amos")       # {labelsTr,labelsTs,labelsVal}/
RESULTS    = Path(r"C:/Salam/AMOS/ACCESS/Results")

# slice_metadata.json files covering all 300 AMOS volumes (Tr+Val+Ts).
# Crop boxes are per-volume/per-slice and independent of the CV fold
# used for the predicted masks, so a single merged index suffices.
SLICE_METADATA_FILES = [
    Path(r"C:/Salam/AMOS/ACCESS/Data/Train/fold_1/slice_metadata.json"),
    Path(r"C:/Salam/AMOS/ACCESS/Data/Val/fold_1/slice_metadata.json"),
    Path(r"C:/Salam/AMOS/ACCESS/Data/Test/fold_1/slice_metadata.json"),
]

N_CLASSES  = 16   # 0 background + 15 organs

ORGAN_NAMES = {
    0:  "background",
    1:  "spleen",
    2:  "right_kidney",
    3:  "left_kidney",
    4:  "gallbladder",
    5:  "esophagus",
    6:  "liver",
    7:  "stomach",
    8:  "aorta",
    9:  "inferior_vena_cava",
    10: "pancreas",
    11: "right_adrenal_gland",
    12: "left_adrenal_gland",
    13: "duodenum",
    14: "bladder",
    15: "prostate_uterus",
}


# ──────────────────────────────────────────────────────────────────────────
#  I/O HELPERS
# ──────────────────────────────────────────────────────────────────────────

def load_mask(path: Path) -> np.ndarray:
    img = Image.open(str(path))
    if img.mode == "P":
        return np.array(img, dtype=np.uint8)  # preserve palette indices as-is
    return np.array(img.convert("L"), dtype=np.uint8)


def save_mask(mask: np.ndarray, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask.astype(np.uint8), mode="L").save(str(path))


def load_nifti(path: Path) -> np.ndarray | None:
    """
    Load a NIfTI label volume and return it with shape (Z, X, Y), where
    (X, Y, Z) = nii.get_fdata().shape — i.e. the SAME (X, Y) axis order
    as the 2D slices produced by preprocessing.py's `data[:, :, z]`.

    Previously this used transpose(2, 1, 0) -> (Z, Y, X), which swaps
    X and Y relative to the predicted 2D masks and was the primary
    cause of near-zero 3D Dice/IoU. Use transpose(2, 0, 1) -> (Z, X, Y)
    instead, which only moves the slice axis to the front without
    swapping the two spatial axes.
    """
    try:
        import nibabel as nib
        vol = nib.load(str(path))
        arr = np.round(vol.get_fdata(dtype=np.float32)).astype(np.uint8)
        arr = np.transpose(arr, (2, 0, 1))  # (X, Y, Z) -> (Z, X, Y)
        return arr
    except ImportError:
        log.warning("nibabel not installed – skipping 3D metrics.")
        return None
    except Exception as exc:
        log.warning(f"Could not load {path}: {exc}")
        return None


def find_nifti(vol_stem: str) -> Path | None:
    """Search labelsTr / labelsTs / labelsVal for {vol_stem}.nii.gz"""
    for subdir in ("labelsTr", "labelsTs", "labelsVal"):
        p = BASE_3D / subdir / f"{vol_stem}.nii.gz"
        if p.exists():
            return p
    return None


# ──────────────────────────────────────────────────────────────────────────
#  GT 2D MASK INDEX
# ──────────────────────────────────────────────────────────────────────────

def _build_gt_index() -> dict[str, Path]:
    """
    Walk BASE_DATA/{Train,Val,Test}/{fold_*}/masks/ once and index
    every .png by its stem.  Falls back gracefully if masks/ does not
    exist (tries the fold dir directly).
    """
    index: dict[str, Path] = {}
    for split in ("Train", "Val", "Test", "train", "val", "test"):
        split_dir = BASE_DATA / split
        if not split_dir.exists():
            continue
        # Two possible layouts:
        #   split/fold_N/masks/<stem>.png   ← primary
        #   split/fold_N/<stem>.png         ← fallback
        for fold_dir in split_dir.iterdir():
            if not fold_dir.is_dir():
                continue
            masks_dir = fold_dir / "masks"
            search_dir = masks_dir if masks_dir.exists() else fold_dir
            for p in search_dir.glob("*.png"):
                index[p.stem] = p
    return index


_GT_INDEX: dict[str, Path] | None = None


def find_gt_slice(vol_stem: str, z_idx: int) -> np.ndarray | None:
    global _GT_INDEX
    if _GT_INDEX is None:
        log.info("Building GT 2D mask index (one-time scan)...")
        _GT_INDEX = _build_gt_index()
        log.info(f"  Indexed {len(_GT_INDEX)} GT mask files.")

    stem = f"{vol_stem}_z{z_idx:04d}"
    path = _GT_INDEX.get(stem)
    if path is None:
        return None
    return load_mask(path)


# ──────────────────────────────────────────────────────────────────────────
#  CROP METADATA INDEX  (for 3D reconstruction)
# ──────────────────────────────────────────────────────────────────────────

# (vol_stem, z_idx) -> (r1, r2, c1, c2)
_CROP_INDEX: dict[tuple[str, int], tuple[int, int, int, int]] | None = None


def _build_crop_index() -> dict[tuple[str, int], tuple[int, int, int, int]]:
    """
    Merge slice_metadata.json from Train/fold_1, Val/fold_1, Test/fold_1
    (covering all 300 AMOS volumes) into a single
    {(vol_stem, z_idx): (r1, r2, c1, c2)} lookup.

    The crop box for a given (volume, z_index) is independent of which
    CV fold's predicted masks are being evaluated — it was fixed at
    extraction time — so one merged index covers every fold/model.
    """
    index: dict[tuple[str, int], tuple[int, int, int, int]] = {}
    n_loaded = 0

    for meta_path in SLICE_METADATA_FILES:
        if not meta_path.exists():
            log.warning(f"slice_metadata.json not found: {meta_path}")
            continue
        try:
            with open(meta_path, "r") as f:
                entries = json.load(f)
        except Exception as exc:
            log.warning(f"Could not read {meta_path}: {exc}")
            continue

        for e in entries:
            vol_stem = e.get("volume")
            z_idx    = e.get("z_index")
            crop     = e.get("crop")
            if vol_stem is None or z_idx is None or crop is None:
                continue
            r1, r2, c1, c2 = crop
            key = (vol_stem, int(z_idx))
            if key in index and index[key] != (r1, r2, c1, c2):
                log.warning(
                    f"Conflicting crop box for {key}: "
                    f"{index[key]} vs {(r1, r2, c1, c2)} (keeping first)"
                )
                continue
            index[key] = (int(r1), int(r2), int(c1), int(c2))
            n_loaded += 1

    log.info(
        f"Crop-metadata index: merged {n_loaded} slice entries "
        f"from {sum(p.exists() for p in SLICE_METADATA_FILES)}/"
        f"{len(SLICE_METADATA_FILES)} files "
        f"({len(set(k[0] for k in index))} volumes)."
    )
    return index


def get_crop_box(vol_stem: str, z_idx: int) -> tuple[int, int, int, int] | None:
    global _CROP_INDEX
    if _CROP_INDEX is None:
        _CROP_INDEX = _build_crop_index()
    return _CROP_INDEX.get((vol_stem, z_idx))


# ──────────────────────────────────────────────────────────────────────────
#  POSTPROCESSING OPERATIONS
# ──────────────────────────────────────────────────────────────────────────

def connected_component_analysis(mask: np.ndarray, n_classes: int = N_CLASSES) -> np.ndarray:
    """Keep only the largest connected component per organ class."""
    out = np.zeros_like(mask)
    for c in range(1, n_classes):
        binary = (mask == c).astype(np.uint8)
        if binary.sum() == 0:
            continue
        labeled, n_comp = ndimage.label(binary)
        if n_comp == 0:
            continue
        sizes   = ndimage.sum(binary, labeled, range(1, n_comp + 1))
        largest = int(np.argmax(sizes)) + 1
        out[labeled == largest] = c
    return out


def morphological_closing(mask: np.ndarray, n_classes: int = N_CLASSES,
                           kernel_size: int = 3) -> np.ndarray:
    """Binary closing per class – fills small holes."""
    out    = np.zeros_like(mask)
    struct = ndimage.generate_binary_structure(2, 1)
    struct = ndimage.iterate_structure(struct, max(1, kernel_size // 2))
    for c in range(1, n_classes):
        binary = (mask == c).astype(bool)
        if not binary.any():
            continue
        closed = ndimage.binary_closing(binary, structure=struct)
        out[closed] = c
    return out


def slice_consistency_filter(masks: list[np.ndarray],
                              n_classes: int = N_CLASSES,
                              window: int = 3) -> list[np.ndarray]:
    """
    2.5D: replace each pixel label with the majority vote across
    the neighbouring ±(window//2) slices.
    """
    D = len(masks)
    if D == 0:
        return masks
    H, W  = masks[0].shape
    stack = np.stack(masks, axis=0).astype(np.uint8)
    out   = np.zeros_like(stack)
    half  = window // 2

    for z in range(D):
        z0    = max(0, z - half)
        z1    = min(D, z + half + 1)
        slab  = stack[z0:z1]
        votes = np.zeros((n_classes, H, W), dtype=np.int32)
        for zi in range(slab.shape[0]):
            for c in range(n_classes):
                votes[c] += (slab[zi] == c)
        out[z] = np.argmax(votes, axis=0).astype(np.uint8)

    return [out[z] for z in range(D)]


# ──────────────────────────────────────────────────────────────────────────
#  METHOD REGISTRY
# ──────────────────────────────────────────────────────────────────────────

def method_cca(mask, **_):               return connected_component_analysis(mask)
def method_morphological(mask, **_):     return morphological_closing(mask)
def method_cca_morph(mask, **_):         return morphological_closing(connected_component_analysis(mask))
def method_slice_consistency(mask, **_): return mask   # volume-level only
def method_full(mask, **_):              return morphological_closing(connected_component_analysis(mask))

METHODS: dict[str, callable] = {
    "cca":               method_cca,
    "morphological":     method_morphological,
    "cca_morph":         method_cca_morph,
    "slice_consistency": method_slice_consistency,
    "full":              method_full,
}

NEEDS_SLICE_CONSISTENCY = {"slice_consistency", "full"}


# ──────────────────────────────────────────────────────────────────────────
#  METRIC FUNCTIONS
# ──────────────────────────────────────────────────────────────────────────

def dice_score(pred: np.ndarray, gt: np.ndarray) -> float:
    p, g  = pred.astype(bool), gt.astype(bool)
    inter = (p & g).sum()
    denom = p.sum() + g.sum()
    if denom == 0:
        return np.nan          # both empty → undefined, not 1.0
    return float(2 * inter / denom)


def iou_score(pred: np.ndarray, gt: np.ndarray) -> float:
    p, g  = pred.astype(bool), gt.astype(bool)
    inter = (p & g).sum()
    union = (p | g).sum()
    if union == 0:
        return np.nan          # both empty → undefined
    return float(inter / union)


def precision_recall(pred: np.ndarray, gt: np.ndarray) -> tuple[float, float]:
    p, g = pred.astype(bool), gt.astype(bool)
    tp   = (p & g).sum()
    prec = float(tp / p.sum()) if p.sum() > 0 else np.nan
    rec  = float(tp / g.sum()) if g.sum() > 0 else np.nan
    return prec, rec


def hausdorff_95(pred: np.ndarray, gt: np.ndarray) -> float:
    try:
        from scipy.ndimage import distance_transform_edt
        p, g = pred.astype(bool), gt.astype(bool)
        if not p.any() or not g.any():
            return np.nan
        d_p = distance_transform_edt(~g)[p]
        d_g = distance_transform_edt(~p)[g]
        return float(np.percentile(np.concatenate([d_p, d_g]), 95))
    except Exception:
        return np.nan


def slice_consistency_score(masks: list[np.ndarray],
                             n_classes: int = N_CLASSES,
                             window: int = 3) -> float:
    """
    Fraction of pixels whose label is UNCHANGED between the raw stack
    and the 2.5D slice-consistency-filtered stack.

    This measures how much the slice-consistency postprocessing step
    *alters* the raw prediction — i.e. it is a postprocessing-impact
    metric, not a segmentation-quality metric. A value near 1.0 means
    the raw predictions were already slice-consistent (the 2.5D filter
    made few changes); it does NOT mean the predictions are accurate.
    Do not interpret this as a quality score.
    """
    if len(masks) < 2:
        return 1.0
    smoothed = slice_consistency_filter(masks, n_classes=n_classes, window=window)
    total = agree = 0
    for raw, sm in zip(masks, smoothed):
        agree += int((raw == sm).sum())
        total += int(raw.size)
    return float(agree / total) if total > 0 else 1.0


# ──────────────────────────────────────────────────────────────────────────
#  VOLUME GROUPING
# ──────────────────────────────────────────────────────────────────────────

def _group_by_volume(stems: list[str]) -> dict[str, list[tuple[int, str]]]:
    volumes: dict[str, list[tuple[int, str]]] = defaultdict(list)
    for stem in stems:
        parts = stem.rsplit("_z", 1)
        if len(parts) == 2 and parts[1].isdigit():
            vol_stem, z_idx = parts[0], int(parts[1])
        else:
            vol_stem, z_idx = stem, 0
        volumes[vol_stem].append((z_idx, stem))
    for v in volumes:
        volumes[v].sort(key=lambda x: x[0])
    return volumes


# ──────────────────────────────────────────────────────────────────────────
#  PER-VOLUME METRIC COMPUTATION
# ──────────────────────────────────────────────────────────────────────────

def compute_2d_metrics_for_volume(
    pred_masks: list[np.ndarray],
    stems:      list[str],
    n_classes:  int = N_CLASSES,
) -> dict[str, dict[str, float]]:
    """
    Per-class 2D Dice, IoU, Precision, Recall, HD95 averaged over slices.
    Returns {organ_name: {metric: value}}.
    Only slices for which a GT mask is found contribute to the average.
    Both-empty slices are excluded (NaN) so they don't inflate scores.
    """
    accum: dict[int, dict[str, list[float]]] = {
        c: {"dice": [], "iou": [], "precision": [], "recall": [], "hd95": []}
        for c in range(1, n_classes)
    }
    gt_found = 0

    for pred, stem in zip(pred_masks, stems):
        parts = stem.rsplit("_z", 1)
        if len(parts) != 2 or not parts[1].isdigit():
            continue
        vol_stem, z_idx = parts[0], int(parts[1])
        gt = find_gt_slice(vol_stem, z_idx)
        if gt is None:
            continue
        gt_found += 1

        # Resize GT to match prediction spatial dimensions (nearest-neighbour
        # preserves label values)
        if gt.shape != pred.shape:
            gt = np.array(
                Image.fromarray(gt).resize(
                    (pred.shape[1], pred.shape[0]), Image.NEAREST
                )
            )

        for c in range(1, n_classes):
            p_c = (pred == c)
            g_c = (gt   == c)
            if not p_c.any() and not g_c.any():
                # Both empty: skip — don't contribute NaN or inflated 1.0
                continue
            accum[c]["dice"].append(dice_score(p_c, g_c))
            accum[c]["iou"].append(iou_score(p_c, g_c))
            pr, rc = precision_recall(p_c, g_c)
            accum[c]["precision"].append(pr)
            accum[c]["recall"].append(rc)
            accum[c]["hd95"].append(hausdorff_95(p_c, g_c))

    result: dict[str, dict[str, float]] = {}
    for c in range(1, n_classes):
        name = ORGAN_NAMES.get(c, f"class_{c}")
        a = accum[c]
        result[name] = {
            "2d_dice":      float(np.nanmean(a["dice"]))      if a["dice"]      else np.nan,
            "2d_iou":       float(np.nanmean(a["iou"]))       if a["iou"]       else np.nan,
            "2d_precision": float(np.nanmean(a["precision"])) if a["precision"] else np.nan,
            "2d_recall":    float(np.nanmean(a["recall"]))    if a["recall"]    else np.nan,
            "2d_hd95":      float(np.nanmean(a["hd95"]))      if a["hd95"]      else np.nan,
        }
    return result


def compute_3d_metrics_for_volume(
    vol_stem:    str,
    pred_slices: list[np.ndarray],
    z_indices:   list[int],
    n_classes:   int = N_CLASSES,
) -> dict[str, dict[str, float]] | None:
    """
    Reconstruct a full-size 3D predicted volume from cropped 2D slices
    and compare against the NIfTI GT. Returns per-class 3D Dice, IoU,
    HD95, or None if no GT/crop metadata is available.

    Reconstruction:
      - GT is loaded as (Z, X, Y) via load_nifti's transpose(2,0,1),
        matching preprocessing.py's `data[:, :, z]` slicing (no X/Y swap).
      - Each predicted slice (saved at its CROPPED resolution) is placed
        back into its original (r1:r2, c1:c2) location on a full (X, Y)
        canvas using the crop box from the merged slice_metadata index.
        It is NOT resized to fill the whole frame.
      - If a slice's predicted crop dimensions don't match the metadata
        crop box (e.g. an unexpected resize occurred upstream), the
        slice is resized to fit the box as a fallback, with a warning
        logged once per volume.

    Both-empty classes are NaN (not 1.0).
    """
    nifti_path = find_nifti(vol_stem)
    if nifti_path is None:
        return None
    gt_vol = load_nifti(nifti_path)
    if gt_vol is None:
        return None

    D_gt, X_gt, Y_gt = gt_vol.shape  # (Z, X, Y)

    pred_vol = np.zeros_like(gt_vol)
    crop_mismatch_warned = False

    for z, pmask in zip(z_indices, pred_slices):
        if z >= D_gt:
            continue

        crop = get_crop_box(vol_stem, z)
        if crop is None:
            # No crop metadata for this slice — cannot place it correctly.
            log.warning(
                f"No crop metadata for {vol_stem}_z{z:04d}; "
                f"skipping this slice in 3D reconstruction."
            )
            continue

        r1, r2, c1, c2 = crop
        target_h, target_w = (r2 - r1), (c2 - c1)

        if pmask.shape != (target_h, target_w):
            if not crop_mismatch_warned:
                log.warning(
                    f"{vol_stem}: predicted slice shape {pmask.shape} != "
                    f"crop box size {(target_h, target_w)} at z={z}; "
                    f"resizing to fit crop box (fallback)."
                )
                crop_mismatch_warned = True
            pmask = np.array(
                Image.fromarray(pmask).resize((target_w, target_h), Image.NEAREST)
            )

        # Clamp crop box to GT volume bounds (defensive).
        r1c, r2c = max(0, r1), min(X_gt, r2)
        c1c, c2c = max(0, c1), min(Y_gt, c2)
        if r2c <= r1c or c2c <= c1c:
            continue

        ph, pw = pmask.shape
        pmask_clamped = pmask[: (r2c - r1c), : (c2c - c1c)] if (
            (r2c - r1c) != ph or (c2c - c1c) != pw
        ) else pmask

        pred_vol[z, r1c:r2c, c1c:c2c] = pmask_clamped

    result: dict[str, dict[str, float]] = {}
    for c in range(1, n_classes):
        name = ORGAN_NAMES.get(c, f"class_{c}")
        p_c  = (pred_vol == c)
        g_c  = (gt_vol   == c)
        if not p_c.any() and not g_c.any():
            result[name] = {"3d_dice": np.nan, "3d_iou": np.nan, "3d_hd95": np.nan}
        else:
            result[name] = {
                "3d_dice": dice_score(p_c, g_c),
                "3d_iou":  iou_score(p_c, g_c),
                "3d_hd95": hausdorff_95(p_c, g_c),
            }
    return result


# ──────────────────────────────────────────────────────────────────────────
#  CORE PIPELINE: per-fold
# ──────────────────────────────────────────────────────────────────────────

def process_fold(
    fold_dir:    Path,
    out_fold:    Path,
    method_name: str,
    fn:          callable,
    skip_3d:     bool = False,
) -> list[dict]:
    mask_files = sorted(fold_dir.glob("*.png"))
    if not mask_files:
        log.warning(f"No PNG files in {fold_dir}")
        return []

    log.info(f"  {len(mask_files)} slices in {fold_dir.name}")

    # ── Step 1: per-slice postprocessing ──────────────────────────────────
    processed: dict[str, np.ndarray] = {}
    for mpath in tqdm(mask_files, desc=f"  Postprocess {fold_dir.name}", leave=False, unit="sl"):
        processed[mpath.stem] = fn(load_mask(mpath))

    # ── Step 2: volume-level slice consistency ─────────────────────────────
    volumes = _group_by_volume(list(processed.keys()))

    if method_name in NEEDS_SLICE_CONSISTENCY:
        for vol_stem, entries in tqdm(volumes.items(), desc="  SliceConsist", leave=False):
            ordered_stems = [e[1] for e in entries]
            smoothed      = slice_consistency_filter([processed[s] for s in ordered_stems])
            for s, m in zip(ordered_stems, smoothed):
                processed[s] = m

    # ── Step 3: save postprocessed masks ──────────────────────────────────
    for stem, mask in processed.items():
        save_mask(mask, out_fold / f"{stem}.png")

    # ── Step 4: per-volume metrics ─────────────────────────────────────────
    rows: list[dict] = []

    for vol_stem, entries in tqdm(volumes.items(), desc="  Metrics", leave=False):
        z_indices     = [e[0] for e in entries]
        ordered_stems = [e[1] for e in entries]
        pred_slices   = [processed[s] for s in ordered_stems]

        sc_score   = slice_consistency_score(pred_slices)
        metrics_2d = compute_2d_metrics_for_volume(pred_slices, ordered_stems)
        metrics_3d = (
            None if skip_3d
            else compute_3d_metrics_for_volume(vol_stem, pred_slices, z_indices)
        )

        for c in range(1, N_CLASSES):
            name  = ORGAN_NAMES.get(c, f"class_{c}")
            m2d   = metrics_2d.get(name, {})
            m3d   = (metrics_3d or {}).get(name, {})

            def _fmt(v):
                if v is None or (isinstance(v, float) and np.isnan(v)):
                    return ""
                return round(float(v), 6)

            rows.append({
                "volume":                   vol_stem,
                "organ":                    name,
                "organ_id":                 c,
                "n_slices":                 len(entries),
                "slice_consistency_score":  _fmt(sc_score),
                "2d_dice":                  _fmt(m2d.get("2d_dice")),
                "2d_iou":                   _fmt(m2d.get("2d_iou")),
                "2d_precision":             _fmt(m2d.get("2d_precision")),
                "2d_recall":                _fmt(m2d.get("2d_recall")),
                "2d_hd95":                  _fmt(m2d.get("2d_hd95")),
                "3d_dice":                  _fmt(m3d.get("3d_dice"))  if m3d else "",
                "3d_iou":                   _fmt(m3d.get("3d_iou"))   if m3d else "",
                "3d_hd95":                  _fmt(m3d.get("3d_hd95"))  if m3d else "",
            })

    return rows


# ──────────────────────────────────────────────────────────────────────────
#  TOP-LEVEL PIPELINE
# ──────────────────────────────────────────────────────────────────────────

def run_pipeline(method_name: str, target_model: str | None = None,
                 skip_3d: bool = False):
    fn = METHODS[method_name]

    if not BASE_MASKS.exists():
        log.error(f"BASE_MASKS not found: {BASE_MASKS}")
        return

    model_dirs = [d for d in sorted(BASE_MASKS.iterdir()) if d.is_dir()]
    if not model_dirs:
        log.error(f"No model directories under {BASE_MASKS}")
        return

    all_rows:  list[dict] = []
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    for model_dir in model_dirs:
        model_name = model_dir.name
        if target_model and model_name != target_model:
            continue

        log.info(f"\n{'='*60}")
        log.info(f"Model: {model_name}")

        fold_dirs = sorted(model_dir.glob("fold_*"))
        if not fold_dirs:
            # No fold subdirs → treat model_dir itself as a single fold
            fold_dirs = [model_dir]
            log.info("  (no fold subdirs – treating as single fold)")

        for fold_dir in fold_dirs:
            fold_name = fold_dir.name if fold_dir != model_dir else "fold_1"
            log.info(f"  Fold: {fold_name}")

            out_fold  = RESULTS / "postprocessed" / model_name / fold_name
            fold_rows = process_fold(fold_dir, out_fold, method_name, fn, skip_3d)

            for row in fold_rows:
                row["model"]  = model_name
                row["fold"]   = fold_name
                row["method"] = method_name
            all_rows.extend(fold_rows)

    if not all_rows:
        log.warning("No metrics computed – check your directory paths.")
        return

    # ── Write CSV ──────────────────────────────────────────────────────────
    csv_path = RESULTS / f"metrics_{method_name}_{timestamp}.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    FIELDNAMES = [
        "model", "fold", "method", "volume", "organ", "organ_id", "n_slices",
        "slice_consistency_score",
        "2d_dice", "2d_iou", "2d_precision", "2d_recall", "2d_hd95",
        "3d_dice", "3d_iou", "3d_hd95",
    ]

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(all_rows)

    log.info(f"\nCSV saved → {csv_path}")
    _print_summary(all_rows)


def _print_summary(rows: list[dict]):
    from collections import defaultdict as dd
    grouped_2d: dict[tuple, list[float]] = dd(list)
    grouped_3d: dict[tuple, list[float]] = dd(list)
    for r in rows:
        v2 = r.get("2d_dice", "")
        if v2 != "":
            try:
                grouped_2d[(r["model"], r["fold"])].append(float(v2))
            except (ValueError, TypeError):
                pass
        v3 = r.get("3d_dice", "")
        if v3 != "":
            try:
                grouped_3d[(r["model"], r["fold"])].append(float(v3))
            except (ValueError, TypeError):
                pass

    keys = sorted(set(grouped_2d) | set(grouped_3d))
    print(f"\n{'─'*78}")
    print(f"{'Model':<32} {'Fold':<10} {'Mean 2D Dice':>14} {'Mean 3D Dice':>14}")
    print(f"{'─'*78}")
    for model, fold in keys:
        v2 = grouped_2d.get((model, fold), [])
        v3 = grouped_3d.get((model, fold), [])
        m2 = np.nanmean(v2) if v2 else float("nan")
        m3 = np.nanmean(v3) if v3 else float("nan")
        print(f"{model:<32} {fold:<10} {m2:>14.4f} {m3:>14.4f}")
    print(f"{'─'*78}\n")


# ──────────────────────────────────────────────────────────────────────────
#  CLI
# ──────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="AMOS postprocessing + fold-wise metric evaluation"
    )
    parser.add_argument("--method",      type=str, default=None)
    parser.add_argument("--model",       type=str, default=None,
                        help="Restrict to a single model name (optional)")
    parser.add_argument("--base_masks",  type=str, default=None)
    parser.add_argument("--base_data",   type=str, default=None)
    parser.add_argument("--base_3d",     type=str, default=None)
    parser.add_argument("--results",     type=str, default=None)
    parser.add_argument("--skip_3d",     action="store_true",
                        help="Skip 3D metric computation")
    parser.add_argument("--list",        action="store_true")
    args = parser.parse_args()

    if args.list or args.method is None:
        print("\nAvailable postprocessing methods:")
        for name in METHODS:
            print(f"  {name}")
        print("\nUsage: python postprocessing.py --method <name>")
        return

    if args.method not in METHODS:
        log.error(f"Unknown method: '{args.method}'")
        return

    global BASE_MASKS, BASE_DATA, BASE_3D, RESULTS
    if args.base_masks: BASE_MASKS = Path(args.base_masks)
    if args.base_data:  BASE_DATA  = Path(args.base_data)
    if args.base_3d:    BASE_3D    = Path(args.base_3d)
    if args.results:    RESULTS    = Path(args.results)

    log.info(f"Method     : {args.method}")
    log.info(f"BASE_MASKS : {BASE_MASKS}")
    log.info(f"BASE_DATA  : {BASE_DATA}")
    log.info(f"BASE_3D    : {BASE_3D}")
    log.info(f"RESULTS    : {RESULTS}")
    log.info(f"Skip 3D    : {args.skip_3d}")

    run_pipeline(args.method, target_model=args.model, skip_3d=args.skip_3d)
    log.info("Done.")


if __name__ == "__main__":
    main()