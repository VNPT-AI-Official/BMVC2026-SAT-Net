"""Registration for the single-class polyp segmentation benchmark
(`xdecoder_data/data_polyp/`). Layout:

    data_polyp/
        train/
            image/<id>.png
            mask/<id>.png         # 8-bit grayscale, foreground = 255
        test/
            CVC-300/{images,masks}/<id>.png
            CVC-ClinicDB/{images,masks}/<id>.png
            CVC-ColonDB/{images,masks}/<id>.png
            ETIS-LaribPolypDB/{images,masks}/<id>.png
            Kvasir/{images,masks}/<id>.png

This is binary segmentation (polyp vs background), not class-conditional.
Only one fg class is registered.
"""
import io
import os
import json
import logging

from detectron2.data import DatasetCatalog, MetadataCatalog
from detectron2.utils.file_io import PathManager

logger = logging.getLogger(__name__)


def _is_image_loadable(path: str) -> bool:
    """Return True iff the image at `path` can be decoded by PIL end-to-end.

    Detectron2's `utils.read_image` uses PIL, which raises
    `OSError: image file is truncated` on certain corrupted polyp images
    (notably some in ETIS-LaribPolypDB). We test with the same library
    the mapper will use so the filter matches what the mapper would accept.

    `.load()` is the strict check — it forces full decode of pixel data.
    `Image.open()` alone is lazy and would pass corrupt files.
    """
    try:
        from PIL import Image
        with Image.open(path) as img:
            img.load()
        return True
    except Exception:
        return False


def _filter_corrupted_images(items, cache_path: str = None):
    """Drop items whose `file_name` or `mask_name` PIL cannot decode.

    If `cache_path` is provided, the (image_path, ok) verdicts are cached so
    subsequent runs only re-test files whose path changed. Set
    POLYP_SIMPLE_RECHECK=1 in the environment to force a rescan.
    """
    cache = {}
    force_recheck = os.environ.get("POLYP_SIMPLE_RECHECK", "0") == "1"
    if cache_path is not None and os.path.isfile(cache_path) and not force_recheck:
        try:
            with open(cache_path, "r") as f:
                cache = json.load(f)
        except Exception:
            cache = {}

    kept = []
    dropped = []
    new_cache = dict(cache)
    for it in items:
        paths = [it["file_name"], it["mask_name"]]
        ok = True
        for p in paths:
            v = new_cache.get(p)
            if v is None:
                v = _is_image_loadable(p)
                new_cache[p] = v
            if not v:
                ok = False
                break
        if ok:
            kept.append(it)
        else:
            dropped.append(it["file_name"])

    if cache_path is not None and new_cache != cache:
        try:
            os.makedirs(os.path.dirname(cache_path), exist_ok=True)
            with open(cache_path, "w") as f:
                json.dump(new_cache, f)
        except Exception as e:
            logger.warning(f"[polyp_simple] failed to write cache to {cache_path}: {e}")

    if dropped:
        logger.warning(
            f"[polyp_simple] dropped {len(dropped)} corrupted images "
            f"(set POLYP_SIMPLE_RECHECK=1 to force re-scan). "
            f"First few: {dropped[:5]}"
        )
    return kept


# Per-dataset metadata. Use the unified `polyp_simple_*_sem_seg` prefix so the
# pipeline can route them via simple substring matching (see datasets/build.py).
_PREDEFINED_SPLITS_POLYP_SIMPLE = {
    "polyp_simple_train_sem_seg": {
        "split": "train",
        "image_dir": "data_polyp/train/image",
        "mask_dir": "data_polyp/train/mask",
    },
    "polyp_simple_test_kvasir_sem_seg": {
        "split": "test",
        "image_dir": "data_polyp/test/Kvasir/images",
        "mask_dir": "data_polyp/test/Kvasir/masks",
    },
    "polyp_simple_test_cvc300_sem_seg": {
        "split": "test",
        "image_dir": "data_polyp/test/CVC-300/images",
        "mask_dir": "data_polyp/test/CVC-300/masks",
    },
    "polyp_simple_test_cvc_clinicdb_sem_seg": {
        "split": "test",
        "image_dir": "data_polyp/test/CVC-ClinicDB/images",
        "mask_dir": "data_polyp/test/CVC-ClinicDB/masks",
    },
    "polyp_simple_test_cvc_colondb_sem_seg": {
        "split": "test",
        "image_dir": "data_polyp/test/CVC-ColonDB/images",
        "mask_dir": "data_polyp/test/CVC-ColonDB/masks",
    },
    "polyp_simple_test_etis_sem_seg": {
        "split": "test",
        "image_dir": "data_polyp/test/ETIS-LaribPolypDB/images",
        "mask_dir": "data_polyp/test/ETIS-LaribPolypDB/masks",
    },
}

# Single fg class. Kept hex-keyed for compatibility with the existing
# GroundingEvaluatorPolyp's `_color_map` interface, even though we don't
# actually render with these colors (masks are binary).
CLASS_MAPPING = {
    "#00ff00": ("polyp", 0),
    "#000000": ("undefined", -1),
}

# Extensions to try when matching image → mask. Some splits use the same
# extension; others mix (e.g. .jpg image with .png mask).
_MASK_EXTENSIONS = [".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"]


def _find_mask(mask_dir: str, image_filename: str):
    """Return the mask path corresponding to an image filename, trying each
    extension in turn. Returns None if no match is found."""
    base = os.path.splitext(image_filename)[0]
    # Prefer the same extension first.
    same_ext = os.path.join(mask_dir, image_filename)
    if PathManager.isfile(same_ext):
        return same_ext
    for ext in _MASK_EXTENSIONS:
        candidate = os.path.join(mask_dir, base + ext)
        if PathManager.isfile(candidate):
            return candidate
    return None


def load_polyp_simple_semseg(image_dir, mask_dir, cache_path=None):
    """Build the list of dataset items: each is one image + its binary mask.
    Filters out images that PIL cannot decode (truncated / corrupted files).
    """
    if not PathManager.isdir(image_dir):
        logger.warning(f"[polyp_simple] image dir not found: {image_dir}")
        return []
    if not PathManager.isdir(mask_dir):
        logger.warning(f"[polyp_simple] mask dir not found: {mask_dir}")
        return []

    ret = []
    n_missing = 0
    image_names = sorted(os.listdir(image_dir))
    for image_name in image_names:
        # Skip non-image files (e.g. .DS_Store)
        if not image_name.lower().endswith((".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")):
            continue
        image_path = os.path.join(image_dir, image_name)
        mask_path = _find_mask(mask_dir, image_name)
        if mask_path is None:
            n_missing += 1
            continue
        ret.append({
            "file_name": image_path,
            "mask_name": mask_path,
            "class_mapping": CLASS_MAPPING,
            # `labels` is required by the balance-sampling path; for single
            # class, every image contributes class 0.
            "labels": [0],
            # `pixel_balance_labels` placeholder. We don't oversample here,
            # but downstream code may expect the key to exist.
            "pixel_balance_labels": [0],
        })
    if n_missing > 0:
        logger.warning(
            f"[polyp_simple] {n_missing} images had no matching mask in {mask_dir}"
        )

    n_before = len(ret)
    ret = _filter_corrupted_images(ret, cache_path=cache_path)
    n_after = len(ret)
    logger.info(
        f"[polyp_simple] {n_after} items from {image_dir} "
        f"({n_before - n_after} dropped as corrupted)"
    )
    return ret


def register_polyp_simple_semseg(name, root, image_dir, mask_dir, split):
    full_image_dir = os.path.join(root, image_dir)
    full_mask_dir = os.path.join(root, mask_dir)
    # Cache the per-image loadability verdicts so the scan runs once and
    # subsequent process launches reuse the result. Set
    # POLYP_SIMPLE_RECHECK=1 in the env to force a rescan (e.g. after
    # restoring corrupted files).
    cache_path = os.path.join(root, "data_polyp", ".cache", f"loadable_{name}.json")
    DatasetCatalog.register(
        name,
        lambda: load_polyp_simple_semseg(
            full_image_dir, full_mask_dir, cache_path=cache_path,
        ),
    )
    MetadataCatalog.get(name).set(
        image_dir=full_image_dir,
        mask_dir=full_mask_dir,
        split=split,
        # Reuse the polyp grounding evaluator. It will see only one fg class
        # and emit polyp_mIoU/mDice/cIoU/cDice in addition to the
        # class-agnostic mIoU/mDice/cIoU/cDice.
        evaluator_type="grounding_neopolyp",
        class_mapping=CLASS_MAPPING,
        thing_classes=["polyp"],
        stuff_classes=["polyp"],
        num_classes=1,
    )


def register_all_polyp_simple_semseg(root):
    for prefix, data in _PREDEFINED_SPLITS_POLYP_SIMPLE.items():
        full_image_dir = os.path.join(root, data["image_dir"])
        if not os.path.isdir(full_image_dir):
            logger.info(
                f"[polyp_simple] skip {prefix!r}: image dir not found at {full_image_dir}"
            )
            continue
        register_polyp_simple_semseg(
            name=prefix,
            root=root,
            image_dir=data["image_dir"],
            mask_dir=data["mask_dir"],
            split=data["split"],
        )


_root = os.getenv("DATASET", "xdecoder_data")
register_all_polyp_simple_semseg(_root)
