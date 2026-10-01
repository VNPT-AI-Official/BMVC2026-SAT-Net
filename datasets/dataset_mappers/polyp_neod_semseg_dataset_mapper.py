import copy
import logging
import numpy as np
import random
import os
import torch
import cv2
import json

from transformers import AutoTokenizer
from detectron2.data import detection_utils as utils
from detectron2.data import DatasetCatalog

from detectron2.data import transforms as T
from detectron2.structures import BitMasks, Boxes, Instances, BoxMode
from pycocotools import mask as coco_mask
from modeling.utils import configurable
from modeling.language import build_tokenizer
from utils import prompt_engineering_polyp
from ..visual_sampler.sampler import build_shape_sampler
from ..registration.register_polyp_neod_semseg import _polygon_vertices
import random

logger = logging.getLogger(__name__)


def build_transform_gen(cfg, is_train):
    cfg_input = cfg["INPUT"]
    image_size = cfg_input["IMAGE_SIZE"]
    min_scale = cfg_input["MIN_SCALE"]
    max_scale = cfg_input["MAX_SCALE"]

    augmentation = []
    if is_train:
        if cfg_input["RANDOM_FLIP"] != "none" and cfg_input["RANDOM_FLIP"] is not None:
            if isinstance(cfg_input["RANDOM_FLIP"], str):
                augmentation.append(
                    T.RandomFlip(
                        horizontal=cfg_input["RANDOM_FLIP"] == "horizontal",
                        vertical=cfg_input["RANDOM_FLIP"] == "vertical",
                    )
                )
            elif isinstance(cfg_input["RANDOM_FLIP"], list):
                for flip in cfg_input["RANDOM_FLIP"]:
                    augmentation.append(
                        T.RandomFlip(
                            horizontal=flip == "horizontal",
                            vertical=flip == "vertical",
                        )
                    )
        augmentation.extend(
            [
                T.ResizeScale(
                    min_scale=min_scale,
                    max_scale=max_scale,
                    target_height=image_size,
                    target_width=image_size,
                ),
                T.FixedSizeCrop(crop_size=(image_size, image_size)),
            ]
        )
    else:
        augmentation.extend(
            [
                T.ResizeShortestEdge(
                    cfg_input["MIN_SIZE_TEST"],
                    max_size=cfg_input["MAX_SIZE_TEST"],
                ),
            ]
        )
    return augmentation


class PhotometricAugmentor:
    """Mask-safe photometric augmentation.

    Touches only the image (RGB uint8, HxWx3). Masks/geometry are unchanged,
    so this can never reduce the number of foreground instances. Each
    op fires independently with the per-op probability or strength below.
    """

    def __init__(
        self,
        brightness: float = 0.3,
        contrast: float = 0.3,
        saturation: float = 0.3,
        hue: float = 0.05,
        gamma: float = 0.2,
        blur_prob: float = 0.2,
        blur_kernel: int = 5,
        noise_prob: float = 0.2,
        noise_std: float = 8.0,
        p: float = 0.8,
    ):
        self.brightness = brightness
        self.contrast = contrast
        self.saturation = saturation
        self.hue = hue
        self.gamma = gamma
        self.blur_prob = blur_prob
        self.blur_kernel = blur_kernel if blur_kernel % 2 == 1 else blur_kernel + 1
        self.noise_prob = noise_prob
        self.noise_std = noise_std
        self.p = p

    def __call__(self, image: np.ndarray) -> np.ndarray:
        if random.random() > self.p:
            return image
        in_dtype = image.dtype
        img = image.astype(np.float32)
        if self.brightness > 0:
            img *= 1.0 + random.uniform(-self.brightness, self.brightness)
        if self.contrast > 0:
            mean = img.mean(axis=(0, 1), keepdims=True)
            img = (img - mean) * (
                1.0 + random.uniform(-self.contrast, self.contrast)
            ) + mean
        if self.gamma > 0:
            g = 1.0 + random.uniform(-self.gamma, self.gamma)
            img = np.clip(img, 0, 255)
            img = (np.power(img / 255.0, g) * 255.0)
        if self.saturation > 0 or self.hue > 0:
            img_u8 = np.clip(img, 0, 255).astype(np.uint8)
            hsv = cv2.cvtColor(img_u8, cv2.COLOR_RGB2HSV).astype(np.float32)
            if self.hue > 0:
                hsv[..., 0] = (
                    hsv[..., 0] + random.uniform(-self.hue, self.hue) * 180.0
                ) % 180.0
            if self.saturation > 0:
                hsv[..., 1] *= 1.0 + random.uniform(-self.saturation, self.saturation)
                hsv[..., 1] = np.clip(hsv[..., 1], 0, 255)
            img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB).astype(
                np.float32
            )
        if self.blur_prob > 0 and random.random() < self.blur_prob:
            img_u8 = np.clip(img, 0, 255).astype(np.uint8)
            img = cv2.GaussianBlur(
                img_u8, (self.blur_kernel, self.blur_kernel), 0
            ).astype(np.float32)
        if self.noise_prob > 0 and random.random() < self.noise_prob:
            img = img + np.random.randn(*img.shape).astype(np.float32) * self.noise_std
        return np.clip(img, 0, 255).astype(in_dtype)


def build_photometric_aug(cfg, is_train):
    if not is_train:
        return None
    pcfg = cfg.get("INPUT", {}).get("PHOTOMETRIC_AUG", {}) or {}
    if not pcfg.get("ENABLED", False):
        return None
    return PhotometricAugmentor(
        brightness=pcfg.get("BRIGHTNESS", 0.3),
        contrast=pcfg.get("CONTRAST", 0.3),
        saturation=pcfg.get("SATURATION", 0.3),
        hue=pcfg.get("HUE", 0.05),
        gamma=pcfg.get("GAMMA", 0.2),
        blur_prob=pcfg.get("BLUR_PROB", 0.2),
        blur_kernel=pcfg.get("BLUR_KERNEL", 5),
        noise_prob=pcfg.get("NOISE_PROB", 0.2),
        noise_std=pcfg.get("NOISE_STD", 8.0),
        p=pcfg.get("P", 0.8),
    )


class CrossClassCutPaste:
    """Cross-class copy-paste augmentation for polyp semseg.

    For each call, with probability `p`, pull 1..MAX_PASTE polygons from other
    training images, randomly rescale, and paste onto the (already-geometrically-
    augmented) target image. Each paste contributes a *new instance*: its mask
    + class are appended to the target's GT lists. The augmentation never
    removes existing instances, so it cannot create no-object items.

    Targets the size→class shortcut: by randomly rescaling pasted polygons, the
    same benign polyp can appear at "malignant-typical" sizes (and vice versa),
    forcing the model to use visual content rather than apparent size to
    classify.
    """

    def __init__(
        self,
        source_pool,
        *,
        p: float = 0.5,
        max_paste: int = 2,
        scale_range=(0.5, 2.0),
        feather_kernel: int = 5,
        max_placement_tries: int = 10,
        source_classes=None,
        avoid_overlap: bool = True,
        min_patch_size: int = 8,
        max_patch_frac: float = 0.5,
        cross_class_only: bool = True,
        color_harmonize: str = "lab",
    ):
        self.source_pool = source_pool
        self.p = p
        self.max_paste = max(1, max_paste)
        self.scale_range = tuple(scale_range)
        self.feather_kernel = (
            feather_kernel if feather_kernel % 2 == 1 else feather_kernel + 1
        )
        self.max_placement_tries = max_placement_tries
        self.source_classes = set(source_classes) if source_classes else None
        self.avoid_overlap = avoid_overlap
        self.min_patch_size = min_patch_size
        self.max_patch_frac = max_patch_frac
        self.cross_class_only = cross_class_only
        ch = (color_harmonize or "none").lower()
        if ch not in ("none", "lab", "lab_l", "rgb"):
            logger.warning(
                "CrossClassCutPaste: unknown COLOR_HARMONIZE=%r, falling back to 'none'", ch
            )
            ch = "none"
        self.color_harmonize = ch
        self._all_classes_cache = None

    def _all_classes(self):
        """Set of all foreground class ids visible in the source pool's
        class_mapping. Cached after first call."""
        if self._all_classes_cache is not None:
            return self._all_classes_cache
        ids = set()
        for it in self.source_pool[:32]:  # any one is enough; sample for safety
            for (_, cid) in (it.get("class_mapping", {}) or {}).values():
                if cid is not None and cid >= 0:
                    ids.add(cid)
        self._all_classes_cache = ids
        return ids

    def _color_harmonize_patch(self, target_image, patch_img, patch_fg, valid_mask):
        """Reinhard mean+std color transfer: shift the patch's color statistics
        (computed over its fg pixels) to match the target image's statistics
        (computed over its non-padded pixels).

        target_image: HxWx3 uint8 RGB (the post-geometric target).
        patch_img:    HpxWpx3 uint8 RGB (already scaled to placement size).
        patch_fg:     HpxWp bool — fg pixels of the patch.
        valid_mask:   HxW uint8/bool — valid (non-padded) pixels of target.
        Returns a new uint8 RGB patch image of the same shape.
        """
        mode = self.color_harmonize
        if mode == "none" or not patch_fg.any():
            return patch_img

        if valid_mask is not None:
            v = np.asarray(valid_mask)
            if v.ndim == 3:
                v = v[..., 0]
            ref_mask = v > 0
        else:
            ref_mask = np.ones(target_image.shape[:2], dtype=bool)
        if not ref_mask.any():
            return patch_img

        if mode in ("lab", "lab_l"):
            t = cv2.cvtColor(target_image, cv2.COLOR_RGB2LAB).astype(np.float32)
            p = cv2.cvtColor(patch_img, cv2.COLOR_RGB2LAB).astype(np.float32)
            channels = (0,) if mode == "lab_l" else (0, 1, 2)
            transform_back = lambda arr: cv2.cvtColor(
                np.clip(arr, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB
            )
        else:  # "rgb"
            t = target_image.astype(np.float32)
            p = patch_img.astype(np.float32)
            channels = (0, 1, 2)
            transform_back = lambda arr: np.clip(arr, 0, 255).astype(np.uint8)

        for c in channels:
            t_vals = t[..., c][ref_mask]
            p_vals = p[..., c][patch_fg]
            if t_vals.size == 0 or p_vals.size == 0:
                continue
            t_mu = float(t_vals.mean())
            t_std = float(t_vals.std()) + 1e-6
            p_mu = float(p_vals.mean())
            p_std = float(p_vals.std()) + 1e-6
            p[..., c] = (p[..., c] - p_mu) / p_std * t_std + t_mu

        return transform_back(p)

    @staticmethod
    def _valid_bounds(valid_mask, default_shape):
        """Return (y0, y1, x0, x1) bounding box of the non-padded region, or
        None if there's no valid area at all."""
        H, W = default_shape
        if valid_mask is None:
            return (0, H, 0, W)
        v = np.asarray(valid_mask)
        if v.ndim == 3:
            v = v[..., 0]
        ys, xs = np.where(v > 0)
        if ys.size == 0:
            return None
        return (int(ys.min()), int(ys.max()) + 1,
                int(xs.min()), int(xs.max()) + 1)

    def __call__(self, image, masks, classes, class_names, valid_mask=None):
        """image: HxWx3 uint8 (modified in-place is fine, we copy).
        masks: list of HxW bool/np.uint8 ndarrays.
        classes: list[int]. class_names: list[str].
        valid_mask: optional HxW uint8 marker of non-padded pixels — if given,
            pastes are restricted to land entirely on valid pixels (no pasting
            onto FixedSizeCrop's gray padding).
        Returns (image, masks, classes, class_names) with pastes appended."""
        if not self.source_pool or random.random() > self.p:
            return image, masks, classes, class_names

        # Decide which source classes are allowed for this target image.
        # Cross-class-only mode: forbid pasting any class the target already
        # contains. Combined with the configured `source_classes` filter, this
        # gives the targeted "size-shortcut breaker" behavior.
        allowed = self.source_classes if self.source_classes else self._all_classes()
        if self.cross_class_only:
            allowed = allowed - set(int(c) for c in classes)
        if not allowed:
            return image, masks, classes, class_names

        bounds = self._valid_bounds(valid_mask, image.shape[:2])
        if bounds is None:
            return image, masks, classes, class_names

        image = np.ascontiguousarray(image.copy())
        masks = [np.ascontiguousarray(np.asarray(m).copy()) for m in masks]
        classes = list(classes)
        class_names = list(class_names)

        n_paste = random.randint(1, self.max_paste)
        for _ in range(n_paste):
            sample = self._sample_patch(allowed)
            if sample is None:
                continue
            patch_img, patch_mask, cid, cname = sample
            full_mask = self._place_patch(
                image, masks, patch_img, patch_mask,
                valid_bounds=bounds, valid_mask=valid_mask,
            )
            if full_mask is None:
                continue
            masks.append(full_mask)
            classes.append(cid)
            class_names.append(cname)
        return image, masks, classes, class_names

    def _sample_patch(self, allowed_classes=None):
        """Pick a random source item + valid polygon. Returns
        (patch_img HcxWcx3, patch_mask HcxWc uint8, class_id, class_name)
        cropped tight to the polygon's bbox, or None on failure."""
        for _ in range(8):
            src = random.choice(self.source_pool)
            meta_path = src.get("metadata_path")
            if not meta_path or not os.path.isfile(meta_path):
                continue
            try:
                with open(meta_path, "r", encoding="utf-8") as f:
                    meta = json.load(f)
            except Exception:
                continue
            regions = meta.get("region_list", []) or meta.get("polypRegions", [])
            class_mapping = src.get("class_mapping", {})
            # Convert RGB-key class_mapping to hex-key if needed (the loader
            # stores hex keys, but be defensive).
            valid = []
            for r in regions:
                color = r.get("label", {}).get("color", None)
                cname, cid = class_mapping.get(color, (None, None))
                if cid is None or cid < 0:
                    continue
                if allowed_classes is not None and cid not in allowed_classes:
                    continue
                verts = _polygon_vertices(r)
                if not verts:
                    continue
                valid.append((cname, cid, verts))
            if not valid:
                continue
            cname, cid, verts = random.choice(valid)

            try:
                src_img = utils.read_image(src["file_name"], format="RGB")
            except Exception:
                continue
            src_h, src_w = src_img.shape[:2]
            points = np.array(
                [[int(pt.get("x", 0) * src_w), int(pt.get("y", 0) * src_h)] for pt in verts],
                dtype=np.int32,
            )
            poly_mask = np.zeros((src_h, src_w), dtype=np.uint8)
            cv2.fillPoly(poly_mask, [points], 255)
            ys, xs = np.where(poly_mask > 0)
            if ys.size == 0:
                continue
            y0, y1 = int(ys.min()), int(ys.max()) + 1
            x0, x1 = int(xs.min()), int(xs.max()) + 1
            crop_img = np.ascontiguousarray(src_img[y0:y1, x0:x1])
            crop_mask = np.ascontiguousarray(poly_mask[y0:y1, x0:x1])
            return crop_img, crop_mask, cid, cname
        return None

    def _place_patch(self, image, masks, patch_img, patch_mask,
                     valid_bounds=None, valid_mask=None):
        """Resize patch by a random factor, find a valid placement, alpha-blend
        into image. Returns the placed full-image bool mask, or None on failure.

        Placement is sampled inside `valid_bounds` (the bbox of non-padded
        pixels in the target image) and further checked against `valid_mask`
        so the patch's foreground never lands on FixedSizeCrop's padding."""
        H, W = image.shape[:2]
        if valid_bounds is None:
            v_y0, v_y1, v_x0, v_x1 = 0, H, 0, W
        else:
            v_y0, v_y1, v_x0, v_x1 = valid_bounds
        valid_h = v_y1 - v_y0
        valid_w = v_x1 - v_x0

        s = random.uniform(*self.scale_range)
        new_h = max(1, int(round(patch_img.shape[0] * s)))
        new_w = max(1, int(round(patch_img.shape[1] * s)))
        if new_h < self.min_patch_size or new_w < self.min_patch_size:
            return None
        # Size caps now refer to the valid region, not the full padded canvas
        if new_h > self.max_patch_frac * valid_h or new_w > self.max_patch_frac * valid_w:
            return None
        if new_h >= valid_h or new_w >= valid_w:
            return None
        pi = cv2.resize(patch_img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        pm = cv2.resize(patch_mask, (new_w, new_h), interpolation=cv2.INTER_NEAREST)

        # Statistical color transfer: harmonize the patch's tone to the target
        # image's, so the polyp doesn't carry the source frame's WB/exposure.
        # Done once before the placement loop since it's identical regardless
        # of where in the target we land.
        pi = self._color_harmonize_patch(image, pi, pm > 0, valid_mask)

        for _ in range(self.max_placement_tries):
            py = random.randint(v_y0, v_y1 - new_h)
            px = random.randint(v_x0, v_x1 - new_w)
            # Defence-in-depth: confirm fg pixels land on non-padded image
            # (covers any case where valid region isn't a perfect rectangle).
            if valid_mask is not None:
                v_roi = np.asarray(
                    valid_mask[py : py + new_h, px : px + new_w]
                )
                if v_roi.ndim == 3:
                    v_roi = v_roi[..., 0]
                if not (v_roi[pm > 0] > 0).all():
                    continue
            if self.avoid_overlap and masks:
                region_fg = np.zeros((new_h, new_w), dtype=bool)
                for m in masks:
                    region_fg |= np.asarray(
                        m[py : py + new_h, px : px + new_w], dtype=bool
                    )
                if region_fg[pm > 0].any():
                    continue
            alpha = pm.astype(np.float32) / 255.0
            if self.feather_kernel > 1:
                alpha = cv2.GaussianBlur(
                    alpha, (self.feather_kernel, self.feather_kernel), 0
                )
            alpha3 = alpha[..., None]
            roi = image[py : py + new_h, px : px + new_w].astype(np.float32)
            blended = roi * (1.0 - alpha3) + pi.astype(np.float32) * alpha3
            image[py : py + new_h, px : px + new_w] = np.clip(
                blended, 0, 255
            ).astype(image.dtype)
            full_mask = np.zeros((H, W), dtype=bool)
            full_mask[py : py + new_h, px : px + new_w] = pm > 127
            return full_mask
        return None


def build_cross_class_cutpaste(cfg, is_train):
    if not is_train:
        return None
    block = cfg.get("INPUT", {}).get("CROSS_CLASS_CUTPASTE", {}) or {}
    if not block.get("ENABLED", False):
        return None
    train_names = cfg.get("DATASETS", {}).get("TRAIN", [])
    if isinstance(train_names, str):
        train_names = [train_names]
    if not train_names:
        logger.warning(
            "CROSS_CLASS_CUTPASTE enabled but DATASETS.TRAIN is empty; disabling."
        )
        return None
    source_pool = []
    for name in train_names:
        try:
            items = DatasetCatalog.get(name)
        except Exception as e:
            logger.warning(
                "CROSS_CLASS_CUTPASTE: failed to fetch dataset %s for source pool: %s",
                name, e,
            )
            continue
        for item in items:
            if "metadata_path" in item and "file_name" in item:
                source_pool.append(item)
    if not source_pool:
        logger.warning(
            "CROSS_CLASS_CUTPASTE: no source items (need items with "
            "metadata_path + file_name); disabling."
        )
        return None
    
    return CrossClassCutPaste(
        source_pool=source_pool,
        p=block.get("P", 0.5),
        max_paste=block.get("MAX_PASTE", 2),
        scale_range=block.get("SCALE_RANGE", [0.5, 2.0]),
        feather_kernel=block.get("FEATHER_KERNEL", 5),
        max_placement_tries=block.get("MAX_PLACEMENT_TRIES", 10),
        source_classes=block.get("CLASSES", None),
        avoid_overlap=block.get("AVOID_OVERLAP", True),
        min_patch_size=block.get("MIN_PATCH_SIZE", 8),
        max_patch_frac=block.get("MAX_PATCH_FRAC", 0.5),
        cross_class_only=block.get("CROSS_CLASS_ONLY", True),
        color_harmonize=block.get("COLOR_HARMONIZE", "lab"),
    )


def hex_to_rgb(hex_color: str):
    hex_color = hex_color.lstrip("#")  # remove '#' if present
    if len(hex_color) != 6:
        raise ValueError("Hex color must be 6 characters long")

    r = int(hex_color[0:2], 16)
    g = int(hex_color[2:4], 16)
    b = int(hex_color[4:6], 16)

    return (r, g, b)


class NeoPolypSemsegDatasetMapper:

    @configurable
    def __init__(
        self,
        is_train=True,
        *,
        tfm_gens,
        fallback_tfm_gens,
        max_aug_retries,
        image_format,
        grounding,
        max_grounding_num,
        shape_sampler,
        max_token_num,
        tokenizer,
        label_source,
        photometric_aug=None,
        cross_class_cutpaste=None,
    ):
        self.is_train = is_train
        self.tfm_gens = tfm_gens
        self.fallback_tfm_gens = fallback_tfm_gens
        self.max_aug_retries = max_aug_retries
        self.grounding = grounding
        self.max_grounding_num = max_grounding_num
        self.photometric_aug = photometric_aug
        self.cross_class_cutpaste = cross_class_cutpaste

        logging.getLogger(__name__).info(
            "[NeoPolypDatasetMapper] Full TransformGens used in training: {}".format(
                str(self.tfm_gens)
            )
        )
        self.img_format = image_format
        self.shape_sampler = shape_sampler
        self.max_token_num = max_token_num
        self.tokenizer = tokenizer
        self.label_source = label_source

        # Diagnostics: count how many json_label calls fall through to the
        # fake-empty-instance fallback (useful for confirming whether the
        # phantom-class-0 GT is contributing to slow convergence).
        self._json_call_count = 0
        self._json_empty_mask_count = 0

        print("Building NeoPolypSemsegDatasetMapper with configurations:")
        print(f"is_train: {is_train}")
        print(f"grounding: {grounding}")
        print(f"max_grounding_num: {max_grounding_num}")
        print(f"shape_sampler: {shape_sampler}")
        print(f"max_token_num: {max_token_num}")
        print(f"tokenizer: {tokenizer}")
        print(f"label_source: {label_source}")
        print(f"max_aug_retries: {max_aug_retries}")
        print(f"photometric_aug: {photometric_aug}")
        print(f"cross_class_cutpaste: {cross_class_cutpaste}")
        # exit()

    @classmethod
    def from_config(cls, cfg, is_train=True):
        tfm_gens = build_transform_gen(cfg, is_train)
        # Deterministic fallback used only when the random training pipeline crops
        # every mask out — a plain square resize so the polygon always survives.
        fallback_tfm_gens = None
        if is_train:
            image_size = cfg["INPUT"]["IMAGE_SIZE"]
            fallback_tfm_gens = [T.Resize((image_size, image_size))]
        shape_sampler = build_shape_sampler(cfg)
        lang_model = cfg["MODEL"]["TEXT"]["NAME"]
        max_token_num = cfg["MODEL"]["TEXT"]["CONTEXT_LENGTH"]
        label_source = cfg["DATASETS"].get("LABEL_SOURCE", "image")
        assert label_source in [
            "image",
            "json",
        ], f"{cls.__class__.__name__} expects LABEL_SOURCE to be 'image' or 'json', but got {label_source}"
        if "llama" in lang_model:
            tokenizer = AutoTokenizer.from_pretrained(lang_model, padding_side="right")
            tokenizer.pad_token = tokenizer.eos_token
        else:
            tokenizer = build_tokenizer(cfg["MODEL"]["TEXT"])
        ret = {
            "is_train": is_train,
            "grounding": cfg["MODEL"]["DECODER"]["GROUNDING"]["ENABLED"],
            "max_grounding_num": cfg["MODEL"]["DECODER"]["GROUNDING"]["MAX_LEN"],
            "tfm_gens": tfm_gens,
            "fallback_tfm_gens": fallback_tfm_gens,
            "max_aug_retries": cfg["INPUT"].get("MAX_AUG_RETRIES", 10),
            "image_format": cfg["INPUT"]["FORMAT"],
            "shape_sampler": shape_sampler,
            "max_token_num": max_token_num,
            "tokenizer": tokenizer,
            "label_source": label_source,
            "photometric_aug": build_photometric_aug(cfg, is_train),
            "cross_class_cutpaste": build_cross_class_cutpaste(cfg, is_train),
        }
        return ret

    def _valid_pixels_mask(self, tfms, in_h, in_w):
        """Return a HxW uint8 mask of pixels that came from the source image
        (vs padding inserted by FixedSizeCrop). 1 = valid image pixel,
        0 = padded region. Built by running a ones-mask through the same
        transforms — `seg_pad_value` defaults to 0 in detectron2, so
        padded areas end up zero."""
        return tfms.apply_segmentation(np.ones((in_h, in_w), dtype=np.uint8))

    def _augment_with_mask_survival(self, image, build_masks_fn, has_annotations):
        """Apply self.tfm_gens, retrying if the augmentation crops every mask out.

        On the final retry failure, falls back to self.fallback_tfm_gens (a plain
        square resize) so at least one mask is guaranteed to survive whenever the
        source image actually had annotations.

        build_masks_fn(transforms) -> (masks, classes, class_names)

        Returns (img, tfms, build_masks_fn(tfms), valid_mask) where valid_mask
        is the HxW uint8 marker of non-padded pixels in the output image space.
        """
        in_h, in_w = image.shape[:2]
        if not self.is_train or not has_annotations or self.fallback_tfm_gens is None:
            img, tfms = T.apply_transform_gens(self.tfm_gens, image)
            return img, tfms, build_masks_fn(tfms), self._valid_pixels_mask(tfms, in_h, in_w)
        for _ in range(self.max_aug_retries):
            img, tfms = T.apply_transform_gens(self.tfm_gens, np.copy(image))
            result = build_masks_fn(tfms)
            if len(result[0]) > 0:
                return img, tfms, result, self._valid_pixels_mask(tfms, in_h, in_w)
        img, tfms = T.apply_transform_gens(self.fallback_tfm_gens, np.copy(image))
        return img, tfms, build_masks_fn(tfms), self._valid_pixels_mask(tfms, in_h, in_w)

    def __call__(self, dataset_dict):
        if self.label_source == "image":
            return self._call_image_label(dataset_dict)
        elif self.label_source == "json":
            return self._call_json_label(dataset_dict)
        else:
            raise ValueError(f"Unknown label source: {self.label_source}")

    def _call_image_label(self, dataset_dict):

        # dataset dict:
        # {
        #     "file_name": image_path,
        #     "label_name": label_name,
        #     "class_mapping": class_mapping, {"#ff0000": "Neoplastic", "#00ff00": "Non-neoplastic", "#ffff00": "Undefined"}
        # }
        dataset_dict = copy.deepcopy(dataset_dict)
        image = utils.read_image(
            dataset_dict["file_name"], format=self.img_format
        )  # RGB
        im_w, im_h = image.shape[1], image.shape[0]
        utils.check_image_size(
            dataset_dict, image
        )  # asssign 'width', and 'height' to dataset_dict

        class_mapping_hex = dataset_dict["class_mapping"]
        class_mapping_rgb = {hex_to_rgb(k): v for k, v in class_mapping_hex.items()}

        semseg_gt_full = utils.read_image(dataset_dict["label_name"], format="RGB")

        # Detect whether the source image has any annotated (non-undefined) class
        # at all — if not, retrying the augmentation can't help.
        has_annotations = any(
            class_name != "undefined"
            and np.any(np.all(semseg_gt_full == class_color, axis=-1))
            for class_color, (class_name, _) in class_mapping_rgb.items()
        )

        def build_masks(tfms):
            semseg_gt = tfms.apply_segmentation(semseg_gt_full)
            out_masks, out_classes, out_names = [], [], []
            for class_color, (class_name, class_id) in class_mapping_rgb.items():
                if class_name == "undefined":
                    continue
                m = np.all(semseg_gt == class_color, axis=-1)
                if np.sum(m) > 0:
                    out_masks.append(m)
                    out_classes.append(class_id)
                    out_names.append(class_name)
            return out_masks, out_classes, out_names

        image, transforms, (masks, classes, class_names), valid_mask = self._augment_with_mask_survival(
            image, build_masks, has_annotations=has_annotations,
        )
        if self.cross_class_cutpaste is not None:
            image, masks, classes, class_names = self.cross_class_cutpaste(
                image, list(masks), list(classes), list(class_names),
                valid_mask=valid_mask,
            )
        if self.photometric_aug is not None:
            image = self.photometric_aug(image)
        image_shape = image.shape[:2]

        dataset_dict["image"] = torch.as_tensor(
            np.ascontiguousarray(image.transpose(2, 0, 1))
        )

        instances = Instances(image_shape)

        is_things = [True for _ in classes]
        classes = np.array(classes)
        is_things = np.array(is_things)
        instances.gt_classes = torch.tensor(classes, dtype=torch.int64)
        instances.is_things = torch.tensor(is_things, dtype=torch.int64)

        if len(masks) == 0:  # does not contain any objects
            masks = BitMasks(torch.zeros((0, image_shape[0], image_shape[1])))
            instances.gt_masks = masks
            instances.gt_raw_masks = copy.deepcopy(masks)
            instances.gt_boxes = Boxes(torch.zeros((0, 4)))

        else:
            masks = BitMasks(
                torch.stack(
                    [torch.from_numpy(np.ascontiguousarray(x.copy())) for x in masks]
                )
            )
            instances.gt_masks = masks
            instances.gt_raw_masks = copy.deepcopy(masks)
            instances.gt_boxes = masks.get_bounding_boxes()

        dataset_dict["instances"] = instances
        spatial_query_utils = self.shape_sampler(instances)  # bug here
        rand_shape = spatial_query_utils["rand_shape"]
        if rand_shape.shape[-1] == 3:
            print("Buggy image: ", dataset_dict["file_name"])
            print("shape type: ", spatial_query_utils["types"])
            print(
                "gt shape masks: ",
                spatial_query_utils["gt_masks"].shape,
                torch.unique(spatial_query_utils["gt_masks"]),
            )
            print("shape indices: ", spatial_query_utils.get("indices"))
            image_bug = image[:, :, ::-1]  # revert to BGR
            cv2.imwrite(
                f"buggy_image_{dataset_dict['file_name'].split('/')[-1]}", image_bug
            )

        dataset_dict["spatial_query"] = spatial_query_utils

        if self.grounding:
            masks_grd = instances.gt_masks.tensor
            grounding_len = random.randint(1, self.max_grounding_num - 1)
            mode = "class"
            unify_class = (
                random.random() < 0.25 and self.is_train
            )  # only available in train mode
            unify_class = False
            if len(masks_grd) == 0:
                masks_grd = torch.tensor([])
                texts_grd = ["none"]
                hash_grd = np.array([hash(txt) for txt in texts_grd])
            elif not unify_class:
                texts_grd = np.array(class_names)
                hash_grd = np.array([hash(txt) for txt in texts_grd])
                unique_hash_grd = np.unique(hash_grd)
                np.random.shuffle(unique_hash_grd)
                max_len = min(grounding_len, len(unique_hash_grd))
                indices = np.random.permutation(max_len)
                selected_unique_hash_grd = unique_hash_grd[indices]
                selected_mask = np.in1d(hash_grd, selected_unique_hash_grd)
                texts_grd = texts_grd[selected_mask]
                hash_grd = hash_grd[
                    selected_mask
                ]  # hash the class name for later unification
                masks_grd = masks_grd[selected_mask]
                texts_grd = [
                    prompt_engineering_polyp(
                        text,
                        topk=100000,
                        suffix=".",
                        is_eval=not self.is_train,
                    )
                    for text in texts_grd
                ]
            else:
                hash_grd = np.array([hash('')])
                dtype = masks_grd.dtype
                masks_grd = torch.any(masks_grd, dim=0, keepdim=True).to(dtype)
                texts_grd = [
                    prompt_engineering_polyp(
                        "",
                        topk=100000,
                        suffix=".",
                        is_eval=not self.is_train,
                    )
                ]

            groundings = {
                "masks": masks_grd,
                "texts": texts_grd,
                "classes": classes,
                "mode": mode,
                "hash": hash_grd,
                "is_polyp": True,
            }

            dataset_dict["groundings"] = groundings

        return dataset_dict

    def _call_json_label(self, dataset_dict):
        dataset_dict = copy.deepcopy(dataset_dict)
        image = utils.read_image(dataset_dict["file_name"], format=self.img_format)
        im_w, im_h = image.shape[1], image.shape[0]
        utils.check_image_size(dataset_dict, image)

        class_mapping_hex = dataset_dict['class_mapping']
        json_label_path = dataset_dict['metadata_path']
        json_label = json.load(open(json_label_path, 'r', encoding='utf-8'))
        region_list = json_label.get('region_list', []) or json_label.get('polypRegions', [])

        # Pre-rasterise each valid region in original image space so the retry
        # loop below can re-test them against fresh transforms cheaply.
        pre_regions = []  # list of (mask_rgb_uint8, class_id, class_name)
        for region in region_list:
            coordinates = region.get('border', {}).get('vertices', []) or region.get('region', {}).get('vertices', [])
            label = region.get('label', {}).get('color', None)
            if not (coordinates and label):
                continue
            class_name, class_id = class_mapping_hex.get(label, ("undefined", -1))
            if class_id == -1:  # skip undefined class
                continue
            mask_full = np.zeros((im_h, im_w, 3), dtype=np.uint8)
            points = np.array(
                [[int(pt['x'] * im_w), int(pt['y'] * im_h)] for pt in coordinates],
                dtype=np.int32,
            )
            cv2.fillPoly(mask_full, [points], (255, 255, 255))
            pre_regions.append((mask_full, class_id, class_name))

        def build_masks(tfms):
            out_masks, out_classes, out_names = [], [], []
            for mask_full, class_id, class_name in pre_regions:
                m = tfms.apply_segmentation(mask_full)
                m = np.any(m, axis=-1)
                if np.all(m == 0):
                    continue
                out_masks.append(m)
                out_classes.append(class_id)
                out_names.append(class_name)
            return out_masks, out_classes, out_names

        image, transforms, (masks, classes, class_names), valid_mask = self._augment_with_mask_survival(
            image, build_masks, has_annotations=len(pre_regions) > 0,
        )
        if self.cross_class_cutpaste is not None:
            image, masks, classes, class_names = self.cross_class_cutpaste(
                image, list(masks), list(classes), list(class_names),
                valid_mask=valid_mask,
            )
        if self.photometric_aug is not None:
            image = self.photometric_aug(image)

        self._json_call_count += 1

        image_shape = image.shape[:2]
        dataset_dict["image"] = torch.as_tensor(
            np.ascontiguousarray(image.transpose(2, 0, 1))
        )

        instances = Instances(image_shape)

        if len(masks) == 0:
            self._json_empty_mask_count += 1
            logger.warning(
                "[NeoPolypSemsegDatasetMapper json_label] empty masks post-aug "
                "(occurrence %d/%d, src_had_regions=%s, file=%s)",
                self._json_empty_mask_count,
                self._json_call_count,
                len(pre_regions) > 0,
                dataset_dict["file_name"],
            )
            # Emit zero instances (matching _call_image_label). Previously this
            # path injected a phantom class-0 (benign) instance with an empty
            # mask, which fed fake-benign supervision on every aug failure.
            masks_tensor = BitMasks(torch.zeros((0, image_shape[0], image_shape[1])))
            raw_masks_tensor = BitMasks(torch.zeros((0, im_h, im_w)))
            instances.gt_masks = masks_tensor
            instances.gt_boxes = Boxes(torch.zeros((0, 4)))
            instances.gt_raw_masks = raw_masks_tensor

            classes = np.array([], dtype=np.int64)
            instances.gt_classes = torch.tensor(classes, dtype=torch.long)
            instances.is_things = torch.tensor([], dtype=torch.long)
        else:
            classes = np.array(classes)
            instances.gt_classes = torch.tensor(classes, dtype=torch.long)
            instances.is_things = torch.tensor([True for _ in classes], dtype=torch.long)
            masks_tensor = BitMasks(torch.stack(
                [torch.from_numpy(np.ascontiguousarray(x.copy())) for x in masks]
            ))
            raw_masks_tensor = BitMasks(torch.stack(
                [torch.from_numpy(np.ascontiguousarray(x.copy())) for x in masks]
            ))
            instances.gt_masks = masks_tensor
            instances.gt_boxes = masks_tensor.get_bounding_boxes()
            instances.gt_raw_masks = raw_masks_tensor
        
        dataset_dict['instances'] = instances
        spatial_query_utils = self.shape_sampler(instances)
        dataset_dict['spatial_query'] = spatial_query_utils

        if self.grounding:
            masks_grd = instances.gt_masks.tensor
            grounding_len = random.randint(1, self.max_grounding_num - 1)
            mode = "class"
            # Random unify-class trigger: 25% of the time during training we
            # treat all polyp regions as one "polyp" concept rather than per-
            # class. Helps the grounding head learn the class-agnostic
            # "colorectal polyp" prompt that eval actually uses.
            unify_class = (
                random.random() < 0.3 and self.is_train
            )  # only available in train mode
            unify_class = True # always train with class-agnostic prompt
            if len(masks_grd) == 0:
                masks_grd = torch.tensor([])
                texts_grd = ["none"]
                hash_grd = np.array([hash(txt) for txt in texts_grd])
            elif not unify_class:
                texts_grd = np.array(class_names)
                hash_grd = np.array([hash(txt) for txt in texts_grd])
                unique_hash_grd = np.unique(hash_grd)
                np.random.shuffle(unique_hash_grd)
                max_len = min(grounding_len, len(unique_hash_grd))
                indices = np.random.permutation(max_len)
                selected_unique_hash_grd = unique_hash_grd[indices]
                selected_mask = np.in1d(hash_grd, selected_unique_hash_grd)
                texts_grd = texts_grd[selected_mask]
                hash_grd = hash_grd[
                    selected_mask
                ]  # hash the class name for later unification
                masks_grd = masks_grd[selected_mask]
                texts_grd = [
                    prompt_engineering_polyp(
                        text,
                        topk=100000,
                        suffix=".",
                        is_eval=not self.is_train,
                    )
                    for text in texts_grd
                ]
            else:
                # Unify-class: keep every instance mask separate (do NOT
                # collapse with torch.any), but make all instances share one
                # class concept. The shared hash lets loss_groundings'
                # hash_table average predictions across all unified instances
                # without forcing the masks themselves to merge — the model
                # still has to localize each polyp region.
                n = int(masks_grd.shape[0])
                unified_raw = ""  # empty class name → class-agnostic prompt
                hash_grd = np.array([hash(unified_raw)] * n)
                # One independently-sampled prompt-engineered string per
                # instance (mirrors the non-unify branch, which also
                # resamples per instance for the same class name). All draw
                # from the empty-class prompt pool so they describe the same
                # underlying concept.
                texts_grd = [
                    prompt_engineering_polyp(
                        unified_raw,
                        topk=100000,
                        suffix=".",
                        is_eval=not self.is_train,
                    )
                    for _ in range(n)
                ]
                # masks_grd stays as-is: shape [n, H, W], one per region.

            groundings = {
                "masks": masks_grd,
                "texts": texts_grd,
                "classes": classes,
                "mode": mode,
                "hash": hash_grd,
                "is_polyp": True,
            }

            dataset_dict["groundings"] = groundings

        return dataset_dict