"""Dataset mapper for single-class polyp segmentation.

Reads (image, binary_mask) pairs and emits a single fg instance per image
(class id 0 = "polyp"). No class-conditional logic, no JSON metadata parsing,
no multi-class cutpaste — just the lightweight path needed for binary
foreground/background polyp segmentation.

Designed to compose with the existing seem_v1 model and the polyp grounding
evaluator. The model sees one fg class; the grounding head sees a single
"polyp"-flavored prompt per image.
"""
import copy
import logging
import os
import random

import cv2
import numpy as np
import torch

from transformers import AutoTokenizer
from detectron2.data import detection_utils as utils
from detectron2.data import transforms as T
from detectron2.structures import BitMasks, Boxes, Instances

from modeling.utils import configurable
from modeling.language import build_tokenizer
from utils import prompt_engineering_polyp
from ..visual_sampler.sampler import build_shape_sampler


logger = logging.getLogger(__name__)


def build_transform_gen(cfg, is_train):
    cfg_input = cfg["INPUT"]
    image_size = cfg_input["IMAGE_SIZE"]
    min_scale = cfg_input.get("MIN_SCALE", 0.75)
    max_scale = cfg_input.get("MAX_SCALE", 1.5)

    augmentation = []
    if is_train:
        if cfg_input.get("RANDOM_FLIP", "none") != "none":
            if isinstance(cfg_input["RANDOM_FLIP"], str):
                augmentation.append(T.RandomFlip(
                    horizontal=(cfg_input["RANDOM_FLIP"] == "horizontal"),
                    vertical=(cfg_input["RANDOM_FLIP"] == "vertical"),
                ))
            else:
                augmentation.append(T.RandomFlip())
        augmentation.extend([
            T.ResizeScale(
                min_scale=min_scale,
                max_scale=max_scale,
                target_height=image_size,
                target_width=image_size,
            ),
            T.FixedSizeCrop(crop_size=(image_size, image_size)),
        ])
    else:
        # Eval: deterministic square resize so IoU is reproducible.
        augmentation.append(T.Resize((image_size, image_size)))
    return augmentation


class PhotometricAugmentor:
    """Mask-safe photometric augmentation — touches only the image. Same
    contract as `polyp_neod_semseg_dataset_mapper.PhotometricAugmentor`."""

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
        clahe_prob: float = 0.0,
        clahe_clip: float = 3.0,
        clahe_tile: int = 8,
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
        self.clahe_prob = clahe_prob
        self.clahe_clip = clahe_clip
        self.clahe_tile = int(max(1, clahe_tile))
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
            img = (img - mean) * (1.0 + random.uniform(-self.contrast, self.contrast)) + mean
        if self.gamma > 0:
            g = 1.0 + random.uniform(-self.gamma, self.gamma)
            img = np.clip(img, 0, 255)
            img = np.power(img / 255.0, g) * 255.0
        if self.saturation > 0 or self.hue > 0:
            img_u8 = np.clip(img, 0, 255).astype(np.uint8)
            hsv = cv2.cvtColor(img_u8, cv2.COLOR_RGB2HSV).astype(np.float32)
            if self.hue > 0:
                hsv[..., 0] = (hsv[..., 0] + random.uniform(-self.hue, self.hue) * 180.0) % 180.0
            if self.saturation > 0:
                hsv[..., 1] *= 1.0 + random.uniform(-self.saturation, self.saturation)
                hsv[..., 1] = np.clip(hsv[..., 1], 0, 255)
            img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB).astype(np.float32)
        if self.blur_prob > 0 and random.random() < self.blur_prob:
            img_u8 = np.clip(img, 0, 255).astype(np.uint8)
            img = cv2.GaussianBlur(img_u8, (self.blur_kernel, self.blur_kernel), 0).astype(np.float32)
        if self.clahe_prob > 0 and random.random() < self.clahe_prob:
            # CLAHE on the L channel in LAB space — local contrast normalization
            # that's standard in endoscopy. Forces the model off any global-
            # brightness shortcut for "this region looks polyp-y".
            img_u8 = np.clip(img, 0, 255).astype(np.uint8)
            lab = cv2.cvtColor(img_u8, cv2.COLOR_RGB2LAB)
            clahe = cv2.createCLAHE(
                clipLimit=float(self.clahe_clip),
                tileGridSize=(self.clahe_tile, self.clahe_tile),
            )
            lab[..., 0] = clahe.apply(lab[..., 0])
            img = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB).astype(np.float32)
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
        clahe_prob=pcfg.get("CLAHE_PROB", 0.0),
        clahe_clip=pcfg.get("CLAHE_CLIP", 3.0),
        clahe_tile=pcfg.get("CLAHE_TILE", 8),
        p=pcfg.get("P", 0.8),
    )


def _read_binary_mask(mask_path: str, fallback_shape):
    """Load a binary mask robustly. Some splits store grayscale masks (0/255);
    others store RGB masks with slight JPEG artifacts. Threshold > 127 to
    binarize. Returns a (H, W) uint8 array with values in {0, 1}.
    """
    mask = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)
    if mask is None:
        return np.zeros(fallback_shape, dtype=np.uint8)
    if mask.ndim == 3:
        # RGB or RGBA mask — collapse to single channel (any channel encodes
        # the binary mask since they should agree).
        mask = mask[..., 0]
    return (mask > 127).astype(np.uint8)


class PolypSimpleSemsegDatasetMapper:
    """Mapper for single-class polyp segmentation (polyp vs background).

    Each dataset item is one image + one binary mask. The mapper emits one
    Instances object containing zero or one polyp instance (class id 0). When
    grounding is enabled, the grounding head sees a single "polyp"-style
    prompt per item.
    """

    @configurable
    def __init__(
        self,
        is_train=True,
        *,
        tfm_gens,
        image_format,
        grounding,
        max_grounding_num,
        shape_sampler,
        max_token_num,
        tokenizer,
        photometric_aug=None,
    ):
        self.is_train = is_train
        self.tfm_gens = tfm_gens
        self.img_format = image_format
        self.grounding = grounding
        self.max_grounding_num = max_grounding_num
        self.shape_sampler = shape_sampler
        self.max_token_num = max_token_num
        self.tokenizer = tokenizer
        self.photometric_aug = photometric_aug
        logging.getLogger(__name__).info(
            f"[PolypSimpleSemsegDatasetMapper] is_train={is_train} "
            f"tfm_gens={tfm_gens} photometric_aug={photometric_aug}"
        )

    @classmethod
    def from_config(cls, cfg, is_train=True):
        tfm_gens = build_transform_gen(cfg, is_train)
        shape_sampler = build_shape_sampler(cfg)
        max_token_num = cfg["MODEL"]["TEXT"]["CONTEXT_LENGTH"]
        lang_model = cfg["MODEL"]["TEXT"]["NAME"]
        if "llama" in lang_model:
            tokenizer = AutoTokenizer.from_pretrained(lang_model, padding_side="right")
            tokenizer.pad_token = tokenizer.eos_token
        else:
            tokenizer = build_tokenizer(cfg["MODEL"]["TEXT"])
        return {
            "is_train": is_train,
            "tfm_gens": tfm_gens,
            "image_format": cfg["INPUT"]["FORMAT"],
            "grounding": cfg["MODEL"]["DECODER"]["GROUNDING"]["ENABLED"],
            "max_grounding_num": cfg["MODEL"]["DECODER"]["GROUNDING"]["MAX_LEN"],
            "shape_sampler": shape_sampler,
            "max_token_num": max_token_num,
            "tokenizer": tokenizer,
            "photometric_aug": build_photometric_aug(cfg, is_train),
        }

    def __call__(self, dataset_dict):
        dataset_dict = copy.deepcopy(dataset_dict)
        image = utils.read_image(dataset_dict["file_name"], format=self.img_format)
        utils.check_image_size(dataset_dict, image)
        H_orig, W_orig = image.shape[:2]

        original_image = image  # keep for retry/fallback
        mask_orig = _read_binary_mask(
            dataset_dict["mask_name"], fallback_shape=(H_orig, W_orig),
        )

        # Geometric transforms — apply same to image and mask. If the source
        # image had a polyp but augmentation cropped it out, retry up to a few
        # times before falling back to a deterministic square resize that
        # preserves the whole image. This avoids feeding zero-instance
        # targets into the Hungarian matcher, which is a known fragility
        # (empty per-batch-item targets break some JIT code paths and add
        # noise to the gradient on every step).
        source_has_polyp = bool(mask_orig.sum() > 0)
        max_retries = 5 if (self.is_train and source_has_polyp) else 0
        image, transforms, mask = None, None, None
        for _ in range(max(max_retries, 1)):
            image, transforms = T.apply_transform_gens(self.tfm_gens, np.copy(original_image))
            mask = transforms.apply_segmentation(mask_orig)
            if mask.sum() > 0 or not source_has_polyp:
                break
        else:
            # Final retry didn't preserve the mask either — fall back to
            # plain square resize, which can't crop anything out.
            image_size = image.shape[0] if image is not None else max(H_orig, W_orig)
            fallback_gens = [T.Resize((image_size, image_size))]
            image, transforms = T.apply_transform_gens(fallback_gens, np.copy(original_image))
            mask = transforms.apply_segmentation(mask_orig)

        if self.photometric_aug is not None:
            image = self.photometric_aug(image)
        image_shape = image.shape[:2]

        dataset_dict["image"] = torch.as_tensor(
            np.ascontiguousarray(image.transpose(2, 0, 1))
        )

        # Build Instances: at most one polyp instance (class 0).
        instances = Instances(image_shape)
        has_polyp = bool(mask.sum() > 0)
        if has_polyp:
            mask_tensor = torch.from_numpy(np.ascontiguousarray(mask.astype(bool)))
            masks = BitMasks(mask_tensor.unsqueeze(0))    # [1, H, W]
            instances.gt_masks = masks
            instances.gt_raw_masks = copy.deepcopy(masks)
            instances.gt_boxes = masks.get_bounding_boxes()
            instances.gt_classes = torch.tensor([0], dtype=torch.long)
            instances.is_things = torch.tensor([True], dtype=torch.long)
            classes = np.array([0])
            class_names = ["polyp"]
        else:
            masks = BitMasks(torch.zeros((0, image_shape[0], image_shape[1])))
            instances.gt_masks = masks
            instances.gt_raw_masks = copy.deepcopy(masks)
            instances.gt_boxes = Boxes(torch.zeros((0, 4)))
            instances.gt_classes = torch.tensor([], dtype=torch.long)
            instances.is_things = torch.tensor([], dtype=torch.long)
            classes = np.array([])
            class_names = []

        dataset_dict["instances"] = instances
        dataset_dict["spatial_query"] = self.shape_sampler(instances)

        if self.grounding:
            masks_grd = instances.gt_masks.tensor
            if len(masks_grd) == 0:
                masks_grd = torch.tensor([])
                texts_grd = ["none"]
                hash_grd = np.array([hash("none")])
            else:
                # Single class → single prompt. Use the empty class name so
                # `prompt_engineering_polyp` returns a class-agnostic polyp
                # prompt template, matching what eval_grounding does
                # ("a polyp.").
                texts_grd = [
                    prompt_engineering_polyp(
                        "",
                        topk=100000,
                        suffix=".",
                        is_eval=not self.is_train,
                    )
                ]
                hash_grd = np.array([hash("polyp")])

            dataset_dict["groundings"] = {
                "masks": masks_grd,
                "texts": texts_grd,
                "classes": classes,
                "mode": "class",
                "hash": hash_grd,
                "is_polyp": True,
            }
        return dataset_dict
