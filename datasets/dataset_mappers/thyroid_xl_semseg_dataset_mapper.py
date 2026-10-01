import copy
import logging

import numpy as np
import random
import torch
import traceback

from transformers import AutoTokenizer

from detectron2.data import detection_utils as utils
from detectron2.data import transforms as T
from albumentations import ColorJitter, MultiplicativeNoise, ElasticTransform, Compose
from detectron2.structures import BitMasks, Boxes, Instances, BoxMode
from detectron2.structures.boxes import pairwise_iou
from detectron2.data import MetadataCatalog
from pycocotools import mask as coco_mask

from utils import prompt_engineering_thyroid
from modeling.language import build_tokenizer
from modeling.language.misc import text_noun_with_prompt_all
from modeling.utils import configurable
from ..visual_sampler.sampler import build_shape_sampler

logger = logging.getLogger(__name__)


def build_transform_gen(cfg, is_train):
    cfg_input = cfg["INPUT"]
    image_size = cfg_input["IMAGE_SIZE"]
    min_scale = cfg_input["MIN_SCALE"]
    max_scale = cfg_input["MAX_SCALE"]

    augmentation = []
    if is_train:
        if (
            cfg_input["RANDOM_FLIP"] != "none"
            and cfg_input["RANDOM_FLIP"] is not None
        ):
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


def convert_thyroid_poly_to_mask(segmentations, height, width):
    masks = []
    for polygon in segmentations:
        rles = coco_mask.frPyObjects(polygon, height, width)
        mask = coco_mask.decode(rles)
        if len(mask.shape) < 3:
            mask = mask[..., None]
        mask = torch.as_tensor(mask, dtype=torch.uint8)
        mask = mask.any(dim=2)
        masks.append(mask)
    if masks:
        masks = torch.stack(masks, dim=0)
    else:
        masks = torch.zeros((0, height, width), dtype=torch.uint8)
    return masks


class ThyroidXLSemSegDatasetMapper:

    @configurable
    def __init__(
        self,
        is_train=True,
        *,
        tfm_gens,
        color_aug,
        image_format,
        grounding,
        max_grounding_num,
        shape_sampler,
        max_token_num,
        tokenizer,
    ):
        self.is_train = is_train
        self.tfm_gens = tfm_gens
        self.color_aug = color_aug
        self.grounding = grounding
        self.max_grounding_num = max_grounding_num
        logging.getLogger(__name__).info(
            "[ThyroidXLSemSegDatasetMapper] Full TransformGens used in training: {}".format(
                str(self.tfm_gens)
            )
        )
        self.img_format = image_format
        self.shape_sampler = shape_sampler
        self.max_token_num = max_token_num
        self.tokenizer = tokenizer
        print("Building ThyroidXLSemSegDatasetMapper with configurations:")
        print(f"is_train: {is_train}")
        print(f"grounding: {grounding}")
        print(f"max_grounding_num: {max_grounding_num}")
        print(f"shape_sampler: {shape_sampler}")
        print(f"max_token_num: {max_token_num}")
        print(f"tokenizer: {tokenizer}")

    @classmethod
    def from_config(cls, cfg, is_train=True):
        tfm_gens = build_transform_gen(cfg, is_train)
        color_aug = Compose([
            ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            MultiplicativeNoise(multiplier=(0.8, 1.2)),
            ElasticTransform(alpha=1, sigma=50, alpha_affine=50),
        ])
        shape_sampler = build_shape_sampler(cfg)
        lang_model = cfg["MODEL"]["TEXT"]["NAME"]
        max_token_num = cfg["MODEL"]["TEXT"]["CONTEXT_LENGTH"]
        if "llama" in lang_model:
            tokenizer = AutoTokenizer.from_pretrained(
                lang_model, padding_side="right"
            )
            tokenizer.pad_token = tokenizer.eos_token
        else:
            tokenizer = build_tokenizer(cfg["MODEL"]["TEXT"])
        ret = {
            "is_train": is_train,
            "grounding": cfg["MODEL"]["DECODER"]["GROUNDING"]["ENABLED"],
            "max_grounding_num": cfg["MODEL"]["DECODER"]["GROUNDING"][
                "MAX_LEN"
            ],
            "tfm_gens": tfm_gens,
            "color_aug": color_aug,
            "image_format": cfg["INPUT"]["FORMAT"],
            "shape_sampler": shape_sampler,
            "max_token_num": max_token_num,
            "tokenizer": tokenizer,
        }
        return ret

    def __call__(self, dataset_dict):
        # {
        #         "file_name": os.path.join(image_dir, image_file_name),
        #         "image_id": image_id,
        #         "patient_id": patient_id,
        #         "patient_annotation": patient_annotation,
        #         "segments_info": ann,
        #         "width": image_annotation['width'],
        #         "height": image_annotation['height'],
        #         "image_info": image_annotation,
        #     }
        # print(f"USING THYROID XL SEM SEG DATASET MAPPER, {self.grounding}")
        dataset_dict = copy.deepcopy(
            dataset_dict
        )  # it will be modified by code below
        image = utils.read_image(
            dataset_dict["file_name"], format=self.img_format
        )
        im_w, im_h = image.shape[1], image.shape[0]
        utils.check_image_size(dataset_dict, image)

        image, transforms = T.apply_transform_gens(self.tfm_gens, image)

        # Process segments to get mask early
        segments_info = dataset_dict["segments_info"]
        has_mask = len(segments_info["segmentation"][0]) >= 6
        if has_mask:
            try:
                rles = coco_mask.frPyObjects(
                    segments_info["segmentation"],
                    dataset_dict["height"],
                    dataset_dict["width"],
                )
            except Exception as e:
                logger.error(
                    f"Error during mask creation: {e}: {dataset_dict['file_name']}, {dataset_dict['height'], dataset_dict['width']}, {segments_info['segmentation']}"
                )
                raise e
            sem_seg_gt = coco_mask.decode(rles)
            raw_sem_seg_gt = sem_seg_gt.copy()
            if len(sem_seg_gt.shape) < 3:
                sem_seg_gt = sem_seg_gt[..., None]
            sem_seg_gt = transforms.apply_segmentation(sem_seg_gt)
        else:
            sem_seg_gt = None
            raw_sem_seg_gt = None

        if self.is_train and hasattr(self, 'color_aug') and self.color_aug is not None:
            if has_mask:
                # Albumentations expects mask shape to be (H, W) or (H, W, C).
                # We squeeze out the extra dimension to prevent issues, then restore.
                mask_for_aug = sem_seg_gt[..., 0] if (len(sem_seg_gt.shape) == 3 and sem_seg_gt.shape[2] == 1) else sem_seg_gt
                
                # Apply color and spatial augmentations simultaneously to keep image and mask aligned
                augmented = self.color_aug(image=image, mask=mask_for_aug)
                image = augmented['image']
                mask_augmented = augmented['mask']
                
                sem_seg_gt = mask_augmented[..., None] if (len(sem_seg_gt.shape) == 3 and len(mask_augmented.shape) == 2) else mask_augmented
            else:
                augmented = self.color_aug(image=image)
                image = augmented['image']

        image_shape = image.shape[:2]  # h, w

        dataset_dict["image"] = torch.as_tensor(
            np.ascontiguousarray(image.transpose(2, 0, 1))
        )
        # if not self.is_train:
        #     dataset_dict.pop("annotations", None)
        #     return dataset_dict

        if has_mask:
            sem_seg_gt = sem_seg_gt > 0  # binary mask
            raw_sem_seg_gt = raw_sem_seg_gt > 0  # binary mask
            masks = [sem_seg_gt]
            raw_masks = [raw_sem_seg_gt]
        else:
            masks = []
            raw_masks = []

        instances = Instances(image_shape)
        classes = [segments_info["category_id"]]
        classes = np.array(classes)  # 1
        instances.gt_classes = torch.tensor(classes, dtype=torch.int64)
        instances.is_things = torch.tensor([True], dtype=torch.int64)

        if len(masks) == 0:
            masks = BitMasks(torch.zeros((1, image_shape[0], image_shape[1])))
            raw_masks = BitMasks(torch.zeros((1, im_h, im_w)))
            instances.gt_masks = masks
            instances.gt_boxes = Boxes(torch.zeros((1, 4)))
            instances.gt_raw_masks = raw_masks
        else:
            masks = BitMasks(
                torch.stack(
                    [
                        torch.from_numpy(np.ascontiguousarray(x.copy()))
                        for x in masks
                    ]
                ).squeeze(-1)
            )
            raw_masks = BitMasks(
                torch.stack(
                    [
                        torch.from_numpy(np.ascontiguousarray(x.copy()))
                        for x in raw_masks
                    ]
                ).squeeze(-1)
            )
            instances.gt_raw_masks = raw_masks
            instances.gt_masks = masks
            instances.gt_boxes = masks.get_bounding_boxes()
        dataset_dict["instances"] = instances

        spatial_query_utils = self.shape_sampler(instances)
        dataset_dict["spatial_query"] = spatial_query_utils

        if self.grounding:
            masks_grd = instances.gt_masks.tensor
            grounding_len = random.randint(1, self.max_grounding_num - 1)
            mode = "class"

            if not has_mask:
                masks_grd = torch.tensor([])
                texts_grd = ["none"]
                hash_grd = np.array([hash(txt) for txt in texts_grd])
            else:
                texts_grd = np.array(
                    [dataset_dict["categories"][idx] for idx in classes]
                )
                hash_grd = np.array([hash(txt) for txt in texts_grd])
                unique_hash_grd = np.unique(hash_grd)
                np.random.shuffle(unique_hash_grd)
                max_len = min(grounding_len, len(unique_hash_grd))
                # print(f"max_len: {max_len}")
                indices = np.random.permutation(max_len)
                selected_unique_hash_grd = unique_hash_grd[indices]
                selected_mask = np.in1d(hash_grd, selected_unique_hash_grd)
                texts_grd = texts_grd[selected_mask]
                hash_grd = hash_grd[selected_mask]
                masks_grd = masks_grd[selected_mask]
                texts_grd = [
                    prompt_engineering_thyroid(
                        text, topk=10000, suffix=".", is_eval=not self.is_train
                    )
                    for text in texts_grd
                ]
            groundings = {
                "masks": masks_grd,
                "texts": texts_grd,
                "mode": mode,
                "hash": hash_grd,
                "is_thyroid": True,
            }
            # print(f"image shape: {image.shape} {dataset_dict['image'].shape}")
            # print(f"masks shape: {masks_grd.shape}")

            dataset_dict["groundings"] = groundings
            # print("GROUNDING IS ENABLED")
        return dataset_dict
