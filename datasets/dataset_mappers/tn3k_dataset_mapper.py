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


class TN3KDatasetMapper:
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
        load_multi_mask,
    ):
        self.is_train = is_train
        self.tfm_gens = tfm_gens
        self.color_aug = color_aug
        self.img_format = image_format
        self.grounding = grounding
        self.max_grounding_num = max_grounding_num
        self.shape_sampler = shape_sampler
        self.max_token_num = max_token_num
        self.tokenizer = tokenizer
        self.load_multi_mask = load_multi_mask

    @classmethod
    def from_config(cls, cfg, is_train=True):
        tfm_gens = build_transform_gen(cfg, is_train)
        color_aug = Compose([
            ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            MultiplicativeNoise(multiplier=(0.8, 1.2)),
            ElasticTransform(alpha=1, sigma=50),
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
            "load_multi_mask": cfg["INPUT"].get("LOAD_MULTI_MASK", False),
            "shape_sampler": shape_sampler,
            "max_token_num": max_token_num,
            "tokenizer": tokenizer,
        }
        return ret
    
    def __call__(self, dataset_dict):
        if self.load_multi_mask:
            return self.process_separated_masks(dataset_dict)
        else:
            return self.process_single_mask(dataset_dict)
    
    def process_single_mask(self, dataset_dict):
        dataset_dict = copy.deepcopy(dataset_dict)
        
        image = utils.read_image(dataset_dict["file_name"], format=self.img_format)
        
        im_w, im_h = image.shape[1], image.shape[0]
        utils.check_image_size(dataset_dict, image)
        
        image, transforms = T.apply_transform_gens(self.tfm_gens, image)
        image_shape = image.shape[:2]
        
        mask = utils.read_image(dataset_dict['sem_seg_file_name'], format='1').astype(np.uint8) # binarized mask
        raw_mask = mask.copy()
        mask = transforms.apply_segmentation(mask[..., None])[:, :, 0] # H x W

        has_mask = mask.sum() > 0

        if self.is_train and hasattr(self, 'color_aug') and self.color_aug is not None:
            if has_mask:
                augmented = self.color_aug(image=image, mask=mask)
                image = augmented['image']
                mask = augmented['mask']
            else:
                image = self.color_aug(image=image)['image']

        image_shape = image.shape[:2] # H x W

        dataset_dict['image'] = torch.as_tensor(
            np.ascontiguousarray(image.transpose(2, 0, 1))
        )

        if has_mask:
            mask = mask > 0 # binarize
            raw_mask = raw_mask > 0
            masks = [mask]
            raw_masks = [raw_mask]
        else:
            masks = []
            raw_masks = []
        
        instances = Instances(image_shape)
        classes = [dataset_dict['label']]
        classes = np.array(classes)
        instances.gt_classes = torch.tensor(classes, dtype=torch.long)
        instances.is_things = torch.tensor([True for _ in classes], dtype=torch.long)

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
                class_mapping = {0: "benign", 1: "malignant"}
                texts_grd = np.array(
                    [class_mapping[idx] for idx in classes]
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
                "hash": hash_grd,
                "mode": mode,
                "is_thyroid": True
            }
            dataset_dict['groundings'] = groundings

        return dataset_dict

    def process_separated_masks(self, dataset_dict):
        dataset_dict = copy.deepcopy(dataset_dict)
        
        image = utils.read_image(dataset_dict["file_name"], format=self.img_format)
        
        im_w, im_h = image.shape[1], image.shape[0]
        utils.check_image_size(dataset_dict, image)
        
        image, transforms = T.apply_transform_gens(self.tfm_gens, image)
        image_shape = image.shape[:2]
        
        mask = utils.read_image(dataset_dict['sem_seg_file_name'], format='1').astype(np.uint8) # binarized mask
        
        import cv2
        mask_uint8 = (mask > 0).astype(np.uint8) * 255
        kernel_erode = np.ones((5,5), np.uint8)
        eroded_mask = cv2.erode(mask_uint8, kernel_erode, iterations=1)
        
        num_labels, labels = cv2.connectedComponents(eroded_mask, connectivity=8)
        
        kernel_dilate = np.ones((5,5), np.uint8)
        dilated_labels = np.zeros_like(labels, dtype=np.uint8)
        for i in range(1, num_labels):
            comp_mask = (labels == i).astype(np.uint8)
            dilated_comp = cv2.dilate(comp_mask, kernel_dilate, iterations=1)
            dilated_labels[dilated_comp > 0] = i
            
        if num_labels <= 1:
            dilated_labels = (mask > 0).astype(np.uint8)
            
        raw_mask = dilated_labels.copy()
        
        mask = transforms.apply_segmentation(raw_mask[..., None])[:, :, 0] # H x W

        has_mask = mask.sum() > 0

        if self.is_train and hasattr(self, 'color_aug') and self.color_aug is not None:
            if has_mask:
                augmented = self.color_aug(image=image, mask=mask)
                image = augmented['image']
                mask = augmented['mask']
            else:
                image = self.color_aug(image=image)['image']

        image_shape = image.shape[:2] # H x W

        dataset_dict['image'] = torch.as_tensor(
            np.ascontiguousarray(image.transpose(2, 0, 1))
        )

        masks = []
        raw_masks = []

        if has_mask:
            unique_labels = np.unique(mask)
            for i in unique_labels:
                if i == 0:
                    continue
                masks.append(mask == i)
                raw_masks.append(raw_mask == i)
        
        instances = Instances(image_shape)
        
        if len(masks) == 0:
            masks_tensor = BitMasks(torch.zeros((1, image_shape[0], image_shape[1])))
            raw_masks_tensor = BitMasks(torch.zeros((1, im_h, im_w)))
            instances.gt_masks = masks_tensor
            instances.gt_boxes = Boxes(torch.zeros((1, 4)))
            instances.gt_raw_masks = raw_masks_tensor
            
            classes = np.array([dataset_dict['label']])
            instances.gt_classes = torch.tensor(classes, dtype=torch.long)
            instances.is_things = torch.tensor([True for _ in classes], dtype=torch.long)
        else:
            classes = [dataset_dict['label']] * len(masks)
            classes = np.array(classes)
            instances.gt_classes = torch.tensor(classes, dtype=torch.long)
            instances.is_things = torch.tensor([True for _ in classes], dtype=torch.long)

            masks_tensor = BitMasks(
                torch.stack(
                    [
                        torch.from_numpy(np.ascontiguousarray(x.copy()))
                        for x in masks
                    ]
                )
            )
            raw_masks_tensor = BitMasks(
                torch.stack(
                    [
                        torch.from_numpy(np.ascontiguousarray(x.copy()))
                        for x in raw_masks
                    ]
                )
            )
            instances.gt_raw_masks = raw_masks_tensor
            instances.gt_masks = masks_tensor
            instances.gt_boxes = masks_tensor.get_bounding_boxes()
        
        dataset_dict["instances"] = instances
        spatial_query_utils = self.shape_sampler(instances)
        dataset_dict["spatial_query"] = spatial_query_utils

        if self.grounding:
            masks_grd = instances.gt_masks.tensor
            grounding_len = random.randint(1, self.max_grounding_num - 1)
            mode = "class"
            
            if not has_mask or len(masks) == 0:
                masks_grd = torch.tensor([])
                texts_grd = ["none"]
                hash_grd = np.array([hash(txt) for txt in texts_grd])

            else:
                class_mapping = {0: "benign", 1: "malignant"}
                texts_grd = np.array(
                    [class_mapping.get(idx, "unknown") for idx in classes]
                )
                hash_grd = np.array([hash(txt) for txt in texts_grd])
                unique_hash_grd = np.unique(hash_grd)
                np.random.shuffle(unique_hash_grd)
                max_len = min(grounding_len, len(unique_hash_grd))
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
                "hash": hash_grd,
                "mode": mode,
                "is_thyroid": True
            }

            dataset_dict['groundings'] = groundings

        return dataset_dict