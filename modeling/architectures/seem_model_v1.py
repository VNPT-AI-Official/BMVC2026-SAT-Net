# --------------------------------------------------------
# SEEM -- Segment Everything Everywhere All at Once
# Licensed under The Apache License 2.0 [see LICENSE for details]
# Written by Xueyan Zou (xueyan@cs.wisc.edu)
# --------------------------------------------------------

import random
from typing import Tuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from kornia.contrib import distance_transform

from detectron2.structures import Boxes, ImageList, Instances, BitMasks
from detectron2.utils.memory import retry_if_cuda_oom
from detectron2.data import MetadataCatalog

from .build import register_model

from ..utils import configurable, get_class_names, get_iou, Spatial_ImageList
from ..vision.backbone import build_backbone, Backbone
from ..body import build_xdecoder_head
from ..modules import (
    sem_seg_postprocess,
    SetCriterion,
    HungarianMatcher,
    bbox_postprocess,
)
from ..language import build_language_encoder
from ..language.loss import vl_similarity
from utils.prompt_engineering import prompt_engineering
from utils.constants import COCO_PANOPTIC_CLASSES


class GeneralizedSEEM(nn.Module):

    @configurable
    def __init__(
        self,
        *,
        backbone: Backbone,
        sem_seg_head: nn.Module,
        criterion: nn.Module,
        losses: dict,
        num_queries: int,
        object_mask_threshold: float,
        overlap_threshold: float,
        metadata,
        task_switch: dict,
        phrase_prob: float,
        size_divisibility: int,
        sem_seg_postprocess_before_inference: bool,
        pixel_mean: Tuple[float],
        pixel_std: Tuple[float],
        # inference
        semantic_on: bool,
        panoptic_on: bool,
        instance_on: bool,
        test_topk_per_image: int,
        train_dataset_name: str,
        interactive_mode: str,
        interactive_iter: str,
        dilation_kernel: torch.Tensor,
        train_max_iter: int,
        is_thyroid: bool,
        is_polyp: bool,
        multi_mask: bool,
        semseg_logit_adjustment=None,
        semseg_channel_norm: bool = False,
    ):
        """
        Args:
            backbone: a backbone module, must follow detectron2's backbone interface
            sem_seg_head: a module that predicts semantic segmentation from backbone features
            criterion: a module that defines the loss
            num_queries: int, number of queries
            object_mask_threshold: float, threshold to filter query based on classification score
                for panoptic segmentation inference
            overlap_threshold: overlap threshold used in general inference for panoptic segmentation
            metadata: dataset meta, get `thing` and `stuff` category names for panoptic
                segmentation inference
            size_divisibility: Some backbones require the input height and width to be divisible by a
                specific integer. We can use this to override such requirement.
            sem_seg_postprocess_before_inference: whether to resize the prediction back
                to original input size before semantic segmentation inference or after.
                For high-resolution dataset like Mapillary, resizing predictions before
                inference will cause OOM error.
            pixel_mean, pixel_std: list or tuple with #channels element, representing
                the per-channel mean and std to be used to normalize the input image
            semantic_on: bool, whether to output semantic segmentation prediction
            instance_on: bool, whether to output instance segmentation prediction
            panoptic_on: bool, whether to output panoptic segmentation prediction
            test_topk_per_image: int, instance segmentation parameter, keep topk instances per image
        """
        super().__init__()
        self.backbone = backbone
        self.sem_seg_head = sem_seg_head
        self.criterion = criterion
        self.losses = losses
        self.num_queries = num_queries
        self.overlap_threshold = overlap_threshold
        self.object_mask_threshold = object_mask_threshold
        self.metadata = metadata
        if size_divisibility < 0:
            # use backbone size_divisibility if not set
            size_divisibility = self.backbone.size_divisibility
        self.size_divisibility = size_divisibility
        self.sem_seg_postprocess_before_inference = sem_seg_postprocess_before_inference
        self.register_buffer(
            "pixel_mean", torch.Tensor(pixel_mean).view(-1, 1, 1), False
        )
        self.register_buffer("pixel_std", torch.Tensor(pixel_std).view(-1, 1, 1), False)

        # additional args
        self.semantic_on = semantic_on
        self.instance_on = instance_on
        self.panoptic_on = panoptic_on

        # caption argument
        self.task_switch = task_switch
        self.phrase_prob = phrase_prob
        self.train_max_iter = train_max_iter

        # thyroid argument
        self.is_thyroid = is_thyroid
        self.is_polyp = is_polyp

        # inference-time class-prior correction for semseg (medical eval path)
        if semseg_logit_adjustment is not None and len(semseg_logit_adjustment) > 0:
            self.register_buffer(
                "semseg_logit_adjustment",
                torch.as_tensor(list(semseg_logit_adjustment), dtype=torch.float32),
                persistent=False,
            )
        else:
            self.semseg_logit_adjustment = None
        self.semseg_channel_norm = bool(semseg_channel_norm)

        self.test_topk_per_image = test_topk_per_image
        self.train_class_names = get_class_names(train_dataset_name)
        self.interactive_mode = interactive_mode
        self.interactive_iter = interactive_iter

        if not self.semantic_on:
            assert self.sem_seg_postprocess_before_inference

        self.register_buffer("dilation_kernel", dilation_kernel)
        self.multi_mask = multi_mask

        print("USING MULTI MASK FOR EVALUATION: ", self.multi_mask)

    @classmethod
    def from_config(cls, cfg):
        enc_cfg = cfg["MODEL"]["ENCODER"]
        dec_cfg = cfg["MODEL"]["DECODER"]

        # Loss parameters:
        deep_supervision = dec_cfg["DEEP_SUPERVISION"]  # true
        no_object_weight = dec_cfg["NO_OBJECT_WEIGHT"]  # 0.1

        # loss weights
        loss_weights = {
            "mask": {
                "ce": dec_cfg["CLASS_WEIGHT"],
                "dice": dec_cfg["DICE_WEIGHT"],
                "bce": dec_cfg["MASK_WEIGHT"],
                "constrastive": dec_cfg.get("CONTRASTIVE_WEIGHT", 0.0),
                "semantic": dec_cfg.get("SEMANTIC_WEIGHT", 0.0),
                "query_diversity": dec_cfg.get("QUERY_DIVERSITY_WEIGHT", 0.0),
                "pool_class": dec_cfg.get("POOL_CLASS_WEIGHT", 0.0),
                # SupCon on Hungarian-matched object queries' class_embed.
                # See loss_class_embed_contrastive in criterion.py for math
                # and motivation. Default 0.0 keeps the loss off until the
                # YAML explicitly turns it on.
                "class_embed_contrastive": dec_cfg.get("CLASS_EMBED_CONTRASTIVE", {}).get("WEIGHT", 0.0),
            },  # default training without contrastive loss
            "bbox": {
                "l1": dec_cfg["BBOX_WEIGHT"],
                "giou": dec_cfg["GIOU_WEIGHT"],
            },
            "spatial": {
                "ce": dec_cfg["SCLASS_WEIGHT"],
                "dice": dec_cfg["SDICE_WEIGHT"],
                "bce": dec_cfg["SMASK_WEIGHT"],
            },
            "grounding": {
                "ce": dec_cfg["GCLASS_WEIGHT"],
                "dice": dec_cfg["GDICE_WEIGHT"],
                "bce": dec_cfg["GMASK_WEIGHT"],
                "boundary": dec_cfg.get("GBOUNDARY_WEIGHT", 0.0),
            },
            "openimage": {
                "ce": dec_cfg["OCLASS_WEIGHT"],
                "dice": dec_cfg["ODICE_WEIGHT"],
                "bce": dec_cfg["OMASK_WEIGHT"],
            },
        }

        openimage_switch = {
            "grounding": dec_cfg["OPENIMAGE"]["GROUNDING"].get("ENABLED", False),
            "mask": dec_cfg["OPENIMAGE"].get("ENABLED", False),
        }

        task_switch = {
            "bbox": dec_cfg.get("DETECTION", False),  # False
            "mask": dec_cfg["MASK"].get("ENABLED", True),  # True
            "spatial": dec_cfg["SPATIAL"].get("ENABLED", False),  # True
            "grounding": dec_cfg["GROUNDING"].get("ENABLED", False),  # True
            "openimage": openimage_switch,
        }  # {'grounding': False, 'mask': False}

        top_x_layers = {
            "mask": dec_cfg.get("TOP_MASK_LAYERS", 10),  # 10
            "grounding": dec_cfg.get("TOP_GROUNDING_LAYERS", 10),  # 10
            "openimage": dec_cfg.get("TOP_OPENIMAGE_LAYERS", 10),  # 10
            "spatial": dec_cfg.get("TOP_SPATIAL_LAYERS", 10),
        }  # 10

        spatial_cost = {
            "class_weight": dec_cfg["COST_SPATIAL"]["CLASS_WEIGHT"],  # 5
            "mask_weight": dec_cfg["COST_SPATIAL"]["MASK_WEIGHT"],  # 2
            "dice_weight": dec_cfg["COST_SPATIAL"]["DICE_WEIGHT"],
        }  # 2

        extra = {"task_switch": task_switch}
        backbone = build_backbone(cfg)  # focal
        lang_encoder = build_language_encoder(cfg)  # vlpencoder
        # print(f"lang_encoder: {lang_encoder}")
        # exit()
        sem_seg_head = build_xdecoder_head(
            cfg, backbone.output_shape(), lang_encoder, extra=extra
        )

        # building criterion
        matcher = HungarianMatcher(
            cost_class=loss_weights["mask"]["ce"],
            cost_mask=loss_weights["mask"]["bce"],
            cost_dice=loss_weights["mask"]["dice"],
            num_points=dec_cfg["TRAIN_NUM_POINTS"],
            spatial_cost=spatial_cost,
            # Class-query separation: partition NUM_OBJECT_QUERIES into per-class
            # bands so Hungarian can only match GT of class c to queries in
            # band c. Anti-collapse mechanism — see HungarianMatcher.__init__.
            class_query_separation=dec_cfg.get("CLASS_QUERY_SEPARATION", False),
            num_classes=cfg["MODEL"]["ENCODER"]["NUM_CLASSES"],
            # Asymmetric pool sizes: balance per-query training intensity by
            # giving majority classes larger pools. None → equal partition.
            pool_sizes=dec_cfg.get("CLASS_QUERY_POOL_SIZES", None),
        )

        # init weight dict and criterion loss functions.
        losses = {"seg": [], "openimage": []}
        if task_switch["mask"]:  # true
            losses["seg"] += ["labels", "masks", "contrastive", "semantic", "query_diversity", "pool_class", "class_embed_contrastive"]
        if task_switch["spatial"]:  # true
            losses["seg"] += ["spatials"]
        if task_switch["grounding"]:  # true
            losses["seg"] += ["groundings"]
        if task_switch["openimage"]:
            losses["openimage"] += ["labels_openimage", "masks"]
        if task_switch["openimage"]["grounding"]:
            losses["openimage"] += ["groundings"]

        # Drop losses whose weights are all zero / None — otherwise they still run
        # in the forward pass and any NaN/Inf they produce poisons the total loss
        # (0 * NaN == NaN), which causes the FP16 GradScaler to skip optimizer steps.
        loss_name_to_weight_keys = {
            "labels":          [("mask",      "ce")],
            "masks":           [("mask",      "bce"),   ("mask",      "dice")],
            "contrastive":     [("mask",      "constrastive")],
            "semantic":        [("mask",      "semantic")],
            "query_diversity": [("mask",      "query_diversity")],
            "pool_class":      [("mask",      "pool_class")],
            "class_embed_contrastive": [("mask", "class_embed_contrastive")],
            "spatials":        [("spatial",   "ce"),    ("spatial",   "bce"),  ("spatial",  "dice")],
            "groundings":      [("grounding", "ce"),    ("grounding", "bce"),  ("grounding","dice"), ("grounding", "boundary")],
        }

        def _has_active_weight(loss_name):
            keys = loss_name_to_weight_keys.get(loss_name)
            if keys is None:
                return True  # unknown loss name — leave it untouched
            for group, k in keys:
                w = loss_weights.get(group, {}).get(k, 0.0)
                if w is not None and float(w) != 0.0:
                    return True
            return False

        dropped_seg = [l for l in losses["seg"] if not _has_active_weight(l)]
        if dropped_seg:
            print(f"[seem_model_v1] dropping zero-weight seg losses: {dropped_seg}")
        losses["seg"] = [l for l in losses["seg"] if _has_active_weight(l)]

        # loss_weights = {'mask': {'ce': 2.0, 'dice': 5.0, 'bce': 5.0},
        #                 'bbox': {'l1': 0.5, 'giou': 2.0},
        #                 'spatial': {'ce': 0.4, 'dice': 2.0, 'bce': 1.0},
        #                 'grounding': {'ce': 0.4, 'dice': 1.0, 'bce': 1.0},
        #                 'openimage': {'ce': 0.4, 'dice': 1.0, 'bce': 1.0}}

        # task_switch = {'bbox':  False
        #                    'mask':  True
        #                    'spatial':  True
        #                    'grounding':  True
        #                    'openimage': {'grounding': False, 'mask': False}
        # }

        weight_dict = {}
        for key, turn_on in task_switch.items():
            if turn_on:
                if isinstance(loss_weights[key], dict):
                    # HACK it should support bbox in the future
                    for key_, weight in loss_weights[key].items():
                        weight_dict["loss_{}_{}_0".format(key, key_)] = (
                            weight  # NOTE: hard code for segmentation that has multiple loss
                        )
                else:
                    weight_dict["loss_{}_0".format(key)] = loss_weights[key]
        print(weight_dict)
        # exit()
        # weight_dict = {
        #     'loss_mask_ce_0': 2.0,
        #     'loss_mask_dice_0': 5.0,
        #     'loss_mask_bce_0': 5.0,
        #     'loss_spatial_ce_0': 0.4,
        #     'loss_spatial_dice_0': 2.0,
        #     'loss_spatial_bce_0': 1.0,
        #     'loss_grounding_ce_0': 0.4,
        #     'loss_grounding_dice_0': 1.0,
        #     'loss_grounding_bce_0': 1.0,
        # }
        # generate full weight dict and remove not computed layers.
        if deep_supervision:
            dec_layers = dec_cfg["DEC_LAYERS"]  # 10
            aux_weight_dict = {}
            for i in range(dec_layers - 1):
                for k, v in weight_dict.items():
                    if (i + 1) > (top_x_layers[k.split("_")[1]] - 1):
                        continue
                    aux_weight_dict.update({k.replace("_0", f"_{i+1}"): v})
            weight_dict.update(aux_weight_dict)

        # add loss for 9 other layers if deep_supervision is True
        # weight_dict = {
        #     'loss_mask_ce_i': 2.0,
        #     'loss_mask_dice_i': 5.0,
        #     'loss_mask_bce_i': 5.0,
        #     'loss_spatial_ce_i': 0.4,
        #     'loss_spatial_dice_i': 2.0,
        #     'loss_spatial_bce_i': 1.0,
        #     'loss_grounding_ce_i': 0.4,
        #     'loss_grounding_dice_i': 1.0,
        #     'loss_grounding_bce_i': 1.0,
        # } i = 0, 1, 2, ..., 9

        grd_weight = {
            "text": dec_cfg["GROUNDING"]["TEXT_WEIGHT"],
            "class": dec_cfg["GROUNDING"]["CLASS_WEIGHT"],
        }
        # grd_weight = {'text': 2.0, 'class': 0.5}
        # generate critenrion for loss function.
        criterion = SetCriterion(
            sem_seg_head.num_classes,
            matcher=matcher,
            weight_dict=weight_dict,
            top_x_layers=top_x_layers,
            eos_coef=no_object_weight,
            losses=[],
            num_points=dec_cfg["TRAIN_NUM_POINTS"],  # 12544
            oversample_ratio=dec_cfg["OVERSAMPLE_RATIO"],  # 3
            importance_sample_ratio=dec_cfg["IMPORTANCE_SAMPLE_RATIO"],  # 0.75
            grounding_weight=grd_weight,
            class_weights=dec_cfg.get("CLASS_WEIGHTS", None),
            semantic_class_weights=dec_cfg.get("SEMANTIC_CLASS_WEIGHTS", None),
            focal_gamma=dec_cfg.get("FOCAL_GAMMA", 0.0),
            # Pool partitioning used by loss_pool_class — same shape as matcher's.
            pool_sizes=dec_cfg.get("CLASS_QUERY_POOL_SIZES", None),
            num_object_queries=dec_cfg.get("NUM_OBJECT_QUERIES", None),
            boundary_kernel_size=dec_cfg.get("BOUNDARY_KERNEL_SIZE", 3),
            class_embed_contrastive_temperature=dec_cfg.get(
                "CLASS_EMBED_CONTRASTIVE", {}
            ).get("TEMPERATURE", 0.1),
        )
        is_thyroid = cfg["MODEL"].get("IS_THYROID", False)
        is_polyp = cfg["MODEL"].get("IS_POLYP", False)
        # extra logistic
        train_dataset_name = cfg["DATASETS"]["TRAIN"][
            0
        ]  # HACK for only one training set.
        train_max_iter = dec_cfg["SPATIAL"].get("MAX_ITER", 3)
        phrase_prob = dec_cfg["CAPTION"].get("PHRASE_PROB", 0.5)
        interactive_mode = cfg["STROKE_SAMPLER"]["EVAL"]["MODE"]
        interactive_iter = cfg["STROKE_SAMPLER"]["EVAL"]["MAX_ITER"]

        multi_mask = cfg.get("TN3K", {}).get("INPUT", {}).get("LOAD_MULTI_MASK", False) or cfg.get("DATASETS", {}).get("MULTI_MASK", False)

        dilation = 3
        dilation_kernel = torch.ones(
            (1, 1, dilation, dilation), device=torch.cuda.current_device()
        )

        return {
            "backbone": backbone,
            "sem_seg_head": sem_seg_head,
            "criterion": criterion,
            "losses": losses,
            "num_queries": dec_cfg["NUM_OBJECT_QUERIES"],
            "object_mask_threshold": dec_cfg["TEST"]["OBJECT_MASK_THRESHOLD"],
            "overlap_threshold": dec_cfg["TEST"]["OVERLAP_THRESHOLD"],
            "metadata": MetadataCatalog.get(cfg["DATASETS"]["TRAIN"][0]),
            "size_divisibility": dec_cfg["SIZE_DIVISIBILITY"],
            "sem_seg_postprocess_before_inference": (
                dec_cfg["TEST"]["SEM_SEG_POSTPROCESSING_BEFORE_INFERENCE"]
                or dec_cfg["TEST"]["PANOPTIC_ON"]
                or dec_cfg["TEST"]["INSTANCE_ON"]
            ),
            "pixel_mean": cfg["INPUT"]["PIXEL_MEAN"],
            "pixel_std": cfg["INPUT"]["PIXEL_STD"],
            "task_switch": task_switch,
            "phrase_prob": phrase_prob,
            # inference
            "semantic_on": dec_cfg["TEST"]["SEMANTIC_ON"],
            "instance_on": dec_cfg["TEST"]["INSTANCE_ON"],
            "panoptic_on": dec_cfg["TEST"]["PANOPTIC_ON"],
            "test_topk_per_image": cfg["TEST"]["DETECTIONS_PER_IMAGE"],
            "train_dataset_name": train_dataset_name,
            "interactive_mode": interactive_mode,
            "interactive_iter": interactive_iter,
            "dilation_kernel": dilation_kernel,
            "train_max_iter": train_max_iter,
            "is_thyroid": is_thyroid,
            "is_polyp": is_polyp,
            "multi_mask": multi_mask,
            "semseg_logit_adjustment": dec_cfg["TEST"].get("SEMSEG_LOGIT_ADJUSTMENT", None),
            "semseg_channel_norm": dec_cfg["TEST"].get("SEMSEG_CHANNEL_NORM", False),
        }

    @property
    def device(self):
        return self.pixel_mean.device

    def forward(self, batched_inputs, mode="default"):
        """
        Args:
            batched_inputs: a list, batched outputs of :class:`DatasetMapper`.
                Each item in the list contains the inputs for one image.
                For now, each item in the list is a dict that contains:
                   * "image": Tensor, image in (C, H, W) format.
                   * "instances": per-region ground truth
                   * Other information that's included in the original dicts, such as:
                     "height", "width" (int): the output resolution of the model (may be different
                     from input resolution), used in inference.
        Returns:
            list[dict]:
                each dict has the results for one image. The dict contains the following keys:

                * "sem_seg":
                    A Tensor that represents the
                    per-pixel segmentation prediced by the head.
                    The prediction has shape KxHxW that represents the logits of
                    each class for each pixel.
                * "panoptic_seg":
                    A tuple that represent panoptic output
                    panoptic_seg (Tensor): of shape (height, width) where the values are ids for each segment.
                    segments_info (list[dict]): Describe each segment in `panoptic_seg`.
                        Each dict contains keys "id", "category_id", "isthing".
        """

        # task_switch = {'bbox': dec_cfg.get('DETECTION', False), # False
        #                'mask': dec_cfg['MASK'].get('ENABLED', True), # True
        #                'spatial': dec_cfg['SPATIAL'].get('ENABLED', False), # True
        #                'grounding': dec_cfg['GROUNDING'].get('ENABLED', False), # True
        #                'openimage': openimage_switch} # {'grounding': False, 'mask': False}
        if self.training:
            losses = {}
            if (
                self.task_switch["mask"]
                or self.task_switch["grounding"]
                or self.task_switch["spatial"]
            ):
                losses_seg = self.forward_seg(batched_inputs)
                losses.update(losses_seg)
            if self.task_switch["openimage"] and self.task_switch["openimage"]["mask"]:
                losses_openimage = self.forward_openimage(batched_inputs["openimage"])
                losses_openimage = {
                    key.replace("mask", "openimage"): value
                    for key, value in losses_openimage.items()
                }
                losses_openimage = {
                    key.replace("grounding", "grounding_openimage"): value
                    for key, value in losses_openimage.items()
                }
                losses.update(losses_openimage)
            for k in list(losses.keys()):
                if k in self.criterion.weight_dict:
                    losses[k] *= self.criterion.weight_dict[k]
                else:  # remove this loss if not specified in `weight_dict`
                    losses.pop(k)
            return losses
        else:
            if mode == "interactive":
                return self.evaluate_interactive(batched_inputs)
            elif mode == "interactive_grounding":
                return self.evaluate_interactive_grounding(batched_inputs)
            elif mode == "grounding_spatial":
                return self.evaluate_grounding_sptial(batched_inputs, mode)
            elif mode in [
                "grounding_phrasecut",
                "grounding_refcoco",
                "grounding_neopolyp",
                "grounding_tn3k"
            ]:
                return self.evaluate_grounding(batched_inputs, mode, multi_mask=self.multi_mask)
            else:
                return self.evaluate(batched_inputs)

    def forward_seg(self, batched_inputs):
        images = [x["image"].to(self.device) for x in batched_inputs]
        images = [(x - self.pixel_mean) / self.pixel_std for x in images]
        images = ImageList.from_tensors(
            images, self.size_divisibility
        )  # pad to 32 divisible and batchify

        # xdecoder_head.seem_v1.lang_encoder.get_text_embeddings(self.train_class_names, is_eval=False) # n_classes, 512
        # vlpencoder
        # randomly create prompt for each class, embed them using a small transformer, output n_classes x 512, set attributes "default_text_embeddings" in vlpencoder
        self.sem_seg_head.predictor.lang_encoder.get_text_embeddings(
            self.train_class_names, is_eval=False
        )  # n_classes, 512

        extra = {}
        # mask classification target
        if "instances" in batched_inputs[0]:
            # input bounding box is checked to be correct.
            # prepare targets
            # targets is a list of dicts, each dict with keys "labels", "is_things", "masks", "boxes", "gt_spatial_masks", "grounding_masks", "grounding_query_embs", "grounding_class_embs", "grounding_hash", "grounding_task"
            # "labels" is a tensor with shape n (number of segmentation  instances in the image, shape 1 for thyroid)
            # "is_things" is a tensor with shape n (boolean tensor indicating whether the instance is a thing, shape 1, value = True for thyroid)
            # "masks" is a tensor with shape n x h x w (padded masks of the segmentation instances, shape 1 x h x w for thyroid)
            # "boxes" is a tensor with shape n x 4 (bounding boxes of the segmentation instances, shape 1 x 4 for thyroid)
            # "gt_spatial_masks" is a tensor with shape n x h x w (padded masks of the spatial query instances, shape 1 x h x w for thyroid)
            # "grounding_masks" is a tensor with shape n x h x w (padded masks of the grounding instances, shape 1 x h x w for thyroid)
            # "grounding_query_embs" is a tensor with shape total_n_tokens_selected x 512, total_n_tokens_selected is the number of non-zero attention_mask items
            # "grounding_class_embs" is a tensor with shape n_prompt_unique x 512 (1 x 512 for thyroid)
            # "grounding_hash" is an array of n hashes
            # "grounding_task" is a string 'class' for thyroid
            # n_prompt_unique = len(np.unique(grd_hash))

            targets = self.prepare_targets(batched_inputs, images)

            # print('outer task switch:', self.task_switch)

            if self.task_switch["grounding"]:  # true
                grounding_tokens = [
                    x["grounding_query_embs"] for x in targets
                ]  # need to pad for more than one grounding token
                grounding_tokens = nn.utils.rnn.pad_sequence(
                    grounding_tokens, padding_value=-1
                )  # pad to the same length, shape max_n_tokens_selected x batch_size  x 512 (batch_first = False)
                non_zero_query_mask = (
                    grounding_tokens.sum(dim=-1) == -grounding_tokens.shape[-1]
                )
                grounding_tokens[non_zero_query_mask] = (
                    0  # mask all the padded embeddings to 0
                )

                extra["grounding_tokens"] = (
                    grounding_tokens  # shape max_n_tokens_selected x batch_size  x 512 (batch_first = False)
                )
                extra["grounding_nonzero_mask"] = (
                    non_zero_query_mask.t()
                )  # shape batch_size x max_n_tokens_selected

            if self.task_switch["spatial"]:
                pos_masks = [
                    x["spatial_query"]["rand_shape"].to(self.device)
                    for x in batched_inputs
                ]  # list of shape n x h x w (1 x h x w for thyroid)
                neg_masks = [
                    (x["spatial_query"]["rand_shape"].to(self.device) & False)
                    for x in batched_inputs
                ]  # list of shape n x h x w (1 x h x w for thyroid)

                fp_masks = nn.utils.rnn.pad_sequence(
                    [
                        (x["spatial_query"]["rand_shape"].to(self.device) & False)
                        for x in batched_inputs
                    ],
                    padding_value=False,
                    batch_first=True,
                )  # shape batch_size x max_n x h x w
                extra.update(
                    {
                        "spatial_query_pos_mask": pos_masks,
                        "spatial_query_neg_mask": neg_masks,
                        "false_positive_mask": fp_masks,
                    }
                )

        # features: dict of shape
        #  {'res2': B x 192 x H1 x W1,
        #  'res3': B x 384 x H2 x W2,
        #  'res4': B x 768 x H3 x W3,
        #  'res5': B x 1536 x H4 x W4}
        features = self.backbone(images.tensor)

        # using transformer encoder fpn to get mask features, transformer encoder features, and multi-scale features
        # mask_features: B x 512 x H1 x W1 highest resolution feature map
        # transformer_encoder_features: B x 512 x H4 x W4
        # multi_scale_features: list of tensors, shape [B x 512 x H4 x W4, B x 512 x H3 x W3, B x 512 x H2 x W2]
        mask_features, _, multi_scale_features = (
            self.sem_seg_head.pixel_decoder.forward_features(features)
        )

        # forward spatial only without gradient
        if self.task_switch["spatial"]:  # true
            with torch.no_grad():
                # generate random integeter between [0,3]
                rand_iter_num = random.randint(0, self.train_max_iter)
                for i in range(rand_iter_num):
                    outputs = self.sem_seg_head.predictor(
                        multi_scale_features,
                        mask_features,
                        extra=extra,
                        task="spatial",
                    )
                    # outputs:
                    # pred_logits: B x 101 x n_class (index from predictions_class)
                    # pred_masks: B x 101 x H1 x W1 (index from predictions_mask with query_object)
                    # pred_gmasks: B x 101 x H1 x W1 (index from predictions_gmasks with query_grounding)
                    # pred_smasks: B x (3 x max_n) x H1 x W1 (index from predictions_smasks with query_spatial)
                    # pred_captions: B x 101 x 512 (index from predictions_caption with query_object)
                    # pred_gtexts: B x 101 x 512 (index from predictions_gtexts with query_grounding)
                    # pred_stexts: B x (3 x max_n) x 512 (index from predictions_stexts with query_spatial)
                    # pred_smaskembs: B x (3 x max_n) x 512 (index from predictions_maskemb with query_spatial)
                    # pred_pspatials: B x max_n x 512 (index from predictions_pspatials with all)
                    # pred_nspatials: B x max_n x 512 (index from predictions_nspatials with all)
                    # prev_mask: B x max_n x H1 x W1
                    extra.update(outputs)
                    extra.update(self.prepare_next_spaital_mask(extra, batched_inputs))

        outputs = self.sem_seg_head.predictor(
            multi_scale_features, mask_features, extra=extra, task="seg"
        )  # no prev_mask this time

        extra = {
            "lang_logit": self.sem_seg_head.predictor.lang_encoder.logit_scale,
            "class_embeddings": getattr(
                self.sem_seg_head.predictor.lang_encoder,
                "{}_text_embeddings".format("default"),
            ),  # n_class x 512
            "false_positive_mask": extra["false_positive_mask"],
            "epoch": batched_inputs[0]['epoch'],
            "total_epoch": batched_inputs[0]['total_epoch'],
            # forwarded so loss_semantic can save its crafted GT semseg map
            # next to the source image for visual debugging.
            "file_names": [x.get("file_name", None) for x in batched_inputs],
        }
        # bipartite matching-based loss
        self.criterion.losses = self.losses[
            "seg"
        ]  # seg criterion losses, masks, labels, spatials, groundings

        if self.task_switch["mask"]:
            losses = self.criterion(outputs, targets, extra)
        else:
            losses = self.criterion.forward_vlp(outputs, targets, extra)

        del outputs
        return losses

    def evaluate(self, batched_inputs):
        images = [x["image"].to(self.device) for x in batched_inputs]
        images = [(x - self.pixel_mean) / self.pixel_std for x in images]

        images = ImageList.from_tensors(images, self.size_divisibility)
        img_bs = images.tensor.shape[0]

        targets = targets_grounding = queries_grounding = None
        features = self.backbone(images.tensor)
        outputs = self.sem_seg_head(features, target_queries=queries_grounding)

        mask_cls_results = outputs["pred_logits"]
        mask_pred_results = outputs["pred_masks"]
        box_pred_results = (
            outputs["pred_boxes"]
            if self.task_switch["bbox"]
            else [None for i in range(len(mask_pred_results))]
        )

        # upsample masks
        mask_pred_results = F.interpolate(
            mask_pred_results,
            size=(images.tensor.shape[-2], images.tensor.shape[-1]),
            mode="bilinear",
            align_corners=False,
        )

        input_size = mask_pred_results.shape[-2:]
        del outputs

        processed_results = []
        for (
            mask_cls_result,
            mask_pred_result,
            box_pred_result,
            input_per_image,
            image_size,
        ) in zip(
            mask_cls_results,
            mask_pred_results,
            box_pred_results,
            batched_inputs,
            images.image_sizes,
        ):
            height = input_per_image.get("height", image_size[0])
            width = input_per_image.get("width", image_size[1])
            processed_results.append({})

            if self.sem_seg_postprocess_before_inference:
                mask_pred_result = retry_if_cuda_oom(sem_seg_postprocess)(
                    mask_pred_result, image_size, height, width
                )
                mask_cls_result = mask_cls_result.to(mask_pred_result)

            # semantic segmentation inference
            if self.semantic_on:
                r = retry_if_cuda_oom(self.semantic_inference)(
                    mask_cls_result, mask_pred_result
                )
                if not self.sem_seg_postprocess_before_inference:
                    r = retry_if_cuda_oom(sem_seg_postprocess)(
                        r, image_size, height, width
                    )
                processed_results[-1]["sem_seg"] = r

            # panoptic segmentation inference
            if self.panoptic_on:
                panoptic_r = retry_if_cuda_oom(self.panoptic_inference)(
                    mask_cls_result, mask_pred_result
                )
                processed_results[-1]["panoptic_seg"] = panoptic_r

            # instance segmentation inference
            if self.instance_on:
                if self.task_switch["bbox"]:
                    box_pred_result = bbox_postprocess(
                        box_pred_result, input_size, image_size, height, width
                    )
                instance_r = retry_if_cuda_oom(self.instance_inference)(
                    mask_cls_result, mask_pred_result, box_pred_result
                )
                processed_results[-1]["instances"] = instance_r

        return processed_results

    def evaluate_interactive(self, batched_inputs):
        assert self.task_switch["spatial"]
        assert "spatial_query" in batched_inputs[0]
        assert len(batched_inputs) == 1, "only support batch size equal to 1"

        images = [x["image"].to(self.device) for x in batched_inputs]
        images = [(x - self.pixel_mean) / self.pixel_std for x in images]
        images = ImageList.from_tensors(images, self.size_divisibility)
        img_bs = images.tensor.shape[0]

        targets = targets_grounding = queries_grounding = None
        extra = {}

        features = self.backbone(images.tensor)
        mask_features, transformer_encoder_features, multi_scale_features = (
            self.sem_seg_head.pixel_decoder.forward_features(features)
        )

        image_sizes = [x["image"].shape[-2:] for x in batched_inputs]

        all_batch_shape_iou = []
        pred_smask_pointer = None
        prev_smask_pointer = None
        pred_smask_all = None

        # visualization code
        # v_pred_mask = []
        # v_pos_mask = []
        # v_neg_mask = []
        # v_gt_mask = batched_inputs[0]['spatial_query']['gt_masks'][0]
        query_index = self.sem_seg_head.predictor.query_index
        if self.interactive_mode in ["best", "best_random"]:
            pos_masks = [
                x["spatial_query"]["rand_shape"].to(self.device)[:, 0]
                for x in batched_inputs
            ]
            pos_masks = ImageList.from_tensors(
                pos_masks, self.size_divisibility
            ).tensor.unbind(0)

            neg_masks = [
                (x["spatial_query"]["rand_shape"].to(self.device) & False)[:, 0]
                for x in batched_inputs
            ]

            neg_masks = ImageList.from_tensors(
                neg_masks, self.size_divisibility
            ).tensor.unbind(0)
            extra.update(
                {
                    "spatial_query_pos_mask": pos_masks,
                    "spatial_query_neg_mask": neg_masks,
                }
            )
        elif self.interactive_mode == "random":
            assert False, "interactive mode not correctly implemented"
            pos_masks = (
                batched_inputs[0]["spatial_query"]["rand_shape"].to(self.device) == 1
            ).unbind(0)
            pos_masks = ImageList.from_tensors(pos_masks, self.size_divisibility).tensor

            neg_masks = (
                batched_inputs[0]["spatial_query"]["rand_shape"].to(self.device) == -1
            ).unbind(0)
            neg_masks = ImageList.from_tensors(neg_masks, self.size_divisibility).tensor
            extra.update(
                {
                    "spatial_query_pos_mask": pos_masks[:, 0:1].unbind(),
                    "spatial_query_neg_mask": neg_masks[:, 0:1].unbind(),
                }
            )
        else:
            assert False, "invalid interactive mode"

        for i in range(self.interactive_iter):
            # v_pos_mask += [extra['spatial_query_pos_mask'][0][0][:image_sizes[0][0],:image_sizes[0][1]].float().cpu().numpy()]
            # v_neg_mask += [extra['spatial_query_neg_mask'][0][0][:image_sizes[0][0],:image_sizes[0][1]].float().cpu().numpy()]
            outputs = self.sem_seg_head.predictor(
                multi_scale_features,
                mask_features,
                target_queries=queries_grounding,
                extra=extra,
                task="spatial",
            )
            extra.update(outputs)
            pred_smask = F.interpolate(
                outputs["prev_mask"], images.tensor.shape[-2:], mode="bilinear"
            )
            # v_pred_mask += [(pred_smask[0,0][:image_sizes[0][0],:image_sizes[0][1]].sigmoid() > 0.5).float().cpu().numpy()]

            s = image_sizes[0]
            b = batched_inputs[0]
            pred_smask_all = (
                F.interpolate(
                    pred_smask[:, :, : s[0], : s[1]],
                    (b["height"], b["width"]),
                    mode="bilinear",
                )[0].sigmoid()
                > 0.5
            )
            gt_smask = b["gt_masks_orisize"]
            ious = get_iou(gt_smask, pred_smask_all)
            all_batch_shape_iou += [ious]
            if (ious > 0.9).sum() == len(ious):
                all_batch_shape_iou += [
                    ious for j in range(self.interactive_iter - i - 1)
                ]
                break
            if self.interactive_mode in ["best", "best_random"]:
                extra.update(
                    self.prepare_next_spaital_mask(
                        extra, batched_inputs, mode=self.interactive_mode
                    )
                )
            elif self.interactive_mode == "random":
                extra.update(
                    {
                        "spatial_query_pos_mask": pos_masks[:, i + 1 : i + 2].unbind(),
                        "spatial_query_neg_mask": neg_masks[:, i + 1 : i + 2].unbind(),
                    }
                )
            else:
                assert False, "invalid interactive mode"
        all_batch_shape_iou = torch.stack(all_batch_shape_iou)
        processed_results = [
            {"mask_iou": all_batch_shape_iou[:, i]}
            for i in range(len(all_batch_shape_iou[0]))
        ]

        return processed_results

    def evaluate_interactive_single(self, batched_inputs, extra={}):
        assert self.task_switch["spatial"]
        assert "spatial_query" in batched_inputs[0]
        assert len(batched_inputs) == 1, "only support batch size equal to 1"

        images = [x["image"].to(self.device) for x in batched_inputs]
        images = [(x - self.pixel_mean) / self.pixel_std for x in images]
        images = ImageList.from_tensors(images, self.size_divisibility)
        img_bs = images.tensor.shape[0]

        targets = targets_grounding = queries_grounding = None

        features = self.backbone(images.tensor)
        mask_features, transformer_encoder_features, multi_scale_features = (
            self.sem_seg_head.pixel_decoder.forward_features(features)
        )

        image_sizes = [x["image"].shape[-2:] for x in batched_inputs]
        nm = len(batched_inputs[0]["spatial_query"]["rand_shape"])
        multi_scale_features = [m.repeat(nm, 1, 1, 1) for m in multi_scale_features]
        mask_features = mask_features.repeat(nm, 1, 1, 1)

        outputs = self.sem_seg_head.predictor(
            multi_scale_features,
            mask_features,
            target_queries=queries_grounding,
            extra=extra,
            task="spatial",
        )
        pred_smask = F.interpolate(
            outputs["prev_mask"], images.tensor.shape[-2:], mode="bicubic"
        )

        s = image_sizes[0]
        b = batched_inputs[0]
        pred_smask_ori = (
            F.interpolate(
                pred_smask[:, :, : s[0], : s[1]],
                (b["height"], b["width"]),
                mode="bicubic",
            )[:, 0].sigmoid()
            > 0.5
        )
        pred_smask_batch = pred_smask[:, :, : s[0], : s[1]].sigmoid() > 0.5
        ious = []
        if "gt_masks_orisize" in b:
            gt_smask = b["gt_masks_orisize"].to(pred_smask_ori.device)
            ious = get_iou(gt_smask, pred_smask_ori)
        processed_results = [
            {
                "mask_iou": ious,
                "pred_mask_ori": pred_smask_ori,
                "pred_mask_batch": pred_smask_batch,
            }
        ]
        return processed_results

    def evaluate_interactive_grounding(self, batched_inputs):
        assert self.task_switch["spatial"]
        assert "spatial_query" in batched_inputs[0]
        assert len(batched_inputs) == 1, "only support batch size equal to 1"

        images = [x["image"].to(self.device) for x in batched_inputs]
        images = [(x - self.pixel_mean) / self.pixel_std for x in images]
        images = ImageList.from_tensors(images, self.size_divisibility)
        img_bs = images.tensor.shape[0]

        targets = targets_grounding = queries_grounding = None
        extra = {}

        features = self.backbone(images.tensor)
        mask_features, transformer_encoder_features, multi_scale_features = (
            self.sem_seg_head.pixel_decoder.forward_features(features)
        )

        image_sizes = [x["image"].shape[-2:] for x in batched_inputs]
        nm = len(batched_inputs[0]["spatial_query"]["rand_shape"])
        multi_scale_features = [m.repeat(nm, 1, 1, 1) for m in multi_scale_features]
        mask_features = mask_features.repeat(nm, 1, 1, 1)

        all_batch_shape_iou = []
        pred_smask_pointer = None
        prev_smask_pointer = None
        pred_smask_all = None

        # visualization code
        # v_pred_mask = []
        # v_pos_mask = []
        # v_neg_mask = []
        # v_gt_mask = batched_inputs[0]['spatial_query']['gt_masks'][0]
        query_index = self.sem_seg_head.predictor.query_index
        if self.interactive_mode in ["best", "best_random"]:
            pos_masks = (
                batched_inputs[0]["spatial_query"]["rand_shape"].to(self.device)
            ).unbind(0)
            pos_masks = ImageList.from_tensors(
                pos_masks, self.size_divisibility
            ).tensor.unbind(0)

            neg_masks = (
                batched_inputs[0]["spatial_query"]["rand_shape"].to(self.device) & False
            ).unbind(0)
            neg_masks = ImageList.from_tensors(
                neg_masks, self.size_divisibility
            ).tensor.unbind(0)
            extra.update(
                {
                    "spatial_query_pos_mask": pos_masks,
                    "spatial_query_neg_mask": neg_masks,
                }
            )
        elif self.interactive_mode == "random":
            pos_masks = (
                batched_inputs[0]["spatial_query"]["rand_shape"].to(self.device) == 1
            ).unbind(0)
            pos_masks = ImageList.from_tensors(pos_masks, self.size_divisibility).tensor

            neg_masks = (
                batched_inputs[0]["spatial_query"]["rand_shape"].to(self.device) == -1
            ).unbind(0)
            neg_masks = ImageList.from_tensors(neg_masks, self.size_divisibility).tensor
            extra.update(
                {
                    "spatial_query_pos_mask": pos_masks[:, 0:1].unbind(),
                    "spatial_query_neg_mask": neg_masks[:, 0:1].unbind(),
                }
            )
        else:
            assert False, "invalid interactive mode"

        grd_texts = batched_inputs[0]["classes"]
        gtext = self.sem_seg_head.predictor.lang_encoder.get_text_token_embeddings(
            grd_texts, name="grounding", token=False, norm=False
        )
        token_emb = gtext["token_emb"]
        tokens = gtext["tokens"]
        query_emb = nn.utils.rnn.pad_sequence(
            [
                _token_emb[_tokens.bool()]
                for _token_emb, _tokens in zip(token_emb, tokens["attention_mask"])
            ],
            padding_value=-1,
        )
        non_zero_query_mask = query_emb.sum(dim=-1) < 0

        extra["grounding_tokens"] = query_emb
        extra["grounding_nonzero_mask"] = non_zero_query_mask.t()

        for i in range(self.interactive_iter):
            # v_pos_mask += [extra['spatial_query_pos_mask'][0][0][:image_sizes[0][0],:image_sizes[0][1]].float().cpu().numpy()]
            # v_neg_mask += [extra['spatial_query_neg_mask'][0][0][:image_sizes[0][0],:image_sizes[0][1]].float().cpu().numpy()]
            outputs = self.sem_seg_head.predictor(
                multi_scale_features,
                mask_features,
                target_queries=queries_grounding,
                extra=extra,
                task="spatial",
            )
            extra.update(outputs)
            pred_smask = F.interpolate(
                outputs["prev_mask"], images.tensor.shape[-2:], mode="bilinear"
            )
            # v_pred_mask += [(pred_smask[0,0][:image_sizes[0][0],:image_sizes[0][1]].sigmoid() > 0.5).float().cpu().numpy()]

            s = image_sizes[0]
            b = batched_inputs[0]
            pred_smask_all = (
                F.interpolate(
                    pred_smask[:, :, : s[0], : s[1]],
                    (b["height"], b["width"]),
                    mode="bilinear",
                )[:, 0].sigmoid()
                > 0.5
            )
            gt_smask = b["gt_masks_orisize"]
            ious = get_iou(gt_smask, pred_smask_all)
            all_batch_shape_iou += [ious]
            if (ious > 0.9).sum() == len(ious):
                all_batch_shape_iou += [
                    ious for j in range(self.interactive_iter - i - 1)
                ]
                break
            if self.interactive_mode in ["best", "best_random"]:
                extra.update(
                    self.prepare_next_spaital_mask(
                        extra, batched_inputs, mode=self.interactive_mode
                    )
                )
            elif self.interactive_mode == "random":
                extra.update(
                    {
                        "spatial_query_pos_mask": pos_masks[:, i + 1 : i + 2].unbind(),
                        "spatial_query_neg_mask": neg_masks[:, i + 1 : i + 2].unbind(),
                    }
                )
            else:
                assert False, "invalid interactive mode"
        all_batch_shape_iou = torch.stack(all_batch_shape_iou)
        processed_results = [
            {"mask_iou": all_batch_shape_iou[:, i]}
            for i in range(len(all_batch_shape_iou[0]))
        ]

        # visualization
        # VL.step()
        # import cv2
        # v_masks = []
        # v_pos_masks = []
        # v_neg_masks = []
        # txt = []

        # img = batched_inputs[0]['image'].permute(1,2,0).cpu().numpy()
        # mask_img = VL.overlay_single_mask_to_image(img[:,:,::-1], v_gt_mask.cpu().float().numpy())
        # acc_pos_mask = np.zeros(v_pos_mask[0].shape)
        # acc_neg_mask = np.zeros(v_neg_mask[0].shape)
        # for x,y,z,iou in zip(v_pos_mask, v_neg_mask, v_pred_mask, all_batch_shape_iou):
        #     # dilate x,y
        #     x = cv2.dilate(x, np.ones((5,5), np.uint8), iterations=3)
        #     y = cv2.dilate(y, np.ones((5,5), np.uint8), iterations=3)
        #     acc_pos_mask += x
        #     acc_neg_mask += y

        #     v_masks += [z]
        #     v_pos_masks += [acc_pos_mask.clip(0,1)]
        #     v_neg_masks += [acc_neg_mask.clip(0,1)]
        #     txt += ["pred_{}".format(str(iou[0].item())[0:5])]

        # VL.add_image(img[:,:,::-1])
        # VL.insert(mask_img, "gt_mask")
        # VL.overlay_obj_mask_to_image_withposneg(img[:,:,::-1], v_masks, v_pos_masks, v_neg_masks, txt, max_len=20)
        return processed_results

    def evaluate_referring_image(self, batched_inputs, extra={}):
        assert self.task_switch["spatial"]
        assert len(batched_inputs) == 1, "only support batch size equal to 1"
        assert self.interactive_mode == "best"

        images = [x["image"].to(self.device) for x in batched_inputs]
        images = [(x - self.pixel_mean) / self.pixel_std for x in images]
        images = ImageList.from_tensors(images, self.size_divisibility)
        img_bs = images.tensor.shape[0]

        targets = targets_grounding = queries_grounding = None
        features = self.backbone(images.tensor)
        mask_features, transformer_encoder_features, multi_scale_features = (
            self.sem_seg_head.pixel_decoder.forward_features(features)
        )

        if "spatial_query" in batched_inputs[0]:
            image_sizes = [x["image"].shape[-2:] for x in batched_inputs]
            nm = len(batched_inputs[0]["spatial_query"]["rand_shape"])
            multi_scale_features = [m.repeat(nm, 1, 1, 1) for m in multi_scale_features]
            mask_features = mask_features.repeat(nm, 1, 1, 1)

            query_index = self.sem_seg_head.predictor.query_index
            pos_masks = (
                batched_inputs[0]["spatial_query"]["rand_shape"].to(self.device)
            ).unbind(0)
            pos_masks = ImageList.from_tensors(
                pos_masks, self.size_divisibility
            ).tensor.unbind(0)

            neg_masks = (
                batched_inputs[0]["spatial_query"]["rand_shape"].to(self.device) & False
            ).unbind(0)
            neg_masks = ImageList.from_tensors(
                neg_masks, self.size_divisibility
            ).tensor.unbind(0)
            extra.update(
                {
                    "spatial_query_pos_mask": pos_masks,
                    "spatial_query_neg_mask": neg_masks,
                }
            )

        outputs = self.sem_seg_head.predictor(
            multi_scale_features,
            mask_features,
            target_queries=queries_grounding,
            extra=extra,
            task="refimg",
        )
        return outputs, images.tensor.shape

    def semantic_inference_eval(self, mask_cls, mask_pred, single_class=True):
        num_classes = mask_cls.shape[-1]
        # Logit adjustment: subtract per-fg-class log-prior before softmax to
        # counter the class-imbalance bias that pulls argmax toward the majority
        # class. Bg slot is left unchanged.
        if self.semseg_logit_adjustment is not None:
            adj = self.semseg_logit_adjustment.to(mask_cls.device, mask_cls.dtype)
            n_adj = min(adj.numel(), num_classes - 1)
            mask_cls = mask_cls.clone()
            mask_cls[..., :n_adj] = mask_cls[..., :n_adj] - adj[:n_adj]
        mask_cls = F.softmax(mask_cls, dim=-1)[
            ..., :-1
        ]  #  101 x (n_class - 1) ignore background        mask_pred = mask_pred.sigmoid()
        mask_pred = mask_pred.sigmoid()
        semseg = torch.einsum(
            "qc,qhw->chw", mask_cls, mask_pred
        )  #  n_class - 1 x H1 x W1
        # Per-class normalization: divide each channel by its mean activation so
        # a minority class that's confidently activated on a few pixels can
        # still win argmax over a majority class with diffuse low activation.
        if self.semseg_channel_norm:
            ch_mean = semseg.mean(dim=(1, 2), keepdim=True).clamp(min=1e-6)
            semseg = semseg / ch_mean
        semseg_score = semseg.max(dim=0)[0]  # H x W
        semseg = torch.argmax(semseg, dim=0)
        semseg[torch.where(semseg_score < 0.5)] = (
            num_classes - 1
        )  # background if not pass threshold

        if single_class:
            # print("Single class: ", single_class, num_classes)
            class_count = torch.tensor(
                [torch.sum(semseg == i) for i in range(num_classes - 1)]
            )  # count the number of pixels for each class, exclude background
            class_pred = torch.argmax(class_count)
            for i in range(num_classes - 1):
                semseg[torch.where(semseg == i)] = class_pred
            return semseg

        return semseg

    def evaluate_grounding(self, batched_inputs, mode, multi_mask=False):
        images = [x["image"].to(self.device) for x in batched_inputs]
        images = [(x - self.pixel_mean) / self.pixel_std for x in images]
        images = ImageList.from_tensors(images, self.size_divisibility)
        assert (
            len(images.tensor) == 1
        ), "grounding evaluation only support single batch size now"

        extra = {}
        mask_pred_results = []
        class_pred_results = []
        pred_scores = []

        semseg_mask_pred_results = []
        num_classes = -1

        has_background = getattr(
            self.sem_seg_head.predictor.lang_encoder, "has_background", False
        )
        for idx, batch_per_image in enumerate(batched_inputs):
            # print(batch_per_image.keys())
            # exit()
            is_thyroid = batch_per_image["groundings"].get("is_thyroid", False)
            is_polyp = batch_per_image["groundings"].get("is_polyp", False)
            if is_thyroid:  # change test prompt to "thyroid tumor."
                grd_texts = [
                    "thyroid tumor."
                ]
            elif is_polyp:
                grd_texts = [
                    "a polyp."
                ]
            else:
                grd_texts = batch_per_image["groundings"]["texts"]

            # Dataset mappers may store grounding texts as either strings or
            # one-element containers. Keep literal override prompts intact.
            grd_texts = [
                x[0] if isinstance(x, (list, tuple, np.ndarray)) else x
                for x in grd_texts
            ]
            # print(grd_texts)

            gtext = self.sem_seg_head.predictor.lang_encoder.get_text_token_embeddings(
                grd_texts, name="grounding", token=False, norm=False
            )
            token_emb = gtext["token_emb"]
            tokens = gtext["tokens"]

            query_emb = token_emb[tokens["attention_mask"].bool()]
            non_zero_query_mask = torch.zeros(
                query_emb[:, None].shape[:-1],
                dtype=torch.bool,
                device=query_emb.device,
            )

            extra["grounding_tokens"] = query_emb[:, None]
            extra["grounding_nonzero_mask"] = non_zero_query_mask.t()

            features = self.backbone(images.tensor)
            outputs = self.sem_seg_head(features, extra=extra, task="grounding_eval")

            # Diagnostic: log the per-query class assignment at eval time.
            # Each of the 20 object queries owns a region of the image; its
            # argmax(cls_logits[:-1]) decides what class that region gets
            # labeled. If this vector changes drastically epoch-to-epoch,
            # the benign↔malig oscillation is being driven by query-level
            # class flips (since few queries × thousands of pixels each =
            # huge metric swings per flip). If it's stable, the swing comes
            # from somewhere else (per-pixel mask sigmoid, matcher, etc.).
            with torch.no_grad():
                _cls_logits = outputs["pred_logits"][0]              # [Q, C+1]
                _cls_argmax = _cls_logits[..., :-1].argmax(dim=-1)    # [Q]
                _cls_softmax = _cls_logits.softmax(dim=-1)            # [Q, C+1]
                # Per-query: argmax class + its confidence (post-softmax)
                _conf = _cls_softmax.gather(-1, _cls_argmax.unsqueeze(-1)).squeeze(-1)
                # print(
                #     f"[query-class-debug] image={batch_per_image.get('file_name', '<?>').split('/')[-1]} | "
                #     f"argmax: {_cls_argmax.tolist()} | "
                #     f"conf: {[round(c.item(), 2) for c in _conf]}"
                # )

            pred_gmasks = outputs["pred_gmasks"][idx]  # 101 x H1 x W1
            v_emb = outputs["pred_gtexts"][idx]  # 101 x 512
            t_emb = gtext["class_emb"]  # 1 x 512

            t_emb = t_emb / (t_emb.norm(dim=-1, keepdim=True) + 1e-7)
            v_emb = v_emb / (v_emb.norm(dim=-1, keepdim=True) + 1e-7)

            temperature = self.sem_seg_head.predictor.lang_encoder.logit_scale
            out_prob = vl_similarity(v_emb, t_emb, temperature=temperature)  # 101 x 1

            matched_id = out_prob.max(0)[1]  # select one of the 101 queries
            if multi_mask:
                matched_mask = out_prob.squeeze(-1) > 0.5 # pick masks that are > 0.15 similar to the text prompt
                num_matched = torch.sum(matched_mask).item()
                if num_matched == 0:
                    print(f"No object matched for {batch_per_image['file_name']}, fall back to the max match")
                    pred = pred_gmasks[matched_id, :, :]
                else:
                    pred = pred_gmasks[matched_mask, :, :]
                mask_pred_results += [pred] # n x H x W
            else:
                mask_pred_results += [pred_gmasks[matched_id, :, :]] # 1 x H x W
            # scores = F.sigmoid(outputs['pred_logits'][0][matched_id])
            pred_score = None
            if has_background:
                # print(outputs['pred_logits'][0].shape, matched_id, out_prob.shape)
                class_pred_results += [
                    outputs["pred_logits"][0][matched_id][:, :-1].max(dim=-1)[1].item()
                ]
                pred_score = F.sigmoid(
                    outputs["pred_logits"][0][matched_id][:, :-1].max(dim=-1)[0]
                )
            else:
                class_pred_results += [
                    outputs["pred_logits"][0][matched_id][:, :-1].max(dim=-1)[1].item()
                ]
                pred_score = F.sigmoid(
                    outputs["pred_logits"][0][matched_id][:, :-1].max(dim=-1)[0]
                )
            pred_scores += [pred_score]

            # semantic segmentation inference
            # semseg_outputs = self.sem_seg_head(features, target_queries=None)
            semseg_mask_cls_result = outputs["pred_logits"][0]
            semseg_mask_pred_result = outputs["pred_masks"]
            # print("semseg output shape: ", semseg_mask_pred_result.shape)
            semseg_mask_pred_result = F.interpolate(
                semseg_mask_pred_result,
                size=(
                    batch_per_image.get("height", images.image_sizes[idx][0]),
                    batch_per_image.get("width", images.image_sizes[idx][1]),
                ),
                mode="bilinear",
                align_corners=False,
            )[
                0
            ]  # 101 x H x W
            num_classes = semseg_mask_cls_result.shape[-1]
            semseg_mask_pred_result = self.semantic_inference_eval(
                semseg_mask_cls_result,
                semseg_mask_pred_result,
                single_class=is_thyroid,
            )
            semseg_mask_pred_results.append(semseg_mask_pred_result)  # H x W
            # import cv2
            # import numpy as np
            # print(semseg_mask_pred_result.shape)
            # save_image = (semseg_mask_pred_result.cpu().numpy() / np.max(semseg_mask_pred_result.cpu().numpy()) * 255).astype(np.uint8)
            # cv2.imwrite(f'semseg_mask_pred_result_{idx}.png', save_image)
            # exit()

        for i in range(len(mask_pred_results)):
            # upsample masks
            # print("mask pred result shape: ", mask_pred_results[i].shape)
            mask_pred_results[i] = F.interpolate(
                mask_pred_results[i][None,],
                size=(images.tensor.shape[-2], images.tensor.shape[-1]),
                mode="bilinear",
                align_corners=False,
            )[
                0
            ]  # 1 x H x W

        # print(f'Predicted {len(class_pred_results)} classes, {len(mask_pred_results)} masks')
        processed_results = []
        for (
            mask_pred_result,
            class_pred_result,
            pred_score,
            semseg_mask_pred_result,
            input_per_image,
            image_size,
        ) in zip(
            mask_pred_results,
            class_pred_results,
            pred_scores,
            semseg_mask_pred_results,
            batched_inputs,
            images.image_sizes,
        ):
            height = input_per_image.get("height", image_size[0])
            width = input_per_image.get("width", image_size[1])
            processed_results.append({})

            # print("mask pred result shape: ", mask_pred_result.shape)
            mask_pred_result = retry_if_cuda_oom(sem_seg_postprocess)(
                mask_pred_result, image_size, height, width
            )
            # print("mask pred result shape: ", mask_pred_result.shape)
            processed_results[-1]["grounding_mask"] = mask_pred_result
            processed_results[-1]["grounding_class"] = class_pred_result
            processed_results[-1]["grounding_score"] = pred_score
            processed_results[-1]["semseg_mask"] = semseg_mask_pred_result
            processed_results[-1]["num_classes"] = num_classes

            # Diagnostic for "should we add SupCon on class_embed?". Grab
            # the per-query class_embed (== pred_captions, verified via
            # attention_data_struct_seemv1.predict_name_matcher: both
            # pred_captions and pred_logits index the same queries_object
            # slice of `class_embed = decoder_output @ self.class_embed`),
            # plus the predicted foreground class and a mask-area proxy
            # for query "activeness". GroundingEvaluatorPolyp buckets these
            # by predicted class and reports intra/inter-class mean cosine.
            # Reading: intra ≫ inter ⇒ head geometry already separated, so
            # SupCon unlikely to help. intra ~ inter ⇒ flat geometry, so
            # SupCon could pull benign/malignant clusters apart.
            with torch.no_grad():
                _pred_caps = outputs.get("pred_captions", None)
                if _pred_caps is not None:
                    _ce = _pred_caps[idx]  # (Q, D)
                    _ce_norm = _ce / (_ce.norm(dim=-1, keepdim=True) + 1e-7)
                    _logits_full = outputs["pred_logits"][idx]  # (Q, C+1)
                    # argmax over foreground classes only (drop trailing
                    # background slot) so we get "which fg class does this
                    # query bet on, regardless of how strong the bet is".
                    _pred_cls_q = _logits_full[..., :-1].argmax(dim=-1)  # (Q,)
                    _conf_q = _logits_full.softmax(dim=-1).max(dim=-1)[0]  # (Q,)
                    # Mask-area activeness gate: queries that don't fire on
                    # this image carry no class evidence — including them
                    # in the cosine pool just measures random-init noise.
                    _m_sig = outputs["pred_masks"][idx].sigmoid()  # (Q, H, W)
                    _area_frac = (_m_sig > 0.5).flatten(1).float().mean(-1)  # (Q,)
                    _gt_cls = -1
                    if "instances" in batch_per_image and len(
                        batch_per_image["instances"].gt_classes
                    ) > 0:
                        _gt_cls = int(
                            batch_per_image["instances"].gt_classes[0].item()
                        )
                    processed_results[-1]["class_embed_diag"] = {
                        "class_embed": _ce_norm.detach().cpu(),
                        "pred_class": _pred_cls_q.detach().cpu(),
                        "conf": _conf_q.detach().cpu(),
                        "area_frac": _area_frac.detach().cpu(),
                        "gt_class": _gt_cls,
                    }
            # compute bbox
            # bbox = BitMasks(mask_pred_result > 0).get_bounding_boxes()
            # bbox = BoxMode.convert(bbox.tensor, BoxMode.XYXY_ABS, BoxMode.XYWH_ABS)
            # processed_results[-1]['grounding_box'] = bbox
        # exit()
        return processed_results

    def evaluate_grounding_sptial(self, batched_inputs, mode):
        images = [x["image"].to(self.device) for x in batched_inputs]
        images = [(x - self.pixel_mean) / self.pixel_std for x in images]
        images = ImageList.from_tensors(images, self.size_divisibility)
        assert (
            len(images.tensor) == 1
        ), "grounding evaluation only support single batch size now"

        extra = {}
        dilation = 3
        pos_masks = (
            batched_inputs[0]["spatial_query"]["rand_shape"].to(self.device)
        ).unbind(0)
        pos_masks = ImageList.from_tensors(pos_masks, self.size_divisibility).tensor
        pos_masks = (
            F.conv2d(pos_masks.float(), self.dilation_kernel, padding=dilation // 2) > 0
        ).unbind(0)

        neg_masks = (
            batched_inputs[0]["spatial_query"]["rand_shape"].to(self.device) & False
        ).unbind(0)
        neg_masks = ImageList.from_tensors(
            neg_masks, self.size_divisibility
        ).tensor.unbind(0)

        mask_pred_results = []
        for idx, batch_per_image in enumerate(batched_inputs):
            grd_texts = batch_per_image["groundings"]["texts"]
            grd_masks = []
            for idx2, anno_text in enumerate(grd_texts):
                extra.update(
                    {
                        "spatial_query_pos_mask": [pos_masks[idx2]],
                        "spatial_query_neg_mask": [neg_masks[idx2]],
                    }
                )

                gtext = (
                    self.sem_seg_head.predictor.lang_encoder.get_text_token_embeddings(
                        [anno_text[0]], name="grounding", token=False, norm=False
                    )
                )
                token_emb = gtext["token_emb"]
                tokens = gtext["tokens"]

                grd_emb = token_emb[0][tokens["attention_mask"].bool()[0]]
                non_zero_query_mask = torch.zeros(
                    grd_emb[:, None].shape[:-1],
                    dtype=torch.bool,
                    device=grd_emb.device,
                )
                extra["grounding_tokens"] = grd_emb[:, None]
                extra["grounding_nonzero_mask"] = non_zero_query_mask.t()

                assert (
                    len(images.tensor) == 1
                ), "grounding evaluation only support single batch size now"
                features = self.backbone(images.tensor)
                outputs = self.sem_seg_head(
                    features, extra=extra, task="grounding_eval"
                )

                pred_gmasks = outputs["pred_gmasks"][idx]
                v_emb = outputs["pred_gtexts"][idx]
                t_emb = gtext["class_emb"]

                t_emb = t_emb / (t_emb.norm(dim=-1, keepdim=True) + 1e-7)
                v_emb = v_emb / (v_emb.norm(dim=-1, keepdim=True) + 1e-7)

                temperature = self.sem_seg_head.predictor.lang_encoder.logit_scale
                out_prob = vl_similarity(v_emb, t_emb, temperature=temperature)

                matched_id = out_prob.max(0)[1]
                grd_masks += [pred_gmasks[matched_id, :, :]]
                # grd_masks += [outputs['prev_mask'][0]]

            mask_pred_results += [torch.cat(grd_masks)]

        # comment for multi object inference.
        # mask_pred_results = []
        # for idx, batch_per_image in enumerate(batched_inputs):
        #     grd_texts = batch_per_image['groundings']['texts']
        #     grd_texts = [x[0] for x in grd_texts]

        #     gtext = self.sem_seg_head.predictor.lang_encoder.get_text_token_embeddings(grd_texts, name='grounding', token=False, norm=False)
        #     token_emb = gtext['token_emb']
        #     tokens = gtext['tokens']
        #     query_emb = token_emb[tokens['attention_mask'].bool()]
        #     non_zero_query_mask = torch.zeros(query_emb[:,None].shape[:-1], dtype=torch.bool, device=query_emb.device)

        #     extra['grounding_tokens'] = query_emb[:,None]
        #     extra['grounding_nonzero_mask'] = non_zero_query_mask.t()

        #     features = self.backbone(images.tensor)
        #     outputs = self.sem_seg_head(features, extra=extra, task='grounding_eval')

        #     pred_gmasks = outputs['pred_gmasks'][idx]
        #     v_emb = outputs['pred_gtexts'][idx]
        #     t_emb = gtext['class_emb']

        #     t_emb = t_emb / (t_emb.norm(dim=-1, keepdim=True) + 1e-7)
        #     v_emb = v_emb / (v_emb.norm(dim=-1, keepdim=True) + 1e-7)

        #     temperature = self.sem_seg_head.predictor.lang_encoder.logit_scale
        #     out_prob = vl_similarity(v_emb, t_emb, temperature=temperature)

        #     matched_id = out_prob.max(0)[1]
        #     mask_pred_results += [pred_gmasks[matched_id,:,:]]

        for i in range(len(mask_pred_results)):
            # upsample masks
            mask_pred_results[i] = F.interpolate(
                mask_pred_results[i][None,],
                size=(images.tensor.shape[-2], images.tensor.shape[-1]),
                mode="bilinear",
                align_corners=False,
            )[0]

        processed_results = []
        for mask_pred_result, input_per_image, image_size in zip(
            mask_pred_results, batched_inputs, images.image_sizes
        ):
            height = input_per_image.get("height", image_size[0])
            width = input_per_image.get("width", image_size[1])
            processed_results.append({})

            mask_pred_result = retry_if_cuda_oom(sem_seg_postprocess)(
                mask_pred_result, image_size, height, width
            )
            processed_results[-1]["grounding_mask"] = mask_pred_result

        return processed_results

    def prepare_targets(self, batched_inputs, images):
        h_pad, w_pad = images.tensor.shape[-2:]
        new_targets = []
        for idx, batch_per_image in enumerate(batched_inputs):
            target_dict = {}
            if self.task_switch["mask"]:  # true
                targets_per_image = batch_per_image["instances"].to(self.device)
                # pad gt
                gt_masks = targets_per_image.gt_masks.tensor
                padded_masks = torch.zeros(
                    (gt_masks.shape[0], h_pad, w_pad),
                    dtype=gt_masks.dtype,
                    device=gt_masks.device,
                )
                padded_masks[:, : gt_masks.shape[1], : gt_masks.shape[2]] = gt_masks

                gt_boxes = targets_per_image.gt_boxes.tensor
                ratio = torch.tensor([w_pad, h_pad, w_pad, h_pad]).to(gt_boxes.device)[
                    None, :
                ]
                gt_boxes = gt_boxes / ratio
                xc, yc, w, h = (
                    (gt_boxes[:, 0] + gt_boxes[:, 2]) / 2,
                    (gt_boxes[:, 1] + gt_boxes[:, 3]) / 2,
                    gt_boxes[:, 2] - gt_boxes[:, 0],
                    gt_boxes[:, 3] - gt_boxes[:, 1],
                )
                gt_boxes = torch.stack([xc, yc, w, h]).permute(1, 0)  # shape n x 4

                target_dict.update(
                    {
                        "labels": targets_per_image.gt_classes,  # shape n
                        "is_things": targets_per_image.is_things,  # shape n
                        "masks": padded_masks,  # shape n x h x w
                        "boxes": gt_boxes,  # shape n x 4,
                        "file_name": batch_per_image["file_name"],
                    }
                )

            if self.task_switch["spatial"]:  # true
                # prepare targets for spatial query
                target_dict["gt_spatial_masks"] = batch_per_image["spatial_query"][
                    "gt_masks"
                ]  # shape n x h x w

            if self.task_switch["grounding"]:  # true
                grd_masks = batch_per_image["groundings"]["masks"]  # shape n x h x w
                grd_texts = batch_per_image["groundings"]["texts"]  # list of n strings
                grd_hash = batch_per_image["groundings"]["hash"]  # array of n hashes
                grd_task = batch_per_image["groundings"]["mode"]  # 'class' for thyroid

                if len(grd_masks) == 0:
                    padded_masks = None
                else:
                    padded_masks = torch.zeros(
                        (grd_masks.shape[0], h_pad, w_pad),
                        dtype=grd_masks.dtype,
                        device=grd_masks.device,
                    )
                    padded_masks[:, : grd_masks.shape[1], : grd_masks.shape[2]] = (
                        grd_masks
                    )

                # tokenize the grouding texts, set attributes "grounding_tokens_embeddings" as a dict with keys "tokens", "token_emb", "class_emb"
                # tokens is a dictionary with keys "input_ids", "attention_mask" each with shape n x max_token_num
                # token_emb is a tensor with shape n x max_token_num x 512
                # class_emb is a tensor with shape n x 512
                gtext = (
                    self.sem_seg_head.predictor.lang_encoder.get_text_token_embeddings(
                        grd_texts, name="grounding", token=False, norm=False
                    )
                )
                token_emb = gtext[
                    "token_emb"
                ]  # shape n x max_token_num x 512 ( 1 x 77 x 512 for thyroid)
                class_emb_ = gtext["class_emb"]  # shape n x 512 (1 x 512 for thyroid)
                tokens = gtext["tokens"]  # shape n x 512 (1 x 512 for thyroid)

                unique_hash_id = np.unique(grd_hash, return_index=True)[
                    1
                ]  # list of unique hash indices length = n_prompt_unique
                selected_mask = np.zeros(len(grd_hash)).astype(bool)
                selected_mask[unique_hash_id] = (
                    True  # binary mask of length n, True for the first index of each unique hash
                )

                selected_token_emb = token_emb[
                    selected_mask
                ]  # shape n_prompt_unique x max_token_num x 512 (1 x 77 x 512 for thyroid)
                selected_attn_mask = tokens["attention_mask"][
                    selected_mask
                ]  # shape n_prompt_unique x max_token_num (1 x 77 for thyroid)
                query_emb = selected_token_emb[
                    selected_attn_mask.bool()
                ]  # shape total_n_tokens_selected x 512
                class_idx = (
                    tokens["attention_mask"].sum(dim=-1) - 1
                )  # shape n_prompt_unique (tensor storing the index of the last non-padding token for each prompt)
                class_idx = torch.stack(
                    (
                        torch.arange(len(class_idx), device=class_idx.device),
                        class_idx,
                    )
                ).tolist()  # shape n_prompt_unique x 2 (tensor storing the index of the last non-padding token for each prompt and the index of the last non-padding token)
                class_emb_dep = token_emb[
                    class_idx
                ]  # select the embedding of the last non-padding token for each prompt, shape n_prompt_unique x 512 (1 x 512 for thyroid)
                class_emb = class_emb_  # keep shape n x 512 to match number of masks
                target_dict["grounding_masks"] = padded_masks  # shape n x h x w
                target_dict["grounding_query_embs"] = (
                    query_emb  # shape total_n_tokens_selected x 512
                )
                target_dict["grounding_class_embs"] = (
                    class_emb  # shape n x 512 
                )
                target_dict["grounding_hash"] = grd_hash  # array of n hashes
                target_dict["grounding_task"] = grd_task  # 'class' for thyroid

            new_targets.append(target_dict)
        return new_targets

    def prepare_next_spaital_mask(self, outputs, batched_inputs, mode="best"):
        # outputs:
        # pred_logits: B x 101 x n_class (index from predictions_class)
        # pred_masks: B x 101 x H1 x W1 (index from predictions_mask with query_object)
        # pred_gmasks: B x 101 x H1 x W1 (index from predictions_gmasks with query_grounding)
        # pred_smasks: B x (3 x max_n) x H1 x W1 (index from predictions_smasks with query_spatial)
        # pred_captions: B x 101 x 512 (index from predictions_caption with query_object)
        # pred_gtexts: B x 101 x 512 (index from predictions_caption with query_grounding)
        # pred_stexts: B x (3 x max_n) x 512 (index from predictions_caption with query_spatial)
        # pred_smaskembs: B x (3 x max_n) x 512 (index from predictions_maskemb with query_spatial)
        # pred_pspatials: B x max_n x 512 (index from predictions_pspatials with all)
        # pred_nspatials: B x max_n x 512 (index from predictions_nspatials with all)
        # prev_mask: B x max_n x H1 x W1
        gt_masks = [
            batched_inputs[i]["spatial_query"]["gt_masks"]
            for i in range(len(batched_inputs))
        ]
        gt_masks = Spatial_ImageList.from_tensors(
            gt_masks, self.size_divisibility
        ).tensor

        pred_masks = (
            F.interpolate(
                outputs["prev_mask"],
                size=gt_masks.shape[-2:],
                mode="bilinear",
                align_corners=False,
            ).sigmoid()
            > 0.5
        )  # B x max_n x H x W
        prev_masks = nn.utils.rnn.pad_sequence(
            outputs["spatial_query_pos_mask"],
            padding_value=False,
            batch_first=True,
        ) | nn.utils.rnn.pad_sequence(
            outputs["spatial_query_neg_mask"],
            padding_value=False,
            batch_first=True,
        )  # B x max_n x H x W

        fn = (
            gt_masks & (~(gt_masks & pred_masks)) & (~prev_masks)
        )  # fn: False Negative, gt:1, pred:0, prev:0
        fp = (~gt_masks & pred_masks) & (
            ~prev_masks
        )  # fp: False Positive, gt:0, pred:1, prev:0

        # compute iou between gt and pred
        iou = (gt_masks & pred_masks).sum(list(range(2, len(fn.shape)))) / (
            (gt_masks | pred_masks).sum(dim=list(range(2, len(fn.shape)))) + 1e-8
        )  # B x max_n
        fn_sum = fn.sum(dim=list(range(2, len(fn.shape))))  # B x max_n
        fp_sum = fp.sum(dim=list(range(2, len(fp.shape))))  # B x max_n

        is_postive = fn_sum > fp_sum
        select_mask = torch.zeros_like(fn)
        select_mask[is_postive] = fn[is_postive]
        select_mask[~is_postive] = fp[~is_postive]
        # is_postive = torch.ones(len(fn_sum), device=torch.cuda.current_device()).bool()

        # conv implementation
        bs, ns, h, w = select_mask.shape
        mask_dt = (
            distance_transform(
                (
                    ~F.pad(select_mask, pad=(1, 1, 1, 1), mode="constant", value=0)
                ).float()
            )[:, :, 1:-1, 1:-1]
        ).reshape(bs * ns, -1)
        if mode == "best":
            max_xy_idx = torch.stack(
                [torch.arange(bs * ns), mask_dt.max(dim=-1)[1].cpu()]
            ).tolist()
        elif mode == "best_random":
            max_xy_idx = torch.stack(
                [
                    torch.arange(bs * ns),
                    torch.cat(
                        [
                            (mask_dt[i] > 0).nonzero()[
                                torch.randint(0, len((mask_dt[i] > 0).nonzero()), (1,))
                            ][0]
                            for i in range(len(mask_dt))
                        ]
                    ).cpu(),
                ]
            ).tolist()
        next_mask = torch.zeros(
            gt_masks.shape, device=torch.cuda.current_device()
        ).bool()
        next_mask = next_mask.view(bs * ns, -1)
        next_mask[max_xy_idx] = True
        next_mask = next_mask.reshape((bs * ns, 1, h, w)).float()
        dilation = 3
        next_mask = (
            F.conv2d(next_mask, self.dilation_kernel, padding=dilation // 2).reshape(
                bs, ns, h, w
            )
            > 0
        )

        # determine whether next mask is zero
        keep = iou < 0.925
        next_mask = next_mask & keep.view(bs, ns, 1, 1)

        pos_mask = []
        neg_mask = []
        for idx, ip in enumerate(is_postive):
            mask_len = len(outputs["spatial_query_pos_mask"][idx])
            pos_mask += [
                outputs["spatial_query_pos_mask"][idx]
                | (next_mask[idx][:mask_len] & ip[:mask_len, None, None])
            ]
            neg_mask += [
                outputs["spatial_query_neg_mask"][idx]
                | (next_mask[idx][:mask_len] & (~ip[:mask_len, None, None]))
            ]

        if "false_positive_mask" in outputs:
            fp = outputs["false_positive_mask"] | fp
        return {
            "spatial_query_pos_mask": pos_mask,
            "spatial_query_neg_mask": neg_mask,
            "false_positive_mask": fp,
        }

    def semantic_inference(self, mask_cls, mask_pred):
        mask_cls = F.softmax(mask_cls, dim=-1)[..., :-1]
        mask_pred = mask_pred.sigmoid()
        semseg = torch.einsum("qc,qhw->chw", mask_cls, mask_pred)
        return semseg

    def panoptic_inference(self, mask_cls, mask_pred):
        scores, labels = F.softmax(mask_cls, dim=-1).max(-1)
        mask_pred = mask_pred.sigmoid()

        keep = labels.ne(self.sem_seg_head.num_classes) & (
            scores > self.object_mask_threshold
        )
        cur_scores = scores[keep]
        cur_classes = labels[keep]
        cur_masks = mask_pred[keep]
        cur_mask_cls = mask_cls[keep]
        cur_mask_cls = cur_mask_cls[:, :-1]

        cur_prob_masks = cur_scores.view(-1, 1, 1) * cur_masks

        h, w = cur_masks.shape[-2:]
        panoptic_seg = torch.zeros((h, w), dtype=torch.int32, device=cur_masks.device)
        segments_info = []

        current_segment_id = 0

        if cur_masks.shape[0] == 0:
            # We didn't detect any mask :(
            return panoptic_seg, segments_info
        else:
            # take argmax
            cur_mask_ids = cur_prob_masks.argmax(0)
            stuff_memory_list = {}
            for k in range(cur_classes.shape[0]):
                pred_class = cur_classes[k].item()
                isthing = (
                    pred_class
                    in self.metadata.thing_dataset_id_to_contiguous_id.values()
                )
                mask_area = (cur_mask_ids == k).sum().item()
                original_area = (cur_masks[k] >= 0.5).sum().item()
                mask = (cur_mask_ids == k) & (cur_masks[k] >= 0.5)

                if mask_area > 0 and original_area > 0 and mask.sum().item() > 0:
                    if mask_area / original_area < self.overlap_threshold:
                        continue

                    # merge stuff regions
                    if not isthing:
                        if int(pred_class) in stuff_memory_list.keys():
                            panoptic_seg[mask] = stuff_memory_list[int(pred_class)]
                            continue
                        else:
                            stuff_memory_list[int(pred_class)] = current_segment_id + 1

                    current_segment_id += 1
                    panoptic_seg[mask] = current_segment_id

                    segments_info.append(
                        {
                            "id": current_segment_id,
                            "isthing": bool(isthing),
                            "category_id": int(pred_class),
                        }
                    )

            return panoptic_seg, segments_info

    def instance_inference(self, mask_cls, mask_pred, box_pred):
        # mask_pred is already processed to have the same shape as original input
        image_size = mask_pred.shape[-2:]

        # [Q, K]
        scores = F.softmax(mask_cls, dim=-1)[:, :-1]
        labels = (
            torch.arange(self.sem_seg_head.num_classes, device=self.device)
            .unsqueeze(0)
            .repeat(self.num_queries, 1)
            .flatten(0, 1)
        )
        # scores_per_image, topk_indices = scores.flatten(0, 1).topk(self.num_queries, sorted=False)

        test_topk_per_image = min(
            scores.flatten(0, 1).shape[0], self.test_topk_per_image
        )  # so that out of range error won't happen
        scores_per_image, topk_indices = scores.flatten(0, 1).topk(
            test_topk_per_image, sorted=False
        )

        labels_per_image = labels[topk_indices]
        topk_indices = topk_indices // self.sem_seg_head.num_classes
        # mask_pred = mask_pred.unsqueeze(1).repeat(1, self.sem_seg_head.num_classes, 1).flatten(0, 1)
        mask_pred = mask_pred[topk_indices]
        if box_pred is not None:
            box_pred = box_pred[topk_indices]

        # if this is panoptic segmentation, we only keep the "thing" classes
        if self.panoptic_on:
            keep = torch.zeros_like(scores_per_image).bool()
            for i, lab in enumerate(labels_per_image):
                keep[i] = (
                    lab in self.metadata.thing_dataset_id_to_contiguous_id.values()
                )

            scores_per_image = scores_per_image[keep]
            labels_per_image = labels_per_image[keep]
            mask_pred = mask_pred[keep]

            if box_pred is not None:
                box_pred = box_pred[keep]

        result = Instances(image_size)
        # mask (before sigmoid)
        result.pred_masks = (mask_pred > 0).float()
        # result.pred_boxes = Boxes(torch.zeros(mask_pred.size(0), 4))
        # Uncomment the following to get boxes from masks (this is slow)

        if box_pred is not None:
            result.pred_boxes = BitMasks(mask_pred > 0).get_bounding_boxes()
        else:
            result.pred_boxes = Boxes(torch.zeros(mask_pred.size(0), 4))

        # calculate average mask prob
        mask_scores_per_image = (
            mask_pred.sigmoid().flatten(1) * result.pred_masks.flatten(1)
        ).sum(1) / (result.pred_masks.flatten(1).sum(1) + 1e-6)
        result.scores = scores_per_image * mask_scores_per_image
        result.pred_classes = labels_per_image

        return result

    def prepare_targets4query(self, targets, images, topk=5):
        h_pad, w_pad = images.tensor.shape[-2:]
        new_targets = []
        new_queries = []
        for targets_per_image in targets:
            # we randomly sample maximally topk concepts
            unique_target_classes = [
                k for k in set(targets_per_image.gt_classes.tolist())
            ]
            selected_target_classes = random.sample(
                unique_target_classes, min(topk, len(unique_target_classes))
            )
            new_targets_per_image = []
            new_queries_per_image = []
            for clss in selected_target_classes:
                indices = (targets_per_image.gt_classes == clss).nonzero().view(-1)
                # pad gt
                gt_masks = targets_per_image.gt_masks[indices]
                padded_masks = torch.zeros(
                    (gt_masks.shape[0], h_pad, w_pad),
                    dtype=gt_masks.dtype,
                    device=gt_masks.device,
                )
                padded_masks[:, : gt_masks.shape[1], : gt_masks.shape[2]] = gt_masks

                # convert class into concept name and then token seq
                self.sem_seg_head.predictor.lang_encoder.get_text_embeddings(
                    [COCO_PANOPTIC_CLASSES[clss]], name="grounding"
                )
                query = getattr(
                    self.sem_seg_head.predictor.lang_encoder,
                    "grounding_text_embeddings",
                )

                new_targets.append(
                    {
                        "labels": targets_per_image.gt_classes[indices],
                        "masks": padded_masks,
                    }
                )
                new_queries_per_image.append(query)
            new_queries.append(new_queries_per_image)

        return new_targets, new_queries


@register_model
def get_seem_model(cfg, **kwargs):
    return GeneralizedSEEM(cfg)
