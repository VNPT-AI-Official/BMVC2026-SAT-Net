# --------------------------------------------------------
# X-Decoder -- Generalized Decoding for Pixel, Image, and Language
# Copyright (c) 2022 Microsoft
# Licensed under The MIT License [see LICENSE for details]
# Modified by Xueyan Zou (xueyan@cs.wisc.edu)
# --------------------------------------------------------

# Copyright (c) Facebook, Inc. and its affiliates.
# Modified by Bowen Cheng from https://github.com/facebookresearch/detr/blob/master/models/detr.py
"""
MaskFormer criterion.
"""
import cv2
import numpy as np
import logging

import torch
import torch.nn.functional as F
from torch import nn

from detectron2.utils.comm import get_world_size
from timm.loss import SoftTargetCrossEntropy
from .point_features import (
    get_uncertain_point_coords_with_randomness,
    get_boundary_aware_point_coords, get_boundary_aware_point_coords_v2, get_boundary_aware_point_coords_v3,
    point_sample,
)

from ..language.loss import (
    ql_multi_contrastive_loss,
    image_text_contrastive_loss_queue,
    vl_similarity,
    all_gather_grad,
)
from ..utils.misc import (
    is_dist_avail_and_initialized,
    nested_tensor_from_tensor_list,
    _max_by_axis,
)
from ..utils import box_ops

# from image2html.visualizer import VL


def dice_loss(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    num_masks: float,
):
    """
    Compute the DICE loss, similar to generalized IOU for masks
    Args:
        inputs: A float tensor of arbitrary shape.
                The predictions for each example.
        targets: A float tensor with the same shape as inputs. Stores the binary
                 classification label for each element in inputs
                (0 for the negative class and 1 for the positive class).
    """
    inputs = inputs.sigmoid()
    inputs = inputs.flatten(1)
    numerator = 2 * (inputs * targets).sum(-1)
    denominator = inputs.sum(-1) + targets.sum(-1)
    loss = 1 - (numerator + 1) / (denominator + 1)
    return loss.sum() / num_masks


dice_loss_jit = torch.jit.script(dice_loss)  # type: torch.jit.ScriptModule


def boundary_dice_loss(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    boundaries: torch.Tensor,
    num_masks: float,
):
    """
    Compute DICE loss explicitly over structurally critical boundary regions
    """
    inputs = inputs.sigmoid()
    
    # Flatten arrays
    inputs = inputs.flatten(1)
    targets = targets.flatten(1)
    boundaries = boundaries.flatten(1)
    if boundaries.sum() == 0:
        boundaries = torch.ones_like(boundaries, device=inputs.device)
    
    inputs_b = inputs * boundaries
    targets_b = targets * boundaries
    
    numerator = 2 * (inputs_b * targets_b).sum(-1)
    denominator = inputs_b.sum(-1) + targets_b.sum(-1)
    
    loss = 1 - (numerator + 1) / (denominator + 1)
    return loss.sum() / num_masks


def sigmoid_ce_loss(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    num_masks: float,
):
    """
    Args:
        inputs: A float tensor of arbitrary shape.
                The predictions for each example.
        targets: A float tensor with the same shape as inputs. Stores the binary
                 classification label for each element in inputs
                (0 for the negative class and 1 for the positive class).
    Returns:
        Loss tensor
    """
    loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")

    return loss.mean(1).sum() / num_masks


sigmoid_ce_loss_jit = torch.jit.script(sigmoid_ce_loss)  # type: torch.jit.ScriptModule


def calculate_uncertainty(logits):
    """
    We estimate uncerainty as L1 distance between 0.0 and the logit prediction in 'logits' for the
        foreground class in `classes`.
    Args:
        logits (Tensor): A tensor of shape (R, 1, ...) for class-specific or
            class-agnostic, where R is the total number of predicted masks in all images and C is
            the number of foreground classes. The values are logits.
    Returns:
        scores (Tensor): A tensor of shape (R, 1, ...) that contains uncertainty scores with
            the most uncertain locations having the highest uncertainty score.
    """
    assert logits.shape[1] == 1
    gt_class_logits = logits.clone()
    return -(torch.abs(gt_class_logits))


class SetCriterion(nn.Module):
    """This class computes the loss for DETR.
    The process happens in two steps:
        1) we compute hungarian assignment between ground truth boxes and the outputs of the model
        2) we supervise each pair of matched ground-truth / prediction (supervise class and box)
    """

    def __init__(
        self,
        num_classes,
        matcher,
        weight_dict,
        eos_coef,
        top_x_layers,
        losses,
        num_points,
        oversample_ratio,
        importance_sample_ratio,
        grounding_weight,
        class_weights=None,
        semantic_class_weights=None,
        focal_gamma=0.0,
        pool_sizes=None,
        num_object_queries=None,
        boundary_kernel_size=3,
        class_embed_contrastive_temperature=0.1,
    ):
        """Create the criterion.
        Parameters:
            num_classes: number of object categories, omitting the special no-object category
            matcher: module able to compute a matching between targets and proposals
            weight_dict: dict containing as key the names of the losses and as values their relative weight.
            eos_coef: relative classification weight applied to the no-object category
            losses: list of all the losses to be applied. See get_loss for list of available losses.
        """
        super().__init__()
        self.num_classes = num_classes  # 2 for thyroid
        self.matcher = matcher  # HungarianMatcher

        # NOTE: previously this block mirrored `loss_grounding_dice_X` weights
        # to `loss_grounding_boundary_X`. That was a bug: it silently overrode
        # the YAML's GBOUNDARY_WEIGHT (which `seem_model_v1.from_config`
        # plumbs through `loss_weights["grounding"]["boundary"]`). The mirror
        # has been removed — boundary weight now comes from the YAML knob.
        self.weight_dict = weight_dict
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
        self.eos_coef = eos_coef  # 0.1
        self.top_x_layers = top_x_layers
        # top_x_layers = {'mask': 10, 'grounding': 10, 'openimage': 10, 'spatial': 10}
        self.losses = (
            losses  # ['labels', 'masks', 'contrastive', 'spatials', 'groundings']
        )
        empty_weight = torch.ones(self.num_classes + 1)  # one for background
        empty_weight[-1] = self.eos_coef
        # Class-balanced CE: per-fg-class weights override the default 1.0s.
        if class_weights is not None and len(class_weights) > 0:
            assert len(class_weights) == self.num_classes, (
                f"class_weights length {len(class_weights)} != num_classes {self.num_classes}"
            )
            empty_weight[: self.num_classes] = torch.as_tensor(
                list(class_weights), dtype=empty_weight.dtype
            )
        self.class_weights = (
            list(class_weights) if class_weights is not None and len(class_weights) > 0 else None
        )
        # Separate per-pixel weights for loss_semantic. loss_labels operates at
        # instance granularity (one CE per matched query) so its imbalance is
        # set by instance counts; loss_semantic operates at pixel granularity
        # so its imbalance is set by pixel areas. These can differ
        # substantially. If semantic_class_weights is None, fall back to
        # class_weights for backwards compatibility.
        if semantic_class_weights is not None and len(semantic_class_weights) > 0:
            assert len(semantic_class_weights) == self.num_classes, (
                f"semantic_class_weights length {len(semantic_class_weights)} "
                f"!= num_classes {self.num_classes}"
            )
            self.semantic_class_weights = list(semantic_class_weights)
        else:
            self.semantic_class_weights = self.class_weights
        self.register_buffer("empty_weight", empty_weight)

        # pointwise mask loss parameters
        self.num_points = num_points  # 12544
        self.oversample_ratio = oversample_ratio  # 3.0
        self.importance_sample_ratio = importance_sample_ratio  # 0.75
        # Width (in logit-grid pixels) of the boundary band that
        # `get_boundary_aware_point_coords_v3` builds via morphological
        # gradient. 3 -> 1-px band (default), 5 -> 2-px band — a more
        # forgiving signal when the model isn't pixel-aligned yet.
        self.boundary_kernel_size = int(boundary_kernel_size)

        # grounding
        self.grounding_weight = grounding_weight  # {'text': 2.0, 'class': 0.5}

        # Focal-loss exponent for loss_labels. gamma=0 → vanilla weighted CE
        # (current behavior, backwards-compatible). gamma>0 → multiplies the
        # per-query CE by (1 - p_target)^gamma, downweighting easy
        # (confidently-correct) predictions so the gradient focuses on the
        # remaining mistakes. Standard value: 2.0 (RetinaNet).
        self.focal_gamma = float(focal_gamma)

        # SupCon temperature for loss_class_embed_contrastive. Smaller → sharper
        # contrast (steeper push/pull); 0.1 is the SupCon-paper default.
        self.class_embed_contrastive_temperature = float(class_embed_contrastive_temperature)

        # Per-query pool assignment for `loss_pool_class`. Each query is
        # statically assigned to one fg class's pool, in contiguous bands.
        # `pool_sizes` is a list summing to `num_object_queries`. If unset,
        # falls back to equal partition. If `num_object_queries` is also
        # unset, the pool assignment will be computed lazily from runtime
        # tensor shapes (less efficient but works for default configs).
        self.pool_sizes = list(pool_sizes) if pool_sizes is not None else None
        self.num_object_queries = num_object_queries
        # Precompute the per-query class buffer when possible.
        if self.num_object_queries is not None:
            self.register_buffer(
                "pool_q_class",
                self._compute_pool_q_class(self.num_object_queries),
                persistent=False,
            )
        else:
            self.pool_q_class = None

    def _compute_pool_q_class(self, num_queries: int) -> torch.Tensor:
        """Build a [num_queries] tensor mapping each query index to its pool's
        fg class index, given self.pool_sizes (or equal partition fallback)."""
        if self.pool_sizes is not None:
            assert sum(self.pool_sizes) == num_queries, (
                f"pool_sizes sum {sum(self.pool_sizes)} != num_queries {num_queries}"
            )
            sizes = self.pool_sizes
        else:
            per_class = num_queries // self.num_classes
            sizes = [per_class] * self.num_classes
            sizes[-1] = num_queries - per_class * (self.num_classes - 1)
        q_class = torch.zeros(num_queries, dtype=torch.long)
        start = 0
        for c, s in enumerate(sizes):
            q_class[start:start + s] = c
            start += s
        return q_class

    def loss_labels(self, outputs, targets, indices, num_masks, layer_id, extra):
        """Classification loss (NLL)
        targets dicts must contain the key "labels" containing a tensor of dim [nb_target_boxes]
        """
        if layer_id > self.top_x_layers["mask"]:
            # Return a zero-tensor that participates in the autograd graph
            # (rather than a Python int) so DDP can find the unused parameters
            # and the loss-sum semantics stay consistent across branches.
            return {"loss_mask_ce_0": outputs["pred_logits"].sum() * 0.0}

        if indices is None or len(targets) == 0:
            loss_ce = outputs["pred_logits"].sum() * 0.0
            losses = {"loss_mask_ce_0": loss_ce}
            return losses

        assert "pred_logits" in outputs
        src_logits = outputs["pred_logits"].type(self.empty_weight.dtype)

        idx = self._get_src_permutation_idx(
            indices
        )  # flatten batch_indices, query_object_indices
        target_classes_o = torch.cat(
            [t["labels"][J] for t, (_, J) in zip(targets, indices)]
        )  # flatten gt classes
        target_classes = torch.full(
            src_logits.shape[:2],
            self.num_classes,
            dtype=torch.int64,
            device=src_logits.device,
        )  # B x num_queries, fill with background class
        target_classes[idx] = (
            target_classes_o  # fill the matched indices with the gt classes, the rest are background
        )

        if src_logits.shape[2] == self.num_classes + 1:
            empty_weight = (
                torch.ones(self.num_classes + 1)
                .to(src_logits.device)
                .type(self.empty_weight.dtype)
            )
            empty_weight[-1] = self.eos_coef
            if self.class_weights is not None:
                empty_weight[: self.num_classes] = torch.as_tensor(
                    self.class_weights, dtype=empty_weight.dtype, device=empty_weight.device
                )
        else:
            empty_weight = (
                torch.ones(self.num_classes + 1000 + 1)
                .to(src_logits.device)
                .type(self.empty_weight.dtype)
            )
            empty_weight[self.num_classes] = self.eos_coef
            if self.class_weights is not None:
                empty_weight[: self.num_classes] = torch.as_tensor(
                    self.class_weights, dtype=empty_weight.dtype, device=empty_weight.device
                )

        # print("classification loss: ", src_logits.shape, target_classes.shape, empty_weight.shape, torch.unique(target_classes), [torch.sum(target_classes == i) for i in range(self.num_classes + 1)], empty_weight)
        if self.focal_gamma > 0.0:
            # Focal-weighted CE: per-query CE × (1 - p_target)^gamma.
            #
            # Why: with eos_coef=0.1 and most queries unmatched, the bulk of
            # the gradient signal comes from confidently-correct bg
            # predictions. Focal scaling makes those terms ~0 and concentrates
            # gradient on hard examples (wrong matched queries, near-threshold
            # bg queries). The class_weights (empty_weight) still apply as
            # the alpha-balance term, so this composes with our existing
            # per-class weighting.
            #
            # Computed in three steps:
            #   1. log_softmax over class logits per query.
            #   2. Gather log-prob and prob at the target class to get
            #      per-query log p_t and p_t (used by focal factor).
            #   3. Apply class weight (alpha) and focal factor, average.
            log_softmax = F.log_softmax(src_logits, dim=-1)           # [B, Q, C+1]
            tgt = target_classes.unsqueeze(-1)                          # [B, Q, 1]
            log_p_t = log_softmax.gather(dim=-1, index=tgt).squeeze(-1) # [B, Q]
            p_t = log_p_t.exp().clamp(min=1e-7, max=1.0 - 1e-7)         # [B, Q]
            nll = -log_p_t                                              # [B, Q] (per-query CE)
            focal_factor = (1.0 - p_t).pow(self.focal_gamma)            # [B, Q]
            alpha = empty_weight[target_classes]                        # [B, Q]
            loss_per_query = alpha * focal_factor * nll                 # [B, Q]
            # F.cross_entropy with weight uses weighted-mean reduction:
            # sum(loss) / sum(weight). Match that semantics here to keep
            # loss magnitude comparable to the gamma=0 baseline.
            loss_ce = loss_per_query.sum() / alpha.sum().clamp(min=1.0)
        else:
            loss_ce = F.cross_entropy(
                src_logits.transpose(1, 2), target_classes, empty_weight
            )
        losses = {"loss_mask_ce_0": loss_ce}
        return losses

    def loss_labels_openimage(
        self, outputs, targets, indices, num_masks, layer_id, extra
    ):
        """Classification loss (NLL)
        targets dicts must contain the key "labels" containing a tensor of dim [nb_target_boxes]
        """
        if layer_id > self.top_x_layers["mask"]:
            return {"loss_openimage_ce_0": 0}

        assert "pred_captions" in outputs

        if (
            indices is None
            or len(targets) == 0
            or (len(targets) > 0 and len(targets[0]["labels"]) == 0)
        ):
            loss_ce = outputs["pred_captions"].sum() * 0.0
            losses = {"loss_openimage_ce_0": loss_ce}
            return losses

        # compute i2t loss
        loss_openimage_ce = 0
        losses = {}
        for b in range(len(indices)):
            pred_logit = outputs["pred_logits"][b][indices[b][0]]
            gt_logit = torch.zeros_like(pred_logit)
            select_idx = torch.stack(
                (torch.arange(len(indices[b][1])), indices[b][1])
            ).tolist()
            gt_logit[select_idx] = 1
            loss_openimage_ce += torch.sum(
                -gt_logit * F.log_softmax(pred_logit, dim=-1), dim=-1
            ).mean()
        loss_openimage_ce = loss_openimage_ce / len(indices)
        losses.update({"loss_openimage_ce_0": loss_openimage_ce})
        return losses

    def loss_itc(self, outputs, targets, indices, num_masks, layer_id, extra):
        if layer_id >= self.top_x_layers["retrieval"]:
            return {"loss_retrieval_decoder_0": 0}
        t_emb = torch.cat([x["caption_proj"] for x in targets], dim=0)
        v_emb = outputs["pred_captions"][:, -1]
        loss_contrast = image_text_contrastive_loss_queue(
            v_emb, t_emb, extra["lang_encoder"], extra["training"]
        )

        # compute query-token contrastive loss
        ttk_emb = torch.cat([x["caption_tokens"] for x in targets], dim=0)
        ttk_mask = torch.cat([x["caption_mask"] for x in targets], dim=0).float()
        ttk_mask = ttk_mask * torch.cumsum(ttk_mask, dim=1)
        vtk_emb = outputs["pred_captions"][:, :-1]
        keep = torch.cat([x["caption_mask"] for x in targets], dim=0).bool()

        ttk_emb = ttk_emb / (ttk_emb.norm(dim=-1, keepdim=True) + 1e-7)
        vtk_emb = vtk_emb / (vtk_emb.norm(dim=-1, keepdim=True) + 1e-7)
        logit_scale = extra["lang_encoder"].logit_scale.exp().clamp(max=100)

        # prepare gt
        gt = (
            torch.eye(vtk_emb.shape[0]).type_as(ttk_mask).unsqueeze(-1)
            * ttk_mask.unsqueeze(0).repeat(vtk_emb.shape[0], 1, 1)
        )[:, keep].flatten(1)
        gt = gt / (gt.sum(1, keepdim=True) + 1e-7)
        # compute i2t loss
        logits = logit_scale * (vtk_emb @ ttk_emb[keep].transpose(0, 1)).mean(1)
        loss_contrast_fine_vt = SoftTargetCrossEntropy()(logits, gt)
        # loss_contrast_fine = loss_contrast_fine_vt # i2t only

        # compute t2i loss
        bs, nq, _ = vtk_emb.shape
        logits = (
            logit_scale
            * (ttk_emb @ vtk_emb.flatten(0, 1).transpose(0, 1))
            .reshape(bs, -1, bs, nq)
            .mean(dim=-1)[keep, :]
        )
        loss_contrast_fine_tv = SoftTargetCrossEntropy()(logits, gt.t())
        # compute loss
        loss_contrast_fine = loss_contrast_fine_vt * 0.7 + loss_contrast_fine_tv * 0.3

        losses = {"loss_retrieval_decoder_0": loss_contrast + loss_contrast_fine * 0.5}
        return losses

    def loss_captionings(self, outputs, targets, indices, num_masks, layer_id, extra):
        if layer_id >= self.top_x_layers["captioning"]:
            return {"loss_captioning_0": 0}

        pred_captions_gen = outputs["pred_captionings"][:, :-1]
        token_embs = extra["token_embedding"].weight
        # token_embs = (token_embs / token_embs.norm(dim=-1, keepdim=True) + 1e-7)
        # pred_captions_gen = (pred_captions_gen / pred_captions_gen.norm(dim=-1, keepdim=True) + 1e-7)
        pred_captions_gen = pred_captions_gen @ token_embs.t()

        # temperature = extra['lang_encoder'].logit_scale
        # logit_scale = temperature.exp().clamp(max=100)

        target_captions_gen = torch.cat(
            [target["caption_tokenids"] for target in targets], 0
        )[:, 1:]
        target_captions_gen_mask = torch.cat(
            [target["caption_mask"] for target in targets], 0
        )[:, 1:]

        # loss_caption = F.cross_entropy(pred_captions_gen.transpose(1,2) * logit_scale, target_captions_gen, reduction='none')
        loss_caption = F.cross_entropy(
            pred_captions_gen.transpose(1, 2), target_captions_gen, reduction="none"
        )
        loss_caption = (loss_caption * target_captions_gen_mask).sum() / (
            target_captions_gen_mask.sum() + 1
        )
        losses = {"loss_captioning_0": loss_caption}
        return losses

    def loss_captions(self, outputs, targets, indices, num_masks, layer_id, extra):
        if layer_id >= self.top_x_layers["caption"]:
            return {"loss_caption_0": 0}
        matched_tokens = [m[0] for m in indices]
        t_emb_class = torch.cat(
            [
                extra["class_embeddings"][targets[bs]["labels"][m[1]]]
                for bs, m in enumerate(indices)
            ]
        )
        t_hash_class = torch.cat(
            [
                torch.tensor(targets[bs]["labels_hash"])[m[1]]
                for bs, m in enumerate(indices)
            ]
        )

        # pred_captions denotes all unmatched object queries.
        unmatched_pred_captions = []
        matched_pred_captions = []
        for idx, m in enumerate(matched_tokens):
            unmatched_masks = torch.ones(outputs["pred_captions"].shape[1:-1]).bool()
            matched_masks = torch.zeros(outputs["pred_captions"].shape[1:-1]).bool()

            unmatched_masks[m] = False
            matched_masks[m] = True

            unmatched_pred_captions.append(
                outputs["pred_captions"][idx][unmatched_masks]
            )
            matched_pred_captions.append(outputs["pred_captions"][idx][matched_masks])

        outputs["unmatched_pred_captions"] = unmatched_pred_captions
        v_emb_class = torch.cat(matched_pred_captions)
        v_emb_class = v_emb_class / (v_emb_class.norm(dim=-1, keepdim=True) + 1e-7)

        indices = self.matcher(
            outputs,
            targets,
            mode="caption_womask",
            extra={"temperature": extra["lang_logit"]},
        )
        src_idx = self._get_src_permutation_idx(indices)

        t_emb = torch.cat(
            [t["captions"][indices[bs][1]] for bs, t in enumerate(targets)]
        )
        t_hash = torch.cat(
            [
                torch.tensor(t["captions_hash"])[indices[bs][1]]
                for bs, t in enumerate(targets)
            ]
        )

        unmatched_pred_captions, _ = nested_tensor_from_tensor_list(
            unmatched_pred_captions
        ).decompose()
        v_emb = unmatched_pred_captions[src_idx]
        v_emb = v_emb / (v_emb.norm(dim=-1, keepdim=True) + 1e-7)

        loss_contrast = ql_multi_contrastive_loss(
            torch.cat((v_emb, v_emb_class)),
            torch.cat((t_emb, t_emb_class)),
            torch.cat((t_hash, t_hash_class)),
            temperature=extra["lang_logit"],
        )
        losses = {"loss_caption_0": loss_contrast}

        return losses

    def loss_masks(self, outputs, targets, indices, num_masks, layer_id, extra):
        """Compute the losses related to the masks: the focal loss and the dice loss.
        targets dicts must contain the key "masks" containing a tensor of dim [nb_target_boxes, h, w]
        """
        if layer_id >= self.top_x_layers["mask"]:
            zero = outputs["pred_masks"].sum() * 0.0
            return {"loss_mask_bce_0": zero, "loss_mask_dice_0": zero}

        assert "pred_masks" in outputs
        if indices is None or len(targets) == 0:
            loss = outputs["pred_masks"].sum() * 0.0
            losses = {"loss_mask_bce_0": loss, "loss_mask_dice_0": loss}
            return losses

        src_idx = self._get_src_permutation_idx(
            indices
        )  # flatten batch_indices, query_object_indices
        tgt_idx = self._get_tgt_permutation_idx(
            indices
        )  # flatten batch_indices, groundtruth_object_indices
        src_masks = outputs["pred_masks"]  # B x num_queries x H x W
        src_masks = src_masks[src_idx]  # num_matched_queries x H x W
        masks = [t["masks"] for t in targets]
        # TODO use valid to mask invalid areas due to padding in loss
        target_masks, valid = nested_tensor_from_tensor_list(masks).decompose()
        target_masks = target_masks.to(src_masks)
        target_masks = target_masks[tgt_idx]  # num_matched_queries x H x W
        # No need to upsample predictions as we are using normalized coordinates :)
        # N x 1 x H x W
        src_masks = src_masks[:, None]
        target_masks = target_masks[:, None]
        # print("loss_masks 1: ", src_masks.shape, target_masks.shape)

        with torch.no_grad():
            # sample point_coords
            # point_coords = get_uncertain_point_coords_with_randomness(
            #     src_masks,
            #     lambda logits: calculate_uncertainty(logits),
            #     self.num_points,
            #     self.oversample_ratio,
            #     self.importance_sample_ratio,
            # )
            # TODO: change this back
            # print("EXTRA: ", extra['epoch'], extra['total_epoch'])
            point_coords, _ = get_boundary_aware_point_coords_v3(
                src_masks, target_masks,
                lambda logits: calculate_uncertainty(logits),
                self.num_points,
                self.oversample_ratio,
                self.importance_sample_ratio,
                current_epoch=extra.get("epoch", 0) if extra is not None else 0,
                total_epoch=extra.get("total_epoch", 100) if extra is not None else 100,
                boundary_kernel_size=self.boundary_kernel_size,
            )
            point_coords = point_coords.type(
                src_masks.dtype
            )  # get 75% of self.num_points coordinates that has the abs(logits) values closest to 0, and the other 25% are randomly generated
            # n_matched x self.num_points x 2
            # get gt labels
            point_labels = point_sample(
                target_masks,
                point_coords,
                align_corners=False,
            ).squeeze(1) # n_matched x self.num_points

        point_logits = point_sample(
            src_masks,
            point_coords,
            align_corners=False,
        ).squeeze(1) # n_matched x self.num_points

        # print("loss_masks 2: ", point_logits.shape, point_labels.shape)

        losses = {
            "loss_mask_bce_0": sigmoid_ce_loss_jit(
                point_logits, point_labels, num_masks
            ),
            "loss_mask_dice_0": dice_loss_jit(point_logits, point_labels, num_masks),
        }

        del src_masks
        del target_masks
        return losses

    def loss_groundings(self, outputs, targets, indices, num_masks, layer_id, extra):
        """Compute the losses related to the masks: the focal loss and the dice loss.
        targets dicts must contain the key "masks" containing a tensor of dim [nb_target_boxes, h, w]
        """
        assert "pred_gmasks" in outputs
        assert "pred_gtexts" in outputs

        if layer_id >= self.top_x_layers["grounding"]:
            zero = outputs["pred_gmasks"].sum() * 0.0
            return {
                "loss_grounding_bce_0": zero,
                "loss_grounding_dice_0": zero,
                "loss_grounding_ce_0": zero,
                "loss_grounding_boundary_0": zero,
            }

        masks = [t["grounding_masks"] for t in targets]
        if indices is None or None in masks:
            loss = outputs["pred_gmasks"].sum() * 0.0
            return {
                "loss_grounding_bce_0": loss,
                "loss_grounding_dice_0": loss,
                "loss_grounding_ce_0": loss,
                "loss_grounding_boundary_0": loss,
            }

        pred_logits = []
        for b in range(len(indices)):
            t_emb = targets[b]["grounding_class_embs"] # n x 512
            v_emb = outputs["pred_gtexts"][b] # n_queries x 512

            t_emb = t_emb / (t_emb.norm(dim=-1, keepdim=True) + 1e-7)
            v_emb = v_emb / (v_emb.norm(dim=-1, keepdim=True) + 1e-7)

            out_prob = vl_similarity(v_emb, t_emb, temperature=extra["lang_logit"]) # n_queries x n
            pred_logits += [out_prob]
        # Stash under a dedicated key instead of clobbering `outputs["pred_logits"]`
        # (the classifier-head output). The grounding matcher and the CE term
        # below both read from this key. Previously this line did
        # `outputs["pred_logits"] = pred_logits`, which only happened to be
        # safe because `loss_groundings` was the last seg loss in execution
        # order — fragile under any reorder, and would silently corrupt
        # `pool_class` / `query_diversity` if they ever ran after groundings.
        outputs["pred_grounding_logits"] = pred_logits

        indices = self.matcher(
            outputs,
            targets,
            mode="grounding",
            extra={"temperature": extra["lang_logit"]},
        )
        src_idx = self._get_src_permutation_idx(indices)
        tgt_idx = self._get_tgt_permutation_idx(indices)

        src_masks = outputs["pred_gmasks"]
        src_masks = src_masks[src_idx]
        # TODO use valid to mask invalid areas due to padding in loss
        target_masks, valid = nested_tensor_from_tensor_list(masks).decompose()
        target_masks = target_masks.to(src_masks)
        target_masks = target_masks[tgt_idx]
        # No need to upsample predictions as we are using normalized coordinates :)
        # N x 1 x H x W
        src_masks = src_masks[:, None]
        target_masks = target_masks[:, None]

        with torch.no_grad():
            # sample point_coords focused on model uncertainty and explicit structural boundaries!
            # point_coords = get_uncertain_point_coords_with_randomness(
            #     src_masks,
            #     lambda logits: calculate_uncertainty(logits),
            #     self.num_points,
            #     self.oversample_ratio,
            #     self.importance_sample_ratio,
            # )
            # TODO: change this back
            point_coords, point_boundaries = get_boundary_aware_point_coords_v3(
                src_masks, target_masks,
                lambda logits: calculate_uncertainty(logits),
                self.num_points,
                self.oversample_ratio,
                self.importance_sample_ratio,
                current_epoch=extra.get("epoch", 0) if extra is not None else 0,
                total_epoch=extra.get("total_epoch", 100) if extra is not None else 100,
                boundary_kernel_size=self.boundary_kernel_size,
            )
            point_coords = point_coords.type(src_masks.dtype)
            # point_boundaries = point_boundaries.type(src_masks.dtype).squeeze(1)
            
            # get gt labels
            point_labels = point_sample(
                target_masks,
                point_coords,
                align_corners=False,
            ).squeeze(1)

        point_logits = point_sample(
            src_masks,
            point_coords,
            align_corners=False,
        ).squeeze(1)

        losses = {
            "loss_grounding_bce_0": sigmoid_ce_loss_jit(
                point_logits, point_labels, len(src_masks)
            ),
            "loss_grounding_dice_0": dice_loss_jit(
                point_logits, point_labels, len(src_masks)
            ),
            "loss_grounding_boundary_0": boundary_dice_loss(
                point_logits, point_labels, point_boundaries, len(src_masks)
            ),
            # "loss_grounding_boundary_0": torch.tensor(0.0, device=point_logits.device)
        }

        # compute query-token contrastive loss
        # ttk_emb = torch.cat([x['caption_tokens'] for x in targets], dim=0)
        # ttk_mask = torch.cat([x['caption_mask'] for x in targets], dim=0).float()
        # ttk_mask = ttk_mask * torch.cumsum(ttk_mask, dim=1)
        # vtk_emb = outputs['pred_captions'][:,:-1]
        # keep = torch.cat([x['caption_mask'] for x in targets], dim=0).bool()

        # ttk_emb = ttk_emb / (ttk_emb.norm(dim=-1, keepdim=True) + 1e-7)
        # vtk_emb = vtk_emb / (vtk_emb.norm(dim=-1, keepdim=True) + 1e-7)
        # logit_scale = extra['lang_encoder'].logit_scale.exp().clamp(max=100)

        # # prepare gt
        # gt = (torch.eye(vtk_emb.shape[0]).type_as(ttk_mask).unsqueeze(-1) * ttk_mask.unsqueeze(0).repeat(vtk_emb.shape[0], 1, 1))[:,keep].flatten(1)
        # gt = gt / (gt.sum(1, keepdim=True) + 1e-7)
        # # compute i2t loss
        # logits = logit_scale * (vtk_emb @ ttk_emb[keep].transpose(0, 1)).mean(1)
        # loss_contrast_fine_vt = SoftTargetCrossEntropy()(logits, gt)
        # # loss_contrast_fine = loss_contrast_fine_vt # i2t only

        # # compute t2i loss
        # bs, nq, _ = vtk_emb.shape
        # logits = logit_scale * (ttk_emb @ vtk_emb.flatten(0,1).transpose(0, 1)).reshape(bs,-1,bs,nq).mean(dim=-1)[keep,:]
        # loss_contrast_fine_tv = SoftTargetCrossEntropy()(logits, gt.t())
        # # compute loss
        # loss_contrast_fine = (loss_contrast_fine_vt * 0.7 + loss_contrast_fine_tv * 0.3)

        # compute t2i loss
        loss_grd_ce = 0
        for b in range(len(indices)):
            task = targets[b]["grounding_task"]
            # Read from the dedicated grounding-similarity key, not pred_logits.
            pred_logit = outputs["pred_grounding_logits"][b]
            gt_logit = torch.zeros_like(pred_logit)
            select_idx = torch.stack((indices[b][0], indices[b][1])).tolist()
            gt_logit[select_idx] = 1
            t_hash = torch.tensor(targets[b]["grounding_hash"], device=gt_logit.device)
            hash_table = torch.zeros((len(t_hash), len(t_hash)), device=gt_logit.device)
            for idx in range(0, len(hash_table)):
                hash_table[idx][t_hash == t_hash[idx]] = 1
            hash_table = hash_table / hash_table.sum(-1, keepdim=True)
            gt_logit = gt_logit @ hash_table
            loss_grd_ce += (
                self.grounding_weight[task]
                * torch.sum(
                    -gt_logit.t() * F.log_softmax(pred_logit.t(), dim=-1), dim=-1
                ).mean()
            )
        loss_grd_ce = loss_grd_ce / len(indices)
        losses.update({"loss_grounding_ce_0": loss_grd_ce})
        del src_masks
        del target_masks
        return losses

    def loss_spatials(self, outputs, targets, indices, num_masks, layer_id, extra):
        """Compute the losses related to the masks: the focal loss and the dice loss.
        targets dicts must contain the key "masks" containing a tensor of dim [nb_target_boxes, h, w]
        """
        assert "pred_smasks" in outputs
        assert "pred_smaskembs" in outputs

        if layer_id >= self.top_x_layers["spatial"]:
            loss = outputs["pred_smasks"].sum() * 0.0
            loss_grd_ce = outputs["pred_smasks"].sum() * 0.0
            return {
                "loss_spatial_bce_0": loss,
                "loss_spatial_dice_0": loss,
                "loss_spatial_ce_0": loss_grd_ce,
            }

        gt_masks = [x["gt_spatial_masks"] for x in targets]
        # compute a keep index with batch size to avoid empty gt_masks
        stack_gt_mask = torch.cat(gt_masks)
        bs, _, _ = stack_gt_mask.shape
        stack_gt_mask = stack_gt_mask.view(bs, -1).sum(dim=-1)
        keep = stack_gt_mask > 0  # only keep sample contain positive mask

        if keep.sum() == 0:
            loss = outputs["pred_smasks"].sum() * 0.0
            loss_grd_ce = outputs["pred_smasks"].sum() * 0.0
            return {
                "loss_spatial_bce_0": loss,
                "loss_spatial_dice_0": loss,
                "loss_spatial_ce_0": loss_grd_ce,
            }

        # mask embedding logits
        v_emb = outputs["pred_smaskembs"]  # [bs, nq, 512]

        # pos mask
        s_emb = outputs["pred_pspatials"]  # [bs, ns, 512]
        pred_logits = v_emb @ s_emb.transpose(1, 2)
        outputs["pred_pos_logits"] = pred_logits  # [bs, nq, 1]
        # bug here
        indices = None
        try:
            indices = self.matcher(outputs, targets, mode="spatial", extra={})
        except Exception as e:
            print(f"ERROR MATCHING SPATIAL: {e}")
            import traceback
            print(traceback.print_exc())
            for k,v in outputs.items():
                if isinstance(v, torch.Tensor):
                    print("Output: ", k, v.shape, torch.min(v), torch.max(v))
        
            for bid, tb in enumerate(targets):
                for k,v in tb.items():
                    if isinstance(v, torch.Tensor):
                        print(f"Target batch item {bid}: ", k, v.shape, torch.min(v), torch.max(v))
                
        src_idx = self._get_src_permutation_idx(indices)
        tgt_idx = self._get_tgt_permutation_idx(indices)

        # pos class loss
        pred_logit = torch.cat(
            [
                o[: len(t["gt_spatial_masks"])]
                for o, t in zip(outputs["pred_pos_logits"].transpose(1, 2), targets)
            ]
        )
        gt_logit = torch.zeros_like(pred_logit)
        gt_logit = gt_logit[keep]
        _src_idx = [
            torch.arange(keep.sum(), device=src_idx[0].device),
            src_idx[1][keep.cpu()],
        ]
        gt_logit[_src_idx] = 1
        pred_logit = pred_logit[keep]
        loss_spa_ce_pos = torch.sum(
            -gt_logit * F.log_softmax(pred_logit, dim=-1), dim=-1
        ).mean()

        # neg mask
        # s_emb = outputs["pred_nspatials"] # [bs, ns, 512]
        # neg_mask = (s_emb.sum(dim=list(range(1, len(s_emb.shape)))) != 0).float()[keep]
        # pred_logits = v_emb @ s_emb.transpose(1,2)
        # outputs['pred_neg_logits'] = pred_logits # [bs, nq, 1]
        # indices = self.matcher(outputs, targets, mode='spatial_pn', extra=extra)
        # src_idx = self._get_src_permutation_idx(indices)
        # tgt_idx = self._get_tgt_permutation_idx(indices)
        # src_masks_neg = outputs["pred_smasks"][src_idx][keep]
        # src_masks_neg = src_masks_neg*(neg_mask[:,None,None])
        # src_masks_neg = src_masks_neg.clip(0) * (-1)

        # neg class loss
        # pred_logit = outputs["pred_neg_logits"]
        # gt_logit = torch.zeros_like(pred_logit)
        # gt_logit[src_idx] = 1
        # bs,_,ns = pred_logit[keep].shape
        # pred_logit = pred_logit[keep].transpose(1,2).view(bs*ns,-1)
        # gt_logit = gt_logit[keep].transpose(1,2).view(bs*ns,-1)
        # loss_spa_ce_neg = (torch.sum(-gt_logit * F.log_softmax(pred_logit, dim=-1), dim=-1)*neg_mask).sum() / (neg_mask.sum()+1e-6)

        # recompute a keep index with matched tgt
        stack_gt_mask = nn.utils.rnn.pad_sequence(gt_masks, padding_value=-1).transpose(
            0, 1
        )[tgt_idx]
        bs, _, _ = stack_gt_mask.shape
        target_masks = stack_gt_mask
        stack_gt_mask = stack_gt_mask.view(bs, -1).sum(dim=-1)
        keep = stack_gt_mask > 0  # only keep sample contain positive mask
        src_masks_pos = outputs["pred_smasks"][src_idx][keep]

        # TODO use valid to mask invalid areas due to padding in loss
        target_masks = target_masks.to(src_masks_pos)
        target_masks = target_masks[keep]

        # mul = extra['spatial_query_mode'][keep]
        # src_masks_cur = src_masks_cur.clip(0) * mul[:,None,None]
        # src_masks_cur = src_masks_cur

        # if neg_mask[0] == 1:
        #     import cv2
        #     print(src_masks_pos.shape)
        #     print(src_masks_neg.shape)
        #     print(target_masks.shape)
        #     # import pdb; pdb.set_trace()
        #     v_pos_mask = (src_masks_pos[0].sigmoid() > 0.5).float().cpu().detach().numpy() * 255
        #     v_neg_mask = (_src_masks_neg[0].sigmoid() > 0.5).float().cpu().detach().numpy() * 255
        #     v_sum = ((src_masks_pos[0]-_src_masks_neg[0].clip(0)).sigmoid() > 0.5).float().cpu().detach().numpy() * 255
        #     v_gt = target_masks[0].float().cpu().detach().numpy() * 255

        #     cv2.imwrite('v_pos_mask.png', v_pos_mask)
        #     cv2.imwrite('v_neg_mask.png', v_neg_mask)
        #     cv2.imwrite('v_sum.png', v_sum)
        #     cv2.imwrite('v_gt.png', v_gt)
        #     import pdb; pdb.set_trace()

        # src_masks = (src_masks_pos + src_masks_neg)[:, None]
        src_masks = src_masks_pos[:, None]
        target_masks = target_masks[:, None]

        # debug visualization
        # with torch.no_grad():
        #     import cv2
        #     import numpy as np

        #     v_src_masks = (F.interpolate(src_masks, size=target_masks.shape[-2:], mode='bilinear', align_corners=False).sigmoid() > 0.5).float().cpu().numpy()[:,0] * 255
        #     v_target_masks = target_masks.float().cpu().numpy()[:,0] * 255
        #     v_masks = np.concatenate([v_src_masks, v_target_masks], axis=2)

        #     for i in range(len(src_masks)):
        #         v1 = v_src_masks[i]
        #         v2 = v_target_masks[i]
        #         v = np.concatenate([v1,v2], axis=1)
        #         cv2.imwrite('v{}.png'.format(i), v)
        #     import pdb; pdb.set_trace()

        # visualization
        # VL.step()
        # v_img = batched_inputs[0]['image'].permute(1,2,0).cpu().numpy()
        # VL.add_image(v_img[:,:,::-1])
        # candidate_masks = batched_inputs[0]['spatial_query']['rand_shape'].float().cpu().numpy()
        # gt_masks = batched_inputs[0]['spatial_query']['gt_masks'].float().cpu().numpy()
        # texts = ['cmask' for i in range(len(candidate_masks))]
        # VL.overlay_obj_mask_to_image(v_img[:,:,::-1], candidate_masks, texts)
        # texts = ['gmask' for i in range(len(candidate_masks))]
        # VL.overlay_obj_mask_to_image(v_img[:,:,::-1], gt_masks, texts)

        # import cv2
        # for i in range(len(src_masks)):
        #     visual_src_mask_cur = (src_masks_cur[i].sigmoid()>0.5).detach().float().cpu().numpy() * 255
        #     visual_src_mask_mem = (src_masks_mem[i].sigmoid()>0.5).detach().float().cpu().numpy() * 255
        #     visual_src_mask = (src_masks[i,0].sigmoid()>0.5).detach().float().cpu().numpy() * 255
        #     visual_target_mask = (target_masks[i,0].sigmoid()>0.5).detach().float().cpu().numpy() * 255

        #     cv2.imwrite('visual_src_mask_cur_{}_{}.png'.format(i, mul[i].item()), visual_src_mask_cur)
        #     cv2.imwrite('visual_src_mask_mem_{}_{}.png'.format(i, mul[i].item()), visual_src_mask_mem)
        #     cv2.imwrite('visual_src_mask_{}_{}.png'.format(i, mul[i].item()), visual_src_mask)
        #     cv2.imwrite('visual_target_mask_{}_{}.png'.format(i, mul[i].item()), visual_target_mask)
        # import pdb; pdb.set_trace()

        with torch.no_grad():
            # sample point_coords
            point_coords = get_uncertain_point_coords_with_randomness(
                src_masks,
                lambda logits: calculate_uncertainty(logits),
                self.num_points,
                self.oversample_ratio,
                self.importance_sample_ratio,
            ).type(src_masks.dtype)
            # get gt labels
            point_labels = point_sample(
                target_masks,
                point_coords,
                align_corners=False,
            ).squeeze(1)

        point_logits = point_sample(
            src_masks,
            point_coords,
            align_corners=False,
        ).squeeze(1)

        num_masks = len(src_masks)
        losses = {
            "loss_spatial_bce_0": sigmoid_ce_loss_jit(
                point_logits, point_labels, num_masks
            ),
            "loss_spatial_dice_0": dice_loss_jit(point_logits, point_labels, num_masks),
        }

        # losses.update({"loss_spatial_ce_0": loss_spa_ce_pos + loss_spa_ce_neg})
        losses.update({"loss_spatial_ce_0": loss_spa_ce_pos})

        del src_masks
        del target_masks
        return losses

    def loss_boxes(self, outputs, targets, indices, num_boxes, layer_id, extra):
        """Compute the losses related to the bounding boxes, the L1 regression loss and the GIoU loss
        targets dicts must contain the key "boxes" containing a tensor of dim [nb_target_boxes, 4]
        The target boxes are expected in format (center_x, center_y, w, h), normalized by the image size.
        """
        if layer_id >= self.top_x_layers["box"]:
            return {"loss_bbox_0": 0, "loss_giou_0": 0}

        assert "pred_boxes" in outputs

        if indices is None or len(targets) == 0:
            loss = outputs["pred_boxes"].sum() * 0.0
            losses = {"loss_bbox_0": loss, "loss_giou_0": loss}
            return losses

        src_idx = self._get_src_permutation_idx(indices)
        tgt_idx = self._get_tgt_permutation_idx(indices)
        src_boxes = outputs["pred_boxes"]
        src_boxes = src_boxes[src_idx].sigmoid()

        target_boxes = [t["boxes"] for t in targets]
        max_size = _max_by_axis([list(box.shape) for box in target_boxes])
        max_size = [len(target_boxes)] + max_size
        empty_boxes = torch.zeros(max_size).to(src_boxes.device)
        for idx, tar_box in enumerate(target_boxes):
            empty_boxes[idx, : tar_box.shape[0], :] = tar_box
        target_boxes = empty_boxes[tgt_idx]

        # target_isthings = [t['is_things'] for t in targets]
        # max_size = _max_by_axis([list(lab.shape) for lab in target_isthings])
        # max_size = [len(target_isthings)] + max_size
        # empty_lab = torch.zeros(max_size).to(src_boxes.device)

        # for idx, tar_thing in enumerate(target_isthings):
        #     empty_lab[idx,:tar_thing.shape[0]] = tar_thing
        # target_isthings = empty_lab[tgt_idx]

        loss_bbox = F.l1_loss(src_boxes, target_boxes, reduction="none")
        losses = {}
        losses["loss_bbox_0"] = loss_bbox.sum() / num_boxes

        loss_giou = 1 - torch.diag(
            box_ops.generalized_box_iou(
                box_ops.box_cxcywh_to_xyxy(src_boxes),
                box_ops.box_cxcywh_to_xyxy(target_boxes),
            )
        )
        losses["loss_giou_0"] = loss_giou.sum() / num_boxes
        return losses

    def loss_contrastive(
        self, outputs, targets, indices, num_masks, layer_id, extra, temperature=0.2
    ):
        temperature = 0.2
        class_embeddings = extra["class_embeddings"]  # n_classes x 512
        normed_embeddings = F.normalize(class_embeddings, p=2, dim=1)
        sim_matrix = torch.matmul(normed_embeddings, normed_embeddings.t())
        logits = sim_matrix / temperature
        num_classes = class_embeddings.shape[0]
        targets = torch.arange(num_classes, device=class_embeddings.device)
        loss = F.cross_entropy(logits, targets)
        return {"loss_mask_constrastive_0": loss}

    def loss_query_diversity(
        self, outputs, targets, indices, num_masks, layer_id, extra
    ):
        """Anti-collapse regularizer: penalize when the population of object
        queries' class predictions collapse onto a single fg class.

        Motivation: Hungarian matching's sparse training signal frequently
        causes ONE query to specialize as the dominant "polyp detector,"
        and its class assignment defaults to the majority class
        (malignant). Other queries get pushed to bg by `eos_coef` and never
        learn to discriminate. This loss pushes the population-level
        fg-class distribution toward uniform.

        Math:
          1. Softmax over class logits per query.
          2. Take only the fg-class slice (drop bg).
          3. Average across batch and queries → one [C] vector representing
             "across the query population, how much mass is on each class?"
          4. Renormalize to a distribution over fg classes.
          5. KL divergence from uniform — penalizes any deviation.

        Bg-dominated queries contribute small fg mass, so they don't
        spuriously balance the population. The penalty only fires when
        fg-active queries collectively skew toward one class.

        Only computed on the final decoder layer (like loss_contrastive).
        """
        if layer_id >= self.top_x_layers["mask"]:
            return {"loss_mask_query_diversity_0": outputs["pred_logits"].sum() * 0.0}

        import math
        pred_logits = outputs["pred_logits"]  # [B, Q, C+1]

        # Softmax over classes per query, then drop bg slot
        mask_cls = F.softmax(pred_logits, dim=-1)
        fg_cls = mask_cls[..., :-1]  # [B, Q, C]

        # Average across batch and queries → [C]: population-level fg mass
        mean_fg = fg_cls.mean(dim=(0, 1))

        # Renormalize to a proper distribution over fg classes
        mean_fg_norm = mean_fg / (mean_fg.sum() + 1e-7)

        # KL(p || uniform) — zero when balanced, positive when skewed.
        # Bounded above by log(num_fg_classes); for 2-class polyp this caps
        # at log(2) ≈ 0.693 when the population is fully collapsed to one class.
        num_fg_classes = mean_fg_norm.shape[0]
        log_uniform = math.log(1.0 / max(num_fg_classes, 1))
        log_p = (mean_fg_norm + 1e-7).log()
        kl = (mean_fg_norm * (log_p - log_uniform)).sum()
        return {"loss_mask_query_diversity_0": kl}

    def loss_class_embed_contrastive(
        self, outputs, targets, indices, num_masks, layer_id, extra
    ):
        """Supervised contrastive loss (Khosla et al. 2020, NT-Xent variant)
        applied to the object queries' `class_embed` vectors, using the
        Hungarian matcher's labels as the supervision signal.

        Why: the per-eval `class_embed_diag` showed intra-class cos ≈ 0.95,
        inter-class cos ≈ 0.88, centroid cos ≈ 0.98 — i.e. all queries
        collapse onto a narrow cone with the two classes only ~12° apart.
        Classification then relies almost entirely on the text-side geometry
        (which is already separated), making it fragile to query-side noise.
        This loss pulls same-class matched queries together and pushes
        different-class matched queries apart, rotating the class clusters
        off-axis from each other.

        Math (per anchor i, where P(i) = matched queries with same GT class
        as i, excluding i itself):
            L_i = -mean_{p ∈ P(i)} log( exp(z_i·z_p / τ) /
                                         Σ_{a ≠ i} exp(z_i·z_a / τ) )
            L   = mean_i L_i (over i with |P(i)| ≥ 1)

        Implementation notes:
          - Cross-image pooled: every matched query in the batch contributes
            one anchor row in the (N_matched × N_matched) similarity matrix.
            Required because per-image we typically have 1 GT/image → at
            most 1 matched query/class → no within-class pairs.
          - Matched-only: unmatched queries are no-object and their geometry
            should not be constrained by class semantics. They get pulled
            only via loss_labels (toward the no-object slot).
          - Final layer only (skip aux): the geometry we measured at eval
            time is the final-layer geometry. Aux supervision would force
            intermediate decoder representations into the same shape, which
            isn't necessarily right and doubles gradient mass.
          - Inactive when fewer than 2 matched queries from ≥ 2 distinct
            classes exist in the batch (no signal possible).
        """
        if layer_id >= self.top_x_layers["mask"]:
            return {"loss_mask_class_embed_contrastive_0": outputs["pred_captions"].sum() * 0.0}

        if indices is None or len(targets) == 0:
            return {"loss_mask_class_embed_contrastive_0": outputs["pred_captions"].sum() * 0.0}

        pred_caps = outputs["pred_captions"]  # [B, Q, D] == class_embed
        if pred_caps is None:
            return {"loss_mask_class_embed_contrastive_0": outputs["pred_logits"].sum() * 0.0}

        # Flatten matched queries across the batch into one (N, D) pool.
        idx = self._get_src_permutation_idx(indices)  # (batch_idx, src_idx)
        matched_embs = pred_caps[idx]  # [N, D]
        matched_labels = torch.cat(
            [t["labels"][J] for t, (_, J) in zip(targets, indices)]
        )  # [N]

        # Need at least 2 matched and ≥2 distinct classes — otherwise either
        # no pairs at all (N<2) or all-positives-no-negatives (single class).
        # In the all-same-class case the softmax denominator equals the
        # positive numerator and the loss collapses to a measure of cluster
        # tightness independent of class semantics, which would push every
        # query toward a degenerate single point.
        if matched_embs.shape[0] < 2 or matched_labels.unique().numel() < 2:
            return {"loss_mask_class_embed_contrastive_0": pred_caps.sum() * 0.0}

        # L2-normalize so the dot product equals cosine similarity.
        z = F.normalize(matched_embs, p=2, dim=-1)  # [N, D]
        N = z.shape[0]

        # Scaled pairwise similarity. The /τ temperature controls contrast
        # sharpness: smaller τ ⇒ steeper push/pull.
        sim = z @ z.t() / self.class_embed_contrastive_temperature  # [N, N]

        eye = torch.eye(N, dtype=torch.bool, device=z.device)
        # Positive set per anchor: same-class queries excluding self.
        lbl_eq = matched_labels.unsqueeze(0) == matched_labels.unsqueeze(1)
        pos_mask = lbl_eq & ~eye  # [N, N]

        # Anchors with zero positives don't contribute (singletons in their
        # class). Without this guard the per-row mean divides by zero.
        num_pos = pos_mask.sum(dim=1)
        valid = num_pos > 0
        if not valid.any():
            return {"loss_mask_class_embed_contrastive_0": pred_caps.sum() * 0.0}

        # log-softmax over all non-self entries, per anchor row. Setting
        # sim[i, i] = -inf excludes self from the softmax denominator
        # (exp(-inf)=0), which is what we want.
        sim = sim.masked_fill(eye, float('-inf'))
        log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)  # [N, N]

        # CRITICAL: the diagonal of log_prob is now -inf (because sim[i,i] =
        # -inf and logsumexp is finite). When we do `log_prob * pos_mask`
        # below, PyTorch promotes the bool False at the diagonal to float
        # 0.0, and IEEE float gives `-inf * 0.0 = NaN`, not 0.0. Without
        # this masked_fill the loss returns NaN every batch — verified.
        # We zero out the diagonal explicitly; the values there are
        # never used (pos_mask excludes them) but the multiplication
        # would still corrupt the per-row sum.
        log_prob = log_prob.masked_fill(eye, 0.0)

        # Per-anchor mean log-prob over its positives. Use a float cast on
        # pos_mask so the multiplication is unambiguous (also avoids any
        # bool-promotion edge cases for autograd).
        mean_log_prob_pos = (log_prob * pos_mask.float()).sum(dim=1) / num_pos.clamp(min=1)
        loss = -mean_log_prob_pos[valid].mean()

        return {"loss_mask_class_embed_contrastive_0": loss}

    def loss_pool_class(
        self, outputs, targets, indices, num_masks, layer_id, extra
    ):
        """Per-pool class supervision: push each query's fg-conditional class
        distribution toward its statically-assigned pool class.

        Motivation: `class_query_separation` in the matcher only constrains
        WHO gets matched to which GT — it doesn't directly shape what each
        query's classifier head OUTPUTS. As a result, malig-pool queries
        can still fire confident `malig` predictions on visually-polyp-like
        regions of benign-only images, because nothing tells them "your
        fg-class output should be malig only because of your pool membership."
        This loss closes that gap.

        Math (per query q in pool with class c_q):
          softmax = F.softmax(pred_logits[q], dim=-1)         # [C+1]
          fg_cond = softmax[:C] / softmax[:C].sum()           # over fg only
          loss_q  = -log(fg_cond[c_q])

        Bg mass is left untouched — queries can still confidently predict bg.
        Only the RELATIVE fg-class preference is shaped toward the pool's class.

        Applied to ALL queries (matched or not), every step. Final-layer only.
        """
        if layer_id >= self.top_x_layers["mask"]:
            return {"loss_mask_pool_class_0": outputs["pred_logits"].sum() * 0.0}

        pred_logits = outputs["pred_logits"]          # [B, Q, C+1]
        B, Q, _ = pred_logits.shape

        # Get the per-query pool class. Use precomputed buffer if available
        # and matches Q; otherwise rebuild for the runtime Q (less efficient
        # but always correct).
        if self.pool_q_class is not None and self.pool_q_class.shape[0] == Q:
            q_class = self.pool_q_class.to(pred_logits.device)
        else:
            q_class = self._compute_pool_q_class(Q).to(pred_logits.device)

        # Softmax, take fg slice, renormalize to a per-query fg distribution
        softmax = F.softmax(pred_logits, dim=-1)      # [B, Q, C+1]
        fg = softmax[..., :-1]                         # [B, Q, C]
        fg_total = fg.sum(dim=-1, keepdim=True).clamp(min=1e-7)
        fg_cond = fg / fg_total                        # [B, Q, C]

        # Gather each query's probability on its pool's class
        target = q_class.view(1, Q, 1).expand(B, Q, 1)  # [B, Q, 1]
        p_pool = fg_cond.gather(-1, target).squeeze(-1).clamp(min=1e-7)  # [B, Q]
        loss = -p_pool.log().mean()
        return {"loss_mask_pool_class_0": loss}

    def loss_semantic(
        self, outputs, targets, indices, num_masks, layer_id, extra, temperature=0.2
    ):
        """Per-pixel semantic loss that supervises the *exact* quantity the
        inference reads.

        Inference (semantic_inference_eval) does:
            semseg[c,h,w] = Σ_q softmax(cls_q)_c · sigmoid(mask_q_x)   # unnormalized, ∈ [0, Q]
            class = argmax_c semseg[c,h,w]   if  max_c >= 0.5  else  bg

        Stages:
            1. Build the same einsum tensor as inference, no renormalization.
               `semseg_pred[c]` is unbounded above 1 (a single pixel can sum
               contributions from multiple queries).
            2. Per-channel HINGE loss centered at the 0.5 threshold. For each
               pixel, the correct channel is pushed to ≥ 0.5+margin and
               incorrect channels are pushed to ≤ 0.5-margin. Hinge is used
               instead of BCE because BCE would require clamping `semseg_pred`
               into [0, 1], which kills the gradient on over-saturated wrong
               predictions. Hinge handles unbounded input natively.
               Bg pixels ARE supervised (target = 0 on every channel → all
               channels pushed below threshold).
            3. Per-pixel class weighting (semantic_class_weights) and boundary
               weighting (×(1+α) at any fg transition) stack multiplicatively.
            4. Class-balanced OHEM: each class contributes K samples (mining
               the hardest, with oversampling for scarce classes). Final loss
               is the mean across present classes.

        Caveat: "undefined" polyp regions are filtered out upstream (data
        mapper drops class_id=-1) and look identical to bg in gt_stack, so
        they'll be supervised to score 0. Acceptable since undefined regions
        are rare in this dataset; if that changes, plumb an explicit
        ignore-mask through `targets`.
        """
        pred_masks_raw = outputs["pred_masks"]

        # type-stable zero-grad sentinel (so weight=0 paths can't propagate NaN
        # via 0 * NaN, and so total-loss summation never sees a python int).
        def _zero():
            return {"loss_mask_semantic_0": pred_masks_raw.sum() * 0.0}

        if layer_id >= self.top_x_layers["mask"]:
            return _zero()

        # ---- Tunables (co-located so they're easy to find) -----------------
        # α=3 means a boundary pixel contributes 4x the gradient of a body pixel.
        BOUNDARY_ALPHA = 3.0
        # Background pixel weight. Per-pixel weights are stacked multiplicatively
        # as: w_pixel = class_weight[gt_class] * (1 + BOUNDARY_ALPHA * boundary).
        # bg pixels use BG_WEIGHT instead of class_weights (which only covers fg).
        BG_WEIGHT = 1.0
        # Margin for the per-channel hinge loss. We center predictions around
        # 0.5 (the inference threshold) and require the gap between correct
        # and incorrect channels to exceed this margin. Larger = more
        # aggressive separation, more saturated gradient when satisfied.
        # 0.1 means we want correct-class predictions to clear 0.6 and
        # incorrect-class predictions to stay below 0.4. Lower than 0.2 to
        # reduce the "push past threshold" pressure that was amplifying the
        # benign↔malig oscillation under class-balanced OHEM.
        HINGE_MARGIN = 0.1
        # OHEM: class-balanced mining with K samples per class. K is computed
        # as `OHEM_RATIO * total_batch_pixels`, so every class is mined to the
        # same uniform sample count regardless of how many pixels it actually
        # has in the batch.
        #
        #   OHEM_RATIO        -> fraction of total batch pixels that each class
        #                        contributes. e.g. 0.25 → each class gets
        #                        K = 0.25 × (B × H × W) samples. Set to >= 1.0
        #                        to disable mining (plain weighted mean).
        #   OHEM_INCLUDE_BG   -> if True, bg participates in mining as its own
        #                        class. Keeps the 0.5 threshold trained.
        #
        # Per-class sampling rule:
        #   - if class has >= K pixels: take top K hardest (topk).
        #   - if class has  < K pixels: take all available, then oversample
        #     (deterministic repeats + uniform random for the remainder) to K.
        # Each class then contributes one `mean(K samples)` term. The final
        # loss is the unweighted average across present classes.
        #
        # Note: oversampling does not change the expected per-pixel gradient
        # under mean()-reduction — it's a no-op statistically. The benefit is
        # consistent loss magnitude across batches and uniform per-class
        # representation in the loss log.
        #
        # IMPORTANT: class-balanced OHEM requires each minibatch to contain
        # both fg classes for stable training. If one class is absent in a
        # batch, it contributes 0 to the loss that step. Configure
        # `DATALOADER.BALANCE_SAMPLING: True` upstream to enforce mixed batches.
        OHEM_RATIO = 0.25
        OHEM_INCLUDE_BG = True

        # Run the loss math in FP32 — softmax/sigmoid under autocast can
        # underflow to 0 in FP16 and turn log(0) -> -inf -> NaN downstream.
        pred_logits = outputs["pred_logits"].float()    # [B, Q, num_classes+1]
        pred_masks = pred_masks_raw.float()              # [B, Q, H, W]
        H, W = pred_masks.shape[-2:]

        mask_cls = F.softmax(pred_logits, dim=-1)[..., :-1]    # drop no-object slot
        mask_prob = pred_masks.sigmoid()
        # IMPORTANT: no renormalization — supervise the same unnormalized
        # tensor that semantic_inference_eval thresholds.
        semseg_pred = torch.einsum("bqc,bqhw->bchw", mask_cls, mask_prob)  # [B, C, H, W]

        # Build per-pixel class index. self.num_classes is the "bg / no fg
        # class active" slot. We DO supervise bg pixels (target = 0 on every
        # channel); previously bg was ignored which left the 0.5 threshold
        # untrained against.
        gt_list, valid_idx = [], []
        for i, t in enumerate(targets):
            gt_classes, gt_masks = t["labels"], t["masks"]
            gt_semseg = torch.full(
                (H, W),
                self.num_classes,
                dtype=torch.long,
                device=pred_masks.device,
            )
            if gt_classes.numel() > 0:
                gt_masks_lr = F.interpolate(
                    gt_masks.unsqueeze(1).to(torch.float32),
                    size=(H, W),
                    mode="nearest",
                ).squeeze(1)
                for cls_, mask in zip(gt_classes, gt_masks_lr):
                    gt_semseg[mask > 0] = int(cls_)
            # Even an all-bg image is now a valid supervision signal: it tells
            # the model "no fg should fire here." Include it.
            gt_list.append(gt_semseg)
            valid_idx.append(i)

        if len(gt_list) == 0:
            return _zero()

        gt_stack = torch.stack(gt_list, dim=0)         # [B', H, W] in {0..C-1, C(=bg)}
        pred_stack = semseg_pred[valid_idx]             # [B', C, H, W], values in [0, 1]

        # ---- DEBUG: dump the crafted semseg GT next to source image ------
        # Saves up to a hard cap of unique images to `./debug_semseg_gt/`
        # as color-coded PNGs (green=class 0 / benign, red=class 1 /
        # malignant, black=bg). Skips images we've already dumped, so this
        # only fires once per unique source image and stops after the cap.
        # if extra is not None and extra.get("file_names") is not None:
        #     self._save_debug_gt_labels(gt_stack, valid_idx, extra["file_names"])

        # Per-channel binary targets: 1 only on the channel matching the GT
        # class at this pixel, 0 everywhere else (including all channels on bg
        # pixels). Built by one-hot over C+1 channels then dropping the bg slot.
        with torch.no_grad():
            target_full = F.one_hot(gt_stack, self.num_classes + 1)        # [B', H, W, C+1]
            target_onehot = target_full[..., : self.num_classes].permute(0, 3, 1, 2).float().contiguous()  # [B', C, H, W]

        # Per-channel HINGE loss — designed for unbounded scores. The einsum
        # output `semseg_pred` is bounded in [0, num_queries] (can be > 1) so
        # BCE would require clamping, which saturates the gradient on the
        # "model is very confident wrong" side. Hinge accepts unbounded input
        # natively:
        #     loss = max(0, margin - y_signed × (pred - 0.5))
        # where y_signed ∈ {+1, -1} (+1 for correct channel, -1 for others).
        # Geometry:
        #   - Correct channel: gradient is non-zero until pred ≥ 0.5 + margin.
        #     Then gradient becomes exactly 0 (loss satisfied, no overshoot
        #     incentive — the model isn't punished for "being too right").
        #   - Wrong channel:   gradient is non-zero until pred ≤ 0.5 - margin.
        #     Then gradient becomes 0. Crucially, the wrong-channel gradient
        #     is LINEAR in `pred`, so an over-saturated wrong prediction
        #     (pred = 5.0 instead of 0) still produces a strong corrective
        #     signal — unlike BCE, which capped this at log(eps).
        with torch.cuda.amp.autocast(enabled=False):
            pred32 = pred_stack.float()                        # [B', C, H, W], unbounded
            tgt32  = target_onehot.float()                     # [B', C, H, W], {0, 1}
            centered_pred = pred32 - 0.5                       # signed distance from threshold
            centered_tgt  = tgt32 * 2.0 - 1.0                  # {-1, +1}: positive iff correct chan
            hinge = F.relu(HINGE_MARGIN - centered_tgt * centered_pred)  # [B', C, H, W]
        # Sum across class channels: every channel contributes per-pixel.
        # For bg pixels (target=0 everywhere): every channel pushes pred ≤ 0.5-margin.
        # For fg pixel of class c: channel c pushes pred ≥ 0.5+margin; others push down.
        pixel_loss = hinge.sum(dim=1)  # [B', H, W]

        # ---- Per-pixel class weighting --------------------------------------
        # Build a [B', H, W] weight map keyed by each pixel's GT class. This
        # weights the *pixel's* full gradient (both its positive-channel push
        # and its negative-channel pushes) by the importance of its true class.
        # That's the standard class-weighted CE semantics — multiplying the BCE
        # tensor by per-channel weights instead would scale the "push down on
        # benign" signal on bg pixels too, which is exactly backwards.
        # Uses semantic_class_weights (pixel-area-based) rather than
        # class_weights (instance-count-based) — see SetCriterion.__init__.
        with torch.no_grad():
            class_weight_map = torch.full(
                gt_stack.shape, BG_WEIGHT,
                device=pixel_loss.device, dtype=pixel_loss.dtype,
            )
            if self.semantic_class_weights is not None:
                for c, w in enumerate(self.semantic_class_weights):
                    class_weight_map[gt_stack == c] = float(w)

        # ---- (A) Boundary weighting ---------------------------------------
        # Boundary pixel = any fg class changes within a 3x3 window. This
        # picks up fg-fg edges (benign↔malignant) AND fg-bg edges (polyp↔
        # mucosa), both of which are where the 0.5 threshold has to live.
        with torch.no_grad():
            one_hot_full = (
                F.one_hot(gt_stack, self.num_classes + 1).permute(0, 3, 1, 2).float()
            )
            dil = F.max_pool2d(one_hot_full, 3, 1, 1)
            ero = -F.max_pool2d(-one_hot_full, 3, 1, 1)
            boundary = (
                (dil[:, : self.num_classes] - ero[:, : self.num_classes]).amax(dim=1) > 0
            ).float()
            # Combined weight: class importance × boundary boost.
            # Bg pixels keep weight BG_WEIGHT (no class upweighting); boundary
            # boost applies to all pixels including bg, since the 0.5 decision
            # boundary lives at fg-bg edges.
            weight = class_weight_map * (1.0 + BOUNDARY_ALPHA * boundary)  # [B', H, W]

        weighted = pixel_loss * weight

        # ---- (B) OHEM: class-balanced or global -------------------------
        if weighted.numel() == 0:
            return _zero()

        if OHEM_RATIO >= 1.0:
            # No mining — plain weighted mean across all pixels.
            loss_sem = weighted.sum() / weight.sum().clamp(min=1.0)
        else:
            # Class-balanced mining: each class contributes K samples where
            # K is a fixed fraction of total batch pixels. Scarce classes
            # are oversampled to K; abundant classes are top-K mined.
            total_px = gt_stack.numel()           # B' × H × W
            K = max(int(OHEM_RATIO * total_px), 1)

            contributions = []
            log_contributions = {}
            classes_to_mine = list(range(self.num_classes))
            if OHEM_INCLUDE_BG:
                classes_to_mine.append(self.num_classes)  # bg slot index

            for c in classes_to_mine:
                mask = (gt_stack == c)
                n_px = int(mask.sum().item())
                if n_px == 0:
                    continue
                cls_vals = weighted[mask]   # 1D, length n_px

                if n_px >= K:
                    # Abundant class: keep the K hardest.
                    sampled, _ = cls_vals.topk(K)
                else:
                    # Scarce class: take all + oversample (deterministic
                    # repeats first, then uniform random for the remainder)
                    # to reach K. Keeps the loss-magnitude uniform across
                    # classes; per-pixel gradient is unchanged.
                    repeats = K // n_px
                    remainder = K - repeats * n_px
                    base_idx = torch.arange(n_px, device=cls_vals.device).repeat(repeats)
                    if remainder > 0:
                        rand_idx = torch.randint(
                            0, n_px, (remainder,), device=cls_vals.device
                        )
                        idx = torch.cat([base_idx, rand_idx])
                    else:
                        idx = base_idx
                    sampled = cls_vals[idx]
                
                log_contributions[c] = sampled.mean().item()
                contributions.append(sampled.mean())
            # print("contribution: ", log_contributions)

            if not contributions:
                return _zero()

            # Equal weight across present classes. If you want one class
            # weighted more than another, do it via semantic_class_weights
            # inside `weighted` — don't double-count here.
            loss_sem = torch.stack(contributions).mean()
        return {"loss_mask_semantic_0": loss_sem}
    
    def loss_semantic_(
        self, outputs, targets, indices, num_masks, layer_id, extra, temperature=0.2
    ):
        if layer_id >= self.top_x_layers["mask"]:
            return {"loss_mask_semantic_0": 0}

        semseg_mask_cls = outputs['pred_logits'] # B x 101 x num_classes
        semseg_mask_pred = outputs['pred_masks'] # B x 101 x H x W

        H, W = semseg_mask_pred.shape[-2:]
        mask_cls = F.softmax(semseg_mask_cls, dim=-1)[..., :-1] # exclude background class
        mask_pred = semseg_mask_pred.sigmoid()

        semseg_pred = torch.einsum('bqc,bqhw->bchw', mask_cls, mask_pred)

        select_indices = []
        all_gt_masks = []
        all_file_names = []

        for i, t in enumerate(targets):
            gt_classes = t['labels'] # N
            gt_masks = t['masks'] # N x h x w
            file_name = t['file_name']
            if gt_classes.shape[0] == 0: # no objects
                continue
            
            select_indices.append(i)
            gt_masks = F.interpolate(gt_masks.unsqueeze(1).to(torch.float32), size=(H, W), mode='nearest').squeeze(1)

            gt_semseg_mask = torch.zeros((H, W), dtype=torch.long, device=semseg_pred.device) + self.num_classes # fill with num_classes first
            for cls_, mask in zip(gt_classes, gt_masks):
                gt_semseg_mask[mask > 0] = cls_

            all_gt_masks.append(gt_semseg_mask)
            all_file_names.append(file_name)

        all_gt_masks = torch.stack(all_gt_masks, dim=0)  # b x H x W
        semseg_pred = semseg_pred[select_indices]

        # for gt, file_name in zip(all_gt_masks, all_file_names):
        #     print(gt.shape)
        #     print(torch.unique(gt))
        #     print(gt.max(), gt.min())
        #     image = gt.detach().cpu().numpy()

        #     image = image / image.max() * 255
        #     image = image.astype(np.uint8)

        #     file_name = file_name.split("/")[-1]
        #     cv2.imwrite(f"test_image_semantic/gt_{file_name}", image)
        #     exit()
        
        if len(all_gt_masks) == 0:
            return {"loss_mask_semantic_0": torch.tensor(0.0, device=semseg_pred.device)}
        
        semseg_pred = semseg_pred / (
            semseg_pred.sum(dim=1, keepdim=True) + 1e-6
        )
        loss_sem = F.nll_loss(torch.log(semseg_pred + 1e-6), all_gt_masks, ignore_index=self.num_classes)

        return {"loss_mask_semantic_0": loss_sem}

    def _save_debug_gt_labels(
        self,
        gt_stack,
        valid_idx,
        file_names,
        out_dir="./debug_semseg_gt",
        max_saves=200,
    ):
        """Dump the loss-side GT semseg as a color-coded PNG so we can
        visually verify what the semantic loss is being supervised against.

        Each call:
          - skips images we've already dumped (dedup by basename)
          - stops once `max_saves` unique images have been written
          - writes a 3-channel BGR PNG: green=class 0 (benign), red=class 1
            (malignant), black=bg. Matches the polyp class_mapping.

        Only fires when `extra["file_names"]` is forwarded by the model.
        Lazy imports so a slim deploy path doesn't pay for cv2/numpy here.
        """
        import os
        import numpy as np
        import cv2

        if not hasattr(self, "_debug_gt_seen"):
            self._debug_gt_seen = set()
        if len(self._debug_gt_seen) >= max_saves:
            return

        os.makedirs(out_dir, exist_ok=True)

        # class id -> BGR for cv2.imwrite
        palette = {
            0: (0, 255, 0),    # benign  -> green
            1: (0, 0, 255),    # malignant -> red
            self.num_classes: (0, 0, 0),  # bg -> black
        }

        gt_np = gt_stack.detach().cpu().numpy()  # [B', H, W], int64
        for i, b_idx in enumerate(valid_idx):
            if b_idx >= len(file_names):
                continue
            fn = file_names[b_idx]
            if fn is None:
                continue
            basename = os.path.splitext(os.path.basename(fn))[0]
            if basename in self._debug_gt_seen:
                continue
            if len(self._debug_gt_seen) >= max_saves:
                break

            label = gt_np[i]                 # [H, W]
            H, W = label.shape
            out = np.zeros((H, W, 3), dtype=np.uint8)
            for cid, color in palette.items():
                out[label == cid] = color

            try:
                cv2.imwrite(os.path.join(out_dir, f"{basename}.png"), out)
                self._debug_gt_seen.add(basename)
            except Exception:
                # debug-only; don't take down training if disk write fails
                pass

    def _get_src_permutation_idx(self, indices):
        # permute predictions following indices
        batch_idx = torch.cat(
            [torch.full_like(src, i) for i, (src, _) in enumerate(indices)]
        )
        src_idx = torch.cat([src for (src, _) in indices])
        return batch_idx, src_idx

    def _get_tgt_permutation_idx(self, indices):
        # permute targets following indices
        batch_idx = torch.cat(
            [torch.full_like(tgt, i) for i, (_, tgt) in enumerate(indices)]
        )
        tgt_idx = torch.cat([tgt for (_, tgt) in indices])
        return batch_idx, tgt_idx

    def get_loss(self, loss, outputs, targets, indices, num_masks, layer_id, extra):
        loss_map = {
            "labels": self.loss_labels,
            "masks": self.loss_masks,
            "boxes": self.loss_boxes,
            "captions": self.loss_captions,
            "retrievals": self.loss_itc,
            "captionings": self.loss_captionings,
            "groundings": self.loss_groundings,
            "labels_openimage": self.loss_labels_openimage,
            "spatials": self.loss_spatials,
            "contrastive": self.loss_contrastive,
            "semantic": self.loss_semantic,
            "query_diversity": self.loss_query_diversity,
            "pool_class": self.loss_pool_class,
            "class_embed_contrastive": self.loss_class_embed_contrastive,
        }
        assert loss in loss_map, f"do you really want to compute {loss} loss?"
        return loss_map[loss](outputs, targets, indices, num_masks, layer_id, extra)

    def forward(self, outputs, targets, extra=None):
        """This performs the loss computation.
        Parameters:
             outputs: dict of tensors, see the output specification of the model for the format
             targets: list of dicts, such that len(targets) == batch_size.
                      The expected keys in each dict depends on the losses applied, see each loss' doc
        """
        outputs_without_aux = {k: v for k, v in outputs.items() if k != "aux_outputs"}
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

        # Retrieve the matching between the outputs of the last layer and the targets
        indices = self.matcher(
            outputs_without_aux, targets
        )  # list of matching indices [(i, j)] i.e. prediction i assigned to gt object j

        # Compute the average number of target boxes accross all nodes, for normalization purposes
        num_masks = sum(len(t["labels"]) for t in targets)
        # print("indices: ", indices)
        # print("num_masks: ", num_masks)
        num_masks = torch.as_tensor(
            [num_masks],
            dtype=torch.float,
            device=next(iter(outputs_without_aux.values())).device,
        )  # 1 x num_objects_batch
        if is_dist_avail_and_initialized():
            torch.distributed.all_reduce(num_masks)
        num_masks = torch.clamp(num_masks / get_world_size(), min=1).item()

        # Compute all the requested losses
        losses = {}
        for loss in self.losses:
            losses.update(
                self.get_loss(loss, outputs, targets, indices, num_masks, 0, extra)
            )

        # In case of auxiliary losses, we repeat this process with the output of each intermediate layer.
        if "aux_outputs" in outputs:
            # NOTE: we reverse the aux_outputs so that the first is the second last layer
            for i, aux_outputs in enumerate(outputs["aux_outputs"][::-1]):
                indices = self.matcher(aux_outputs, targets)
                for loss in self.losses:
                    # Skip ONLY contrastive on aux layers — it operates on
                    # `class_embeddings` which is layer-independent (set once
                    # per forward via lang_encoder.get_text_embeddings), so
                    # running it on aux layers multiplies the identical scalar.
                    #
                    # query_diversity and pool_class both read pred_logits,
                    # which IS layer-specific. We want every layer's
                    # classifier outputs to respect the pool assignment and
                    # population diversity, not just the final layer.
                    #
                    # class_embed_contrastive is also skipped on aux: the
                    # geometry we measured at eval time is the final-layer
                    # class_embed geometry, and forcing intermediate decoder
                    # outputs into the same cluster shape isn't obviously
                    # right and doubles gradient mass.
                    if loss not in ("contrastive", "class_embed_contrastive"):
                        l_dict = self.get_loss(
                            loss,
                            aux_outputs,
                            targets,
                            indices,
                            num_masks,
                            (i + 1),
                            extra,
                        )
                        l_dict = {
                            k.replace("_0", f"_{i+1}"): v for k, v in l_dict.items()
                        }
                        losses.update(l_dict)

        return losses

    def forward_vlp(self, outputs, targets, extra=None):
        """This performs the loss computation.
        Parameters:
             outputs: dict of tensors, see the output specification of the model for the format
             targets: list of dicts, such that len(targets) == batch_size.
                      The expected keys in each dict depends on the losses applied, see each loss' doc
        """
        # Compute all the requested losses
        losses = {}
        num_masks = indices = None
        for loss in self.losses:
            losses.update(
                self.get_loss(loss, outputs, targets, indices, num_masks, 0, extra)
            )

        # In case of auxiliary losses, we repeat this process with the output of each intermediate layer.
        if "aux_outputs" in outputs:
            # NOTE: we reverse the aux_outputs so that the first is the second last layer
            for i, aux_outputs in enumerate(outputs["aux_outputs"][::-1]):
                for loss in self.losses:
                    l_dict = self.get_loss(
                        loss, aux_outputs, targets, indices, num_masks, (i + 1), extra
                    )
                    l_dict = {k.replace("_0", f"_{i+1}"): v for k, v in l_dict.items()}
                    losses.update(l_dict)

        return losses

    def forward_grounding(self, outputs, targets, extra=None):
        """This performs the loss computation.
        Parameters:
             outputs: dict of tensors, see the output specification of the model for the format
             targets: list of dicts, such that len(targets) == batch_size.
                      The expected keys in each dict depends on the losses applied, see each loss' doc
        """
        # Compute all the requested losses
        losses = {}
        indices = [[] for i in range(len(targets))]

        # Compute the average number of target boxes accross all nodes, for normalization purposes
        num_masks = sum(len(t["grounding_masks"]) for t in targets) + 1e-7
        num_masks = torch.as_tensor(
            [num_masks], dtype=torch.float, device=next(iter(outputs.values())).device
        )
        if is_dist_avail_and_initialized():
            torch.distributed.all_reduce(num_masks)
        num_masks = torch.clamp(num_masks / get_world_size(), min=1).item()

        for loss in self.losses:
            losses.update(
                self.get_loss(loss, outputs, targets, indices, num_masks, 0, extra)
            )

        # In case of auxiliary losses, we repeat this process with the output of each intermediate layer.
        if "aux_outputs" in outputs:
            # NOTE: we reverse the aux_outputs so that the first is the second last layer
            for i, aux_outputs in enumerate(outputs["aux_outputs"][::-1]):
                for loss in self.losses:
                    l_dict = self.get_loss(
                        loss, aux_outputs, targets, indices, num_masks, (i + 1), extra
                    )
                    l_dict = {k.replace("_0", f"_{i+1}"): v for k, v in l_dict.items()}
                    losses.update(l_dict)

        return losses

    def forward_openimage(self, outputs, targets, extra=None):
        """This performs the loss computation.
        Parameters:
             outputs: dict of tensors, see the output specification of the model for the format
             targets: list of dicts, such that len(targets) == batch_size.
                      The expected keys in each dict depends on the losses applied, see each loss' doc
        """
        neg_class_emb = all_gather_grad(
            torch.cat([x["neg_class_emb"] for x in targets])
        )
        neg_hash = all_gather_grad(torch.cat([x["neg_hash"] for x in targets]))

        extra["neg_class_emb"] = neg_class_emb
        extra["neg_hash"] = neg_hash
        outputs_without_aux = {k: v for k, v in outputs.items() if k != "aux_outputs"}

        # Retrieve the matching between the outputs of the last layer and the targets
        indices, pred_logits = self.matcher.openimage_forward(
            outputs_without_aux, targets, extra=extra
        )
        outputs["pred_logits"] = pred_logits

        # Compute the average number of target boxes accross all nodes, for normalization purposes
        num_masks = sum(len(t["labels"]) for t in targets)
        num_masks = torch.as_tensor(
            [num_masks], dtype=torch.float, device=neg_class_emb.device
        )
        if is_dist_avail_and_initialized():
            torch.distributed.all_reduce(num_masks)
        num_masks = torch.clamp(num_masks / get_world_size(), min=1).item()

        # Compute all the requested losses
        losses = {}
        for loss in self.losses:
            losses.update(
                self.get_loss(loss, outputs, targets, indices, num_masks, 0, extra)
            )

        # In case of auxiliary losses, we repeat this process with the output of each intermediate layer.
        if "aux_outputs" in outputs:
            # NOTE: we reverse the aux_outputs so that the first is the second last layer
            for i, aux_outputs in enumerate(outputs["aux_outputs"][::-1]):
                indices, pred_logits = self.matcher.openimage_forward(
                    aux_outputs, targets, extra=extra
                )
                aux_outputs["pred_logits"] = pred_logits
                for loss in self.losses:
                    l_dict = self.get_loss(
                        loss, aux_outputs, targets, indices, num_masks, (i + 1), extra
                    )
                    l_dict = {k.replace("_0", f"_{i+1}"): v for k, v in l_dict.items()}
                    losses.update(l_dict)

        return losses

    def __repr__(self):
        head = "Criterion " + self.__class__.__name__
        body = [
            "matcher: {}".format(self.matcher.__repr__(_repr_indent=8)),
            "losses: {}".format(self.losses),
            "weight_dict: {}".format(self.weight_dict),
            "num_classes: {}".format(self.num_classes),
            "eos_coef: {}".format(self.eos_coef),
            "num_points: {}".format(self.num_points),
            "oversample_ratio: {}".format(self.oversample_ratio),
            "importance_sample_ratio: {}".format(self.importance_sample_ratio),
        ]
        _repr_indent = 4
        lines = [head] + [" " * _repr_indent + line for line in body]
        return "\n".join(lines)
