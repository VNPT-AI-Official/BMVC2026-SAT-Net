# Copyright (c) Facebook, Inc. and its affiliates.
import torch
from torch.nn import functional as F

from detectron2.layers import cat, shapes_to_tensor
from detectron2.structures import BitMasks, Boxes

# from ..layers import cat, shapes_to_tensor
# from ..structures import BitMasks, Boxes

"""
Shape shorthand in this module:

    N: minibatch dimension size, i.e. the number of RoIs for instance segmenation or the
        number of images for semantic segmenation.
    R: number of ROIs, combined over all images, in the minibatch
    P: number of points
"""


def point_sample(input, point_coords, **kwargs):
    """
    A wrapper around :function:`torch.nn.functional.grid_sample` to support 3D point_coords tensors.
    Unlike :function:`torch.nn.functional.grid_sample` it assumes `point_coords` to lie inside
    [0, 1] x [0, 1] square.

    Args:
        input (Tensor): A tensor of shape (N, C, H, W) that contains features map on a H x W grid.
        point_coords (Tensor): A tensor of shape (N, P, 2) or (N, Hgrid, Wgrid, 2) that contains
        [0, 1] x [0, 1] normalized point coordinates.

    Returns:
        output (Tensor): A tensor of shape (N, C, P) or (N, C, Hgrid, Wgrid) that contains
            features for points in `point_coords`. The features are obtained via bilinear
            interplation from `input` the same way as :function:`torch.nn.functional.grid_sample`.
    """
    add_dim = False
    if point_coords.dim() == 3:
        add_dim = True
        point_coords = point_coords.unsqueeze(2)
    output = F.grid_sample(input, 2.0 * point_coords - 1.0, **kwargs)
    if add_dim:
        output = output.squeeze(3)
    return output


def generate_regular_grid_point_coords(R, side_size, device):
    """
    Generate regular square grid of points in [0, 1] x [0, 1] coordinate space.

    Args:
        R (int): The number of grids to sample, one for each region.
        side_size (int): The side size of the regular grid.
        device (torch.device): Desired device of returned tensor.

    Returns:
        (Tensor): A tensor of shape (R, side_size^2, 2) that contains coordinates
            for the regular grids.
    """
    aff = torch.tensor([[[0.5, 0, 0.5], [0, 0.5, 0.5]]], device=device)
    r = F.affine_grid(aff, torch.Size((1, 1, side_size, side_size)), align_corners=False)
    return r.view(1, -1, 2).expand(R, -1, -1)


def get_uncertain_point_coords_with_randomness(
    coarse_logits, uncertainty_func, num_points, oversample_ratio, importance_sample_ratio
):
    """
    Sample points in [0, 1] x [0, 1] coordinate space based on their uncertainty. The unceratinties
        are calculated for each point using 'uncertainty_func' function that takes point's logit
        prediction as input.
    See PointRend paper for details.

    Args:
        coarse_logits (Tensor): A tensor of shape (N, C, Hmask, Wmask) or (N, 1, Hmask, Wmask) for
            class-specific or class-agnostic prediction.
        uncertainty_func: A function that takes a Tensor of shape (N, C, P) or (N, 1, P) that
            contains logit predictions for P points and returns their uncertainties as a Tensor of
            shape (N, 1, P).
        num_points (int): The number of points P to sample.
        oversample_ratio (int): Oversampling parameter.
        importance_sample_ratio (float): Ratio of points that are sampled via importnace sampling.

    Returns:
        point_coords (Tensor): A tensor of shape (N, P, 2) that contains the coordinates of P
            sampled points.
    """
    assert oversample_ratio >= 1 # 3
    assert importance_sample_ratio <= 1 and importance_sample_ratio >= 0 # 0.75
    num_boxes = coarse_logits.shape[0]
    num_sampled = int(num_points * oversample_ratio)
    point_coords = torch.rand(num_boxes, num_sampled, 2, device=coarse_logits.device, dtype=coarse_logits.dtype)
    point_logits = point_sample(coarse_logits, point_coords, align_corners=False) # num_boxes x 1 x num_sampled
    # It is crucial to calculate uncertainty based on the sampled prediction value for the points.
    # Calculating uncertainties of the coarse predictions first and sampling them for points leads
    # to incorrect results.
    # To illustrate this: assume uncertainty_func(logits)=-abs(logits), a sampled point between
    # two coarse predictions with -1 and 1 logits has 0 logits, and therefore 0 uncertainty value.
    # However, if we calculate uncertainties for the coarse predictions first,
    # both will have -1 uncertainty, and the sampled point will get -1 uncertainty.
    point_uncertainties = uncertainty_func(point_logits)
    num_uncertain_points = int(importance_sample_ratio * num_points)
    num_random_points = num_points - num_uncertain_points
    idx = torch.topk(point_uncertainties[:, 0, :], k=num_uncertain_points, dim=1)[1] # num_boxes x k # top k indices with lowest certainty (logits values closest to 0) for each boxes
    shift = num_sampled * torch.arange(num_boxes, dtype=torch.long, device=coarse_logits.device) # num_boxes
    idx += shift[:, None]
    point_coords = point_coords.view(-1, 2)[idx.view(-1), :].view(
        num_boxes, num_uncertain_points, 2
    ) # num_boxes x k x 2 -> top k float-point coordinates with lowest uncertainty for each boxes
    if num_random_points > 0:
        point_coords = cat(
            [
                point_coords,
                torch.rand(num_boxes, num_random_points, 2, device=coarse_logits.device),
            ],
            dim=1,
        ) # random sample some more points
    return point_coords


def get_boundary_aware_point_coords(
    coarse_logits, target_masks, uncertainty_func, num_points, oversample_ratio, importance_sample_ratio
):
    """
    Sample points based on model uncertainty and explicit ground-truth boundaries.
    """
    assert oversample_ratio >= 1
    assert importance_sample_ratio <= 1 and importance_sample_ratio >= 0
    num_boxes = coarse_logits.shape[0]
    num_sampled = int(num_points * oversample_ratio)
    point_coords = torch.rand(num_boxes, num_sampled, 2, device=coarse_logits.device, dtype=coarse_logits.dtype)
    
    # 1. Model uncertainty
    point_logits = point_sample(coarse_logits, point_coords, align_corners=False)
    point_uncertainties = uncertainty_func(point_logits)
    
    # 2. Boundary detection (morphological gradient)
    padding = 2
    dilation_kernel_size = 5
    boundary_targets = F.max_pool2d(target_masks.float(), dilation_kernel_size, 1, padding) - (-F.max_pool2d(-target_masks.float(), dilation_kernel_size, 1, padding))
    point_boundaries = point_sample(boundary_targets, point_coords, align_corners=False)
    
    # Mix uncertainties: Heavily sample boundary regions by boosting their "uncertainty" artificially
    # Boundaries get +10.0 uncertainty score to guarantee they are selected in the top-k pool

    uncertainty_score = torch.exp(-torch.abs(point_uncertainties))
    boundary_score = point_boundaries
    alpha = 0.3
    point_uncertainties = alpha * uncertainty_score + (1 - alpha) * boundary_score
    num_uncertain_points = int(importance_sample_ratio * num_points)

    print("Check values: ", torch.max(uncertainty_score), torch.min(uncertainty_score), torch.max(boundary_score), torch.min(boundary_score), num_uncertain_points, num_points)
    num_random_points = num_points - num_uncertain_points
    idx = torch.topk(point_uncertainties[:, 0, :], k=num_uncertain_points, dim=1)[1]
    
    shift = num_sampled * torch.arange(num_boxes, dtype=torch.long, device=coarse_logits.device)
    idx += shift[:, None]
    
    # Extract structural boundaries for explicit loss penalization
    extracted_boundaries = point_boundaries.view(-1, 1)[idx.view(-1), :].view(num_boxes, 1, num_uncertain_points)
    
    point_coords = point_coords.view(-1, 2)[idx.view(-1), :].view(
        num_boxes, num_uncertain_points, 2
    )

    # TODO: delete this later
    import numpy as np
    import random
    import os
    import cv2

    H, W = target_masks.shape[-2:]
    for bid in range(num_boxes):
        point_coords_saved = point_coords[bid].view(-1, 2).detach().cpu().numpy()
        saved_image = np.zeros((H, W), dtype=np.uint8)

        # Convert normalized coords → pixel coords
        xs = (point_coords_saved[:, 0] * (W - 1)).astype(int)
        ys = (point_coords_saved[:, 1] * (H - 1)).astype(int)

        # Clip just in case (numerical safety)
        xs = np.clip(xs, 0, W - 1)
        ys = np.clip(ys, 0, H - 1)

        # Draw points
        saved_image[ys, xs] = 255
        saved_mask = target_masks[bid][0].detach().cpu().numpy()
        saved_mask = (saved_mask * 255).astype(np.uint8)
        saved_bound = boundary_targets[bid][0].detach().cpu().numpy()
        saved_bound = (saved_bound / np.max(saved_bound) * 255).astype(np.uint8)

        idx_save = random.randint(0, 1000)
        save_dir = "test_sample_point_loss"

        if not os.path.exists(save_dir):
            os.makedirs(save_dir, exist_ok=True)
            os.makedirs(os.path.join(save_dir, "masks"), exist_ok=True)
            os.makedirs(os.path.join(save_dir, "sampled"), exist_ok=True)
            os.makedirs(os.path.join(save_dir, "sampled_bounds"), exist_ok=True)

        save_mask_name = os.path.join(save_dir, "masks", f"{bid}_{idx_save}.png")
        save_sampled_name = os.path.join(save_dir, "sampled", f"{bid}_{idx_save}.png")
        saved_sampled_bound = os.path.join(save_dir, "sampled_bounds", f"{bid}_{idx_save}.png")
        print("Save sample: ", (H, W, np.max(saved_mask), np.max(saved_image), np.max(saved_bound), saved_mask.shape, saved_image.shape, saved_bound.shape, coarse_logits.shape, target_masks.shape, boundary_targets.shape))
        cv2.imwrite(save_mask_name, saved_mask)
        cv2.imwrite(save_sampled_name, saved_image)
        cv2.imwrite(saved_sampled_bound, saved_bound)

    if num_random_points > 0:
        point_coords = cat(
            [
                point_coords,
                torch.rand(num_boxes, num_random_points, 2, device=coarse_logits.device),
            ],
            dim=1,
        )
        # Pad randomly sampled points with 0 boundary weight
        extracted_boundaries = cat(
            [
                extracted_boundaries,
                torch.zeros(num_boxes, 1, num_random_points, device=coarse_logits.device)
            ],
            dim=2
        )
    return point_coords, extracted_boundaries

import torch
import torch.nn.functional as F
from detectron2.layers import cat


def get_boundary_aware_point_coords_v2(
    coarse_logits,
    target_masks,
    uncertainty_func,
    num_points,
    oversample_ratio,
    importance_sample_ratio,
    boundary_ratio=0.3,
):
    """
    Improved boundary-aware point sampling:
    - Guarantees boundary samples
    - Keeps uncertainty-based sampling (PointRend style)
    - Keeps random sampling for coverage
    """

    assert oversample_ratio >= 1
    assert 0 <= importance_sample_ratio <= 1
    assert 0 <= boundary_ratio <= 1
    assert importance_sample_ratio > boundary_ratio

    importance_sample_ratio = importance_sample_ratio - boundary_ratio

    device = coarse_logits.device
    num_boxes = coarse_logits.shape[0]
    H, W = coarse_logits.shape[-2:]

    # ---------------------------------------------------
    # 1. Compute boundary map (stable, thin)
    # ---------------------------------------------------
    if target_masks.dim() == 3:
        target_masks = target_masks.unsqueeze(1)  # (N,1,H,W)

    kernel = 3
    padding = kernel // 2
    boundary_targets = (
        F.max_pool2d(target_masks.float(), kernel, 1, padding)
        - (-F.max_pool2d(-target_masks.float(), kernel, 1, padding))
    )
    boundary_targets = (boundary_targets > 0).float()  # binary thin boundary

    # ---------------------------------------------------
    # 2. Allocate sampling budget
    # ---------------------------------------------------
    num_boundary = int(boundary_ratio * num_points) # number of points to be sample around the boundary
    num_uncertain = int(importance_sample_ratio * num_points) # number of points to be sample based on model uncertainty
    num_random = num_points - num_boundary - num_uncertain # the rest are randomly sampled

    num_boundary = max(num_boundary, 0)
    num_uncertain = max(num_uncertain, 0)
    num_random = max(num_random, 0)

    # ---------------------------------------------------
    # 3. Boundary sampling (guaranteed)
    # ---------------------------------------------------
    boundary_coords_list = []
    boundary_weights_list = []

    for i in range(num_boxes):
        boundary_map = boundary_targets[i, 0]  # (H,W)
        indices = torch.nonzero(boundary_map, as_tuple=False)

        if len(indices) == 0:
            # fallback if no boundary (rare)
            coords = torch.rand(num_boundary, 2, device=device)
            weights = torch.zeros(num_boundary, device=device)
        else:
            # sample with replacement if needed
            choice = torch.randint(len(indices), (num_boundary,), device=device)
            selected = indices[choice]

            # normalize to [0,1]
            coords = torch.stack(
                [
                    selected[:, 1].float() / W,
                    selected[:, 0].float() / H,
                ],
                dim=1,
            )
            weights = torch.ones(num_boundary, device=device)

        boundary_coords_list.append(coords)
        boundary_weights_list.append(weights)

    boundary_coords = torch.stack(boundary_coords_list, dim=0)  # (N, B, 2)
    boundary_weights = torch.stack(boundary_weights_list, dim=0).unsqueeze(1)  # (N,1,B)

    # ---------------------------------------------------
    # 4. Uncertainty sampling (PointRend style)
    # ---------------------------------------------------
    num_sampled = int(num_uncertain * oversample_ratio)

    if num_uncertain > 0:
        point_coords = torch.rand(
            num_boxes, num_sampled, 2, device=device, dtype=coarse_logits.dtype
        )

        point_logits = point_sample(coarse_logits, point_coords, align_corners=False)
        point_uncertainties = uncertainty_func(point_logits)

        # normalize to (0,1]
        uncertainty_score = torch.exp(-torch.abs(point_uncertainties))

        idx = torch.topk(
            uncertainty_score[:, 0, :], k=num_uncertain, dim=1
        )[1]

        shift = num_sampled * torch.arange(
            num_boxes, dtype=torch.long, device=device
        )
        idx += shift[:, None]

        uncertain_coords = point_coords.view(-1, 2)[idx.view(-1)].view(
            num_boxes, num_uncertain, 2
        )

        uncertain_weights = torch.zeros(
            num_boxes, 1, num_uncertain, device=device
        )
    else:
        uncertain_coords = torch.empty(num_boxes, 0, 2, device=device)
        uncertain_weights = torch.empty(num_boxes, 1, 0, device=device)

    # ---------------------------------------------------
    # 5. Random sampling
    # ---------------------------------------------------
    if num_random > 0:
        random_coords = torch.rand(
            num_boxes, num_random, 2, device=device
        )
        random_weights = torch.zeros(
            num_boxes, 1, num_random, device=device
        )
    else:
        random_coords = torch.empty(num_boxes, 0, 2, device=device)
        random_weights = torch.empty(num_boxes, 1, 0, device=device)

    # ---------------------------------------------------
    # 6. Concatenate everything
    # ---------------------------------------------------
    point_coords = cat(
        [boundary_coords, uncertain_coords, random_coords], dim=1
    )
    extracted_boundaries = cat(
        [boundary_weights, uncertain_weights, random_weights], dim=2
    )

    # import numpy as np
    # import random
    # import os
    # import cv2

    # H, W = target_masks.shape[-2:]


    # for bid in range(num_boxes):
    #     point_coords_saved = point_coords[bid].view(-1, 2).detach().cpu().numpy()
    #     saved_image = np.zeros((H, W), dtype=np.uint8)

    #     # Convert normalized coords → pixel coords
    #     xs = (point_coords_saved[:, 0] * (W - 1)).astype(int)
    #     ys = (point_coords_saved[:, 1] * (H - 1)).astype(int)

    #     # Clip just in case (numerical safety)
    #     xs = np.clip(xs, 0, W - 1)
    #     ys = np.clip(ys, 0, H - 1)

    #     # Draw points
    #     saved_image[ys, xs] = 255
    #     saved_mask = target_masks[bid][0].detach().cpu().numpy()
    #     saved_mask = (saved_mask * 255).astype(np.uint8)

    #     idx_save = random.randint(0, 1000)
    #     save_dir = "test_sample_point_loss"

    #     if not os.path.exists(save_dir):
    #         os.makedirs(save_dir, exist_ok=True)
    #         os.makedirs(os.path.join(save_dir, "masks"), exist_ok=True)
    #         os.makedirs(os.path.join(save_dir, "sampled"), exist_ok=True)

    #     save_mask_name = os.path.join(save_dir, "masks", f"{bid}_{idx_save}.png")
    #     save_sampled_name = os.path.join(save_dir, "sampled", f"{bid}_{idx_save}.png")
    #     cv2.imwrite(save_mask_name, saved_mask)
    #     cv2.imwrite(save_sampled_name, saved_image)

    return point_coords, extracted_boundaries

def get_boundary_aware_point_coords_v3(
    coarse_logits,
    target_masks,
    uncertainty_func,
    num_points,
    oversample_ratio,
    importance_sample_ratio,
    current_epoch=0,
    total_epoch=100,
    boundary_kernel_size=3,
):
    """
    Boundary + Interior + Uncertainty-aware point sampling (fixed version)

    Fixes:
    - resolution mismatch (align GT to logits)
    - missing interior supervision (prevents mask truncation)
    - boundary over-dominance

    boundary_kernel_size controls the thickness of the morphological-gradient
    boundary band at logit resolution (must be odd; padding = ks // 2 keeps
    spatial dims). 3 -> 1-px band (default), 5 -> 2-px band.
    """
    assert boundary_kernel_size % 2 == 1, (
        f"boundary_kernel_size must be odd, got {boundary_kernel_size}"
    )
    bk = int(boundary_kernel_size)
    bk_pad = bk // 2
    progress = float(current_epoch) / float(total_epoch)
    progress = min(max(progress, 0.0), 1.0)

    # Linear ramp (was progress**2) so boundary supervision becomes meaningful
    # well before the final epochs, and a non-zero baseline so even epoch 0
    # gets some boundary points in the mix.
    BOUNDARY_BASE = 0.0        # boundary points at epoch 0
    BOUNDARY_MAX  = 0.40        # boundary points at epoch == total_epoch
    INTERIOR_MAX  = 0.10        # interior cap (kept modest so boundary dominates)
    IMPORTANCE_BASE = 0.75      # uncertainty fraction at epoch 0
    IMPORTANCE_FLOOR = 0.40     # uncertainty fraction at epoch == total_epoch

    boundary_ratio = BOUNDARY_BASE + (BOUNDARY_MAX - BOUNDARY_BASE) * progress
    interior_ratio = INTERIOR_MAX * progress
    importance_sample_ratio = IMPORTANCE_BASE - (IMPORTANCE_BASE - IMPORTANCE_FLOOR) * progress

    # safety clamp
    boundary_ratio = min(boundary_ratio, BOUNDARY_MAX)
    interior_ratio = min(interior_ratio, INTERIOR_MAX)
    importance_sample_ratio = max(importance_sample_ratio, IMPORTANCE_FLOOR)

    assert oversample_ratio >= 1
    assert 0 <= importance_sample_ratio <= 1
    assert 0 <= boundary_ratio <= 1
    assert 0 <= interior_ratio <= 1
    assert boundary_ratio + interior_ratio < 1.0
    assert current_epoch <= total_epoch

    device = coarse_logits.device
    num_boxes = coarse_logits.shape[0]
    H, W = coarse_logits.shape[-2:]

    # ---------------------------------------------------
    # 1. Align GT to logits resolution (CRITICAL FIX)
    # ---------------------------------------------------
    if target_masks.dim() == 3:
        target_masks = target_masks.unsqueeze(1)

    target_masks_resized = F.interpolate(
        target_masks.float(),
        size=(H, W),
        mode="nearest"
    )

    # ---------------------------------------------------
    # 2. Boundary + Interior maps
    # ---------------------------------------------------
    boundary_targets = (
        F.max_pool2d(target_masks_resized, bk, 1, bk_pad)
        - (-F.max_pool2d(-target_masks_resized, bk, 1, bk_pad))
    )
    boundary_targets = (boundary_targets > 0).float()

    interior_targets = (target_masks_resized - boundary_targets).clamp(min=0)

    # ---------------------------------------------------
    # 3. Allocate sampling budget
    # ---------------------------------------------------
    num_boundary = int(boundary_ratio * num_points)
    num_interior = int(interior_ratio * num_points)

    remaining = num_points - num_boundary - num_interior
    num_uncertain = int(importance_sample_ratio * remaining)
    num_random = remaining - num_uncertain

    # Safety
    num_boundary = max(num_boundary, 0)
    num_interior = max(num_interior, 0)
    num_uncertain = max(num_uncertain, 0)
    num_random = max(num_random, 0)

    # ---------------------------------------------------
    # 4. Boundary sampling
    # ---------------------------------------------------
    boundary_coords_list = []
    boundary_weights_list = []

    for i in range(num_boxes):
        boundary_map = boundary_targets[i, 0]
        indices = torch.nonzero(boundary_map, as_tuple=False) 

        if len(indices) == 0:
            coords = torch.rand(num_boundary, 2, device=device) 
            weights = torch.zeros(num_boundary, device=device)
        else:
            choice = torch.randint(len(indices), (num_boundary,), device=device) # allow duplicate sampling 
            selected = indices[choice]

            coords = torch.stack(
                [
                    selected[:, 1].float() / W,
                    selected[:, 0].float() / H,
                ],
                dim=1,
            )
            weights = torch.ones(num_boundary, device=device)

        boundary_coords_list.append(coords)
        boundary_weights_list.append(weights)

    boundary_coords = torch.stack(boundary_coords_list, dim=0)
    boundary_weights = torch.stack(boundary_weights_list, dim=0).unsqueeze(1)

    # ---------------------------------------------------
    # 5. Interior sampling (CRITICAL FIX)
    # ---------------------------------------------------
    interior_coords_list = []
    interior_weights_list = []

    for i in range(num_boxes):
        interior_map = interior_targets[i, 0]
        indices = torch.nonzero(interior_map, as_tuple=False)

        if len(indices) == 0:
            coords = torch.rand(num_interior, 2, device=device)
            weights = torch.zeros(num_interior, device=device)
        else:
            choice = torch.randint(len(indices), (num_interior,), device=device) # allow duplicate sampling 
            selected = indices[choice]

            coords = torch.stack(
                [
                    selected[:, 1].float() / W,
                    selected[:, 0].float() / H,
                ],
                dim=1,
            )
            weights = torch.zeros(num_interior, device=device)

        interior_coords_list.append(coords)
        interior_weights_list.append(weights)

    interior_coords = torch.stack(interior_coords_list, dim=0)
    interior_weights = torch.stack(interior_weights_list, dim=0).unsqueeze(1)

    # ---------------------------------------------------
    # 6. Uncertainty sampling (PointRend style)
    # ---------------------------------------------------
    if num_uncertain > 0:
        num_sampled = int(num_uncertain * oversample_ratio)

        point_coords = torch.rand(
            num_boxes, num_sampled, 2,
            device=device, dtype=coarse_logits.dtype
        )

        point_logits = point_sample(coarse_logits, point_coords, align_corners=False)
        point_uncertainties = uncertainty_func(point_logits)

        # normalize uncertainty → (0,1]
        uncertainty_score = torch.exp(-torch.abs(point_uncertainties))

        idx = torch.topk(
            uncertainty_score[:, 0, :], k=num_uncertain, dim=1
        )[1]

        shift = num_sampled * torch.arange(
            num_boxes, dtype=torch.long, device=device
        )
        idx += shift[:, None]

        uncertain_coords = point_coords.view(-1, 2)[idx.view(-1)].view(
            num_boxes, num_uncertain, 2
        )

        uncertain_weights = torch.zeros(
            num_boxes, 1, num_uncertain, device=device
        )
    else:
        uncertain_coords = torch.empty(num_boxes, 0, 2, device=device)
        uncertain_weights = torch.empty(num_boxes, 1, 0, device=device)

    # ---------------------------------------------------
    # 7. Random sampling
    # ---------------------------------------------------
    if num_random > 0:
        random_coords = torch.rand(num_boxes, num_random, 2, device=device)
        random_weights = torch.zeros(num_boxes, 1, num_random, device=device)
    else:
        random_coords = torch.empty(num_boxes, 0, 2, device=device)
        random_weights = torch.empty(num_boxes, 1, 0, device=device)

    # ---------------------------------------------------
    # 8. Combine all samples
    # ---------------------------------------------------
    point_coords = cat(
        [boundary_coords, interior_coords, uncertain_coords, random_coords],
        dim=1
    )

    # import numpy as np
    # import random
    # import os
    # import cv2
    # H, W = target_masks.shape[-2:]

    # for bid in range(num_boxes):
    #     coords = point_coords[bid].detach().cpu().numpy()

    #     # RGB image
    #     saved_image = np.zeros((H, W, 3), dtype=np.uint8)

    #     # Convert normalized coords → pixel coords
    #     xs = (coords[:, 0] * (W - 1)).astype(int)
    #     ys = (coords[:, 1] * (H - 1)).astype(int)

    #     xs = np.clip(xs, 0, W - 1)
    #     ys = np.clip(ys, 0, H - 1)

    #     # ---- Assign colors based on sampling type ----
    #     # Order must match concatenation:
    #     # [boundary, interior, uncertain, random]

    #     idx_b_start = 0
    #     idx_b_end = num_boundary

    #     idx_i_end = idx_b_end + num_interior
    #     idx_u_end = idx_i_end + num_uncertain
    #     idx_r_end = idx_u_end + num_random

    #     print(num_boundary, num_interior, num_uncertain, num_random)

    #     for i in range(len(xs)):
    #         x, y = xs[i], ys[i]

    #         if i < idx_b_end:
    #             color = (0, 0, 255)        # 🔴 boundary (BGR)
    #         elif i < idx_i_end:
    #             color = (0, 255, 0)        # 🟢 interior
    #         elif i < idx_u_end:
    #             color = (255, 0, 0)        # 🔵 uncertainty
    #         else:
    #             color = (0, 255, 255)      # 🟡 random

    #         saved_image[y, x] = color

    #     # Save GT mask
    #     saved_mask = target_masks[bid][0].detach().cpu().numpy()
    #     saved_mask = (saved_mask * 255).astype(np.uint8)

    #     idx_save = random.randint(0, 1000)
    #     save_dir = "test_sample_point_loss"

    #     os.makedirs(os.path.join(save_dir, "masks"), exist_ok=True)
    #     os.makedirs(os.path.join(save_dir, "sampled"), exist_ok=True)

    #     save_mask_name = os.path.join(save_dir, "masks", f"{bid}_{idx_save}.png")
    #     save_sampled_name = os.path.join(save_dir, "sampled", f"{bid}_{idx_save}.png")

    #     cv2.imwrite(save_mask_name, saved_mask)
    #     cv2.imwrite(save_sampled_name, saved_image)

    extracted_boundaries = cat(
        [boundary_weights, interior_weights, uncertain_weights, random_weights],
        dim=2
    )

    return point_coords, extracted_boundaries

def get_uncertain_point_coords_on_grid(uncertainty_map, num_points):
    """
    Find `num_points` most uncertain points from `uncertainty_map` grid.

    Args:
        uncertainty_map (Tensor): A tensor of shape (N, 1, H, W) that contains uncertainty
            values for a set of points on a regular H x W grid.
        num_points (int): The number of points P to select.

    Returns:
        point_indices (Tensor): A tensor of shape (N, P) that contains indices from
            [0, H x W) of the most uncertain points.
        point_coords (Tensor): A tensor of shape (N, P, 2) that contains [0, 1] x [0, 1] normalized
            coordinates of the most uncertain points from the H x W grid.
    """
    R, _, H, W = uncertainty_map.shape
    h_step = 1.0 / float(H)
    w_step = 1.0 / float(W)

    num_points = min(H * W, num_points)
    point_indices = torch.topk(uncertainty_map.view(R, H * W), k=num_points, dim=1)[1]
    point_coords = torch.zeros(R, num_points, 2, dtype=torch.float, device=uncertainty_map.device)
    point_coords[:, :, 0] = w_step / 2.0 + (point_indices % W).to(torch.float) * w_step
    point_coords[:, :, 1] = h_step / 2.0 + (point_indices // W).to(torch.float) * h_step
    return point_indices, point_coords


def point_sample_fine_grained_features(features_list, feature_scales, boxes, point_coords):
    """
    Get features from feature maps in `features_list` that correspond to specific point coordinates
        inside each bounding box from `boxes`.

    Args:
        features_list (list[Tensor]): A list of feature map tensors to get features from.
        feature_scales (list[float]): A list of scales for tensors in `features_list`.
        boxes (list[Boxes]): A list of I Boxes  objects that contain R_1 + ... + R_I = R boxes all
            together.
        point_coords (Tensor): A tensor of shape (R, P, 2) that contains
            [0, 1] x [0, 1] box-normalized coordinates of the P sampled points.

    Returns:
        point_features (Tensor): A tensor of shape (R, C, P) that contains features sampled
            from all features maps in feature_list for P sampled points for all R boxes in `boxes`.
        point_coords_wrt_image (Tensor): A tensor of shape (R, P, 2) that contains image-level
            coordinates of P points.
    """
    cat_boxes = Boxes.cat(boxes)
    num_boxes = [b.tensor.size(0) for b in boxes]

    point_coords_wrt_image = get_point_coords_wrt_image(cat_boxes.tensor, point_coords)
    split_point_coords_wrt_image = torch.split(point_coords_wrt_image, num_boxes)

    point_features = []
    for idx_img, point_coords_wrt_image_per_image in enumerate(split_point_coords_wrt_image):
        point_features_per_image = []
        for idx_feature, feature_map in enumerate(features_list):
            h, w = feature_map.shape[-2:]
            scale = shapes_to_tensor([w, h]) / feature_scales[idx_feature]
            point_coords_scaled = point_coords_wrt_image_per_image / scale.to(feature_map.device)
            point_features_per_image.append(
                point_sample(
                    feature_map[idx_img].unsqueeze(0),
                    point_coords_scaled.unsqueeze(0),
                    align_corners=False,
                )
                .squeeze(0)
                .transpose(1, 0)
            )
        point_features.append(cat(point_features_per_image, dim=1))

    return cat(point_features, dim=0), point_coords_wrt_image


def get_point_coords_wrt_image(boxes_coords, point_coords):
    """
    Convert box-normalized [0, 1] x [0, 1] point cooordinates to image-level coordinates.

    Args:
        boxes_coords (Tensor): A tensor of shape (R, 4) that contains bounding boxes.
            coordinates.
        point_coords (Tensor): A tensor of shape (R, P, 2) that contains
            [0, 1] x [0, 1] box-normalized coordinates of the P sampled points.

    Returns:
        point_coords_wrt_image (Tensor): A tensor of shape (R, P, 2) that contains
            image-normalized coordinates of P sampled points.
    """
    with torch.no_grad():
        point_coords_wrt_image = point_coords.clone()
        point_coords_wrt_image[:, :, 0] = point_coords_wrt_image[:, :, 0] * (
            boxes_coords[:, None, 2] - boxes_coords[:, None, 0]
        )
        point_coords_wrt_image[:, :, 1] = point_coords_wrt_image[:, :, 1] * (
            boxes_coords[:, None, 3] - boxes_coords[:, None, 1]
        )
        point_coords_wrt_image[:, :, 0] += boxes_coords[:, None, 0]
        point_coords_wrt_image[:, :, 1] += boxes_coords[:, None, 1]
    return point_coords_wrt_image


def sample_point_labels(instances, point_coords):
    """
    Sample point labels from ground truth mask given point_coords.

    Args:
        instances (list[Instances]): A list of N Instances, where N is the number of images
            in the batch. So, i_th elememt of the list contains R_i objects and R_1 + ... + R_N is
            equal to R. The ground-truth gt_masks in each instance will be used to compute labels.
        points_coords (Tensor): A tensor of shape (R, P, 2), where R is the total number of
            instances and P is the number of points for each instance. The coordinates are in
            the absolute image pixel coordinate space, i.e. [0, H] x [0, W].

    Returns:
        Tensor: A tensor of shape (R, P) that contains the labels of P sampled points.
    """
    with torch.no_grad():
        gt_mask_logits = []
        point_coords_splits = torch.split(
            point_coords, [len(instances_per_image) for instances_per_image in instances]
        )
        for i, instances_per_image in enumerate(instances):
            if len(instances_per_image) == 0:
                continue
            assert isinstance(
                instances_per_image.gt_masks, BitMasks
            ), "Point head works with GT in 'bitmask' format. Set INPUT.MASK_FORMAT to 'bitmask'."

            gt_bit_masks = instances_per_image.gt_masks.tensor
            h, w = instances_per_image.gt_masks.image_size
            scale = torch.tensor([w, h], dtype=torch.float, device=gt_bit_masks.device)
            points_coord_grid_sample_format = point_coords_splits[i] / scale
            gt_mask_logits.append(
                point_sample(
                    gt_bit_masks.to(torch.float32).unsqueeze(1),
                    points_coord_grid_sample_format,
                    align_corners=False,
                ).squeeze(1)
            )

    point_labels = cat(gt_mask_logits)
    return point_labels
