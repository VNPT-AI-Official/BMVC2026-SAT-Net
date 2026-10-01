import logging
import itertools
import torch
from torchvision.ops import box_iou

from detectron2.structures import BoxMode
from detectron2.data import MetadataCatalog
from detectron2.utils.comm import all_gather, is_main_process, synchronize
from detectron2.evaluation.evaluator import DatasetEvaluator
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)
import cv2
import numpy as np
import os
import torch.nn.functional as F


class GroundingEvaluatorPolyp(DatasetEvaluator):
    def __init__(
        self,
        dataset_name,
        compute_box=False,
        distributed=True,
        save_image=False,
        save_dir="eval_pred_results",
    ):
        self._logger = logging.getLogger(__name__)
        self._dataset_name = dataset_name
        self._distributed = distributed
        self._cpu_device = torch.device("cpu")
        self._compute_box = compute_box
        self._save_image = save_image
        self._save_dir = save_dir
        meta = MetadataCatalog.get(dataset_name)
        self._color_map = meta.get("class_mapping", None)
        # Number of fg classes. Defaults to 2 for the legacy polyp benchmark
        # (benign + malignant). Single-class datasets register `num_classes=1`
        # in their MetadataCatalog entry.
        self._num_fg_classes = int(meta.get("num_classes", 2))

    def reset(self):
        self.cum_I = 0
        self.cum_U = 0
        self.mIoU = 0
        self.mDice = 0

        n = self._num_fg_classes
        self.cum_I_classes = torch.zeros(n, device=self._cpu_device)
        self.cum_U_classes = torch.zeros(n, device=self._cpu_device)
        self.mIoU_classes = torch.zeros(n, device=self._cpu_device)
        self.mDice_classes = torch.zeros(n, device=self._cpu_device)
        self.seg_total_classes = torch.zeros(n, device=self._cpu_device)

        # Per-(gt-category, predicted-class) predicted-pixel accumulators.
        # Rows: gt category index — 0=benign_only, 1=malignant_only, 2=both, 3=neither.
        # Cols: predicted fg class — 0=benign, 1=malignant.
        # Use floats so all_gather + sum stays well-typed across workers.
        self.GT_CATEGORIES = ["benign_only", "malignant_only", "both", "neither"]
        self.pred_px_by_gt = torch.zeros(4, 2, device=self._cpu_device)
        self.gt_px_by_gt = torch.zeros(4, 2, device=self._cpu_device)
        self.image_count_by_gt = torch.zeros(4, device=self._cpu_device)

        self.eval_seg_iou_list = [0.5, 0.6, 0.7, 0.8, 0.9]
        self.seg_correct = torch.zeros(
            len(self.eval_seg_iou_list), device=self._cpu_device
        )
        self.seg_total = 0

        # class_embed cosine diagnostic — bucket active queries by their
        # predicted foreground class, accumulate intra/inter pair cosines.
        # See GroundingEvaluator.reset() in grounding_evaluation.py for the
        # detailed comment; this is the mirror for the polyp evaluator.
        self.ce_cos_intra_sum = {}
        self.ce_cos_intra_cnt = {}
        self.ce_cos_inter_sum = {}
        self.ce_cos_inter_cnt = {}
        self.ce_class_mean = {}
        self.ce_class_qcount = {}
        self.ce_active_queries_per_image = []
        self.ce_per_image = []

        # SECOND diagnostic: restrict to the top-K queries by mask area
        # fraction per image — these are the queries that actually drive
        # the semseg einsum (high mask sigmoid mass → high contribution to
        # any pixel's class softmax). The "all-active" version above can be
        # dominated by a long tail of low-mass queries whose geometry has
        # nothing to do with the final semseg decision. Comparing the two
        # surfaces tells us whether SupCon is separating the decisive
        # queries or just shuffling the tail.
        self.ce_topk_intra_sum = {}
        self.ce_topk_intra_cnt = {}
        self.ce_topk_inter_sum = {}
        self.ce_topk_inter_cnt = {}
        self.ce_topk_class_mean = {}
        self.ce_topk_class_qcount = {}
        self.ce_topk_per_image = []
        # if os.path.exists(self._save_dir):
        #     import shutil
        #     shutil.rmtree(self._save_dir)

    @staticmethod
    def computeIoU(pred_seg, gd_seg):
        I = pred_seg & gd_seg
        U = pred_seg | gd_seg
        return I, U

    def process(self, inputs, outputs):
        for input, output in zip(inputs, outputs):
            logits = output["grounding_mask"].sigmoid()  # H x W
            multi_mask = logits.shape[0] > 1 # check if multiple masks are predicted
            semseg_mask = output["semseg_mask"]  # H x W
            num_classes = output["num_classes"]  # 2

            gt = (
                input["instances"].gt_masks.tensor.bool().to(logits.device)
            )  # 2 x H x W
            # assert (
            #     len(logits.shape) == 2
            # ), f"Unexpected logits shape: {logits.shape}"
            # assert (
            #     len(semseg_mask.shape) == 2
            # ), f"Unexpected semseg_mask shape: {semseg_mask.shape}"
            # assert len(gt.shape) == 3, f"Unexpected gt shape: {gt.shape}"
            classes = input["groundings"]["classes"]

            width, height = input["width"], input["height"]

            # print("before: ", semseg_mask.shape)
            if len(logits.shape) == 2:
                logits = logits.unsqueeze(0)  # 1 x H x W
            if len(gt.shape) == 2:
                gt = gt.unsqueeze(0)
            if len(semseg_mask.shape) == 2:
                semseg_mask = semseg_mask.unsqueeze(0)
                # print("middle: ", semseg_mask.shape)

            logits = F.interpolate(
                logits.unsqueeze(0),
                (height, width),
                mode="bilinear",
                align_corners=False,
            )[0]
            # print("after: ", semseg_mask.shape)
            semseg_mask = F.interpolate(
                semseg_mask.unsqueeze(0), (height, width), mode="nearest"
            )[0]
            try:
                gt = F.interpolate(
                    gt.float().unsqueeze(0), (height, width), mode="nearest"
                )[0].bool()
            except:
                self._logger.error(
                    "gt shape: {}, image name: {}".format(gt.shape, input["file_name"])
                )
                raise
            grounding_pred = logits > 0.75
            if multi_mask:
                grounding_pred = torch.max(grounding_pred, dim=0)[0].unsqueeze(0)
            # C3: bool union of all per-instance / per-class GT masks. The old
            # `torch.sum(gt, dim=0)` produced an int tensor whose values were >1
            # at fg/fg overlap pixels, and the bitwise `&` / `|` in computeIoU
            # then dropped the intersection (1 & 2 == 0) and overcounted the
            # union (1 | 2 == 3). Bool gives a proper logical AND/OR.
            grounding_gt = gt.any(dim=0, keepdim=True)

            bsi = len(grounding_pred)  # expect to be 1

            if self._save_image:
                subset_name = self._dataset_name
                for _prefix in ("polyp_simple_test_", "polyp_neod_test_", "polyp_test_"):
                    if subset_name.startswith(_prefix):
                        subset_name = subset_name[len(_prefix):]
                        break
                if subset_name.endswith("_sem_seg"):
                    subset_name = subset_name[: -len("_sem_seg")]
                subset_dir = os.path.join(self._save_dir, subset_name)
                save_path_grd = os.path.join(subset_dir, "grounding_masks")
                save_path_sem = os.path.join(subset_dir, "semseg_masks")
                if not os.path.exists(save_path_grd):
                    os.makedirs(save_path_grd)
                if not os.path.exists(save_path_sem):
                    os.makedirs(save_path_sem)
                file_path = input["file_name"]
                file_name = os.path.basename(file_path)
                save_name = ".".join(file_name.split(".")[:-1]) + ".png"

                pred_image = (
                    torch.max(grounding_pred, dim=0)[0].cpu().numpy() * 255
                ).astype(np.uint8)
                cv2.imwrite(os.path.join(save_path_grd, save_name), pred_image)

                semseg_map = semseg_mask.cpu().numpy()
                if len(semseg_map.shape) == 3:
                    semseg_map = semseg_map[0]  # H x W

                semseg_image = np.zeros(
                    (semseg_map.shape[0], semseg_map.shape[1], 3), dtype=np.uint8
                )

                if self._color_map is not None:
                    for hex_color, (c_name, class_id) in self._color_map.items():
                        if class_id == -1:
                            continue
                        hex_c = hex_color.lstrip("#")
                        r = int(hex_c[0:2], 16)
                        g = int(hex_c[2:4], 16)
                        b = int(hex_c[4:6], 16)
                        # OpenCV uses BGR
                        semseg_image[semseg_map == class_id] = (b, g, r)

                cv2.imwrite(os.path.join(save_path_sem, save_name), semseg_image)

            # grounding segment metrics
            I, U = self.computeIoU(grounding_pred, grounding_gt)
            self.cum_I += I.sum().cpu()
            self.cum_U += U.sum().cpu()
            IoU = I.reshape(bsi, -1).sum(-1) * 1.0 / (U.reshape(bsi, -1).sum(-1) + 1e-6)
            Dice = (
                2
                * I.reshape(bsi, -1).sum(-1)
                * 1.0
                / (U.reshape(bsi, -1).sum(-1) + I.reshape(bsi, -1).sum(-1) + 1e-6)
            )
            self.mIoU += IoU.sum().cpu()
            self.mDice += Dice.sum().cpu()

            # Per-class semseg metrics (fixes C1 + C2).
            #
            # C1: previously `for cid, cgt_mask in zip(classes, gt)` iterated
            #     once per GT mask. In `_call_image_label` mode that's per
            #     class, but in `_call_json_label` mode `gt_masks` has one mask
            #     per *region*. With two regions of the same class in an image,
            #     the loop ran twice with `semseg_pred_mask = semseg_mask == cid`
            #     (the whole-image class prediction) — predictions of region 2
            #     were counted as FP against region 1 and vice versa.
            #     Fix: aggregate GT per class once (union of regions of that
            #     class), then compare against the whole-image class prediction.
            #
            # C2: the old loop only iterated over classes present in GT, so
            #     false positives for absent classes were never accumulated.
            #     Fix: iterate over ALL fg classes; for absent classes feed an
            #     all-zero `cgt_mask` so FP pixels still go into `cum_U_classes`
            #     and `cIoU` is properly penalized.
            #     For mIoU we still only count images that contain the class
            #     (avoids 0/0 on classes the image never had) — this matches
            #     the conventional per-image macro-IoU semantics.
            classes_t = torch.as_tensor(
                [int(c) for c in classes], device=gt.device, dtype=torch.long
            )
            num_fg_classes = self.cum_I_classes.shape[0]  # 2 for polyp
            for cid in range(num_fg_classes):
                sel = (classes_t == cid)
                present = bool(sel.any().item()) if sel.numel() > 0 else False
                if present:
                    cgt_mask = gt[sel].any(dim=0, keepdim=True)  # (1, H, W) bool
                else:
                    cgt_mask = torch.zeros_like(grounding_gt)    # (1, H, W) bool
                semseg_pred_mask = (semseg_mask == cid)          # (1, H, W) bool
                semseg_I, semseg_U = self.computeIoU(semseg_pred_mask, cgt_mask)

                # Always accumulate cIoU/cDice — this lets FP pixels for
                # absent classes punish the cumulative metric (C2 fix).
                self.cum_I_classes[cid] += semseg_I.sum().cpu()
                self.cum_U_classes[cid] += semseg_U.sum().cpu()

                # Per-image mIoU/mDice: only count images that contain the
                # class in GT, otherwise we'd be averaging in 0/0 cases.
                if present:
                    I_sum = semseg_I.reshape(bsi, -1).sum(-1) * 1.0
                    U_sum = semseg_U.reshape(bsi, -1).sum(-1) * 1.0
                    semseg_IoU = I_sum / (U_sum + 1e-6)
                    semseg_Dice = 2 * I_sum / (U_sum + I_sum + 1e-6)
                    self.mIoU_classes[cid] += semseg_IoU.sum().cpu()
                    self.mDice_classes[cid] += semseg_Dice.sum().cpu()
                    self.seg_total_classes[cid] += bsi

            # ---- Per-(gt-category, predicted-class) pixel diagnostics ------
            # Categorize image by which GT classes are present, then tally
            # predicted pixels per class. Used to see where the model is
            # putting its predictions — e.g. "on benign-only images, how many
            # pixels does the model predict as malignant?"
            present_classes = set(int(c) for c in classes_t.tolist())
            has_benign = 0 in present_classes
            has_malig  = 1 in present_classes
            if has_benign and not has_malig:
                gt_cat = 0   # benign_only
            elif has_malig and not has_benign:
                gt_cat = 1   # malignant_only
            elif has_benign and has_malig:
                gt_cat = 2   # both
            else:
                gt_cat = 3   # neither (shouldn't happen for this dataset)

            self.image_count_by_gt[gt_cat] += 1
            for pred_cid in range(num_fg_classes):
                pred_px = (semseg_mask == pred_cid).sum().item()
                self.pred_px_by_gt[gt_cat, pred_cid] += pred_px
                # Track GT pixel totals too, so we can report
                # "model predicted X% of the benign-GT pixel mass" later.
                sel = (classes_t == pred_cid)
                if sel.any():
                    gt_px = gt[sel].any(dim=0).sum().item()
                else:
                    gt_px = 0
                self.gt_px_by_gt[gt_cat, pred_cid] += gt_px

            self.seg_total += bsi

            # ---- class_embed cosine diagnostic ---------------------------
            # Mirror of GroundingEvaluator: bucket active queries by their
            # predicted foreground class and accumulate intra/inter cosines.
            # We treat the polyp foreground GT category (benign-only,
            # malignant-only, both) as the "image-level" label that lets us
            # split per-image rows; the bucket key on the cosines themselves
            # is the *predicted* class so we can see how the head's geometry
            # clusters whichever way it bets.
            diag = output.get("class_embed_diag")
            if diag is not None:
                ce = diag["class_embed"]               # (Q, D), L2-normalized
                pc = diag["pred_class"]                # (Q,)
                af = diag["area_frac"]                 # (Q,)
                active = (af > 0.001)
                if active.any():
                    ce_a = ce[active]
                    pc_a = pc[active]
                    self.ce_active_queries_per_image.append(int(active.sum().item()))
                    per_class = {}
                    classes_here = torch.unique(pc_a).tolist()
                    for c in classes_here:
                        sel = (pc_a == c)
                        embs_c = ce_a[sel]
                        per_class[c] = embs_c
                        if c not in self.ce_class_mean:
                            self.ce_class_mean[c] = torch.zeros_like(embs_c[0])
                            self.ce_class_qcount[c] = 0
                        self.ce_class_mean[c] += embs_c.sum(dim=0)
                        self.ce_class_qcount[c] += embs_c.shape[0]
                        if embs_c.shape[0] > 1:
                            sims = embs_c @ embs_c.T
                            tri = torch.triu_indices(
                                embs_c.shape[0], embs_c.shape[0], offset=1
                            )
                            intra_pairs = sims[tri[0], tri[1]]
                            self.ce_cos_intra_sum[c] = (
                                self.ce_cos_intra_sum.get(c, 0.0) + intra_pairs.sum().item()
                            )
                            self.ce_cos_intra_cnt[c] = (
                                self.ce_cos_intra_cnt.get(c, 0) + intra_pairs.numel()
                            )
                    cls_sorted = sorted(per_class.keys())
                    for i_c1 in range(len(cls_sorted)):
                        for i_c2 in range(i_c1 + 1, len(cls_sorted)):
                            c1, c2 = cls_sorted[i_c1], cls_sorted[i_c2]
                            inter = per_class[c1] @ per_class[c2].T
                            key = (c1, c2)
                            self.ce_cos_inter_sum[key] = (
                                self.ce_cos_inter_sum.get(key, 0.0) + inter.sum().item()
                            )
                            self.ce_cos_inter_cnt[key] = (
                                self.ce_cos_inter_cnt.get(key, 0) + inter.numel()
                            )
                    counts = {int(k): int((pc_a == k).sum().item()) for k in classes_here}
                    self.ce_per_image.append({
                        "image": os.path.basename(input.get("file_name", "")),
                        "gt_category": self.GT_CATEGORIES[gt_cat],
                        "active_queries": int(active.sum().item()),
                        "pred_class_counts": counts,
                    })

                # ---- top-K (semseg-decisive queries) accumulation ----------
                # Restrict to the K queries with highest mask area fraction
                # per image. These are the queries that contribute the most
                # to the einsum(mask, softmax) at semseg time — i.e. the
                # ones whose class bet actually decides pixel labels.
                # K is bounded above by the number of queries with positive
                # area; images with fewer than 2 such queries contribute
                # nothing to pair stats.
                TOPK = 10
                pos = (af > 0)
                if pos.any():
                    af_pos = af[pos]
                    ce_pos = ce[pos]
                    pc_pos = pc[pos]
                    k = min(TOPK, af_pos.numel())
                    topk_idx = torch.topk(af_pos, k).indices
                    ce_t = ce_pos[topk_idx]
                    pc_t = pc_pos[topk_idx]
                    per_class_t = {}
                    classes_here_t = torch.unique(pc_t).tolist()
                    for c in classes_here_t:
                        sel = (pc_t == c)
                        embs_c = ce_t[sel]
                        per_class_t[c] = embs_c
                        if c not in self.ce_topk_class_mean:
                            self.ce_topk_class_mean[c] = torch.zeros_like(embs_c[0])
                            self.ce_topk_class_qcount[c] = 0
                        self.ce_topk_class_mean[c] += embs_c.sum(dim=0)
                        self.ce_topk_class_qcount[c] += embs_c.shape[0]
                        if embs_c.shape[0] > 1:
                            sims = embs_c @ embs_c.T
                            tri = torch.triu_indices(
                                embs_c.shape[0], embs_c.shape[0], offset=1
                            )
                            intra_pairs = sims[tri[0], tri[1]]
                            self.ce_topk_intra_sum[c] = (
                                self.ce_topk_intra_sum.get(c, 0.0) + intra_pairs.sum().item()
                            )
                            self.ce_topk_intra_cnt[c] = (
                                self.ce_topk_intra_cnt.get(c, 0) + intra_pairs.numel()
                            )
                    cls_sorted_t = sorted(per_class_t.keys())
                    for i_c1 in range(len(cls_sorted_t)):
                        for i_c2 in range(i_c1 + 1, len(cls_sorted_t)):
                            c1, c2 = cls_sorted_t[i_c1], cls_sorted_t[i_c2]
                            inter = per_class_t[c1] @ per_class_t[c2].T
                            key = (c1, c2)
                            self.ce_topk_inter_sum[key] = (
                                self.ce_topk_inter_sum.get(key, 0.0) + inter.sum().item()
                            )
                            self.ce_topk_inter_cnt[key] = (
                                self.ce_topk_inter_cnt.get(key, 0) + inter.numel()
                            )
                    counts_t = {int(c): int((pc_t == c).sum().item()) for c in classes_here_t}
                    # Also stash mean area-frac of the kept top-K, so we can
                    # sanity-check that "top-K" is actually pulling decisive
                    # queries (mean area_frac should be >> 0.001).
                    af_topk_mean = float(af_pos[topk_idx].mean().item())
                    self.ce_topk_per_image.append({
                        "image": os.path.basename(input.get("file_name", "")),
                        "gt_category": self.GT_CATEGORIES[gt_cat],
                        "topk_queries": int(k),
                        "pred_class_counts": counts_t,
                        "mean_area_frac": af_topk_mean,
                    })

    def evaluate(self):
        if self._distributed:
            synchronize()
            self.cum_I = torch.stack(all_gather(self.cum_I)).sum()
            self.cum_U = torch.stack(all_gather(self.cum_U)).sum()
            self.mIoU = torch.stack(all_gather(self.mIoU)).sum()
            self.mDice = torch.stack(all_gather(self.mDice)).sum()

            # Gather class-wise metrics
            self.cum_I_classes = torch.stack(all_gather(self.cum_I_classes)).sum(0)
            self.cum_U_classes = torch.stack(all_gather(self.cum_U_classes)).sum(0)
            self.mIoU_classes = torch.stack(all_gather(self.mIoU_classes)).sum(0)
            self.mDice_classes = torch.stack(all_gather(self.mDice_classes)).sum(0)
            self.seg_total_classes = torch.stack(
                all_gather(self.seg_total_classes)
            ).sum(0)

            # Gather pixel-distribution diagnostics
            self.pred_px_by_gt     = torch.stack(all_gather(self.pred_px_by_gt)).sum(0)
            self.gt_px_by_gt       = torch.stack(all_gather(self.gt_px_by_gt)).sum(0)
            self.image_count_by_gt = torch.stack(all_gather(self.image_count_by_gt)).sum(0)

            self.seg_correct = torch.stack(all_gather(self.seg_correct)).sum(0)
            self.seg_total = sum(all_gather(self.seg_total))

            # class_embed cosine accumulators are dicts (intra/inter sums
            # and counts) plus running class-mean tensors. all_gather is
            # picklable-object compatible, so gather the dicts directly and
            # merge by summing values across ranks.
            def _merge_sum_dicts(local):
                merged = {}
                for d in all_gather(local):
                    for k, v in d.items():
                        if isinstance(v, torch.Tensor):
                            if k not in merged:
                                merged[k] = v.clone()
                            else:
                                merged[k] = merged[k] + v
                        else:
                            merged[k] = merged.get(k, 0) + v
                return merged
            self.ce_cos_intra_sum = _merge_sum_dicts(self.ce_cos_intra_sum)
            self.ce_cos_intra_cnt = _merge_sum_dicts(self.ce_cos_intra_cnt)
            self.ce_cos_inter_sum = _merge_sum_dicts(self.ce_cos_inter_sum)
            self.ce_cos_inter_cnt = _merge_sum_dicts(self.ce_cos_inter_cnt)
            self.ce_class_mean    = _merge_sum_dicts(self.ce_class_mean)
            self.ce_class_qcount  = _merge_sum_dicts(self.ce_class_qcount)
            # top-K accumulators (semseg-decisive queries surface).
            self.ce_topk_intra_sum   = _merge_sum_dicts(self.ce_topk_intra_sum)
            self.ce_topk_intra_cnt   = _merge_sum_dicts(self.ce_topk_intra_cnt)
            self.ce_topk_inter_sum   = _merge_sum_dicts(self.ce_topk_inter_sum)
            self.ce_topk_inter_cnt   = _merge_sum_dicts(self.ce_topk_inter_cnt)
            self.ce_topk_class_mean  = _merge_sum_dicts(self.ce_topk_class_mean)
            self.ce_topk_class_qcount = _merge_sum_dicts(self.ce_topk_class_qcount)
            self.ce_topk_per_image = list(
                itertools.chain(*all_gather(self.ce_topk_per_image))
            )
            self.ce_active_queries_per_image = list(
                itertools.chain(*all_gather(self.ce_active_queries_per_image))
            )
            self.ce_per_image = list(
                itertools.chain(*all_gather(self.ce_per_image))
            )

            if not is_main_process():
                return

        results = {}
        # Overall metrics
        for idx in range(len(self.eval_seg_iou_list)):
            result_str = "precision@{}".format(self.eval_seg_iou_list[idx])
            results[result_str] = (self.seg_correct[idx] * 100 / self.seg_total).item()

        results["cIoU"] = (self.cum_I * 100 / self.cum_U).item()
        results["cDice"] = (self.cum_I * 100 * 2 / (self.cum_U + self.cum_I)).item()
        results["mIoU"] = (self.mIoU * 100 / self.seg_total).item()
        results["mDice"] = (self.mDice * 100 / self.seg_total).item()

        # Class-wise metrics. Use the dataset's class_mapping if available
        # (e.g. {"polyp": 0} for single-class), else fall back to the legacy
        # benign/malignant pair.
        if self._color_map is not None:
            class_names_by_id = {}
            for _, (cname, cid) in self._color_map.items():
                if cid is not None and cid >= 0:
                    class_names_by_id[cid] = cname
            class_names = [class_names_by_id.get(i, f"class_{i}")
                           for i in range(self._num_fg_classes)]
        else:
            class_names = ["benign", "malignant"]
        for cid in range(self._num_fg_classes):
            class_name = class_names[cid] if cid < len(class_names) else f"class_{cid}"
            if self.seg_total_classes[cid] > 0:
                results[f"{class_name}_mIoU"] = (
                    self.mIoU_classes[cid] * 100 / self.seg_total_classes[cid]
                ).item()
                results[f"{class_name}_mDice"] = (
                    self.mDice_classes[cid] * 100 / self.seg_total_classes[cid]
                ).item()
                results[f"{class_name}_cIoU"] = (
                    self.cum_I_classes[cid] * 100 / self.cum_U_classes[cid]
                ).item()
                results[f"{class_name}_cDice"] = (
                    self.cum_I_classes[cid]
                    * 100
                    * 2
                    / (self.cum_U_classes[cid] + self.cum_I_classes[cid])
                ).item()
            else:
                results[f"{class_name}_mIoU"] = 0.0
                results[f"{class_name}_mDice"] = 0.0
                results[f"{class_name}_cIoU"] = 0.0
                results[f"{class_name}_cDice"] = 0.0

        # ---- Pixel-distribution diagnostic table ------------------------
        # Rows: GT category (benign_only, malignant_only, both, neither).
        # Cols: per predicted fg class — total predicted pixels and the
        # mean per image, and the GT-pixel totals for context.
        pred_class_names = class_names
        diag_lines = ["", "[pred-px-by-gt-category] "
                          "for each GT-category, total pixels predicted as each fg class:"]
        diag_lines.append(
            f"  {'gt_category':<16s} {'n_imgs':>7s}  "
            + "  ".join(f"pred_{c}_px_total".rjust(20) for c in pred_class_names)
            + "  "
            + "  ".join(f"pred_{c}_px_perimg".rjust(20) for c in pred_class_names)
            + "  "
            + "  ".join(f"gt_{c}_px_total".rjust(20) for c in pred_class_names)
        )
        for gt_cat_idx, cat_name in enumerate(self.GT_CATEGORIES):
            n_imgs = int(self.image_count_by_gt[gt_cat_idx].item())
            if n_imgs == 0:
                continue
            pred_totals = [int(self.pred_px_by_gt[gt_cat_idx, c].item())
                           for c in range(2)]
            pred_perimg = [pt / max(n_imgs, 1) for pt in pred_totals]
            gt_totals = [int(self.gt_px_by_gt[gt_cat_idx, c].item())
                         for c in range(2)]
            diag_lines.append(
                f"  {cat_name:<16s} {n_imgs:>7d}  "
                + "  ".join(f"{pt:>20d}" for pt in pred_totals)
                + "  "
                + "  ".join(f"{pp:>20.1f}" for pp in pred_perimg)
                + "  "
                + "  ".join(f"{gt:>20d}" for gt in gt_totals)
            )
        # Quick "where do predictions on benign-only images go?" summary —
        # this is the headline number for the benign-collapse investigation.
        if int(self.image_count_by_gt[0].item()) > 0:
            n = max(int(self.image_count_by_gt[0].item()), 1)
            p_b = float(self.pred_px_by_gt[0, 0].item())
            p_m = float(self.pred_px_by_gt[0, 1].item())
            total_fg_pred = p_b + p_m
            if total_fg_pred > 0:
                pct_malig_on_benign = 100.0 * p_m / total_fg_pred
            else:
                pct_malig_on_benign = float("nan")
            diag_lines.append(
                f"  → on benign-only images ({n} imgs): "
                f"{pct_malig_on_benign:.1f}% of predicted-fg pixels are MALIGNANT "
                f"(pred_benign={p_b/n:.0f}/img, pred_malig={p_m/n:.0f}/img)"
            )
        if int(self.image_count_by_gt[1].item()) > 0:
            n = max(int(self.image_count_by_gt[1].item()), 1)
            p_b = float(self.pred_px_by_gt[1, 0].item())
            p_m = float(self.pred_px_by_gt[1, 1].item())
            total_fg_pred = p_b + p_m
            if total_fg_pred > 0:
                pct_benign_on_malig = 100.0 * p_b / total_fg_pred
            else:
                pct_benign_on_malig = float("nan")
            diag_lines.append(
                f"  → on malignant-only images ({n} imgs): "
                f"{pct_benign_on_malig:.1f}% of predicted-fg pixels are BENIGN "
                f"(pred_benign={p_b/n:.0f}/img, pred_malig={p_m/n:.0f}/img)"
            )
        self._logger.info("\n".join(diag_lines))

        # ---- class_embed cosine diagnostic emission --------------------
        # Mirror of GroundingEvaluator: emit intra/inter mean pair cosines
        # per (predicted) class plus the centroid-cosine across class pairs.
        ce_stats = {}
        for c, s in self.ce_cos_intra_sum.items():
            cnt = self.ce_cos_intra_cnt.get(c, 0)
            ce_stats[f'class_embed_intra_cos_class_{int(c)}'] = (s / cnt) if cnt > 0 else float('nan')
            ce_stats[f'class_embed_intra_pairs_class_{int(c)}'] = int(cnt)
        for (c1, c2), s in self.ce_cos_inter_sum.items():
            cnt = self.ce_cos_inter_cnt.get((c1, c2), 0)
            ce_stats[f'class_embed_inter_cos_pair_{int(c1)}_{int(c2)}'] = (s / cnt) if cnt > 0 else float('nan')
            ce_stats[f'class_embed_inter_pairs_{int(c1)}_{int(c2)}'] = int(cnt)
        centroid_norm = {}
        for c, vsum in self.ce_class_mean.items():
            cnt = self.ce_class_qcount.get(c, 0)
            if cnt > 0:
                v = vsum / cnt
                v = v / (v.norm() + 1e-7)
                centroid_norm[c] = v
                ce_stats[f'class_embed_pooled_queries_class_{int(c)}'] = int(cnt)
        cls_keys = sorted(centroid_norm.keys())
        for i_c1 in range(len(cls_keys)):
            for i_c2 in range(i_c1 + 1, len(cls_keys)):
                c1, c2 = cls_keys[i_c1], cls_keys[i_c2]
                cos_centroid = (centroid_norm[c1] @ centroid_norm[c2]).item()
                ce_stats[f'class_embed_centroid_cos_pair_{int(c1)}_{int(c2)}'] = cos_centroid
        if self.ce_active_queries_per_image:
            ce_stats['class_embed_active_queries_mean'] = (
                sum(self.ce_active_queries_per_image) / len(self.ce_active_queries_per_image)
            )
            ce_stats['class_embed_images_pooled'] = len(self.ce_active_queries_per_image)
        intra_b = ce_stats.get('class_embed_intra_cos_class_0')
        intra_m = ce_stats.get('class_embed_intra_cos_class_1')
        inter_bm = ce_stats.get('class_embed_inter_cos_pair_0_1')
        cent_bm = ce_stats.get('class_embed_centroid_cos_pair_0_1')
        if intra_b is not None and intra_m is not None and inter_bm is not None:
            ce_stats['class_embed_benign_malig_separation'] = (
                (intra_b + intra_m) / 2.0 - inter_bm
            )
        if cent_bm is not None:
            ce_stats['class_embed_benign_malig_centroid_cos'] = cent_bm
        results.update(ce_stats)

        # ---- top-K (semseg-decisive) diagnostic emission ----------------
        # Same shape of metrics as above, but restricted to the top-K queries
        # by mask area fraction per image. Key prefix `class_embed_topk_`
        # so the trainer's epoch-log flattening picks them up alongside the
        # full-active ones (they all start with `class_embed_`).
        for c, s in self.ce_topk_intra_sum.items():
            cnt = self.ce_topk_intra_cnt.get(c, 0)
            ce_stats_tk_intra = (s / cnt) if cnt > 0 else float('nan')
            results[f'class_embed_topk_intra_cos_class_{int(c)}'] = ce_stats_tk_intra
            results[f'class_embed_topk_intra_pairs_class_{int(c)}'] = int(cnt)
        for (c1, c2), s in self.ce_topk_inter_sum.items():
            cnt = self.ce_topk_inter_cnt.get((c1, c2), 0)
            results[f'class_embed_topk_inter_cos_pair_{int(c1)}_{int(c2)}'] = (s / cnt) if cnt > 0 else float('nan')
            results[f'class_embed_topk_inter_pairs_{int(c1)}_{int(c2)}'] = int(cnt)
        centroid_norm_t = {}
        for c, vsum in self.ce_topk_class_mean.items():
            cnt = self.ce_topk_class_qcount.get(c, 0)
            if cnt > 0:
                v = vsum / cnt
                v = v / (v.norm() + 1e-7)
                centroid_norm_t[c] = v
                results[f'class_embed_topk_pooled_queries_class_{int(c)}'] = int(cnt)
        cls_keys_t = sorted(centroid_norm_t.keys())
        for i_c1 in range(len(cls_keys_t)):
            for i_c2 in range(i_c1 + 1, len(cls_keys_t)):
                c1, c2 = cls_keys_t[i_c1], cls_keys_t[i_c2]
                cos_centroid = (centroid_norm_t[c1] @ centroid_norm_t[c2]).item()
                results[f'class_embed_topk_centroid_cos_pair_{int(c1)}_{int(c2)}'] = cos_centroid
        if self.ce_topk_per_image:
            results['class_embed_topk_images_pooled'] = len(self.ce_topk_per_image)
            results['class_embed_topk_mean_area_frac'] = (
                sum(r["mean_area_frac"] for r in self.ce_topk_per_image)
                / len(self.ce_topk_per_image)
            )
        intra_b_t = results.get('class_embed_topk_intra_cos_class_0')
        intra_m_t = results.get('class_embed_topk_intra_cos_class_1')
        inter_bm_t = results.get('class_embed_topk_inter_cos_pair_0_1')
        cent_bm_t = results.get('class_embed_topk_centroid_cos_pair_0_1')
        if intra_b_t is not None and intra_m_t is not None and inter_bm_t is not None:
            results['class_embed_topk_benign_malig_separation'] = (
                (intra_b_t + intra_m_t) / 2.0 - inter_bm_t
            )
        if cent_bm_t is not None:
            results['class_embed_topk_benign_malig_centroid_cos'] = cent_bm_t

        # Per-image rows dump (only when save_image was on).
        if self._save_image and self.ce_per_image:
            import json
            ce_dump = os.path.join(self._save_dir, 'class_embed_diag_per_image.json')
            try:
                os.makedirs(self._save_dir, exist_ok=True)
                with open(ce_dump, 'w') as f:
                    json.dump(self.ce_per_image, f, indent=2)
                self._logger.info(f"class_embed per-image diag saved to {ce_dump}")
            except Exception as e:
                self._logger.warning(f"failed to dump class_embed per-image diag: {e}")
            # Also dump top-K per-image so we can inspect which queries
            # were considered decisive on each image.
            if self.ce_topk_per_image:
                tk_dump = os.path.join(self._save_dir, 'class_embed_topk_per_image.json')
                try:
                    with open(tk_dump, 'w') as f:
                        json.dump(self.ce_topk_per_image, f, indent=2)
                    self._logger.info(f"class_embed top-K per-image diag saved to {tk_dump}")
                except Exception as e:
                    self._logger.warning(f"failed to dump top-K per-image diag: {e}")

        self._logger.info(results)
        return {"grounding": results}
