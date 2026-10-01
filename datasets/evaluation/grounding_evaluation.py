# --------------------------------------------------------
# X-Decoder -- Generalized Decoding for Pixel, Image, and Language
# Copyright (c) 2022 Microsoft
# Licensed under The MIT License [see LICENSE for details]
# Modified by Xueyan Zou (xueyan@cs.wisc.edu)
# --------------------------------------------------------
import logging
import itertools
import torch
from torchvision.ops import box_iou

from detectron2.structures import BoxMode
from detectron2.data import MetadataCatalog
from detectron2.utils.comm import all_gather, is_main_process, synchronize
from detectron2.evaluation.evaluator import DatasetEvaluator
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import cv2
import numpy as np
import os
import json


class GroundingEvaluator(DatasetEvaluator):
    """
    Evaluate grounding segmentation metrics.
    """

    def __init__(
        self,
        dataset_name,
        compute_box=False,
        distributed=True,
        save_image=False,
        save_dir="eval_pred_results"
    ):
        self._logger = logging.getLogger(__name__)
        self._dataset_name = dataset_name
        self._distributed = distributed
        self._cpu_device = torch.device("cpu")
        self._compute_box = compute_box
        self._save_image = save_image
        self._save_dir = save_dir
        meta = MetadataCatalog.get(dataset_name)

    def reset(self):
        self.cum_I = 0
        self.cum_U = 0
        self.mIoU = 0
        self.mDice = 0
        self.pred_labels = []
        self.gt_labels = []

        self.cum_I_semseg = 0
        self.cum_U_semseg = 0
        self.mIoU_semseg = 0
        self.mDice_semseg = 0
        self.pred_labels_semseg = []
        self.gt_labels_semseg = []

        # Dictionary to store classification predictions: {image_name: semseg_pred_label}
        self.classification_preds = {}

        

        self.eval_seg_iou_list = [.5, .6, .7, .8, .9]
        self.seg_correct = torch.zeros(len(self.eval_seg_iou_list), device=self._cpu_device)
        self.seg_total = 0
        if self._compute_box:
            self.mIoU_box = 0
            self.seg_correct_box = torch.zeros(len(self.eval_seg_iou_list), device=self._cpu_device)

        # class_embed cosine diagnostic — mirror of GroundingEvaluatorPolyp.
        # See that evaluator's `reset()` for the full doc; this is the
        # thyroid-side instrumentation, identical structure.
        self.ce_cos_intra_sum = {}
        self.ce_cos_intra_cnt = {}
        self.ce_cos_inter_sum = {}
        self.ce_cos_inter_cnt = {}
        self.ce_class_mean = {}
        self.ce_class_qcount = {}
        self.ce_active_queries_per_image = []
        self.ce_per_image = []

        # Top-K (semseg-decisive queries) variant — same metrics but
        # restricted to the K queries with largest mask area per image.
        self.ce_topk_intra_sum = {}
        self.ce_topk_intra_cnt = {}
        self.ce_topk_inter_sum = {}
        self.ce_topk_inter_cnt = {}
        self.ce_topk_class_mean = {}
        self.ce_topk_class_qcount = {}
        self.ce_topk_per_image = []

    @staticmethod
    def computeIoU(pred_seg, gd_seg):
        I = (pred_seg & gd_seg)
        U = (pred_seg | gd_seg)
        return I, U

    def process(self, inputs, outputs):
        for input, output in zip(inputs, outputs):
            logits = output['grounding_mask'].sigmoid() # n x H x W
            multi_mask = logits.shape[0] > 1 # check if multiple masks are predicted

            semseg_mask = output['semseg_mask']
            num_classes = output['num_classes']

            gt = input['instances'].gt_raw_masks.tensor.bool().to(logits.device) if hasattr(input['instances'], 'gt_raw_masks') else input['groundings']['masks'].bool().to(logits.device)
            gt_label = input['instances'].gt_classes[0] # assume 
            pred_label = output['grounding_class']

            # print("Here: ", logits.shape, semseg_mask.shape, gt.shape)

            # print(logits.shape, gt.shape, semseg_mask.shape)
            if len(logits.shape) == 2: # only H x W
                logits = logits.unsqueeze(0)
            if len(gt.shape) == 2:
                gt = gt.unsqueeze(0)

            if logits.shape[-2:] != gt.shape[-2:]:
                import torch.nn.functional as F
                logits = F.interpolate(logits, size=gt.shape[-2:], mode='bilinear', align_corners=False)
            
            if len(semseg_mask.shape) == 2:
                semseg_mask = semseg_mask.unsqueeze(0)

            if semseg_mask.shape[-2:] != gt.shape[-2:]:
                import torch.nn.functional as F
                print(semseg_mask.shape, gt.shape)
                semseg_mask = F.interpolate(semseg_mask.float(), size=gt.shape[-2:], mode='nearest').long()


            pred = logits > 0.5 # n x H x W
            if multi_mask:
                pred = torch.max(pred, dim=0)[0].unsqueeze(0) # get the union

            # save pred and gt as images
            # import cv2
            # import numpy as np
            if self._save_image:
                save_path = os.path.join(self._save_dir, "masks")
                if not os.path.exists(save_path):
                    os.makedirs(save_path)
                file_path = input['file_name']
                file_name = os.path.basename(file_path)
                pred_image = (pred.cpu().numpy()[0] * 255).astype(np.uint8)
                cv2.imwrite(os.path.join(save_path, file_name), pred_image)

                # Save semantic segmentation result (class indices as pixel values,
                # background remapped to 0 so foreground classes are 1..num_classes-1)
                semseg_save_path = os.path.join(self._save_dir, "semseg")
                if not os.path.exists(semseg_save_path):
                    os.makedirs(semseg_save_path)
                semseg_np = semseg_mask.cpu().numpy()[0].astype(np.int32)
                semseg_out = np.where(semseg_np == num_classes - 1, 0, semseg_np + 1).astype(np.uint8)
                cv2.imwrite(os.path.join(semseg_save_path, file_name), semseg_out)

                # Save a colorized version for visual inspection
                semseg_vis_path = os.path.join(self._save_dir, "semseg_vis")
                if not os.path.exists(semseg_vis_path):
                    os.makedirs(semseg_vis_path)
                palette = np.array([
                    [0, 0, 0],         # background
                    [0, 255, 0],       # class 0 (e.g. benign)
                    [0, 0, 255],       # class 1 (e.g. malignant)
                    [255, 255, 0],     # class 2
                    [255, 0, 255],     # class 3
                    [0, 255, 255],     # class 4
                ], dtype=np.uint8)
                vis = np.zeros((semseg_out.shape[0], semseg_out.shape[1], 3), dtype=np.uint8)
                for c in np.unique(semseg_out):
                    vis[semseg_out == c] = palette[c % len(palette)]
                cv2.imwrite(os.path.join(semseg_vis_path, file_name), vis)
            # pred_image = (pred.cpu().numpy()[0] * 255).astype(np.uint8)
            # gt_image = (gt.cpu().numpy()[0] * 255).astype(np.uint8)
            # print(pred_image.shape, gt_image.shape)
            # cv2.imwrite('pred.png', pred_image)
            # cv2.imwrite('gt.png', gt_image)
            # exit()

            bsi = len(pred)
            I, U = self.computeIoU(pred, gt)
            self.cum_I += I.sum().cpu()
            self.cum_U += U.sum().cpu()
            IoU = I.reshape(bsi,-1).sum(-1)*1.0 / (U.reshape(bsi,-1).sum(-1) + 1e-6)
            Dice = 2 * I.reshape(bsi,-1).sum(-1)*1.0 / (U.reshape(bsi,-1).sum(-1) + I.reshape(bsi,-1).sum(-1) + 1e-6)
            self.mIoU += IoU.sum().cpu()
            self.mDice += Dice.sum().cpu()
            self.pred_labels.append(pred_label)
            self.gt_labels.append(gt_label)


            semseg_binary = semseg_mask.clone()
            semseg_binary = semseg_binary != num_classes -1 # background is 0 and other classes are 1
            I_semseg, U_semseg = self.computeIoU(semseg_binary, gt)
            self.cum_I_semseg += I_semseg.sum().cpu()
            self.cum_U_semseg += U_semseg.sum().cpu()
            IoU_semseg = I_semseg.reshape(bsi,-1).sum(-1)*1.0 / (U_semseg.reshape(bsi,-1).sum(-1) + 1e-6)
            Dice_semseg = 2 * I_semseg.reshape(bsi,-1).sum(-1)*1.0 / (U_semseg.reshape(bsi,-1).sum(-1) + I_semseg.reshape(bsi,-1).sum(-1) + 1e-6)
            self.mIoU_semseg += IoU_semseg.sum().cpu()
            self.mDice_semseg += Dice_semseg.sum().cpu()

            all_predicted_labels = torch.unique(semseg_mask).cpu().numpy().tolist() # [class_prediction, background]
            
            alternate_label = next(iter([l for l in range(num_classes-1) if l != gt_label]))    # so that the classification is wrong

            all_predicted_labels_no_bg = [l for l in all_predicted_labels if l != num_classes - 1]
            if len(all_predicted_labels_no_bg) == 0: # only predicted background because no logits pass threshold:
                semseg_pred_label = alternate_label
            elif len(all_predicted_labels_no_bg) != 1: # if somehow predicted more than 1 class (previous post processing failed for some reason)
                self._logger.warning(f"Found more than 1 predicted label for image: {input['file_name']}: {all_predicted_labels}")
                semseg_pred_label = alternate_label
            # pred label is the class that is not background
            else:
                semseg_pred_label = all_predicted_labels_no_bg[0]

            self.pred_labels_semseg.append(semseg_pred_label)
            self.gt_labels_semseg.append(gt_label)

            # Store classification prediction
            image_name = os.path.basename(input['file_name'])
            self.classification_preds[image_name] = int(semseg_pred_label)




            # self.f1 += 2 * self.precision * sel
            # sef.recall / (self.precision + self.recall + 1e-6)
            # print(bsi, I.sum(), U.sum(), IoU.sum(), IoU.shape)

            if self._compute_box:
                pred_box = BoxMode.convert(output['grounding_box'], BoxMode.XYWH_ABS, BoxMode.XYXY_ABS)
                gt_box = BoxMode.convert(input['groundings']['boxes'], BoxMode.XYWH_ABS, BoxMode.XYXY_ABS).cpu()
                IoU_box = box_iou(pred_box, gt_box).diagonal()
                self.mIoU_box += IoU_box.sum()

            for idx in range(len(self.eval_seg_iou_list)):
                eval_seg_iou = self.eval_seg_iou_list[idx]
                self.seg_correct[idx] += (IoU >= eval_seg_iou).sum().cpu()
                if self._compute_box:
                    self.seg_correct_box[idx] += (IoU_box >= eval_seg_iou).sum().cpu()
            self.seg_total += bsi

            # ---- class_embed cosine diagnostic (mirror of polyp evaluator)
            # Bucket queries by predicted fg class via the diag payload that
            # seem_model_v1.evaluate_grounding attaches; gate by mask-area
            # activeness so dead queries don't pollute the cosine pool.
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
                        "image": image_name,
                        "active_queries": int(active.sum().item()),
                        "pred_class_counts": counts,
                    })

                # ---- top-K (semseg-decisive queries) variant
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
                    af_topk_mean = float(af_pos[topk_idx].mean().item())
                    self.ce_topk_per_image.append({
                        "image": image_name,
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
            self.seg_correct = torch.stack(all_gather(self.seg_correct)).sum(0)
            self.seg_total = sum(all_gather(self.seg_total))
            self.pred_labels = list(itertools.chain(*all_gather(self.pred_labels)))
            self.gt_labels = list(itertools.chain(*all_gather(self.gt_labels)))

            self.cum_I_semseg = torch.stack(all_gather(self.cum_I_semseg)).sum()
            self.cum_U_semseg = torch.stack(all_gather(self.cum_U_semseg)).sum()
            self.mIoU_semseg = torch.stack(all_gather(self.mIoU_semseg)).sum()
            self.mDice_semseg = torch.stack(all_gather(self.mDice_semseg)).sum()
            self.pred_labels_semseg = list(itertools.chain(*all_gather(self.pred_labels_semseg)))
            self.gt_labels_semseg = list(itertools.chain(*all_gather(self.gt_labels_semseg)))

            # Gather classification predictions from all processes
            all_classification_preds = all_gather(self.classification_preds)
            self.classification_preds = {}
            for pred_dict in all_classification_preds:
                self.classification_preds.update(pred_dict)

            if self._compute_box:
                self.mIoU_box = torch.stack(all_gather(self.mIoU_box)).sum()
                self.seg_correct_box = torch.stack(all_gather(self.seg_correct_box)).sum(0)

            # class_embed cosine accumulators — dict-of-scalars / dict-of-
            # tensors plus lists. all_gather works on picklable objects;
            # we merge by summing values across ranks.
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
            self.ce_topk_intra_sum   = _merge_sum_dicts(self.ce_topk_intra_sum)
            self.ce_topk_intra_cnt   = _merge_sum_dicts(self.ce_topk_intra_cnt)
            self.ce_topk_inter_sum   = _merge_sum_dicts(self.ce_topk_inter_sum)
            self.ce_topk_inter_cnt   = _merge_sum_dicts(self.ce_topk_inter_cnt)
            self.ce_topk_class_mean  = _merge_sum_dicts(self.ce_topk_class_mean)
            self.ce_topk_class_qcount = _merge_sum_dicts(self.ce_topk_class_qcount)
            self.ce_active_queries_per_image = list(
                itertools.chain(*all_gather(self.ce_active_queries_per_image))
            )
            self.ce_per_image = list(
                itertools.chain(*all_gather(self.ce_per_image))
            )
            self.ce_topk_per_image = list(
                itertools.chain(*all_gather(self.ce_topk_per_image))
            )

            if not is_main_process():
                return
        print(f'GT labels: {len(self.gt_labels)}, Pred labels: {len(self.pred_labels)}')
        acc = accuracy_score(self.gt_labels, self.pred_labels)
        precision = precision_score(self.gt_labels, self.pred_labels)
        recall = recall_score(self.gt_labels, self.pred_labels)
        f1 = f1_score(self.gt_labels, self.pred_labels)

        acc_semseg = accuracy_score(self.gt_labels_semseg, self.pred_labels_semseg)
        precision_semseg = precision_score(self.gt_labels_semseg, self.pred_labels_semseg)
        recall_semseg = recall_score(self.gt_labels_semseg, self.pred_labels_semseg)
        f1_semseg = f1_score(self.gt_labels_semseg, self.pred_labels_semseg)

        results = {}
        for idx in range(len(self.eval_seg_iou_list)):
            result_str = 'precision@{}'.format(self.eval_seg_iou_list[idx])
            results[result_str] = (self.seg_correct[idx]*100 / self.seg_total).item()
            
        results['cIoU'] = (self.cum_I * 100 /self.cum_U).item()
        results['cDice'] = (self.cum_I * 100 * 2 / (self.cum_U + self.cum_I)).item()
        results['mIoU'] = (self.mIoU*100./self.seg_total).item()
        results['mDice'] = (self.mDice*100./self.seg_total).item()
        results['acc'] = acc * 100
        results['precision'] = precision * 100
        results['recall'] = recall * 100
        results['f1'] = f1 * 100

        results['cIoU_semseg'] = (self.cum_I_semseg*100./self.cum_U_semseg).item()
        results['cDice_semseg'] = (self.cum_I_semseg * 100 * 2 / (self.cum_U_semseg + self.cum_I_semseg)).item()
        results['mIoU_semseg'] = (self.mIoU_semseg*100./self.seg_total).item()
        results['mDice_semseg'] = (self.mDice_semseg*100./self.seg_total).item()
        results['acc_semseg'] = acc_semseg * 100
        results['precision_semseg'] = precision_semseg * 100
        results['recall_semseg'] = recall_semseg * 100
        results['f1_semseg'] = f1_semseg * 100
        if self._compute_box:
            for idx in range(len(self.eval_seg_iou_list)):
                result_str = 'precisionB@{}'.format(self.eval_seg_iou_list[idx])
                results[result_str] = (self.seg_correct_box[idx]*100 / self.seg_total).item()
            results['mBIoU'] = (self.mIoU_box*100./self.seg_total).item()

        # ---- class_embed cosine diagnostic emission (mirror of polyp) ----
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
                ce_stats[f'class_embed_centroid_cos_pair_{int(c1)}_{int(c2)}'] = (centroid_norm[c1] @ centroid_norm[c2]).item()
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

        # ---- top-K (semseg-decisive queries) emission ----
        for c, s in self.ce_topk_intra_sum.items():
            cnt = self.ce_topk_intra_cnt.get(c, 0)
            results[f'class_embed_topk_intra_cos_class_{int(c)}'] = (s / cnt) if cnt > 0 else float('nan')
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
                results[f'class_embed_topk_centroid_cos_pair_{int(c1)}_{int(c2)}'] = (centroid_norm_t[c1] @ centroid_norm_t[c2]).item()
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

        self._logger.info(results)

        # Save classification predictions to JSON
        save_path = os.path.join(self._save_dir, 'classification.json')
        if self._save_image:
            with open(save_path, 'w') as f:
                json.dump(self.classification_preds, f, indent=2)
            self._logger.info(f"Classification predictions saved to {save_path}")
            if self.ce_per_image:
                ce_dump = os.path.join(self._save_dir, 'class_embed_diag_per_image.json')
                try:
                    with open(ce_dump, 'w') as f:
                        json.dump(self.ce_per_image, f, indent=2)
                    self._logger.info(f"class_embed per-image diag saved to {ce_dump}")
                except Exception as e:
                    self._logger.warning(f"failed to dump class_embed per-image diag: {e}")
            if self.ce_topk_per_image:
                tk_dump = os.path.join(self._save_dir, 'class_embed_topk_per_image.json')
                try:
                    with open(tk_dump, 'w') as f:
                        json.dump(self.ce_topk_per_image, f, indent=2)
                    self._logger.info(f"class_embed top-K per-image diag saved to {tk_dump}")
                except Exception as e:
                    self._logger.warning(f"failed to dump top-K per-image diag: {e}")

        return {'grounding': results}