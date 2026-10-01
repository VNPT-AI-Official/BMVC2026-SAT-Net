import os
import json
import cv2
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Dict


# =========================
# IOU
# =========================
def compute_iou(pred, gt):
    pred = pred.astype(bool)
    gt = gt.astype(bool)

    inter = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()

    return inter / union if union > 0 else 1.0


def load_mask(path):
    mask = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    return (mask > 127).astype(np.uint8)


def load_image(path):
    return cv2.imread(path, cv2.IMREAD_GRAYSCALE)


# =========================
# SEGMENTATION EVAL
# =========================
def evaluate_all(gt_dir, exp_dirs):
    results = {}
    names = sorted(os.listdir(gt_dir))

    for name in names:
        gt = load_mask(os.path.join(gt_dir, name))

        ious = []
        for exp in exp_dirs:
            pred = load_mask(os.path.join(exp, name))
            ious.append(compute_iou(pred, gt))

        results[name] = ious

    return results


# =========================
# CLASSIFICATION LOAD
# =========================
def load_pred_classes(exp_dirs):
    all_preds = {}

    for i, exp in enumerate(exp_dirs):
        exp = "/".join(exp.split("/")[:-1])
        path = os.path.join(exp, "classification.json")
        with open(path) as f:
            data = json.load(f)

        for k, v in data.items():
            if k not in all_preds:
                all_preds[k] = [None] * len(exp_dirs)
            all_preds[k][i] = int(v)

    return all_preds


def load_gt_classes(gt_cls_dir):
    gt_classes = {}

    for f in os.listdir(gt_cls_dir):
        if not f.endswith(".json"):
            continue

        with open(os.path.join(gt_cls_dir, f)) as jf:
            data = json.load(jf)

        name = f.replace(".json", ".png")

        if data["label"] == "lanhtinh":
            gt_classes[name] = 0
        else:
            gt_classes[name] = 1

    return gt_classes


# =========================
# SCORING
# =========================
def score_sample(ious, pred_cls, gt_cls, tol=0.01):
    # --- segmentation ---
    total_gain = ious[-1] - ious[0]
    penalty = 0
    mono = True

    for i in range(1, len(ious)):
        diff = ious[i] - ious[i - 1]
        if diff < -tol:
            mono = False
            penalty += abs(diff) * 2
        elif diff < 0:
            penalty += abs(diff)

    smooth = -np.std(np.diff(ious))
    seg_score = total_gain + 0.5 * smooth - penalty

    # --- classification ---
    correct = [int(p == gt_cls) for p in pred_cls]

    final_correct = correct[-1]
    initial_correct = correct[0]

    transition_bonus = 1.0 if (initial_correct == 0 and final_correct == 1) else 0
    flips = sum(correct[i] != correct[i - 1] for i in range(1, len(correct)))

    cls_score = final_correct * 2.0 + transition_bonus - flips * 0.3

    return seg_score + cls_score, mono, final_correct


# =========================
# SAMPLE SELECTION
# =========================
def select_samples(seg_results, pred_cls_dict, gt_classes, k=2):
    buckets = {0: [], 1: []}

    for name, ious in seg_results.items():
        # if name not in pred_cls_dict or name not in gt_classes:
        #     continue

        if max(ious) < 0.2 or min(ious) > 0.9:
            continue

        # pred_cls = pred_cls_dict[name]
        # gt_cls = gt_classes[name]
        pred_cls = [0] * len(ious)
        gt_cls = 0

        score, mono, final_correct = score_sample(ious, pred_cls, gt_cls)

        buckets[gt_cls].append({
            "name": name,
            "ious": ious,
            "score": score,
            "mono": mono,
            "final_correct": final_correct,
            "pred_classes": pred_cls,
            "gt_class": gt_cls
        })

    selected = []

    for cls in [0, 1]:
        ranked = sorted(
            buckets[cls],
            key=lambda x: (x["final_correct"], x["mono"], x["score"]),
            reverse=True
        )
        selected.extend(ranked[:k])

    return selected


# =========================
# DRAW OVERLAY
# =========================
def draw_overlay(image, pred, gt, pred_cls):
    img = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    pred_cnt, _ = cv2.findContours(pred, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    gt_cnt, _ = cv2.findContours(gt, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # GT = green
    cv2.drawContours(img, gt_cnt, -1, (0, 255, 0), 2)

    # Pred = red
    cv2.drawContours(img, pred_cnt, -1, (0, 0, 255), 2)

    label = "Benign" if pred_cls == 0 else "Malignant"
    # text = f"Pred: {label}"

    # --- Bottom-left positioning ---
    h, w = img.shape[:2]
    org = (10, h - 15)

    # --- Draw text with outline for readability ---
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 2   # increase size
    thickness = 3

    # # Black outline
    # cv2.putText(img, text, org, font, font_scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
    # # White text
    # cv2.putText(img, text, org, font, font_scale, (255, 0, 255), thickness, cv2.LINE_AA)

    return img


# =========================
# VISUALIZATION
# =========================
def create_figure(samples, image_dir, gt_dir, exp_dirs, exp_names, save_path):
    rows = len(samples)
    cols = len(exp_dirs)
    save_dir = "ablation_study_result_tn3k"
    os.makedirs(save_dir, exist_ok=True)

    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows))

    if rows == 1:
        axes = [axes]

    for r, sample in enumerate(samples):
        name = sample["name"]
        gt_class = sample['gt_class']
        gt_class = "Benign" if gt_class == 0 else "Malignant"

        image = load_image(os.path.join(image_dir, name))
        gt = load_mask(os.path.join(gt_dir, name))

        for c, exp in enumerate(exp_dirs):
            pred = load_mask(os.path.join(exp, name))
            pred_cls = sample["pred_classes"][c]

            vis = draw_overlay(image, pred, gt, pred_cls)
            save_name = gt_class + "_" + name.replace(".png", "") + "_" + exp_names[c] + ".png"
            save_path_sample = os.path.join(save_dir, save_name)
            cv2.imwrite(save_path_sample, vis)

            ax = axes[r][c] if rows > 1 else axes[c]
            ax.imshow(vis)
            ax.axis("off")

            if r == 0:
                ax.set_title(exp_names[c])

            if c == 0:
                label = "Benign" if sample["gt_class"] == 0 else "Malignant"
                ax.set_ylabel(f"{label}\nSample {r+1}")

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

    print(f"Saved to {save_path}")


# =========================
# MAIN
# =========================
if __name__ == "__main__":
    image_dir = "xdecoder_data/tn3k/test-image"
    gt_dir = "xdecoder_data/tn3k/test-mask"
    gt_cls_dir = "xdecoder_data/thyroid_git/test/labels_orig"

    exp_dirs = [
        "eval_pred_results_tn3k_baseline/fold_0/masks",
        # "eval_pred_results_sc/masks",
        # "eval_pred_results_sc_bc/masks",
        "eval_pred_results_tn3k_boundary/masks",
        "eval_pred_results_tn3k_ad_bs/fold_2/masks"
    ]

    exp_names = [
        "Baseline",
        # "+SC",
        # "+SC+CB",
        "+SC+CB+AD",
        "+SC+CB+AD+BS"
    ]

    seg_results = evaluate_all(gt_dir, exp_dirs)
    # pred_classes = load_pred_classes(exp_dirs)
    # gt_classes = load_gt_classes(gt_cls_dir)

    pred_classes = None
    gt_classes = None

    selected = select_samples(seg_results, pred_classes, gt_classes, k=2)
    # selected = [{'name': '00003721_03B3B576_0.png', 'ious': [0.016054765494478627, 0.5708786231884058, 0.7475538160469667, 0.8306924516531503, 0.9064795817062677], 'score': 3.4924818256769004, 'mono': True, 'final_correct': 1, 'pred_classes': [1, 0, 0, 0, 0], 'gt_class': 0}, {'name': '00003067_60E4134E_8.png', 'ious': [0.21517547011618157, 0.21232664685487865, 0.21667125845654636, 0.8774902414341478, 0.8900477658866921], 'score': 3.229940033724934, 'mono': True, 'final_correct': 1, 'pred_classes': [1, 1, 0, 0, 0], 'gt_class': 0}, {'name': '00000706_8251D5E6_2.png', 'ious': [0.001145126688699484, 0.5569157168988321, 0.7256497768443161, 0.7793295327459698, 0.8702025660210048], 'score': 3.4691586317556613, 'mono': True, 'final_correct': 1, 'pred_classes': [0, 0, 1, 1, 1], 'gt_class': 1}, {'name': '00000425_F95E2764_1.png', 'ious': [0.0, 0.7780571159209647, 0.8029016133620515, 0.8432685867381112, 0.8439157824933687], 'score': 3.3800615076588207, 'mono': True, 'final_correct': 1, 'pred_classes': [0, 0, 1, 1, 1], 'gt_class': 1}]

    print("Selected samples:")
    for s in selected:
        print(s["name"], s["gt_class"], s["pred_classes"])
    
    print(selected)

    # selected = ["00003721_03B3B576_0.png", "00003067_60E4134E_8.png", "00000706_8251D5E6_2.png", "00000425_F95E2764_1.png"]
    create_figure(
        selected,
        image_dir,
        gt_dir,
        exp_dirs,
        exp_names,
        save_path="ablation_result.png"
    )