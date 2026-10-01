"""
Per-image error analysis for polyp semseg predictions.

Inputs:
    --pred_dir   directory passed as MODEL.DECODER.TEST.SAVE_DIR at eval time.
                 Expected to contain:
                   semseg_masks/<stem>.png    (BGR-on-disk class colors:
                                              green = benign, red = malignant,
                                              yellow = undefined, black = bg)
                   grounding_masks/<stem>.png (binary 0/255)
    --gt_dir     directory of GT label_images using the same class-color
                 encoding (e.g. xdecoder_data/neo_polyp_large/label_images).
    --img_dir    optional, where the original RGB endoscopy images live.
                 Added to side-by-side composites for visual inspection.

Outputs (under --out_dir, defaults to <pred_dir>/error_analysis_<metric>/):
    per_image_metrics.csv          all images, all metrics
    worst_<N>_<metric>.csv         the worst N rows sorted by --metric
    worst_<N>_<metric>_composites/ side-by-side images (orig | GT | pred)
                                    with a metric banner per file

Usage:
    python analyze_polyp_errors.py \\
        --pred_dir eval_pred_results_polyp_large_sc_cb_ad_bs \\
        --gt_dir   xdecoder_data/neo_polyp_large/label_images \\
        --img_dir  xdecoder_data/neo_polyp_large/images \\
        --metric   benign_iou \\
        --top_n    50

Useful metrics:
    benign_iou       per-image benign cIoU (worst = where benign is misread)
    malignant_iou    per-image malignant cIoU
    grounding_iou    per-image foreground-vs-bg IoU (class-agnostic)
    mean_class_iou   mean of benign & malignant cIoU
    min_class_iou    min of present classes' cIoU (focuses on the worst class
                     per image; ignores classes the image doesn't contain)
"""

import argparse
import csv
import math
import os

import cv2
import numpy as np

# Eval saves class colors via cv2.imwrite, so on-disk byte order is BGR.
# cv2.imread also returns BGR, so we compare BGR-to-BGR.
CLASS_BGR = {
    0: (0, 255, 0),     # benign    = green
    1: (0, 0, 255),     # malignant = red
}
UNDEFINED_BGR = (0, 255, 255)  # yellow


def load_classmap(bgr_img: np.ndarray) -> np.ndarray:
    """BGR class-color image -> int16 class_id map.
    0 = benign, 1 = malignant, -1 = undefined (ignore), 255 = bg."""
    h, w = bgr_img.shape[:2]
    out = np.full((h, w), 255, dtype=np.int16)
    for cid, color in CLASS_BGR.items():
        m = np.all(bgr_img == np.array(color, dtype=bgr_img.dtype), axis=-1)
        out[m] = cid
    ig = np.all(bgr_img == np.array(UNDEFINED_BGR, dtype=bgr_img.dtype), axis=-1)
    out[ig] = -1
    return out


def iou_dice(pred_mask: np.ndarray, gt_mask: np.ndarray):
    inter = int(np.logical_and(pred_mask, gt_mask).sum())
    union = int(np.logical_or(pred_mask, gt_mask).sum())
    psum = int(pred_mask.sum())
    gsum = int(gt_mask.sum())
    iou = inter / (union + 1e-6)
    dice = 2 * inter / (psum + gsum + 1e-6)
    return iou, dice


def _find_with_ext(dir_path: str, stem: str, exts=(".png", ".PNG", ".jpeg", ".jpg", ".JPG")):
    for ext in exts:
        cand = os.path.join(dir_path, stem + ext)
        if os.path.isfile(cand):
            return cand
    return None


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--pred_dir", required=True)
    ap.add_argument("--gt_dir", required=True)
    ap.add_argument("--img_dir", default=None,
                    help="Optional; if set, original images are stacked into composites.")
    ap.add_argument("--top_n", type=int, default=50)
    ap.add_argument("--metric", default="benign_iou",
                    choices=["benign_iou", "malignant_iou", "grounding_iou",
                             "mean_class_iou", "min_class_iou"])
    ap.add_argument("--out_dir", default=None,
                    help="Default: <pred_dir>/error_analysis_<metric>")
    ap.add_argument("--skip_absent", action="store_true",
                    help="When sorting by benign_iou or malignant_iou, drop images "
                         "where that class is absent in GT (otherwise they score 0/0 "
                         "= 0 and dominate the worst list with spurious zeros).")
    ap.add_argument("--no_composites", action="store_true",
                    help="Skip writing the side-by-side composite PNGs.")
    args = ap.parse_args()

    pred_sem_dir = os.path.join(args.pred_dir, "semseg_masks")
    pred_grd_dir = os.path.join(args.pred_dir, "grounding_masks")
    if not os.path.isdir(pred_sem_dir):
        raise SystemExit(f"missing {pred_sem_dir}")

    out_dir = args.out_dir or os.path.join(args.pred_dir, f"error_analysis_{args.metric}")
    os.makedirs(out_dir, exist_ok=True)

    names = sorted(n for n in os.listdir(pred_sem_dir) if n.lower().endswith(".png"))
    print(f"Found {len(names)} predictions in {pred_sem_dir}")

    rows = []
    skipped = 0
    for name in names:
        stem = os.path.splitext(name)[0]
        pred_path = os.path.join(pred_sem_dir, name)
        gt_path = _find_with_ext(args.gt_dir, stem)
        if gt_path is None:
            skipped += 1
            continue

        pred_bgr = cv2.imread(pred_path, cv2.IMREAD_COLOR)
        gt_bgr = cv2.imread(gt_path, cv2.IMREAD_COLOR)
        if pred_bgr is None or gt_bgr is None:
            skipped += 1
            continue
        if pred_bgr.shape != gt_bgr.shape:
            pred_bgr = cv2.resize(
                pred_bgr, (gt_bgr.shape[1], gt_bgr.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            )

        pred_cm = load_classmap(pred_bgr)
        gt_cm = load_classmap(gt_bgr)
        valid = gt_cm != -1  # exclude undefined regions from IoU

        row = {"name": name}
        for cid, cname in [(0, "benign"), (1, "malignant")]:
            gt_m = (gt_cm == cid) & valid
            pred_m = (pred_cm == cid) & valid
            iou, dice = iou_dice(pred_m, gt_m)
            row[f"{cname}_present"] = int(bool(gt_m.any()))
            row[f"{cname}_iou"] = iou
            row[f"{cname}_dice"] = dice
            row[f"{cname}_gt_px"] = int(gt_m.sum())
            row[f"{cname}_pred_px"] = int(pred_m.sum())

        # grounding (foreground = any annotated class)
        grd_path = os.path.join(pred_grd_dir, name)
        grd_iou = grd_dice = math.nan
        if os.path.isfile(grd_path):
            grd = cv2.imread(grd_path, cv2.IMREAD_GRAYSCALE)
            if grd is not None:
                if grd.shape[:2] != gt_bgr.shape[:2]:
                    grd = cv2.resize(
                        grd, (gt_bgr.shape[1], gt_bgr.shape[0]),
                        interpolation=cv2.INTER_NEAREST,
                    )
                grd_pred = (grd > 127) & valid
                grd_gt = ((gt_cm == 0) | (gt_cm == 1)) & valid
                grd_iou, grd_dice = iou_dice(grd_pred, grd_gt)
        row["grounding_iou"] = grd_iou
        row["grounding_dice"] = grd_dice

        bi, mi = row["benign_iou"], row["malignant_iou"]
        row["mean_class_iou"] = (bi + mi) / 2
        present_ious = []
        if row["benign_present"]:
            present_ious.append(bi)
        if row["malignant_present"]:
            present_ious.append(mi)
        row["min_class_iou"] = min(present_ious) if present_ious else math.nan

        rows.append(row)

    if skipped:
        print(f"Skipped {skipped} images (missing GT or unreadable).")
    if not rows:
        raise SystemExit("no rows computed")

    fields = [
        "name",
        "benign_present", "benign_iou", "benign_dice", "benign_gt_px", "benign_pred_px",
        "malignant_present", "malignant_iou", "malignant_dice", "malignant_gt_px", "malignant_pred_px",
        "grounding_iou", "grounding_dice",
        "mean_class_iou", "min_class_iou",
    ]
    full_csv = os.path.join(out_dir, "per_image_metrics.csv")
    with open(full_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"Wrote per-image metrics: {full_csv}  ({len(rows)} rows)")

    # Filter + sort for worst-N
    metric = args.metric
    candidates = rows
    if args.skip_absent and metric in ("benign_iou", "malignant_iou"):
        cname = metric.replace("_iou", "")
        candidates = [r for r in candidates if r[f"{cname}_present"]]
    candidates = [r for r in candidates
                  if not (isinstance(r[metric], float) and math.isnan(r[metric]))]
    candidates.sort(key=lambda r: r[metric])
    worst = candidates[:args.top_n]

    worst_csv = os.path.join(out_dir, f"worst_{args.top_n}_{metric}.csv")
    with open(worst_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in worst:
            w.writerow(r)
    print(f"Wrote worst-{args.top_n}: {worst_csv}")

    if args.no_composites:
        _print_summary(worst, metric)
        return

    composite_dir = os.path.join(out_dir, f"worst_{args.top_n}_{metric}_composites")
    os.makedirs(composite_dir, exist_ok=True)

    for i, r in enumerate(worst, 1):
        name = r["name"]
        stem = os.path.splitext(name)[0]
        pred_path = os.path.join(pred_sem_dir, name)
        grd_path = os.path.join(pred_grd_dir, name)
        gt_path = _find_with_ext(args.gt_dir, stem)
        if gt_path is None:
            continue

        pred = cv2.imread(pred_path, cv2.IMREAD_COLOR)
        gt = cv2.imread(gt_path, cv2.IMREAD_COLOR)
        if pred is None or gt is None:
            continue
        if pred.shape != gt.shape:
            pred = cv2.resize(pred, (gt.shape[1], gt.shape[0]),
                              interpolation=cv2.INTER_NEAREST)

        orig = None
        if args.img_dir:
            orig_path = _find_with_ext(args.img_dir, stem)
            if orig_path is not None:
                orig = cv2.imread(orig_path, cv2.IMREAD_COLOR)
                if orig is not None and orig.shape[:2] != gt.shape[:2]:
                    orig = cv2.resize(orig, (gt.shape[1], gt.shape[0]))

        grd_panel = None
        if os.path.isfile(grd_path):
            g = cv2.imread(grd_path, cv2.IMREAD_GRAYSCALE)
            if g is not None:
                if g.shape[:2] != gt.shape[:2]:
                    g = cv2.resize(g, (gt.shape[1], gt.shape[0]),
                                   interpolation=cv2.INTER_NEAREST)
                grd_panel = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)

        panels = []
        labels = []
        if orig is not None:
            panels.append(orig)
            labels.append("orig")
        panels.append(gt)
        labels.append("GT")
        panels.append(pred)
        labels.append("pred semseg")
        if grd_panel is not None:
            panels.append(grd_panel)
            labels.append("pred grd")

        h, w = gt.shape[:2]
        # per-panel small caption
        labeled_panels = []
        for p, lbl in zip(panels, labels):
            cap = np.full((20, p.shape[1], 3), 32, np.uint8)
            cv2.putText(cap, lbl, (4, 14), cv2.FONT_HERSHEY_SIMPLEX,
                        0.45, (255, 255, 255), 1, cv2.LINE_AA)
            labeled_panels.append(np.concatenate([cap, p], axis=0))
        composite = np.concatenate(labeled_panels, axis=1)

        text = (f"{name}  |  {metric}={r[metric]:.3f}  "
                f"|  ben_iou={r['benign_iou']:.3f}  "
                f"mal_iou={r['malignant_iou']:.3f}  "
                f"grd_iou={r['grounding_iou']:.3f}  "
                f"|  ben_gt_px={r['benign_gt_px']}  "
                f"mal_gt_px={r['malignant_gt_px']}")
        banner = np.full((28, composite.shape[1], 3), 32, np.uint8)
        cv2.putText(banner, text, (6, 19), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (255, 255, 255), 1, cv2.LINE_AA)
        composite = np.concatenate([banner, composite], axis=0)

        out_path = os.path.join(composite_dir, f"{i:03d}__{name}")
        cv2.imwrite(out_path, composite)

    print(f"Wrote composites: {composite_dir}")
    _print_summary(worst, metric)


def _print_summary(worst, metric):
    print()
    print(f"Top 10 worst by {metric}:")
    for i, r in enumerate(worst[:10], 1):
        flags = []
        if r["benign_present"] and not r["malignant_present"]:
            flags.append("benign-only")
        elif r["malignant_present"] and not r["benign_present"]:
            flags.append("malignant-only")
        elif r["benign_present"] and r["malignant_present"]:
            flags.append("mixed")
        else:
            flags.append("no-fg")
        print(f"  {i:>2}. {r['name']:<28}  {metric}={r[metric]:.3f}  "
              f"ben={r['benign_iou']:.3f} mal={r['malignant_iou']:.3f} "
              f"grd={r['grounding_iou']:.3f}  [{','.join(flags)}]")


if __name__ == "__main__":
    main()
