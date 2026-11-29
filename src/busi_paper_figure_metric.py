
from pathlib import Path
from collections.abc import Mapping
import csv

import cv2
import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from mmengine.evaluator import BaseMetric
from mmdet.registry import METRICS
from pycocotools.coco import COCO


def _field(obj, name, default=None):
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    try:
        if hasattr(obj, "get"):
            value = obj.get(name, default)
            if value is not None:
                return value
    except Exception:
        pass
    try:
        return getattr(obj, name)
    except Exception:
        return default


def _img_id(sample):
    value = _field(sample, "img_id", None)
    if value is None:
        value = _field(_field(sample, "metainfo", None), "img_id", None)
    if torch.is_tensor(value):
        value = value.detach().cpu().item()
    if isinstance(value, np.ndarray) and value.size == 1:
        value = value.item()
    return int(value)


def _to_numpy_masks(masks):
    if masks is None:
        return np.zeros((0, 1, 1), dtype=np.uint8)
    if hasattr(masks, "to_ndarray"):
        arr = masks.to_ndarray()
    elif hasattr(masks, "tensor"):
        arr = masks.tensor
        if torch.is_tensor(arr):
            arr = arr.detach().cpu().numpy()
    elif torch.is_tensor(masks):
        arr = masks.detach().cpu().numpy()
    else:
        arr = np.asarray(masks)
    arr = np.asarray(arr)
    if arr.ndim == 4 and arr.shape[1] == 1:
        arr = arr[:, 0]
    if arr.ndim == 2:
        arr = arr[None, ...]
    return arr if arr.ndim == 3 else np.zeros((0, 1, 1), dtype=np.uint8)


def _binarize(mask):
    x = np.asarray(mask)
    if x.dtype == np.bool_:
        return x.copy()
    x = x.astype(np.float32, copy=False)
    finite = x[np.isfinite(x)]
    if finite.size == 0:
        return np.zeros(x.shape, dtype=bool)
    lo, hi = float(finite.min()), float(finite.max())
    if lo < 0:
        return x > 0.0
    if hi <= 1.0:
        return x >= 0.5
    return x > 127.0


def _resize(mask, shape_hw):
    h, w = map(int, shape_hw)
    mask = np.asarray(mask, dtype=bool)
    if mask.shape == (h, w):
        return mask
    return cv2.resize(mask.astype(np.uint8), (w, h),
                      interpolation=cv2.INTER_NEAREST).astype(bool)


def _select_prediction(pred_instances, shape_hw):
    if pred_instances is None:
        return np.zeros(shape_hw, dtype=bool), np.nan, 0
    arr = _to_numpy_masks(_field(pred_instances, "masks", None))
    n = int(arr.shape[0])
    if n == 0:
        return np.zeros(shape_hw, dtype=bool), np.nan, 0
    scores = _field(pred_instances, "scores", None)
    if scores is not None:
        if torch.is_tensor(scores):
            scores = scores.detach().cpu().numpy()
        scores = np.asarray(scores).reshape(-1)
    if scores is not None and len(scores) == n and np.isfinite(scores).any():
        safe = np.where(np.isfinite(scores), scores, -np.inf)
        idx = int(np.argmax(safe))
        score = float(scores[idx])
    else:
        idx, score = 0, np.nan
    return _resize(_binarize(arr[idx]), shape_hw), score, n


def _metrics(gt, pred, eps=1e-15):
    gt = gt.astype(bool)
    pred = pred.astype(bool)
    tp = np.logical_and(gt, pred).sum()
    fp = np.logical_and(~gt, pred).sum()
    fn = np.logical_and(gt, ~pred).sum()
    dice = (2*tp + eps) / (2*tp + fp + fn + eps)
    iou = (tp + eps) / (tp + fp + fn + eps)
    precision = (tp + eps) / (tp + fp + eps)
    recall = (tp + eps) / (tp + fn + eps)
    return float(dice), float(iou), float(precision), float(recall)


@METRICS.register_module(force=True)
class BUSIPaperFigureMetric(BaseMetric):
    default_prefix = "paper"

    def __init__(self, ann_file, out_dir, num_cases=3,
                 collect_device="cpu", prefix=None):
        super().__init__(collect_device=collect_device, prefix=prefix)
        self.ann_file = str(ann_file)
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.mask_dir = self.out_dir / "predicted_masks"
        self.mask_dir.mkdir(parents=True, exist_ok=True)
        self.num_cases = int(num_cases)
        self.coco = COCO(self.ann_file)
        self.image_root = Path(self.ann_file).parent / "images"

    def _gt_and_bbox(self, img_id):
        info = self.coco.loadImgs([img_id])[0]
        h, w = int(info["height"]), int(info["width"])
        gt = np.zeros((h, w), dtype=bool)
        ann_ids = self.coco.getAnnIds(imgIds=[img_id])
        anns = self.coco.loadAnns(ann_ids)
        for ann in anns:
            gt |= self.coco.annToMask(ann).astype(bool)
        bbox = anns[0]["bbox"] if anns else [0, 0, 0, 0]
        return gt, bbox, info

    def process(self, data_batch, data_samples):
        for sample in data_samples:
            img_id = _img_id(sample)
            gt, bbox, info = self._gt_and_bbox(img_id)
            pred_instances = _field(sample, "pred_instances", None)
            pred, score, n_pred = _select_prediction(pred_instances, gt.shape)
            dice, iou, precision, recall = _metrics(gt, pred)

            pred_path = self.mask_dir / f"{img_id:05d}_pred.png"
            cv2.imwrite(str(pred_path), pred.astype(np.uint8) * 255)

            self.results.append({
                "img_id": int(img_id),
                "file_name": info["file_name"],
                "bbox": [float(v) for v in bbox],
                "dice": dice,
                "iou": iou,
                "precision": precision,
                "recall": recall,
                "score": float(score) if np.isfinite(score) else np.nan,
                "n_pred": int(n_pred),
                "gt_pixels": int(gt.sum()),
                "lesion_fraction": float(gt.mean()),
                "pred_path": str(pred_path),
            })

    def _load_case(self, row):
        gt, bbox, info = self._gt_and_bbox(int(row["img_id"]))
        img_path = self.image_root / info["file_name"]
        bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise IOError(f"Cannot read image: {img_path}")
        image = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        pred = cv2.imread(str(row["pred_path"]), cv2.IMREAD_GRAYSCALE)
        pred = pred > 127
        pred = _resize(pred, gt.shape)
        return image, gt, pred, bbox

    def _qualitative_panel(self, selected):
        nrows = len(selected)
        fig, axes = plt.subplots(nrows, 6, figsize=(18, 3.45*nrows))
        if nrows == 1:
            axes = np.expand_dims(axes, 0)

        col_titles = [
            "Input ultrasound", "GT box prompt", "Ground-truth mask",
            "Predicted mask", "GT / prediction contours", "Error map"
        ]
        for j, title in enumerate(col_titles):
            axes[0, j].set_title(title, fontsize=10.5, fontweight="bold")

        for i, (role, row) in enumerate(selected):
            image, gt, pred, bbox = self._load_case(row)
            x, y, w, h = bbox

            axes[i,0].imshow(image)
            axes[i,0].axis("off")

            axes[i,1].imshow(image)
            axes[i,1].add_patch(Rectangle((x,y),w,h,fill=False,linewidth=2))
            axes[i,1].axis("off")

            axes[i,2].imshow(gt, cmap="gray", vmin=0, vmax=1)
            axes[i,2].axis("off")

            axes[i,3].imshow(pred, cmap="gray", vmin=0, vmax=1)
            axes[i,3].axis("off")

            axes[i,4].imshow(image)
            if gt.any():
                axes[i,4].contour(gt.astype(float), levels=[0.5], linewidths=1.8)
            if pred.any():
                axes[i,4].contour(pred.astype(float), levels=[0.5], linewidths=1.8)
            axes[i,4].axis("off")

            err = np.zeros(gt.shape, dtype=np.uint8)
            err[np.logical_and(gt, pred)] = 1
            err[np.logical_and(~gt, pred)] = 2
            err[np.logical_and(gt, ~pred)] = 3
            axes[i,5].imshow(err, vmin=0, vmax=3)
            axes[i,5].axis("off")

            axes[i,0].text(
                0.01, 0.02,
                f"{role.upper()} • ID {int(row['img_id'])}\n"
                f"Dice={row['dice']:.3f}, IoU={row['iou']:.3f}",
                transform=axes[i,0].transAxes, fontsize=9,
                va="bottom", ha="left",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="white", alpha=0.80)
            )

        fig.suptitle(
            "Representative TL-UltraSam-BUSI Test Predictions (Best / Median / Worst)",
            fontsize=15, fontweight="bold", y=0.995
        )
        fig.text(
            0.5, 0.005,
            "GT box is supplied at inference. Contour panel shows GT and prediction boundaries; "
            "error map separates overlap and disagreement pixels.",
            ha="center", fontsize=9
        )
        fig.tight_layout(rect=[0, 0.025, 1, 0.97])
        fig.savefig(self.out_dir / "Fig07_Qualitative_Best_Median_Worst.pdf",
                    bbox_inches="tight")
        fig.savefig(self.out_dir / "Fig07_Qualitative_Best_Median_Worst.png",
                    dpi=600, bbox_inches="tight")
        plt.close(fig)

    def _distribution_figures(self, rows):
        dice = np.array([r["dice"] for r in rows], dtype=float)
        iou = np.array([r["iou"] for r in rows], dtype=float)
        lesion = np.array([r["lesion_fraction"]*100 for r in rows], dtype=float)

        fig, ax = plt.subplots(figsize=(8.6, 5.3))
        ax.hist(dice, bins=min(12, max(6, len(dice)//4)), alpha=0.65, label="Dice")
        ax.hist(iou, bins=min(12, max(6, len(iou)//4)), alpha=0.50, label="IoU")
        ax.axvline(dice.mean(), linestyle="--", linewidth=1.3,
                   label=f"Mean Dice = {dice.mean():.3f}")
        ax.set_xlabel("Per-image score")
        ax.set_ylabel("Number of test images")
        ax.set_title("Distribution of Test-Set Segmentation Performance")
        ax.legend(frameon=False)
        ax.grid(axis="y", alpha=0.25)
        fig.savefig(self.out_dir / "Fig08_Test_Dice_IoU_Distribution.pdf",
                    bbox_inches="tight")
        fig.savefig(self.out_dir / "Fig08_Test_Dice_IoU_Distribution.png",
                    dpi=600, bbox_inches="tight")
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(8.6, 5.3))
        ax.scatter(lesion, dice, s=32, alpha=0.75)
        ax.set_xlabel("Ground-truth lesion area (% of image)")
        ax.set_ylabel("Dice score")
        ax.set_ylim(0, 1.02)
        ax.set_title("Dice Score Versus Lesion Size")
        ax.grid(alpha=0.25)
        fig.savefig(self.out_dir / "Fig09_Dice_vs_Lesion_Size.pdf",
                    bbox_inches="tight")
        fig.savefig(self.out_dir / "Fig09_Dice_vs_Lesion_Size.png",
                    dpi=600, bbox_inches="tight")
        plt.close(fig)

    def compute_metrics(self, results):
        rows = sorted(results, key=lambda r: r["dice"])
        if not rows:
            return {"CasesSaved": 0.0}

        csv_path = self.out_dir / "test_per_case_metrics.csv"
        fields = [
            "img_id", "file_name", "dice", "iou", "precision", "recall",
            "score", "n_pred", "gt_pixels", "lesion_fraction", "pred_path"
        ]
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            for r in rows:
                writer.writerow({k: r.get(k) for k in fields})

        worst = rows[0]
        median = rows[len(rows)//2]
        best = rows[-1]
        self._qualitative_panel([
            ("worst", worst),
            ("median", median),
            ("best", best),
        ])
        self._distribution_figures(rows)

        print("\n[PAPER FIGURES]")
        print("Per-case metrics:", csv_path)
        print("Worst :", worst["img_id"], "Dice=", f"{worst['dice']:.4f}")
        print("Median:", median["img_id"], "Dice=", f"{median['dice']:.4f}")
        print("Best  :", best["img_id"], "Dice=", f"{best['dice']:.4f}")
        print("Figure directory:", self.out_dir)

        return {
            "MeanDice": float(np.mean([r["dice"] for r in rows])),
            "MeanIoU": float(np.mean([r["iou"] for r in rows])),
            "CasesSaved": float(len(rows)),
        }
