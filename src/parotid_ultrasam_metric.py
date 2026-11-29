
import os
import json
import numpy as np
import cv2
import torch
from collections.abc import Mapping

from mmengine.evaluator import BaseMetric
from mmdet.registry import METRICS
from pycocotools.coco import COCO


def _field(obj, name, default=None):
    """Read a field from dict-like MMEngine objects or normal attributes."""
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    try:
        if hasattr(obj, 'get'):
            value = obj.get(name, default)
            if value is not None:
                return value
    except Exception:
        pass
    try:
        return getattr(obj, name)
    except Exception:
        return default


def _sample_img_id(sample):
    """Extract img_id from DetDataSample or dict output."""
    value = _field(sample, 'img_id', None)
    if value is None:
        meta = _field(sample, 'metainfo', None)
        value = _field(meta, 'img_id', None)
    if torch.is_tensor(value):
        value = value.detach().cpu().item()
    if isinstance(value, np.ndarray) and value.size == 1:
        value = value.item()
    if value is None:
        raise KeyError(
            'ParotidSegMetric could not find img_id in the prediction sample. '
            'Keep img_id in PackPointDetInputs.meta_keys.'
        )
    return int(value)


def _as_numpy_masks(masks):
    """Convert MMDet/SAM mask containers to an (N,H,W) numpy array."""
    if masks is None:
        return np.zeros((0, 1, 1), dtype=np.uint8)

    if hasattr(masks, 'to_ndarray'):
        arr = masks.to_ndarray()
    elif hasattr(masks, 'tensor'):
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
    if arr.ndim != 3:
        return np.zeros((0, 1, 1), dtype=np.uint8)
    return arr


def _binarize_mask(mask):
    """Binarize bool / uint8 / probability / logit masks safely."""
    x = np.asarray(mask)
    if x.dtype == np.bool_:
        return x.copy()

    x = x.astype(np.float32, copy=False)
    finite = x[np.isfinite(x)]
    if finite.size == 0:
        return np.zeros(x.shape, dtype=bool)

    lo = float(finite.min())
    hi = float(finite.max())
    if lo < 0.0:          # logits
        return x > 0.0
    if hi <= 1.0:         # probabilities / 0-1 masks
        return x >= 0.5
    return x > 127.0      # common 0/255 raster masks


def _resize_bool(mask, shape_hw):
    h, w = map(int, shape_hw)
    mask = np.asarray(mask, dtype=bool)
    if mask.shape == (h, w):
        return mask
    resized = cv2.resize(
        mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST
    )
    return resized.astype(bool)


def _prediction_scores(pred_instances, n_masks):
    if pred_instances is None or n_masks == 0:
        return None
    scores = _field(pred_instances, 'scores', None)
    if scores is None:
        return None
    if torch.is_tensor(scores):
        scores = scores.detach().cpu().numpy()
    scores = np.asarray(scores).reshape(-1)
    if len(scores) != n_masks:
        return None
    return scores.astype(np.float64, copy=False)


def _select_prediction(pred_instances, target_shape, aggregation='best'):
    """Convert model instance masks into one binary semantic mask.

    aggregation='union' is used for whole-parotid segmentation so that left and
    right prompted glands are both retained. aggregation='best' is used for a
    single lesion target.
    """
    if pred_instances is None:
        return np.zeros(target_shape, dtype=bool), 0, np.nan

    pred_masks = _field(pred_instances, 'masks', None)
    arr = _as_numpy_masks(pred_masks)
    n = int(arr.shape[0])
    if n == 0:
        return np.zeros(target_shape, dtype=bool), 0, np.nan

    scores = _prediction_scores(pred_instances, n)
    if aggregation == 'union':
        pred = np.zeros(target_shape, dtype=bool)
        for i in range(n):
            pred |= _resize_bool(_binarize_mask(arr[i]), target_shape)
        chosen_score = float(np.nanmean(scores)) if scores is not None and np.isfinite(scores).any() else np.nan
        return pred, n, chosen_score

    if aggregation != 'best':
        raise ValueError(f'Unknown prediction aggregation: {aggregation}')
    if scores is not None and np.isfinite(scores).any():
        safe = np.where(np.isfinite(scores), scores, -np.inf)
        idx = int(np.argmax(safe))
        chosen_score = float(scores[idx])
    else:
        idx = 0
        chosen_score = np.nan
    pred = _resize_bool(_binarize_mask(arr[idx]), target_shape)
    return pred, n, chosen_score

def _confusion_metrics(gt, pred, eps=1e-15):
    gt = np.asarray(gt, dtype=bool).reshape(-1)
    pred = np.asarray(pred, dtype=bool).reshape(-1)

    tp = float(np.logical_and(pred, gt).sum())
    tn = float(np.logical_and(~pred, ~gt).sum())
    fp = float(np.logical_and(pred, ~gt).sum())
    fn = float(np.logical_and(~pred, gt).sum())

    gt_pos = tp + fn
    pred_pos = tp + fp

    # For this lesion-only COCO benchmark, empty GT is NOT a valid perfect case.
    # It indicates a dataset/lookup problem (or a normal case that is outside the
    # lesion-segmentation protocol), so never reward empty-empty with Dice=1.
    if gt_pos == 0.0:
        dice = iou = precision = recall = 0.0
    else:
        dice = (2.0 * tp) / max(2.0 * tp + fp + fn, eps)
        iou = tp / max(tp + fp + fn, eps)
        precision = tp / max(tp + fp, eps) if pred_pos > 0.0 else 0.0
        recall = tp / max(tp + fn, eps)

    specificity = tn / max(tn + fp, eps)
    accuracy = (tp + tn) / max(tp + tn + fp + fn, eps)

    return dict(
        Dice=float(dice), IoU=float(iou), Precision=float(precision),
        Recall=float(recall), Specificity=float(specificity),
        Accuracy=float(accuracy), TP=tp, TN=tn, FP=fp, FN=fn,
    )


@METRICS.register_module(force=True)
class ParotidSegMetric(BaseMetric):
    """
    Parotid pixel-level segmentation metric aligned with the COCO evaluator.

    Ground truth is loaded directly from the same COCO annotation JSON used by
    CocoMetric, keyed by img_id. This is required because MMDetection prediction
    data_samples do not necessarily retain gt_instances during evaluation.

    One prompted image -> one final mask. If multiple model masks are emitted,
    choose the highest-confidence prediction (or first if scores are unavailable).
    Per-image metrics are macro-averaged across the split.
    """
    default_prefix = 'pg'

    def __init__(
        self,
        ann_file,
        collect_device='cpu',
        prefix=None,
        eps=1e-15,
        debug_first_n=3,
        save_dir=None,
        aggregation='best',
    ):
        super().__init__(collect_device=collect_device, prefix=prefix)
        self.ann_file = str(ann_file)
        self.eps = float(eps)
        self.debug_first_n = int(debug_first_n)
        self._seen = 0
        self.aggregation = str(aggregation)
        self.coco = COCO(self.ann_file)
        # Optional: write the selected binary prediction of every image as <img_id>.png
        self.save_dir = str(save_dir) if save_dir else None
        if self.save_dir:
            os.makedirs(self.save_dir, exist_ok=True)

    def _gt_from_coco(self, img_id):
        info = self.coco.loadImgs([int(img_id)])[0]
        h, w = int(info['height']), int(info['width'])
        gt = np.zeros((h, w), dtype=bool)
        ann_ids = self.coco.getAnnIds(imgIds=[int(img_id)], iscrowd=None)
        anns = self.coco.loadAnns(ann_ids)
        valid_anns = 0
        for ann in anns:
            if ann.get('iscrowd', 0):
                continue
            if 'segmentation' not in ann:
                continue
            mask = self.coco.annToMask(ann).astype(bool)
            if mask.shape != gt.shape:
                mask = _resize_bool(mask, gt.shape)
            gt |= mask
            valid_anns += 1
        return gt, valid_anns

    def process(self, data_batch, data_samples):
        for sample in data_samples:
            img_id = _sample_img_id(sample)
            gt, n_gt_ann = self._gt_from_coco(img_id)

            pred_instances = _field(sample, 'pred_instances', None)
            pred, n_pred, pred_score = _select_prediction(
                pred_instances, gt.shape, aggregation=self.aggregation
            )

            if self.save_dir:
                ok, buf = cv2.imencode('.png', pred.astype(np.uint8) * 255)
                if ok:
                    buf.tofile(os.path.join(self.save_dir, f'{int(img_id)}.png'))

            m = _confusion_metrics(gt, pred, eps=self.eps)
            missing_gt = int(gt.sum()) == 0

            self.results.append(dict(
                Dice=m['Dice'], IoU=m['IoU'], Precision=m['Precision'],
                Recall=m['Recall'], Specificity=m['Specificity'],
                Accuracy=m['Accuracy'], img_id=int(img_id),
                gt_pixels=int(gt.sum()), pred_pixels=int(pred.sum()),
                n_gt_ann=int(n_gt_ann), n_pred=int(n_pred),
                missing_gt=bool(missing_gt),
                pred_score=(float(pred_score) if np.isfinite(pred_score) else None),
            ))

            if self._seen < self.debug_first_n:
                print(
                    '[ParotidSegMetric debug] '
                    f'sample={self._seen + 1} img_id={img_id} '
                    f'n_gt_ann={n_gt_ann} n_pred={n_pred} '
                    f'score={pred_score if np.isfinite(pred_score) else "NA"} '
                    f'gt_px={int(gt.sum())} pred_px={int(pred.sum())} '
                    f'Dice={m["Dice"]:.6f} IoU={m["IoU"]:.6f}'
                )
            self._seen += 1

    def compute_metrics(self, results):
        if not results:
            return dict(
                Dice=0.0, IoU=0.0, Precision=0.0,
                Recall=0.0, Specificity=0.0, Accuracy=0.0,
                MeanPredCount=0.0, EmptyPredRate=1.0,
                MissingGTRate=1.0,
            )

        if self.save_dir:
            with open(os.path.join(self.save_dir, '_per_image_native.json'), 'w') as f:
                json.dump(results, f, indent=1)

        valid = [r for r in results if not bool(r['missing_gt'])]
        missing_gt_count = len(results) - len(valid)
        if missing_gt_count:
            print(
                f'[ParotidSegMetric WARNING] {missing_gt_count}/{len(results)} '
                'evaluated images had empty GT after COCO lookup. They are '
                'excluded from Dice/IoU macro averages and must be inspected.'
            )
        if not valid:
            raise RuntimeError(
                'ParotidSegMetric found no valid GT lesion masks. Check ann_file '
                'and img_id extraction before continuing training.'
            )

        metric_keys = [
            'Dice', 'IoU', 'Precision', 'Recall', 'Specificity', 'Accuracy'
        ]
        metrics = {
            k: float(np.mean([float(r[k]) for r in valid]))
            for k in metric_keys
        }
        metrics['MeanPredCount'] = float(
            np.mean([int(r['n_pred']) for r in valid])
        )
        metrics['EmptyPredRate'] = float(
            np.mean([int(r['pred_pixels']) == 0 for r in valid])
        )
        metrics['MissingGTRate'] = float(missing_gt_count / len(results))

        if metrics['EmptyPredRate'] >= 0.99:
            print(
                '[ParotidSegMetric WARNING] Nearly all predictions appear empty. '
                'If COCO segm AP is non-zero, inspect pred_instances field access.'
            )

        return metrics
