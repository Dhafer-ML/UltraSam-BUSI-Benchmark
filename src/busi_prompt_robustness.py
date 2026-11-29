
import torch
from mmcv.transforms import BaseTransform
from mmdet.registry import TRANSFORMS

@TRANSFORMS.register_module(force=True)
class DeterministicGetPointBox(BaseTransform):
    """Deterministic counterpart of UltraSam GetPointBox."""
    def __init__(self, normalize=True, max_jitter=0.05, test=True, base_seed=52026):
        self.normalize = normalize
        self.max_jitter = float(max_jitter)
        self.test = test
        self.base_seed = int(base_seed)

    def _get_boxes(self, results):
        bbox_arrays = results["gt_bboxes"].tensor
        if self.normalize:
            img_height, img_width = results["img_shape"]
        else:
            img_height, img_width = 1, 1

        if self.test:
            x_scale, y_scale = results["scale_factor"]

        image_id = int(results.get("img_id", 0))
        boxes = []

        for instance_idx, bbox in enumerate(bbox_arrays):
            xmin, ymin, xmax, ymax = bbox
            x_points = torch.stack([xmin.clone(), xmax.clone()])
            y_points = torch.stack([ymin.clone(), ymax.clone()])

            box_width = xmax - xmin
            box_height = ymax - ymin

            if self.max_jitter > 0:
                g = torch.Generator(device="cpu")
                condition_key = int(round(self.max_jitter * 10000))
                g.manual_seed(
                    self.base_seed
                    + image_id * 100003
                    + instance_idx * 1009
                    + condition_key
                )
                jitter_x = (
                    torch.rand(2, generator=g, dtype=torch.float32)
                    * 2.0 * self.max_jitter - self.max_jitter
                ).to(dtype=bbox.dtype)
                jitter_y = (
                    torch.rand(2, generator=g, dtype=torch.float32)
                    * 2.0 * self.max_jitter - self.max_jitter
                ).to(dtype=bbox.dtype)

                x_points = x_points + jitter_x * box_width
                y_points = y_points + jitter_y * box_height

            if self.test:
                x_points = x_points * x_scale / img_width + 0.5
                y_points = y_points * y_scale / img_height + 0.5
            else:
                x_points = x_points / img_width + 0.5
                y_points = y_points / img_height + 0.5

            boxes.append(torch.stack((x_points, y_points), dim=-1))

        return boxes

    def transform(self, results):
        results["boxes"] = torch.stack(self._get_boxes(results))
        return results
