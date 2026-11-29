import csv
from pathlib import Path
from mmdet.registry import METRICS
from busi_ultrasam_metric import BUSISegMetric
@METRICS.register_module(force=True)
class ResearchPerImageMetric(BUSISegMetric):
    def __init__(self, output_csv, **kwargs):
        super().__init__(**kwargs); self.output_csv=output_csv
    def compute_metrics(self, results):
        ids=[int(r['img_id']) for r in results]
        if len(ids)!=len(set(ids)) or set(ids)!=set(self.coco.getImgIds()) or any(r['missing_gt'] for r in results):
            raise RuntimeError('Missing/duplicate case or empty reference mask')
        p=Path(self.output_csv); p.parent.mkdir(parents=True,exist_ok=True)
        with p.open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(results[0])); w.writeheader(); w.writerows(results)
        return super().compute_metrics(results)
