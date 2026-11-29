
import csv
from collections import defaultdict
from pathlib import Path
import numpy as np

from mmdet.registry import METRICS
from busi_ultrasam_metric import BUSISegMetric

@METRICS.register_module(force=True)
class BUSIWHUExternalMetric(BUSISegMetric):
    def __init__(self, ann_file, manifest_csv, output_csv, prefix='external', **kwargs):
        super().__init__(ann_file=ann_file, prefix=prefix, **kwargs)

        self.output_csv = str(output_csv)
        self.meta = {}

        with open(manifest_csv, 'r', encoding='utf-8', newline='') as f:
            for row in csv.DictReader(f):
                self.meta[int(row['image_id'])] = {
                    'patient_index': str(row['patient_index']),
                    'diagnosis': str(row['diagnosis']),
                    'source_image': str(row['source_image']),
                }

        if len(self.meta) != 927:
            raise RuntimeError(f'Expected 927 metadata rows, got {len(self.meta)}')

    @staticmethod
    def _mean(rows, key):
        return float(np.mean([float(r[key]) for r in rows]))

    def compute_metrics(self, results):
        valid = [r for r in results if not bool(r['missing_gt'])]

        if len(valid) != 927:
            raise RuntimeError(f'Expected 927 valid predictions, got {len(valid)}')

        keys = ['Dice','IoU','Precision','Recall','Specificity','Accuracy']

        rows = []
        for r in valid:
            img_id = int(r['img_id'])
            if img_id not in self.meta:
                raise RuntimeError(f'Missing metadata for image_id={img_id}')

            m = self.meta[img_id]
            row = {
                'image_id': img_id,
                'patient_index': m['patient_index'],
                'diagnosis': m['diagnosis'],
                'source_image': m['source_image'],
                'n_pred': int(r['n_pred']),
                'pred_pixels': int(r['pred_pixels']),
                'gt_pixels': int(r['gt_pixels']),
            }
            for key in keys:
                row[key] = float(r[key])
            rows.append(row)

        Path(self.output_csv).parent.mkdir(parents=True, exist_ok=True)

        fields = [
            'image_id','patient_index','diagnosis','source_image',
            'Dice','IoU','Precision','Recall','Specificity','Accuracy',
            'n_pred','pred_pixels','gt_pixels'
        ]
        with open(self.output_csv, 'w', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

        out = {}

        for key in keys:
            out[f'Image_{key}'] = self._mean(rows, key)

        for label in ['Benign','Malignant']:
            group = [r for r in rows if r['diagnosis'] == label]
            out[f'{label}_Image_N'] = float(len(group))
            for key in keys:
                out[f'{label}_Image_{key}'] = self._mean(group, key)

        by_patient = defaultdict(list)
        for row in rows:
            by_patient[row['patient_index']].append(row)

        patient_rows = []
        for patient_id, group in by_patient.items():
            diagnoses = {r['diagnosis'] for r in group}
            if len(diagnoses) != 1:
                raise RuntimeError(f'Patient {patient_id} has inconsistent diagnoses')

            prow = {
                'patient_index': patient_id,
                'diagnosis': next(iter(diagnoses)),
            }
            for key in keys:
                prow[key] = self._mean(group, key)
            patient_rows.append(prow)

        if len(patient_rows) != 816:
            raise RuntimeError(f'Expected 816 patients, got {len(patient_rows)}')

        for key in keys:
            out[f'Patient_{key}'] = self._mean(patient_rows, key)

        for label in ['Benign','Malignant']:
            group = [r for r in patient_rows if r['diagnosis'] == label]
            out[f'{label}_Patient_N'] = float(len(group))
            for key in keys:
                out[f'{label}_Patient_{key}'] = self._mean(group, key)

        return out
