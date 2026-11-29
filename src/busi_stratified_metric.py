
import csv
import numpy as np

from mmdet.registry import METRICS
from busi_ultrasam_metric import BUSISegMetric


@METRICS.register_module(force=True)
class BUSIStratifiedSegMetric(BUSISegMetric):
    def __init__(
        self,
        ann_file,
        class_map_csv,
        prefix='classwise',
        expected_benign=32,
        expected_malignant=18,
        **kwargs
    ):
        super().__init__(ann_file=ann_file, prefix=prefix, **kwargs)

        self.img_id_to_class = {}

        with open(class_map_csv, 'r', encoding='utf-8', newline='') as f:
            reader = csv.DictReader(f)
            for row in reader:
                img_id = int(row['img_id'])
                diagnosis = str(row['diagnosis']).strip()
                if diagnosis not in ('Benign', 'Malignant'):
                    raise RuntimeError(
                        f'Invalid diagnosis in class map: {diagnosis}'
                    )
                self.img_id_to_class[img_id] = diagnosis

        benign_n = sum(v == 'Benign' for v in self.img_id_to_class.values())
        malignant_n = sum(v == 'Malignant' for v in self.img_id_to_class.values())

        if benign_n != int(expected_benign) or malignant_n != int(expected_malignant):
            raise RuntimeError(
                f'Class map mismatch: benign={benign_n}, malignant={malignant_n}; '
                f'expected benign={expected_benign}, malignant={expected_malignant}'
            )

        if len(self.img_id_to_class) != benign_n + malignant_n:
            raise RuntimeError('Duplicate image IDs in class map.')

        print(
            f'[BUSIStratifiedSegMetric] verified benign={benign_n}, '
            f'malignant={malignant_n}'
        )

    def compute_metrics(self, results):
        valid = [r for r in results if not bool(r['missing_gt'])]
        if not valid:
            raise RuntimeError('No valid GT lesion masks.')

        keys = ['Dice', 'IoU', 'Precision', 'Recall', 'Specificity', 'Accuracy']
        out = {}

        mapped_valid = [
            r for r in valid if int(r['img_id']) in self.img_id_to_class
        ]
        if len(mapped_valid) != len(valid):
            missing = [
                int(r['img_id']) for r in valid
                if int(r['img_id']) not in self.img_id_to_class
            ]
            raise RuntimeError(
                f'Some evaluated image IDs are missing from class map: {missing}'
            )

        for label in ['Benign', 'Malignant']:
            group = [
                r for r in mapped_valid
                if self.img_id_to_class[int(r['img_id'])] == label
            ]

            if not group:
                raise RuntimeError(f'No valid {label} cases found.')

            out[f'{label}_N'] = float(len(group))

            for key in keys:
                out[f'{label}_{key}'] = float(
                    np.mean([float(r[key]) for r in group])
                )

        for key in keys:
            out[f'Gap_BenignMinusMalignant_{key}'] = (
                out[f'Benign_{key}'] - out[f'Malignant_{key}']
            )

        return out
