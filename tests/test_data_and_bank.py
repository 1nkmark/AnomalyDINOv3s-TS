import unittest

import torch

from src.data import split_records
from src.scoring import compact_patch_bank


def records(normal_count=20, defect_count=6):
    rows = [{"source": f"normal/{i:03d}.png", "output": f"normal/{i:03d}.png", "label": "normal"} for i in range(normal_count)]
    rows += [{"source": f"defect/{i:03d}.png", "output": f"defect/{i:03d}.png", "label": "defect"} for i in range(defect_count)]
    return rows


class DataAndBankTests(unittest.TestCase):
    def test_bank_image_cap_is_deterministic(self):
        bank, validation, test, info = split_records(records(), calibration_stride=5, max_bank_images=7)
        self.assertEqual(len(bank), 7)
        self.assertEqual(info["memory_bank_images"], 7)
        self.assertEqual(len(validation) + len(test), 10)

    def test_patch_bank_cap(self):
        features = torch.randn(5, 12, 8)
        compact = compact_patch_bank(features, 17)
        self.assertEqual(tuple(compact.shape), (17, 8))


if __name__ == "__main__":
    unittest.main()

