import unittest

import torch

from src.student import LightweightPatchStudent


class StudentTests(unittest.TestCase):
    def test_patch_grid_and_projection_shapes(self):
        model = LightweightPatchStudent(embedding_dim=32, teacher_dim=64)
        images = torch.randn(2, 3, 448, 1024)
        tokens, projected = model(images, return_teacher_projection=True)
        self.assertEqual(tuple(tokens.shape), (2, 1792, 32))
        self.assertEqual(tuple(projected.shape), (2, 1792, 64))


if __name__ == "__main__":
    unittest.main()

