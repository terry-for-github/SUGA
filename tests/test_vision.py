import unittest
import torch
from demo import tiny


class VisionTest(unittest.TestCase):
    @torch.no_grad()
    def test_patches_are_in_original_order(self):
        image = torch.randn(1, 3, 224, 224)
        for family, offset in [("clip", 1), ("siglip", 0)]:
            with self.subTest(family=family):
                encoder = tiny(family).eval()
                raw = encoder.tower(pixel_values=image).last_hidden_state
                grid = encoder(image)
                self.assertEqual(grid.shape, (1, 64, 14, 14))
                torch.testing.assert_close(
                    grid.flatten(2).transpose(1, 2), raw[:, offset:]
                )
