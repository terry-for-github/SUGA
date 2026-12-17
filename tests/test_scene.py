import unittest
import torch
from suga.sgma import graph_edges, patch_grid, SGMA
from suga.prompter import SGMCP


class SceneTest(unittest.TestCase):
    def test_direction_and_overlaps(self):
        graph = dict(
            objects=[
                dict(id="a", label="a", bbox=[0, 0, 0.5, 1]),
                dict(id="b", label="b", bbox=[0, 0, 1, 1]),
            ],
            relations=[dict(subject="a", predicate="near", object="b")],
        )
        grid = patch_grid(1, 2)
        self.assertEqual(
            set(map(tuple, graph_edges(graph, grid).T.tolist())),
            {(0, 2), (2, 1), (3, 0), (0, 3), (3, 1), (1, 3), (4, 1), (1, 4)},
        )
        features = torch.randn(2, 8)
        words = torch.randn(3, 8, requires_grad=True)
        out = SGMA(8)(features, graph, grid, lambda names: words)
        out[1].sum().backward()
        self.assertGreater(words.grad[2].abs().sum().item(), 0)

    def test_router(self):
        m = SGMCP(16, 3, 4, slots=3, depth=1).eval()
        t = torch.randn(2, 5, 16)
        z = m(t)
        self.assertEqual(z["relations"].shape, (2, 3, 3, 5))
        self.assertTrue((z["boxes"][..., :2] <= z["boxes"][..., 2:]).all())
        self.assertTrue(torch.equal(z["inputs"][:, 3:], t))
        self.assertFalse(
            torch.allclose(z["scene"], m(t, torch.randn(2, 4, 16))["scene"])
        )

    def test_small_box_patch_links(self):

        g = dict(
            objects=[
                dict(id="a", label="apple", bbox=[0, 0, 0.2, 0.2]),
                dict(id="b", label="plate", bbox=[0, 0, 1, 1]),
            ],
            relations=[dict(subject="a", predicate="on", object="b")],
        )
        # The apple is smaller than the first patch center on the coarse grid.
        for side, expected in [(2, 0), (4, 1)]:
            src, dst = graph_edges(g, patch_grid(side, side))
            self.assertEqual(((src >= 3) & (dst == 0)).sum().item(), expected)
