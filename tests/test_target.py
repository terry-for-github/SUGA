import json
import unittest
from pathlib import Path
import torch
from suga.prompter import SGMCP

ROOT = Path(__file__).resolve().parents[1] / "examples/gaze"


class TargetGraphTest(unittest.TestCase):
    def test_two_edits(self):
        graphs = [
            json.loads((ROOT / f"{name}.json").read_text())
            for name in ("initial", "redirect", "move")
        ]
        a, b, c = graphs
        self.assertEqual(a["objects"], b["objects"])
        self.assertEqual(
            [g["relations"][0]["object"] for g in graphs], ["B1", "B2", "B2"]
        )
        self.assertEqual(b["relations"], c["relations"])
        self.assertEqual(b["objects"][:2], c["objects"][:2])
        torch.manual_seed(1)
        router = SGMCP(16, 3, 2, depth=1).eval()

        def embed(names):
            return torch.zeros(len(names), 16)

        x, y, z = [router.encode_target(g, embed) for g in graphs]
        torch.testing.assert_close(x[:3], y[:3])
        self.assertFalse(torch.allclose(x[3], y[3]))
        torch.testing.assert_close(y[:2], z[:2])
        self.assertFalse(torch.allclose(y[2], z[2]))
        self.assertFalse(torch.allclose(y[3], z[3]))
        text = torch.randn(1, 5, 16)
        visual = torch.randn(1, 9, 16)
        out = router(text, visual, target=c, embed=embed)["inputs"]
        self.assertEqual(tuple(out.shape), (1, 9, 16))
        torch.testing.assert_close(out[:, 4:], text)
        c["relations"][0]["object"] = "unknown"
        with self.assertRaises(ValueError):
            router.encode_target(c, embed)
