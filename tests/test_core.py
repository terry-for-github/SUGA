import unittest
import copy
import json
from pathlib import Path
from suga.metrics import validate, score

EXAMPLE = Path(__file__).resolve().parents[1] / "examples/2.json"


class Core(unittest.TestCase):
    def test_graph(self):
        g = json.loads(EXAMPLE.read_text())
        pred = copy.deepcopy(g)
        pred["objects"].reverse()
        self.assertEqual(score(pred, g)["relations_iou50"]["tp"], 1)
        pred["relations"][0]["predicate"] = "right of"
        self.assertEqual(score(pred, g)["relations_iou50"]["tp"], 0)
        pred["relations"][0]["object"] = "missing"
        with self.assertRaises(ValueError):
            validate(pred)

    def test_duplicate(self):
        g = json.loads(EXAMPLE.read_text())
        pred = copy.deepcopy(g)
        pred["objects"].append(dict(g["objects"][0], id="c"))
        self.assertEqual(score(pred, g)["objects_iou50"]["fp"], 1)
