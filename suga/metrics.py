"""Score freely extracted scene graphs. No relation is inferred from boxes."""

import re
import collections
import numpy as np
from scipy.optimize import linear_sum_assignment

LABEL_ALIASES = {
    "man": "person",
    "woman": "person",
    "boy": "person",
    "girl": "person",
    "lady": "person",
    "guy": "person",
    "child": "person",
    "couch": "sofa",
    "vehicle": "car",
    "jeans": "pants",
    "floor lamp": "lamp",
    "table lamp": "lamp",
    "carrots": "carrot",
    "bags": "bag",
    "bikes": "bicycle",
    "bike": "bicycle",
    "tv": "television",
}
PREDICATE_ALIASES = {
    "to the left of": "left of",
    "to the right of": "right of",
    "on top of": "on",
    "underneath": "under",
    "beneath": "under",
    "below": "under",
    "over": "above",
    "inside": "in",
    "inside of": "in",
    "beside": "next to",
    "in back of": "behind",
    "looking towards": "looking at",
    "looking toward": "looking at",
}
SPATIAL = {
    "left of",
    "right of",
    "on",
    "under",
    "above",
    "in",
    "next to",
    "near",
    "behind",
    "in front of",
    "between",
    "around",
    "outside",
    "overlapping",
    "at",
    "by",
}


def text(s):
    return re.sub(r"\s+", " ", s.strip().lower())


def label(s, normalized):
    s = text(s)
    return LABEL_ALIASES.get(s, s) if normalized else s


def edge(e, normalized):
    s, p, o = e["subject"], text(e["predicate"]), e["object"]
    if normalized:
        p = re.sub(r"^(?:is|are)\s+", "", p)
        if p == "contains":
            s, o = o, s
            p = "in"
        p = PREDICATE_ALIASES.get(p, p)
    return s, p, o


def group(p):
    if p in ["left of", "right of", "to the left of", "to the right of"]:
        return "left_right"
    if p in SPATIAL:
        return "other_spatial"
    if p.startswith(
        (
            "sitting",
            "standing",
            "lying",
            "riding",
            "holding",
            "carrying",
            "wearing",
            "looking",
            "watching",
            "reading",
            "eating",
            "drinking",
            "using",
            "touching",
            "leaning",
            "walking",
            "playing",
            "making",
            "washing",
            "pushing",
            "pulling",
            "talking",
            "serving",
            "cutting",
            "rolling",
            "cooking",
        )
    ):
        return "action_interaction"
    return "other"


def validate(g):
    if not isinstance(g, dict) or not all(
        isinstance(g.get(k), list) for k in ("objects", "relations")
    ):
        raise ValueError("Expected objects and relations lists")
    ids = set()
    for o in g["objects"]:
        i = o["id"]
        if (
            not isinstance(i, str)
            or not i
            or i in ids
            or not isinstance(o["label"], str)
            or not o["label"].strip()
        ):
            raise ValueError("Invalid or duplicate object")
        ids.add(i)
        b = o["bbox"]
        if not (
            len(b) == 4
            and all(type(v) in (float, int) and 0 <= v <= 1 for v in b)
            and b[0] < b[2]
            and b[1] < b[3]
        ):
            raise ValueError(f"Invalid normalized xyxy box for {i}")
    for e in g["relations"]:
        if (
            e["subject"] not in ids
            or e["object"] not in ids
            or not isinstance(e["predicate"], str)
            or not e["predicate"].strip()
        ):
            raise ValueError("Invalid relation or missing endpoint")
    return g


EMPTY = {"objects": [], "relations": []}


def iou(a, b):
    inter = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0, min(a[3], b[3]) - max(a[1], b[1])
    )
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union else 0.0


def prf(tp, pred, gt):
    p = tp / pred if pred else 0
    r = tp / gt if gt else 0
    return {
        "tp": tp,
        "fp": pred - tp,
        "fn": gt - tp,
        "predicted": pred,
        "gt": gt,
        "precision": p,
        "recall": r,
        "f1": 2 * tp / (pred + gt) if pred + gt else 0,
    }


def score(pred, gt, normalized=True):
    po, go = pred["objects"], gt["objects"]
    w = np.zeros((len(po), len(go)))
    for i, a in enumerate(po):
        for j, b in enumerate(go):
            v = iou(a["bbox"], b["bbox"])
            if (
                label(a["label"], normalized) == label(b["label"], normalized)
                and v >= 0.5
            ):
                w[i, j] = 1000 + v
    pairs = (
        [
            (int(i), int(j), float(w[i, j] - 1000))
            for i, j in zip(*linear_sum_assignment(-w))
            if w[i, j] > 0
        ]
        if w.size
        else []
    )
    m = {po[i]["id"]: go[j]["id"] for i, j, v in pairs}
    pe = {edge(e, normalized) for e in pred["relations"]}
    ge = {edge(e, normalized) for e in gt["relations"]}
    # Namespace unmatched endpoints so accidental ID equality cannot count as a match.
    pe = {(m.get(s, ("missing", s)), p, m.get(o, ("missing", o))) for s, p, o in pe}
    tp = pe & ge
    pc = collections.Counter(label(o["label"], normalized) for o in po)
    gc = collections.Counter(label(o["label"], normalized) for o in go)
    return {
        "objects_count": prf(sum((pc & gc).values()), len(po), len(go)),
        "objects_iou50": prf(len(pairs), len(po), len(go)),
        "relations_iou50": prf(len(tp), len(pe), len(ge)),
        "relation_groups": {
            k: prf(
                sum(group(e[1]) == k for e in tp),
                sum(group(e[1]) == k for e in pe),
                sum(group(e[1]) == k for e in ge),
            )
            for k in ["left_right", "other_spatial", "action_interaction", "other"]
        },
        "matches": [
            {"pred": po[i]["id"], "gt": go[j]["id"], "iou": v} for i, j, v in pairs
        ],
        "matched_iou_sum": sum(v for i, j, v in pairs),
        "unmatched_predicted_triples": sorted(pe - ge, key=str),
        "missed_GT_triples": sorted(ge - pe),
    }
