"""Graph augmentation of projected visual tokens for a single image."""

import torch
from torch import nn
from .metrics import validate


def patch_grid(rows, cols, device=None):
    if min(rows, cols) < 1:
        raise ValueError("Expected a non-empty spatial grid")
    y, x = torch.meshgrid(
        (torch.arange(rows, device=device) + 0.5) / rows,
        (torch.arange(cols, device=device) + 0.5) / cols,
        indexing="ij",
    )
    return torch.stack([x.flatten(), y.flatten()], 1)


def graph_edges(graph, centers):
    """Node order: instances, predicate occurrences, patches. Edges are src → dst."""
    objects = validate(graph)["objects"]
    ids = {o["id"]: i for i, o in enumerate(objects)}
    relations = graph["relations"]
    offset = len(ids) + len(relations)
    edges = []
    for k, r in enumerate(relations, len(ids)):
        edges.extend([(ids[r["subject"]], k), (k, ids[r["object"]])])
    pairs = torch.tensor(edges, device=centers.device, dtype=torch.long).reshape(-1, 2)
    boxes = centers.new_tensor([o["bbox"] for o in objects]).reshape(-1, 4)
    inside = (
        (centers[:, None] >= boxes[:, :2]) & (centers[:, None] <= boxes[:, 2:])
    ).all(-1)
    v, i = inside.nonzero(as_tuple=True)
    links = torch.stack([v + offset, i], 1)
    return torch.cat([pairs, links, links.flip(1)]).T.contiguous()


class SGMA(nn.Module):
    def __init__(self, dim, depth=3):
        super().__init__()
        self.layers = nn.ModuleList(
            nn.Linear(dim, dim, bias=False) for _ in range(depth)
        )

    def forward(self, visual, graph, centers, embed):
        if centers.shape != (len(visual), 2):
            raise ValueError("One xy center per visual patch required")
        src, dst = graph_edges(graph, centers.to(visual.device))
        names = [o["label"] for o in graph["objects"]] + [
            r["predicate"] for r in graph["relations"]
        ]
        h = torch.cat([embed(names).to(visual), visual]) if names else visual
        degree = torch.bincount(dst, minlength=len(h)).clamp_min(1).to(h.dtype)[:, None]
        for layer in self.layers:
            messages = torch.zeros_like(h).index_add(0, dst, h[src]) / degree
            h = h + torch.nn.functional.gelu(layer(messages))
        return h[len(names) :]


class SceneEncoder(nn.Module):
    """Backbone returns BCHW maps or BNC patches, with special tokens removed."""

    def __init__(self, backbone, channels, dim, depth=3):
        super().__init__()
        self.backbone = backbone
        self.project = nn.Linear(channels, dim)
        self.sgma = SGMA(dim, depth)

    def forward(self, image, text, graph, embed, grid=None):
        features = self.backbone(image)
        if features.size(0) != 1:
            raise ValueError("Encode one graph per call")
        if features.ndim == 4:
            grid = features.shape[-2:]
            features = features.flatten(2).transpose(1, 2)
        if features.ndim != 3 or grid is None:
            raise ValueError("Token encoders need grid=(rows,cols)")
        visual = self.project(features[0])
        scene = self.sgma(visual, graph, patch_grid(*grid, device=visual.device), embed)
        return torch.cat([visual, scene, text], 0).unsqueeze(0)
