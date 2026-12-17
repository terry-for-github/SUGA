"""Experimental SG-MCP. Output logits require supervision before semantic use."""

import torch
from torch import nn
from .metrics import validate


class DualStream(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.visual = nn.TransformerDecoderLayer(d, h, 4 * d, batch_first=True)
        self.text = nn.TransformerDecoderLayer(d, h, 4 * d, batch_first=True)

    def forward(self, v, t):
        return self.visual(v, t), self.text(t, v)


class SGMCP(nn.Module):
    """Accepts dense unpadded text and optional projected image latents [B,N,D]."""

    def __init__(self, dim, classes, relations, slots=8, heads=4, depth=2):
        super().__init__()
        self.geometry = nn.Linear(4, dim)
        self.triple = nn.Linear(3 * dim, dim)
        self.slots = nn.Parameter(torch.randn(1, slots, dim) * 0.02)
        self.latent = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.streams = nn.ModuleList(DualStream(dim, heads) for _ in range(depth))
        self.decode = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(dim, heads, 4 * dim, batch_first=True), depth
        )
        self.entities = nn.Linear(dim, classes + 1)
        self.box = nn.Linear(dim, 4)
        self.edges = nn.Linear(2 * dim, relations + 1)
        self.describe = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.fuse = nn.Sequential(
            nn.Linear(2 * dim + 4 + classes + 1 + relations + 1, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )

    def encode_target(self, graph, embed):
        """One token per instance, then one per ordered (subject, predicate, object)."""
        objects = validate(graph)["objects"]
        if not objects:
            raise ValueError("Target graph requires an instance")
        index = {obj["id"]: i for i, obj in enumerate(objects)}
        boxes = self.geometry.weight.new_tensor([o["bbox"] for o in objects])
        nodes = embed([o["label"] for o in objects]).to(boxes) + self.geometry(boxes)
        relations = graph["relations"]
        if not relations:
            return nodes
        subjects = [index[r["subject"]] for r in relations]
        targets = [index[r["object"]] for r in relations]
        predicates = embed([r["predicate"] for r in relations]).to(nodes)
        triples = torch.cat([nodes[subjects], predicates, nodes[targets]], dim=-1)
        return torch.cat([nodes, self.triple(triples)], dim=0)

    def forward(self, text, visual=None, *, target=None, embed=None):
        batch = text.size(0)
        v = self.latent.expand(batch, -1, -1) if visual is None else visual
        t = text
        for stream in self.streams:
            v, t = stream(v, t)
        if target is not None:
            if batch != 1 or embed is None:
                raise ValueError(
                    "An edited graph requires one scene and a label embedder"
                )
            tokens = self.encode_target(target, embed).unsqueeze(0)
            scene = self.decode(tokens, torch.cat([v, t], 1))
            return dict(scene=scene, inputs=torch.cat([scene, text], 1))
        h = self.decode(self.slots.expand(batch, -1, -1), torch.cat([v, t], 1))
        n = h.size(1)
        start, end = self.box(h).sigmoid().chunk(2, -1)
        boxes = torch.cat([torch.minimum(start, end), torch.maximum(start, end)], -1)
        objects = self.entities(h)
        src = h[:, :, None].expand(-1, -1, n, -1)
        edges = self.edges(torch.cat([src, src.transpose(1, 2)], -1))
        valid = ~torch.eye(n, device=h.device, dtype=torch.bool)
        rel = (edges.softmax(-1) * valid[None, :, :, None]).sum(2) / max(n - 1, 1)
        desc = self.describe(h, text, text, need_weights=False)[0]
        scene = self.fuse(torch.cat([h, objects.softmax(-1), rel, boxes, desc], -1))
        return dict(
            objects=objects,
            relations=edges,
            boxes=boxes,
            scene=scene,
            inputs=torch.cat([scene, text], 1),
        )
