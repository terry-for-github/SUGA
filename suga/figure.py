"""Render the fox example using SGMA edges and crops of the source patches."""

from pathlib import Path
import json
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from PIL import Image
from .sgma import graph_edges, patch_grid

ROOT = Path(__file__).resolve().parents[1]


def render(out):
    g = json.loads((ROOT / "examples/fox.json").read_text())
    im = Image.open(ROOT / "assets/5_137.png").convert("RGB")
    nodes = g["objects"]
    n = len(nodes)
    offset = n + len(g["relations"])
    side = 14
    edges = set(map(tuple, graph_edges(g, patch_grid(side, side)).T.tolist()))
    colors = ["#87620a", "#b53e16", "#006e82", "#6c458b"]
    ink = "#192c41"
    fig, ax = plt.subplots(figsize=(15.2, 8.6))
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set(xlim=(0, 1520), ylim=(860, 0))
    ax.axis("off")

    def text(x, y, s, size=13, color=ink, bold=False, ha="center"):
        ax.text(
            x,
            y,
            s,
            va="center",
            ha=ha,
            fontsize=size,
            color=color,
            weight="bold" if bold else "normal",
            zorder=6,
        )

    def box(x, y, w, h, color, fc, r=9):
        ax.add_patch(
            FancyBboxPatch(
                (x - w / 2, y - h / 2),
                w,
                h,
                boxstyle=f"round,pad=0,rounding_size={r}",
                fc=fc,
                ec=color,
                lw=1.7,
                zorder=3,
            )
        )

    def arrow(a, b, c, both=False):
        ax.annotate(
            "",
            xy=b,
            xytext=a,
            arrowprops=dict(
                arrowstyle="<|-|>" if both else "-|>",
                lw=1.65,
                color=c,
                mutation_scale=14,
                shrinkA=0,
                shrinkB=0,
            ),
            zorder=2,
        )

    for x, title in [
        (286, "01    Object boxes"),
        (694, "02    Scene graph"),
        (1170, "03    All linked patches"),
    ]:
        text(x, 37, title, 17, ink, True)
    x0, y0, w = 20, 158, 530
    ax.imshow(im, extent=[x0, x0 + w, y0 + w, y0])
    ys = [148, 326, 504, 682]
    for i, (o, c, y) in enumerate(zip(nodes, colors, ys)):
        x, a, u, b = [v * w for v in o["bbox"]]
        for color, width in [("white", 3.8), (c, 2)]:
            ax.add_patch(
                Rectangle(
                    (x0 + x, y0 + a), u - x, b - a, fill=False, ec=color, lw=width
                )
            )
        label = o["label"].capitalize()
        tx = x0 + x + 32
        ty = y0 + a + 13
        box(tx, ty, 64, 26, c, c, 3)
        text(tx, ty, label, 11, "white", True)
        box(694, y, 162, 50, c, c)
        text(694, y, label, 16, "white", True)
    for j, e in enumerate(g["relations"]):
        assert (j, n + j) in edges and (n + j, j + 1) in edges
        y = ys[j] + 89
        box(694, y, 112, 32, "#a6b4c1", "#f1f5fa", 15)
        text(694, y, e["predicate"], 12)
        arrow((694, ys[j] + 26), (694, y - 18), ink)
        arrow((694, y + 17), (694, ys[j + 1] - 27), ink)
    members = [
        {p - offset for p, d in edges if p >= offset and d == i} for i in range(n)
    ]
    for i, (ids, y, c) in enumerate(zip(members, ys, colors)):
        assert all((i, offset + k) in edges for k in ids)
        rows, cols = zip(*(divmod(k, side) for k in ids))
        nr, nc = max(rows) - min(rows) + 1, max(cols) - min(cols) + 1
        assert nr * nc == len(ids)

        # Keep the original row/column arrangement. The crop shows the entire box
        # even where the patch-center selection omits a sliver of its boundary.
        def crop(bounds):
            return im.crop(tuple(round(a * im.width) for a in bounds))

        x1, y1, x2, y2 = nodes[i]["bbox"]
        size = min(128 / (y2 - y1), 188 / (x2 - x1))
        w, h = size * (x2 - x1), size * (y2 - y1)
        left = 944 - w / 2
        ax.imshow(crop((x1, y1, x2, y2)), extent=(left, left + w, y + h / 2, y - h / 2))
        ax.add_patch(Rectangle((left, y - h / 2), w, h, fill=False, ec=c, lw=1.7))
        arrow((783, y), (left - 7, y), c, True)
        cell = min(144 / nr, 284 / nc)
        w, h = nc * cell, nr * cell
        left, top = 1200 - w / 2, y - h / 2
        ax.imshow(
            crop(
                (
                    min(cols) / side,
                    min(rows) / side,
                    (max(cols) + 1) / side,
                    (max(rows) + 1) / side,
                )
            ),
            extent=(left, left + w, top + h, top),
        )
        for j in range(1, nc):
            ax.plot([left + j * cell] * 2, [top, top + h], color="white", lw=1)
        for j in range(1, nr):
            ax.plot([left, left + w], [top + j * cell] * 2, color="white", lw=1)
        ax.add_patch(Rectangle((left, top), w, h, fill=False, ec=c, lw=1.7))
        text(1425, y - 14, f"{len(ids)} patches", 14, c, True)
        text(1425, y + 15, f"{nr} × {nc}", 13)
        print(nodes[i]["label"], nr, nc, len(ids))
    text(286, 816, "Manual annotations", 12, "#495c70")
    text(694, 816, "4 objects  ·  3 predicate nodes", 12, "#495c70")
    text(944, 816, "Full box crop", 12, "#495c70")
    text(1200, 816, "Linked patches", 12, "#495c70")
    text(1425, 816, "Rows × columns", 12, "#495c70")
    print(len(set.union(*members)), sum(map(len, members)))
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)
    print(f"{len(edges)} directed edges in the full graph")


if __name__ == "__main__":
    render(ROOT / "assets/scene-graph.png")
