"""Plot actual SGMA graph memberships, including overlapping instances."""

import argparse
import json
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image
from .sgma import graph_edges, patch_grid


def draw(image, graph, out, grids=(14, 24)):
    palette = ["#1755b4", "#bd4508", "#117954", "#8b49a5", "#855223"]
    objects = graph["objects"]
    offset = len(objects) + len(graph["relations"])
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.65))
    fig.subplots_adjust(left=0.015, right=0.985, top=0.87, bottom=0.12, wspace=0.08)
    for ax in axes:
        ax.set(xlim=(0, 1), ylim=(1, 0), aspect="equal")
        ax.axis("off")
    axes[0].imshow(image, extent=(0, 1, 1, 0))
    axes[0].set_title("Input boxes", loc="left", fontweight="bold", pad=11)
    for i, o in enumerate(objects):
        x, y, u, v = o["bbox"]
        c = palette[i % len(palette)]
        axes[0].add_patch(Rectangle((x, y), u - x, v - y, fill=False, ec=c, lw=1.8))
        axes[0].text(
            x,
            y - 0.012,
            o["label"],
            color="white",
            size=9,
            bbox=dict(facecolor=c, ec="none", pad=2),
        )
    labels = {o["id"]: o["label"] for o in objects}
    if graph["relations"]:
        r = graph["relations"][0]
        axes[0].text(
            0,
            1.085,
            f"{labels[r['subject']]}  →  {r['predicate']}  →  {labels[r['object']]}",
            fontsize=10,
        )
    for ax, k in zip(axes[1:], grids):
        grid = patch_grid(k, k)
        src, dst = graph_edges(graph, grid)
        membership = [[] for _ in grid]
        for s, d in zip(src.tolist(), dst.tolist()):
            if s >= offset:
                membership[s - offset].append(d)
        ax.set_title(f"{k} × {k} patch grid", loc="left", fontweight="bold", pad=11)
        for patch, owners in enumerate(membership):
            x, y = (patch % k) / k, (patch // k) / k
            for j, owner in enumerate(owners or [None]):
                w = 1 / k / max(1, len(owners))
                ax.add_patch(
                    Rectangle(
                        (x + j * w, y),
                        w,
                        1 / k,
                        fc=palette[owner % len(palette)] if owners else "#e9eef4",
                        ec="white",
                        lw=0.8,
                    )
                )
        for i, o in enumerate(objects):
            x, y, u, v = o["bbox"]
            ax.add_patch(
                Rectangle(
                    (x, y),
                    u - x,
                    v - y,
                    fill=False,
                    ec=palette[i % len(palette)],
                    ls="--",
                    lw=1.2,
                )
            )
        ax.scatter(*grid.T, s=2, color="#283749", alpha=0.6)
        ax.text(
            0,
            1.085,
            f"{sum(map(bool, membership))} covered patches   /   {len(src)} directed edges",
            fontsize=10,
        )
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=Path, default=Path("assets/2_42.png"))
    parser.add_argument("--graph", type=Path, default=Path("examples/2.json"))
    parser.add_argument("--out", type=Path, default=Path("runs/patches.png"))
    args = parser.parse_args()
    draw(
        Image.open(args.image).convert("RGB"),
        json.loads(args.graph.read_text()),
        args.out,
    )
