"""Pair archived Janus-Pro outputs by seed, with excerpts from their prompts."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.transforms import Bbox

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"


def main():
    prompts = json.loads((ASSETS / "prompts.json").read_text())
    fig = plt.figure(figsize=(14, 6.7), facecolor="white")
    ink = "#192e43"
    fig.text(
        0.022,
        0.91,
        "Which way does the kingfisher face?",
        fontsize=23,
        weight="bold",
        color=ink,
    )
    fig.text(
        0.978,
        0.91,
        "Janus-Pro-7B   /   Text to image",
        ha="right",
        fontsize=15,
        color="#496378",
    )
    for col, (idx, color) in enumerate([(1, "#007666"), (0, "#b54220")]):
        x = 0.022 + 0.492 * col
        phrase = prompts[idx].split("perched on ")[1].split(" over a still")[0]
        branch, facing = phrase.split(", ")
        fig.text(x, 0.815, "“…" + branch + ",", fontsize=15, color=ink)
        fig.text(x, 0.751, facing + "…”", fontsize=17, weight="bold", color=color)
        for k, seed in enumerate([42, 137, 2026]):
            ax = fig.add_axes([x + k * 0.157, 0.39, 0.15, 0.15 * 14 / 6.7])
            ax.imshow(plt.imread(ASSETS / f"{idx}_{seed}.png"))
            ax.axis("off")
        fig.text(
            x, 0.296, "←   All three face left", fontsize=16, weight="bold", color=ink
        )
        fig.text(
            x,
            0.21,
            "3 / 3 match the requested direction"
            if idx == 1
            else "0 / 3 match the requested direction",
            fontsize=15,
            color=color,
            weight="bold",
        )
    fig.savefig(
        ASSETS / "kingfisher.png",
        dpi=160,
        bbox_inches=Bbox.from_bounds(0, 1.02, 14, 5.68),
    )
    plt.close(fig)


if __name__ == "__main__":
    main()
