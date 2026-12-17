"""Draw SUGA module interfaces and the intended shared backbone."""

from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

fig, ax = plt.subplots(figsize=(15, 7.7))
fig.subplots_adjust(0, 0, 1, 1)
ax.set(xlim=(0, 1500), ylim=(770, 0))
ax.axis("off")
ink, green, grey = "#192e43", "#007666", "#496378"


def text(x, y, s, n=15, c=ink, b=False):
    ax.text(x, y, s, fontsize=n, color=c, va="center", weight="bold" if b else "normal")


def box(x, y, w, h, c):
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0,rounding_size=12", fc=c, ec="none"
        )
    )


def node(x, y, w, title, detail, c="#edf2f7"):
    box(x, y, w, 96, c)
    text(x + 16, y + 30, title, 15, ink, True)
    text(x + 16, y + 66, detail, 13, grey)


def arrow(x, y, X, Y):
    ax.annotate(
        "",
        xy=(X, Y),
        xytext=(x, y),
        arrowprops=dict(arrowstyle="-|>", lw=2, color=green, mutation_scale=18),
    )


text(25, 42, "SUGA   /   Multi-turn scene editing", 23, ink, True)
text(820, 42, "Understanding and generation share the same Transformer.", 14, grey)
for number, title, y in [
    ("01", "Understanding", 155),
    ("02", "Editing", 360),
    ("03", "Generation", 610),
]:
    text(25, y - 21, number, 16, green, True)
    text(25, y + 14, title, 14, ink, True)

blue = "#dfe9f8"
mint = "#daf3eb"
node(227, 107, 251, "Current image", "Reference or first draft")
node(521, 107, 250, "SGMA", "Patches + input graph", mint)
node(814, 107, 285, "Shared Transformer", "Read the scene", blue)
node(1142, 107, 290, "Scene graph", "Objects, boxes, relations")
for y in [155, 610]:
    for x in [478, 771, 1099]:
        arrow(x + 2, y, x + 41, y)
arrow(1287, 204, 1287, 264)
box(227, 266, 1205, 201, "#eaf7f2")
text(248, 296, "Editable scene graph", 16, green, True)
text(1084, 296, "Keep IDs across turns", 14, green, True)
node(248, 326, 302, "Initial state", "Cat → looks at → B1", "white")
arrow(553, 374, 595, 374)
node(
    598, 326, 392, "Turn 1    /    Instruction", "Change the gaze target to B2", "white"
)
arrow(993, 374, 1035, 374)
node(1038, 326, 371, "Turn 2    /    Drag", "Move B2 and keep the gaze on B2", "white")
ax.plot([1224, 1224, 794], [423, 446, 446], color=green, lw=1.8)
arrow(794, 446, 794, 423)
text(248, 445, "Repeat until the layout is ready", 13, green)
arrow(646, 468, 646, 560)
text(663, 513, "Confirmed boxes and relations", 14, green, True)
node(227, 562, 251, "Original prompt", "User’s text")
node(521, 562, 250, "SG-MCP", "Build scene tokens", mint)
node(814, 562, 285, "Shared Transformer", "Predict image codes", blue)
node(1142, 562, 290, "Visual decoder", "Render the new image")
ax.plot(
    [1287, 1287, 212, 212, 348], [660, 722, 722, 82, 82], lw=1.6, color=grey, ls="--"
)
arrow(348, 82, 348, 106)
ax.add_patch(plt.Rectangle((578, 696), 610, 49, color="white", zorder=2.5))
text(595, 721, "Next round    /    Use the new image as the reference", 14, grey, True)
fig.savefig(
    Path(__file__).resolve().parents[1] / "assets/gaze-architecture.png", dpi=150
)
