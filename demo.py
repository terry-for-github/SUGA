"""Run SGMA offline or load pretrained CLIP / SigLIP vision towers."""

import argparse
import json
from pathlib import Path
import torch
from PIL import Image
from transformers import (
    CLIPVisionConfig,
    CLIPVisionModel,
    SiglipVisionConfig,
    SiglipVisionModel,
)
from suga.vision import PatchEncoder, CHECKPOINTS
from suga.sgma import SceneEncoder
from suga.prompter import SGMCP


def tiny(family):
    config, model = {
        "clip": (CLIPVisionConfig, CLIPVisionModel),
        "siglip": (SiglipVisionConfig, SiglipVisionModel),
    }[family]
    return PatchEncoder(
        model(
            config(
                hidden_size=64,
                intermediate_size=128,
                num_attention_heads=4,
                num_hidden_layers=2,
                image_size=224,
                patch_size=16,
            )
        )
    )


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pretrained", choices=CHECKPOINTS)
    parser.add_argument("--checkpoint", help="Local model and processor directory")
    args = parser.parse_args()
    if args.checkpoint and not args.pretrained:
        parser.error("Choose --pretrained clip or siglip")
    torch.manual_seed(42)
    torch.set_num_threads(2)
    graph = json.loads(Path("examples/2.json").read_text())
    image = Image.open("assets/2_42.png").convert("RGB")
    text = torch.randn(7, 64)
    words = torch.nn.Embedding(3, 64)

    def embed(names):
        vocabulary = ["blue ceramic pitcher", "orange", "left of"]
        return words(torch.tensor([vocabulary.index(s) for s in names]))

    router = SGMCP(64, classes=8, relations=5).eval()
    print("SG-MCP text only", tuple(router(text[None])["inputs"].shape))
    for family in [args.pretrained] if args.pretrained else CHECKPOINTS:
        if args.pretrained:
            tower, processor = PatchEncoder.pretrained(family, args.checkpoint)
            pixels = processor(
                images=image.resize((tower.size, tower.size)), return_tensors="pt"
            ).pixel_values
        else:
            from torchvision.transforms.functional import to_tensor

            tower = tiny(family)
            pixels = to_tensor(image.resize((224, 224)))[None] * 2 - 1
        encoder = SceneEncoder(tower, tower.channels, 64).eval()
        packed = encoder(pixels, text, graph, embed)
        n = tower.side**2
        assert packed.shape == (1, 2 * n + len(text), 64)
        print(family, "V", tuple(packed[:, :n].shape), "V-S-T", tuple(packed.shape))
        print(
            "SG-MCP reference interface",
            tuple(router(text[None], packed[:, :n])["inputs"].shape),
        )


if __name__ == "__main__":
    main()
