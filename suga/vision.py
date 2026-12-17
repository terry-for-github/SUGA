"""CLIP-family patch tokens, with spatial order preserved for SGMA."""

from torch import nn
from transformers import CLIPVisionModel, SiglipVisionModel, AutoImageProcessor

CHECKPOINTS = {
    "clip": "openai/clip-vit-base-patch16",
    "siglip": "google/siglip-base-patch16-224",
}


class PatchEncoder(nn.Module):
    def __init__(self, tower):
        super().__init__()
        if not isinstance(tower, (CLIPVisionModel, SiglipVisionModel)):
            raise TypeError("Expected CLIPVisionModel or SiglipVisionModel")
        self.tower = tower
        self.channels = tower.config.hidden_size
        self.size = tower.config.image_size
        self.side = self.size // tower.config.patch_size
        self.prefix = int(isinstance(tower, CLIPVisionModel))

    @classmethod
    def pretrained(cls, family, path=None):
        checkpoint = path or CHECKPOINTS[family]
        model = {"clip": CLIPVisionModel, "siglip": SiglipVisionModel}[family]
        encoder = cls(model.from_pretrained(checkpoint))
        processor = AutoImageProcessor.from_pretrained(checkpoint)
        return encoder, processor

    def forward(self, image):
        if image.shape[-2:] != (self.size, self.size):
            raise ValueError("Preprocess to the vision checkpoint's square resolution")
        patches = self.tower(pixel_values=image).last_hidden_state[:, self.prefix :]
        if patches.size(1) != self.side**2:
            raise ValueError("Unexpected patch count after removing prefix tokens")
        return patches.transpose(1, 2).reshape(
            len(image), self.channels, self.side, self.side
        )
