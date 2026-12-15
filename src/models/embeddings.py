"""CLIP encoder for image and text embeddings (used by search and zero-shot tagging)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm


class ClipEncoder:
    """Thin wrapper around open_clip that returns L2-normalised float32 vectors."""

    def __init__(
        self,
        model_name: str = "ViT-B-32",
        pretrained: str = "laion2b_s34b_b79k",
        device: str | None = None,
    ) -> None:
        import open_clip

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained, device=self.device
        )
        self.tokenizer = open_clip.get_tokenizer(model_name)
        self.model.eval()

    @staticmethod
    def _normalise(x: torch.Tensor) -> np.ndarray:
        x = x / x.norm(dim=-1, keepdim=True)
        return x.cpu().numpy().astype("float32")

    @torch.no_grad()
    def encode_pil(self, images: Sequence[Image.Image]) -> np.ndarray:
        batch = torch.stack([self.preprocess(im.convert("RGB")) for im in images]).to(self.device)
        return self._normalise(self.model.encode_image(batch))

    def encode_paths(self, paths: Sequence[str | Path], batch_size: int = 64) -> np.ndarray:
        out = []
        for i in tqdm(range(0, len(paths), batch_size), desc="Encoding images"):
            images = [Image.open(p) for p in paths[i : i + batch_size]]
            out.append(self.encode_pil(images))
        return np.concatenate(out, axis=0)

    @torch.no_grad()
    def encode_text(self, texts: Sequence[str]) -> np.ndarray:
        tokens = self.tokenizer(list(texts)).to(self.device)
        return self._normalise(self.model.encode_text(tokens))

    def zero_shot(self, image: Image.Image, labels: Sequence[str], template: str) -> list[tuple[str, float]]:
        """Rank `labels` for an image, e.g. template='a photo of a {} product'."""
        img = self.encode_pil([image])
        txt = self.encode_text([template.format(lbl) for lbl in labels])
        logits = 100.0 * img @ txt.T
        probs = torch.softmax(torch.from_numpy(logits[0]), dim=0).numpy()
        order = np.argsort(-probs)
        return [(labels[i], float(probs[i])) for i in order]
