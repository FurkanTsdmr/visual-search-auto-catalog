"""Fine-tune a timm backbone to predict the product type from an image."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


def build_transforms(image_size: int = 224, train: bool = True) -> transforms.Compose:
    norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    if train:
        return transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.RandomHorizontalFlip(),
                transforms.ColorJitter(0.1, 0.1),
                transforms.ToTensor(),
                norm,
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            norm,
        ]
    )


class ProductDataset(Dataset):
    def __init__(self, df: pd.DataFrame, target: str, classes: list[str], tfm) -> None:
        self.paths = df["image_path"].tolist()
        self.labels = [classes.index(c) for c in df[target]]
        self.tfm = tfm

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int):
        img = Image.open(self.paths[i]).convert("RGB")
        return self.tfm(img), self.labels[i]


def build_model(backbone: str, num_classes: int, pretrained: bool = True) -> nn.Module:
    import timm

    return timm.create_model(backbone, pretrained=pretrained, num_classes=num_classes)


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: str) -> dict[str, float]:
    model.eval()
    y_true, y_pred = [], []
    for x, y in loader:
        y_pred += model(x.to(device)).argmax(1).cpu().tolist()
        y_true += y.tolist()
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
    }


def train(df: pd.DataFrame, cfg: dict, checkpoint_path: Path) -> dict[str, float]:
    """Train on split=='train', select on 'val', report on 'test'. Saves the best checkpoint."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    target = cfg["target"]
    classes = sorted(df[target].unique())

    def loader(split: str, is_train: bool) -> DataLoader:
        ds = ProductDataset(
            df[df["split"] == split], target, classes, build_transforms(cfg["image_size"], is_train)
        )
        return DataLoader(
            ds, batch_size=cfg["batch_size"], shuffle=is_train, num_workers=cfg.get("num_workers", 2)
        )

    train_dl, val_dl, test_dl = loader("train", True), loader("val", False), loader("test", False)

    model = build_model(cfg["backbone"], len(classes)).to(device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=cfg["lr"])
    loss_fn = nn.CrossEntropyLoss()
    best_f1 = -1.0

    for epoch in range(cfg["epochs"]):
        model.train()
        for x, y in train_dl:
            optimiser.zero_grad()
            loss = loss_fn(model(x.to(device)), y.to(device))
            loss.backward()
            optimiser.step()
        val = evaluate(model, val_dl, device)
        print(f"epoch {epoch + 1}: val acc={val['accuracy']:.3f} macro-F1={val['macro_f1']:.3f}")
        if val["macro_f1"] > best_f1:
            best_f1 = val["macro_f1"]
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "classes": classes,
                    "backbone": cfg["backbone"],
                    "image_size": cfg["image_size"],
                },
                checkpoint_path,
            )

    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["state_dict"])
    return evaluate(model, test_dl, device)


class TagPredictor:
    """Load a saved checkpoint and predict the top-k product types for a PIL image."""

    def __init__(self, checkpoint_path: str | Path, device: str | None = None) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(checkpoint_path, map_location=self.device)
        self.classes = ckpt["classes"]
        self.model = build_model(ckpt["backbone"], len(self.classes), pretrained=False)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.to(self.device).eval()
        self.tfm = build_transforms(ckpt["image_size"], train=False)

    @torch.no_grad()
    def predict(self, image: Image.Image, k: int = 3) -> list[tuple[str, float]]:
        x = self.tfm(image.convert("RGB")).unsqueeze(0).to(self.device)
        probs = self.model(x).softmax(1)[0]
        top = probs.topk(min(k, len(self.classes)))
        return [(self.classes[i], float(p)) for p, i in zip(top.values.tolist(), top.indices.tolist())]
