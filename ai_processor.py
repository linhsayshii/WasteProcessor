"""Inference engine for WasteProcessor supporting timm and legacy torchvision checkpoints."""

from __future__ import annotations

import os
from typing import Any

import numpy as np
from PIL import Image, ImageOps
import timm
import torch
from torchvision import models, transforms

from waste_taxonomy import WasteExpert

DEFAULT_MEAN = (0.485, 0.456, 0.406)
DEFAULT_STD = (0.229, 0.224, 0.225)
DEFAULT_IMG_SIZE = 224


class AIModel:
    """Loads a trained waste classifier checkpoint and runs single-view or 3-view TTA inference."""

    def __init__(self, model_path: str | None = None) -> None:
        self.model_path = model_path or os.environ.get("WASTE_MODEL_PATH", "waste_classifier.pth")
        self.device = self._select_device()
        self.loaded = False
        self.model: torch.nn.Module | None = None
        self.class_names: list[str] = []
        self.img_size: int = DEFAULT_IMG_SIZE
        self.mean: tuple[float, ...] = DEFAULT_MEAN
        self.std: tuple[float, ...] = DEFAULT_STD
        self.metadata: dict[str, Any] = {
            "model_path": self.model_path,
            "device": str(self.device),
            "loaded": False,
        }
        self._load_checkpoint(self.model_path)
        self._build_transforms()

    @staticmethod
    def _select_device() -> torch.device:
        if torch.backends.mps.is_available():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")

    def _load_torch_checkpoint(self, path: str) -> dict[str, Any]:
        try:
            return torch.load(path, map_location="cpu", weights_only=True)
        except Exception:
            return torch.load(path, map_location="cpu", weights_only=False)

    def _build_legacy_model(self, state_dict: dict[str, Any], num_classes: int) -> tuple[torch.nn.Module, str]:
        candidates = [
            ("resnet50 (legacy)", lambda: models.resnet50(weights=None)),
            ("resnet18 (legacy)", lambda: models.resnet18(weights=None)),
        ]
        last_err: Exception | None = None
        for label, factory in candidates:
            try:
                model = factory()
                in_ftrs = model.fc.in_features
                model.fc = torch.nn.Linear(in_ftrs, num_classes)
                model.load_state_dict(state_dict)
                return model, label
            except Exception as exc:
                last_err = exc
        raise RuntimeError(f"Không thể khớp trọng số legacy với ResNet50/ResNet18: {last_err}")

    def _load_checkpoint(self, model_path: str) -> None:
        if not os.path.exists(model_path):
            print(f"⚠️ Cảnh báo: Không tìm thấy file model '{model_path}'.")
            return
        try:
            ckpt = self._load_torch_checkpoint(model_path)
            class_names = list(ckpt["class_names"])
            state_dict = ckpt["model_state"]
            arch = ckpt.get("arch")
            backend = ckpt.get("backend")

            if backend == "timm" or (arch and "legacy" not in str(arch).lower()):
                model = timm.create_model(str(arch), pretrained=False, num_classes=len(class_names))
                model.load_state_dict(state_dict)
                resolved_arch = str(arch)
            else:
                model, resolved_arch = self._build_legacy_model(state_dict, len(class_names))

            self.img_size = int(ckpt.get("img_size", DEFAULT_IMG_SIZE))
            self.mean = tuple(float(x) for x in ckpt.get("mean", DEFAULT_MEAN))
            self.std = tuple(float(x) for x in ckpt.get("std", DEFAULT_STD))
            self.class_names = class_names
            self.model = model.to(self.device)
            self.model.eval()
            self.loaded = True
            self.metadata = {
                "model_path": model_path,
                "device": str(self.device),
                "loaded": True,
                "arch": resolved_arch,
                "img_size": self.img_size,
                "num_classes": len(class_names),
                "val_acc": ckpt.get("val_acc"),
                "val_macro_f1": ckpt.get("val_macro_f1"),
                "test_acc": ckpt.get("test_acc"),
                "test_macro_f1": ckpt.get("test_macro_f1"),
                "test_tta_acc": ckpt.get("test_tta_acc"),
                "test_tta_macro_f1": ckpt.get("test_tta_macro_f1"),
                "trained_at": ckpt.get("trained_at"),
            }
            print(
                f"✅ Đã load model '{resolved_arch}' ({len(class_names)} lớp) trên {self.device}."
            )
        except Exception as exc:
            self.loaded = False
            self.model = None
            print(f"❌ Lỗi khi load model '{model_path}': {exc}")

    def _build_transforms(self) -> None:
        resize_edge = int(round(self.img_size * 1.14))
        tight_crop = max(16, int(round(self.img_size * 0.95)))
        normalize = transforms.Normalize(self.mean, self.std)

        self.preprocess = transforms.Compose(
            [
                transforms.Resize(resize_edge),
                transforms.CenterCrop(self.img_size),
                transforms.ToTensor(),
                normalize,
            ]
        )
        self.tta_transforms = [
            self.preprocess,
            transforms.Compose(
                [
                    transforms.Resize(resize_edge),
                    transforms.CenterCrop(self.img_size),
                    transforms.RandomHorizontalFlip(p=1.0),
                    transforms.ToTensor(),
                    normalize,
                ]
            ),
            transforms.Compose(
                [
                    transforms.Resize(resize_edge),
                    transforms.CenterCrop(tight_crop),
                    transforms.Resize((self.img_size, self.img_size)),
                    transforms.ToTensor(),
                    normalize,
                ]
            ),
        ]

    @staticmethod
    def _to_rgb_pil(image: Image.Image | np.ndarray | str) -> Image.Image:
        if isinstance(image, np.ndarray):
            arr = image
            if arr.dtype != np.uint8:
                arr = np.clip(arr, 0, 255).astype(np.uint8)
            pil_img = Image.fromarray(arr)
        elif isinstance(image, str):
            with Image.open(image) as opened:
                pil_img = ImageOps.exif_transpose(opened).copy()
        else:
            pil_img = ImageOps.exif_transpose(image)
        return pil_img.convert("RGB")

    def predict_probs(self, image: Image.Image | np.ndarray | str | None, use_tta: bool = False) -> dict[str, float]:
        if not self.loaded or self.model is None or image is None:
            return {}
        rgb = self._to_rgb_pil(image)
        if use_tta:
            batch = torch.stack([tf(rgb) for tf in self.tta_transforms], dim=0).to(self.device)
        else:
            batch = self.preprocess(rgb).unsqueeze(0).to(self.device)

        with torch.no_grad():
            outputs = self.model(batch)
            probs = torch.softmax(outputs.float(), dim=1).mean(dim=0).cpu().tolist()

        return {label: float(prob) for label, prob in zip(self.class_names, probs)}

    def predict_top_k(
        self,
        image: Image.Image | np.ndarray | str | None,
        k: int = 5,
        use_tta: bool = False,
    ) -> list[tuple[str, float]]:
        if not self.loaded or self.model is None or image is None:
            return [("Error: Model not loaded", 0.0)]
        probs = self.predict_probs(image, use_tta=use_tta)
        ranked = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
        return ranked[: max(1, k)]

    def predict(self, image: Image.Image | np.ndarray | str | None, use_tta: bool = False) -> tuple[str, float]:
        """Backward-compatible top-1 prediction returning (label_en, confidence)."""
        if not self.loaded or self.model is None:
            return "Error: Model not loaded", 0.0
        if image is None:
            return "Error: Empty image", 0.0
        top1 = self.predict_top_k(image, k=1, use_tta=use_tta)[0]
        return top1[0], float(top1[1])


__all__ = ["AIModel", "WasteExpert"]
