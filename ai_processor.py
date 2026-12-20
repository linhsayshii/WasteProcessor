"""Inference engine for WasteProcessor supporting single timm, FP16, ensemble, and legacy checkpoints."""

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


def _upcast_state_dict(state_dict: dict[str, Any]) -> dict[str, Any]:
    """Safely upcast FP16/BF16 floating tensors to FP32 for CPU/MPS/CUDA inference compatibility."""
    return {
        k: v.float() if torch.is_tensor(v) and v.is_floating_point() and v.dtype != torch.float32 else v
        for k, v in state_dict.items()
    }


def _build_eval_transforms(
    img_size: int,
    mean: tuple[float, ...],
    std: tuple[float, ...],
) -> tuple[transforms.Compose, list[transforms.Compose]]:
    resize_edge = int(round(img_size * 1.14))
    tight_crop = max(16, int(round(img_size * 0.95)))
    normalize = transforms.Normalize(mean, std)

    preprocess = transforms.Compose(
        [
            transforms.Resize(resize_edge),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),
            normalize,
        ]
    )
    tta_transforms = [
        preprocess,
        transforms.Compose(
            [
                transforms.Resize(resize_edge),
                transforms.CenterCrop(img_size),
                transforms.RandomHorizontalFlip(p=1.0),
                transforms.ToTensor(),
                normalize,
            ]
        ),
        transforms.Compose(
            [
                transforms.Resize(resize_edge),
                transforms.CenterCrop(tight_crop),
                transforms.Resize((img_size, img_size)),
                transforms.ToTensor(),
                normalize,
            ]
        ),
    ]
    return preprocess, tta_transforms


class AIModel:
    """Loads a trained waste classifier checkpoint (single, FP16, ensemble, or legacy) and runs inference."""

    def __init__(self, model_path: str | None = None) -> None:
        self.model_path = model_path or os.environ.get("WASTE_MODEL_PATH", "waste_classifier.pth")
        self.device = self._select_device()
        self.loaded = False
        self.model: torch.nn.Module | None = None
        self.ensemble_members: list[dict[str, Any]] = []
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
            backend = ckpt.get("backend")

            if backend == "timm_ensemble":
                raw_members = list(ckpt["members"])
                loaded_members: list[dict[str, Any]] = []
                total_w = 0.0
                for mem in raw_members:
                    m_arch = str(mem["arch"])
                    m_size = int(mem.get("img_size", DEFAULT_IMG_SIZE))
                    m_mean = tuple(float(x) for x in mem.get("mean", DEFAULT_MEAN))
                    m_std = tuple(float(x) for x in mem.get("std", DEFAULT_STD))
                    m_weight = float(mem.get("weight", 1.0))
                    m_model = timm.create_model(m_arch, pretrained=False, num_classes=len(class_names))
                    m_model.load_state_dict(_upcast_state_dict(mem["model_state"]), strict=True)
                    m_model = m_model.to(self.device)
                    m_model.eval()
                    preprocess, tta_tfs = _build_eval_transforms(m_size, m_mean, m_std)
                    loaded_members.append(
                        {
                            "arch": m_arch,
                            "img_size": m_size,
                            "mean": m_mean,
                            "std": m_std,
                            "weight": m_weight,
                            "model": m_model,
                            "preprocess": preprocess,
                            "tta_transforms": tta_tfs,
                        }
                    )
                    total_w += m_weight
                for mem in loaded_members:
                    mem["weight"] = mem["weight"] / (total_w or 1.0)

                primary = loaded_members[0]
                self.ensemble_members = loaded_members
                self.model = primary["model"]
                self.img_size = primary["img_size"]
                self.mean = primary["mean"]
                self.std = primary["std"]
                resolved_arch = str(
                    ckpt.get("arch", "ensemble(" + " + ".join(m["arch"] for m in loaded_members) + ")")
                )
            else:
                state_dict = _upcast_state_dict(ckpt["model_state"])
                arch = ckpt.get("arch")
                if backend == "timm" or (arch and "legacy" not in str(arch).lower()):
                    model = timm.create_model(str(arch), pretrained=False, num_classes=len(class_names))
                    model.load_state_dict(state_dict)
                    resolved_arch = str(arch)
                else:
                    model, resolved_arch = self._build_legacy_model(state_dict, len(class_names))

                self.ensemble_members = []
                self.img_size = int(ckpt.get("img_size", DEFAULT_IMG_SIZE))
                self.mean = tuple(float(x) for x in ckpt.get("mean", DEFAULT_MEAN))
                self.std = tuple(float(x) for x in ckpt.get("std", DEFAULT_STD))
                self.model = model.to(self.device)
                self.model.eval()

            self.class_names = class_names
            self.loaded = True
            self.metadata = {
                "model_path": model_path,
                "device": str(self.device),
                "loaded": True,
                "arch": resolved_arch,
                "img_size": self.img_size,
                "num_classes": len(class_names),
                "is_ensemble": bool(self.ensemble_members),
                "num_members": len(self.ensemble_members) if self.ensemble_members else 1,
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
            self.ensemble_members = []
            print(f"❌ Lỗi khi load model '{model_path}': {exc}")

    def _build_transforms(self) -> None:
        self.preprocess, self.tta_transforms = _build_eval_transforms(self.img_size, self.mean, self.std)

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

        if self.ensemble_members:
            if use_tta:
                blended: torch.Tensor | None = None
                with torch.no_grad():
                    for mem in self.ensemble_members:
                        tfs = mem["tta_transforms"][:2]  # Clean 2-view flip TTA per member
                        batch = torch.stack([tf(rgb) for tf in tfs], dim=0).to(self.device)
                        outputs = mem["model"](batch)
                        mem_probs = torch.softmax(outputs.float(), dim=1).mean(dim=0)
                        weighted = mem_probs * float(mem["weight"])
                        blended = weighted if blended is None else blended + weighted
                probs = blended.cpu().tolist() if blended is not None else []
            else:
                # Fast real-time mode (webcam): run primary member single-view
                primary = self.ensemble_members[0]
                batch = primary["preprocess"](rgb).unsqueeze(0).to(self.device)
                with torch.no_grad():
                    outputs = primary["model"](batch)
                    probs = torch.softmax(outputs.float(), dim=1).mean(dim=0).cpu().tolist()
        else:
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
