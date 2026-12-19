"""Two-stage transfer learning trainer for WasteProcessor using timm backbones."""

from __future__ import annotations

import argparse
from collections import Counter
import copy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, f1_score
import timm
from timm.data import Mixup
from timm.loss import SoftTargetCrossEntropy
from timm.utils import ModelEmaV2
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, transforms
from tqdm import tqdm

DEFAULT_MEAN = (0.485, 0.456, 0.406)
DEFAULT_STD = (0.229, 0.224, 0.225)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def create_backbone(arch: str, num_classes: int, pretrained: bool, drop_path_rate: float = 0.2) -> nn.Module:
    try:
        return timm.create_model(
            arch,
            pretrained=pretrained,
            num_classes=num_classes,
            drop_path_rate=drop_path_rate,
        )
    except TypeError:
        return timm.create_model(
            arch,
            pretrained=pretrained,
            num_classes=num_classes,
        )


def resolve_data_config(model: nn.Module, img_size: int) -> tuple[tuple[float, ...], tuple[float, ...]]:
    data_cfg = getattr(model, "pretrained_cfg", None) or getattr(model, "default_cfg", None) or {}
    mean = tuple(float(x) for x in data_cfg.get("mean", DEFAULT_MEAN))
    std = tuple(float(x) for x in data_cfg.get("std", DEFAULT_STD))
    return mean, std


def get_classifier_param_ids(model: nn.Module) -> set[int]:
    classifier = model.get_classifier()
    if isinstance(classifier, nn.Module):
        return {id(p) for p in classifier.parameters()}
    if isinstance(classifier, nn.Parameter):
        return {id(classifier)}
    # Fallback by parameter name
    return {
        id(p)
        for name, p in model.named_parameters()
        if any(tok in name for tok in ("head", "fc", "classifier"))
    }


def set_backbone_trainable(model: nn.Module, trainable: bool) -> None:
    cls_ids = get_classifier_param_ids(model)
    for param in model.parameters():
        if id(param) in cls_ids:
            param.requires_grad = True
        else:
            param.requires_grad = trainable


def build_stage2_optimizer(
    model: nn.Module,
    lr: float,
    backbone_lr_mult: float,
    weight_decay: float,
) -> optim.Optimizer:
    cls_ids = get_classifier_param_ids(model)
    backbone_params = [p for p in model.parameters() if p.requires_grad and id(p) not in cls_ids]
    head_params = [p for p in model.parameters() if p.requires_grad and id(p) in cls_ids]
    param_groups = []
    if backbone_params:
        param_groups.append({"params": backbone_params, "lr": lr * backbone_lr_mult})
    if head_params:
        param_groups.append({"params": head_params, "lr": lr})
    return optim.AdamW(param_groups, weight_decay=weight_decay)


def build_transforms(
    img_size: int,
    mean: tuple[float, ...],
    std: tuple[float, ...],
) -> tuple[transforms.Compose, transforms.Compose]:
    train_tf = transforms.Compose(
        [
            transforms.RandomResizedCrop(img_size, scale=(0.7, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.TrivialAugmentWide(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
            transforms.RandomErasing(p=0.2),
        ]
    )
    resize_edge = int(round(img_size * 1.14))
    eval_tf = transforms.Compose(
        [
            transforms.Resize(resize_edge),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )
    return train_tf, eval_tf


def build_weighted_sampler(targets: list[int], power: float = 0.35) -> WeightedRandomSampler:
    counts = Counter(targets)
    class_weights = {cls_idx: (1.0 / max(1, cnt)) ** power for cls_idx, cnt in counts.items()}
    sample_weights = [class_weights[t] for t in targets]
    return WeightedRandomSampler(
        weights=torch.DoubleTensor(sample_weights),
        num_samples=len(sample_weights),
        replacement=True,
    )


def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    criterion: nn.Module,
    use_amp: bool = False,
) -> tuple[float, float, float, list[int], list[int]]:
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_preds: list[int] = []
    all_targets: list[int] = []

    with torch.no_grad():
        for inputs, labels in loader:
            inputs = inputs.to(device, non_blocking=device.type == "cuda")
            labels = labels.to(device, non_blocking=device.type == "cuda")
            with torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                outputs = model(inputs)
                loss = criterion(outputs, labels)
            preds = outputs.argmax(dim=1)
            batch_size = inputs.size(0)
            total_loss += loss.item() * batch_size
            total_samples += batch_size
            all_preds.extend(preds.cpu().tolist())
            all_targets.extend(labels.cpu().tolist())

    avg_loss = total_loss / max(1, total_samples)
    acc = sum(int(p == t) for p, t in zip(all_preds, all_targets)) / max(1, total_samples)
    macro_f1 = float(f1_score(all_targets, all_preds, average="macro", zero_division=0)) if all_targets else 0.0
    return avg_loss, float(acc), macro_f1, all_preds, all_targets


def evaluate_model_tta(
    model: nn.Module,
    dataset: datasets.ImageFolder,
    img_size: int,
    mean: tuple[float, ...],
    std: tuple[float, ...],
    device: torch.device,
    batch_size: int,
    num_workers: int,
    use_amp: bool = False,
) -> tuple[float, float, list[int], list[int]]:
    """3-view Test-Time Augmentation: standard center crop, horizontal flip, 88% tight crop."""
    resize_edge = int(round(img_size * 1.14))
    tight_crop = max(16, int(round(img_size * 0.88)))
    view_transforms = [
        transforms.Compose(
            [
                transforms.Resize(resize_edge),
                transforms.CenterCrop(img_size),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ]
        ),
        transforms.Compose(
            [
                transforms.Resize(resize_edge),
                transforms.CenterCrop(img_size),
                transforms.RandomHorizontalFlip(p=1.0),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ]
        ),
        transforms.Compose(
            [
                transforms.Resize(resize_edge),
                transforms.CenterCrop(tight_crop),
                transforms.Resize((img_size, img_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ]
        ),
    ]

    model.eval()
    total_probs: list[np.ndarray] | None = None
    all_targets: list[int] = []

    with torch.no_grad():
        for view_idx, tf in enumerate(view_transforms):
            view_ds = copy.copy(dataset)
            view_ds.transform = tf
            loader = DataLoader(
                view_ds,
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers,
                pin_memory=device.type == "cuda",
            )
            probs_chunks: list[np.ndarray] = []
            targets_chunks: list[int] = []
            for inputs, labels in loader:
                inputs = inputs.to(device, non_blocking=device.type == "cuda")
                with torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                    outputs = model(inputs)
                probs = torch.softmax(outputs.float(), dim=1).cpu().numpy()
                probs_chunks.append(probs)
                if view_idx == 0:
                    targets_chunks.extend(labels.cpu().tolist())
            stacked = np.concatenate(probs_chunks, axis=0) if probs_chunks else np.empty((0, len(dataset.classes)))
            if total_probs is None:
                total_probs = [stacked]
                all_targets = targets_chunks
            else:
                total_probs.append(stacked)

    avg_probs = np.mean(total_probs, axis=0) if total_probs else np.empty((0, len(dataset.classes)))
    all_preds = avg_probs.argmax(axis=1).tolist() if len(avg_probs) else []
    acc = sum(int(p == t) for p, t in zip(all_preds, all_targets)) / max(1, len(all_targets))
    macro_f1 = float(f1_score(all_targets, all_preds, average="macro", zero_division=0)) if all_targets else 0.0
    return float(acc), macro_f1, all_preds, all_targets


def plot_training_curves(history: list[dict], out_path: Path) -> None:
    epochs = [row["epoch"] for row in history]
    train_loss = [row["train_loss"] for row in history]
    val_loss = [row["val_loss"] for row in history]
    val_acc = [row["val_acc"] for row in history]
    val_f1 = [row["val_macro_f1"] for row in history]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(epochs, train_loss, marker="o", label="Train Loss")
    axes[0].plot(epochs, val_loss, marker="s", label="Val Loss")
    axes[0].set_title("Loss theo Epoch")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, val_acc, marker="o", label="Val Accuracy")
    axes[1].plot(epochs, val_f1, marker="s", label="Val Macro F1")
    axes[1].set_title("Accuracy & Macro F1 theo Epoch")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].set_ylim(0, 1.05)
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_confusion_matrix(cm: np.ndarray, class_names: list[str], out_path: Path) -> None:
    n = len(class_names)
    fig_size = max(7, int(n * 0.72))
    fig, ax = plt.subplots(figsize=(fig_size, fig_size * 0.88))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Greens)
    ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set(
        xticks=np.arange(n),
        yticks=np.arange(n),
        xticklabels=class_names,
        yticklabels=class_names,
        ylabel="Nhãn thực tế",
        xlabel="Nhãn dự đoán",
        title="Ma trận nhầm lẫn (Test set)",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    thresh = cm.max() / 2.0 if cm.size and cm.max() > 0 else 0.5
    for i in range(n):
        for j in range(n):
            val = int(cm[i, j])
            ax.text(
                j,
                i,
                str(val),
                ha="center",
                va="center",
                color="white" if val > thresh else "black",
                fontsize=8,
            )

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Huấn luyện mô hình phân loại rác WasteProcessor (timm).")
    parser.add_argument("--data-dir", type=str, default="./dataset")
    parser.add_argument("--save-path", type=str, default="waste_classifier.pth")
    parser.add_argument("--output-dir", type=str, default="./outputs")
    parser.add_argument("--arch", type=str, default="convnext_small.fb_in22k_ft_in1k")
    parser.add_argument("--no-pretrained", action="store_true", help="Không tải trọng số pretrained.")
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--epochs", type=int, default=14)
    parser.add_argument("--warmup-epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--warmup-lr", type=float, default=1e-3)
    parser.add_argument("--backbone-lr-mult", type=float, default=0.25)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--mixup", type=float, default=0.2)
    parser.add_argument("--cutmix", type=float, default=0.5)
    parser.add_argument("--no-mixup", action="store_true")
    parser.add_argument("--no-ema", action="store_true")
    parser.add_argument("--num-workers", type=int, default=min(4, os.cpu_count() or 2))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", type=str, default="")
    parser.add_argument(
        "--init-weights",
        type=str,
        default="",
        help="Khởi tạo trọng số từ checkpoint đã train trước (warm-start fine-tune).",
    )
    return parser.parse_args(argv)


def train_model(args: argparse.Namespace) -> dict:
    set_seed(args.seed)
    device = select_device()
    use_amp = device.type == "cuda"

    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    save_path = Path(args.save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    train_dir = data_dir / "train"
    val_dir = data_dir / "val"
    test_dir = data_dir / "test"

    if not train_dir.exists():
        raise FileNotFoundError(f"Không tìm thấy thư mục train: {train_dir}")
    if not val_dir.exists():
        if test_dir.exists():
            print("⚠️ Không thấy thư mục 'val/', tạm dùng 'test/' làm tập validation.")
            val_dir = test_dir
        else:
            raise FileNotFoundError(f"Không tìm thấy thư mục val hoặc test trong {data_dir}")
    if not test_dir.exists():
        test_dir = val_dir

    print(f"🖥️ Thiết bị: {device} | AMP CUDA: {use_amp} | Arch: {args.arch}")

    # Create model first to resolve architecture-specific normalization stats
    temp_train_ds = datasets.ImageFolder(str(train_dir))
    class_names = list(temp_train_ds.classes)
    num_classes = len(class_names)

    model = create_backbone(
        arch=args.arch,
        num_classes=num_classes,
        pretrained=not args.no_pretrained and not (args.init_weights and Path(args.init_weights).exists()),
        drop_path_rate=0.2,
    )
    mean, std = resolve_data_config(model, args.img_size)

    if args.init_weights and Path(args.init_weights).exists() and not (args.resume and Path(args.resume).exists()):
        print(f"🔁 Warm-start trọng số từ {args.init_weights}...")
        iw_ckpt = torch.load(args.init_weights, map_location="cpu", weights_only=False)
        iw_state = iw_ckpt.get("model_state", iw_ckpt)
        iw_classes = list(iw_ckpt.get("class_names", [])) if isinstance(iw_ckpt, dict) else []
        if iw_classes and iw_classes == class_names:
            model.load_state_dict(iw_state, strict=True)
            print("   ✅ Khớp toàn bộ trọng số (bao gồm head phân loại).")
        else:
            model_dict = model.state_dict()
            matched = {k: v for k, v in iw_state.items() if k in model_dict and model_dict[k].shape == v.shape}
            model_dict.update(matched)
            model.load_state_dict(model_dict)
            print(f"   ✅ Đã nạp {len(matched)}/{len(model_dict)} tensor tương thích.")
        if isinstance(iw_ckpt, dict):
            mean = tuple(float(x) for x in iw_ckpt.get("mean", mean))
            std = tuple(float(x) for x in iw_ckpt.get("std", std))

    model = model.to(device)

    train_tf, eval_tf = build_transforms(args.img_size, mean, std)
    train_ds = datasets.ImageFolder(str(train_dir), transform=train_tf)
    val_ds = datasets.ImageFolder(str(val_dir), transform=eval_tf)
    test_ds = datasets.ImageFolder(str(test_dir), transform=eval_tf)

    print(
        f"📂 Dataset: {len(train_ds)} train | {len(val_ds)} val | {len(test_ds)} test | {num_classes} lớp"
    )
    print(f"🏷️ Labels: {class_names}")

    # Safely decide whether MixUp/CutMix can run
    mixup_requested = (not args.no_mixup) and (args.mixup > 0 or args.cutmix > 0)
    use_mixup = mixup_requested and (args.batch_size % 2 == 0) and (len(train_ds) >= args.batch_size) and (num_classes > 1)
    if mixup_requested and not use_mixup:
        print("ℹ️ Tự động tắt MixUp/CutMix do batch size lẻ hoặc dataset quá nhỏ.")

    sampler = build_weighted_sampler(train_ds.targets, power=0.35)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        drop_last=use_mixup,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    eval_criterion = nn.CrossEntropyLoss()
    train_ce_criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    mixup_fn = (
        Mixup(
            mixup_alpha=args.mixup,
            cutmix_alpha=args.cutmix,
            prob=0.5,
            switch_prob=0.5,
            label_smoothing=args.label_smoothing,
            num_classes=num_classes,
        )
        if use_mixup
        else None
    )
    mixup_criterion = SoftTargetCrossEntropy() if use_mixup else None

    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start_epoch = 0
    best_val_f1 = -1.0
    best_val_acc = -1.0
    best_model_wts = copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})
    history: list[dict] = []

    optimizer: optim.Optimizer | None = None
    scheduler: optim.lr_scheduler.LRScheduler | None = None
    model_ema: ModelEmaV2 | None = None
    current_stage = 0

    # Resume support
    if args.resume and Path(args.resume).exists():
        print(f"♻️ Đang tiếp tục huấn luyện từ {args.resume}...")
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        model = model.to(device)
        start_epoch = int(ckpt["epoch"]) + 1
        best_val_f1 = float(ckpt.get("best_val_f1", -1.0))
        best_val_acc = float(ckpt.get("best_val_acc", -1.0))
        history = list(ckpt.get("history", []))
        if "best_model_state" in ckpt:
            best_model_wts = ckpt["best_model_state"]
        else:
            best_model_wts = copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})
        saved_stage = 1 if start_epoch < args.warmup_epochs else 2
        current_stage = saved_stage
        if saved_stage == 1:
            set_backbone_trainable(model, False)
            optimizer = optim.AdamW(
                [p for p in model.parameters() if p.requires_grad],
                lr=args.warmup_lr,
                weight_decay=args.weight_decay,
            )
        else:
            set_backbone_trainable(model, True)
            optimizer = build_stage2_optimizer(
                model,
                lr=args.lr,
                backbone_lr_mult=args.backbone_lr_mult,
                weight_decay=args.weight_decay,
            )
            scheduler = optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=max(1, args.epochs - args.warmup_epochs),
                eta_min=1e-6,
            )
            if not args.no_ema:
                model_ema = ModelEmaV2(model, decay=0.999, device=device)
        if ckpt.get("optimizer_state") is not None:
            try:
                optimizer.load_state_dict(ckpt["optimizer_state"])
            except Exception as exc:
                print(f"⚠️ Không nạp lại được optimizer_state ({exc}), khởi tạo mới.")
        if scheduler is not None and ckpt.get("scheduler_state") is not None:
            try:
                scheduler.load_state_dict(ckpt["scheduler_state"])
            except Exception as exc:
                print(f"⚠️ Không nạp lại được scheduler_state ({exc}), khởi tạo mới.")

    t0 = time.time()
    print("\n🔥 BẮT ĐẦU HUẤN LUYỆN...")

    for epoch in range(start_epoch, args.epochs):
        target_stage = 1 if epoch < args.warmup_epochs else 2
        if target_stage != current_stage:
            current_stage = target_stage
            if current_stage == 1:
                print("🧊 Stage 1 (Warmup): đóng băng backbone, chỉ train lớp phân loại.")
                set_backbone_trainable(model, False)
                optimizer = optim.AdamW(
                    [p for p in model.parameters() if p.requires_grad],
                    lr=args.warmup_lr,
                    weight_decay=args.weight_decay,
                )
                scheduler = None
                model_ema = None
            else:
                print("🚀 Stage 2 (Fine-tune): mở khóa toàn bộ mạng + differential LR + CosineAnnealing.")
                set_backbone_trainable(model, True)
                optimizer = build_stage2_optimizer(
                    model,
                    lr=args.lr,
                    backbone_lr_mult=args.backbone_lr_mult,
                    weight_decay=args.weight_decay,
                )
                scheduler = optim.lr_scheduler.CosineAnnealingLR(
                    optimizer,
                    T_max=max(1, args.epochs - args.warmup_epochs),
                    eta_min=1e-6,
                )
                if not args.no_ema:
                    model_ema = ModelEmaV2(model, decay=0.999, device=device)

        assert optimizer is not None
        model.train()
        running_loss = 0.0
        seen = 0

        pbar = tqdm(
            train_loader,
            desc=f"Epoch {epoch + 1}/{args.epochs} [S{current_stage}]",
            unit="batch",
            leave=False,
        )
        for inputs, labels in pbar:
            inputs = inputs.to(device, non_blocking=device.type == "cuda")
            labels = labels.to(device, non_blocking=device.type == "cuda")

            active_mixup = (current_stage == 2) and (mixup_fn is not None) and (inputs.size(0) % 2 == 0)
            if active_mixup:
                inputs, soft_targets = mixup_fn(inputs, labels)
            else:
                soft_targets = None

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                outputs = model(inputs)
                if active_mixup and mixup_criterion is not None and soft_targets is not None:
                    loss = mixup_criterion(outputs, soft_targets)
                else:
                    loss = train_ce_criterion(outputs, labels)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            if model_ema is not None:
                model_ema.update(model)

            bs = inputs.size(0)
            running_loss += float(loss.item()) * bs
            seen += bs
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        if scheduler is not None:
            scheduler.step()

        train_loss = running_loss / max(1, seen)
        val_loss, val_acc, val_f1, _, _ = evaluate_model(model, val_loader, device, eval_criterion, use_amp=use_amp)
        eval_source = "live"
        chosen_state = model.state_dict()

        if model_ema is not None:
            ema_loss, ema_acc, ema_f1, _, _ = evaluate_model(
                model_ema.module, val_loader, device, eval_criterion, use_amp=use_amp
            )
            if (ema_f1, ema_acc) >= (val_f1, val_acc):
                val_loss, val_acc, val_f1 = ema_loss, ema_acc, ema_f1
                eval_source = "ema"
                chosen_state = model_ema.module.state_dict()

        lr_now = float(optimizer.param_groups[-1]["lr"])
        row = {
            "epoch": epoch + 1,
            "stage": current_stage,
            "eval_source": eval_source,
            "lr": lr_now,
            "train_loss": round(train_loss, 5),
            "val_loss": round(val_loss, 5),
            "val_acc": round(val_acc, 5),
            "val_macro_f1": round(val_f1, 5),
        }
        history.append(row)
        print(
            f"Epoch {epoch + 1}/{args.epochs} [S{current_stage}|{eval_source}] "
            f"| train_loss={train_loss:.4f} | val_loss={val_loss:.4f} "
            f"| val_acc={val_acc:.4f} | val_f1={val_f1:.4f} | lr={lr_now:.2e}"
        )

        if (val_f1, val_acc) > (best_val_f1, best_val_acc):
            best_val_f1 = val_f1
            best_val_acc = val_acc
            best_model_wts = copy.deepcopy({k: v.cpu() for k, v in chosen_state.items()})
            # Save best inference checkpoint immediately so progress is never lost
            torch.save(
                {
                    "model_state": best_model_wts,
                    "class_names": class_names,
                    "arch": str(args.arch),
                    "backend": "timm",
                    "img_size": int(args.img_size),
                    "mean": list(mean),
                    "std": list(std),
                    "val_acc": float(max(0.0, best_val_acc)),
                    "val_macro_f1": float(max(0.0, best_val_f1)),
                    "trained_at": datetime.now(timezone.utc).isoformat(),
                },
                save_path,
            )
            print(f"   🌟 Kỷ lục mới! Val Macro F1={best_val_f1:.4f} | Val Acc={best_val_acc:.4f} (đã lưu {save_path})")

        # Write live progress.json every epoch
        progress_payload = {
            "status": "running",
            "arch": str(args.arch),
            "img_size": int(args.img_size),
            "epoch": epoch + 1,
            "total_epochs": int(args.epochs),
            "stage": current_stage,
            "eval_source": eval_source,
            "train_loss": round(train_loss, 5),
            "val_acc": round(val_acc, 5),
            "val_macro_f1": round(val_f1, 5),
            "best_val_acc": round(max(0.0, best_val_acc), 5),
            "best_val_macro_f1": round(max(0.0, best_val_f1), 5),
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        (output_dir / "progress.json").write_text(
            json.dumps(progress_payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        # Save resumable checkpoint every epoch
        torch.save(
            {
                "epoch": epoch,
                "model_state": {k: v.cpu() for k, v in model.state_dict().items()},
                "best_model_state": best_model_wts,
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
                "best_val_f1": best_val_f1,
                "best_val_acc": best_val_acc,
                "history": history,
                "class_names": class_names,
                "arch": args.arch,
                "img_size": args.img_size,
            },
            output_dir / "checkpoint_last.pth",
        )

    # Final evaluation on test set using best weights
    model.load_state_dict(best_model_wts)
    model = model.to(device)
    test_loss, test_acc, test_f1, test_preds, test_targets = evaluate_model(
        model, test_loader, device, eval_criterion, use_amp=use_amp
    )
    test_tta_acc, test_tta_f1, tta_preds, tta_targets = evaluate_model_tta(
        model=model,
        dataset=test_ds,
        img_size=args.img_size,
        mean=mean,
        std=std,
        device=device,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        use_amp=use_amp,
    )

    report = classification_report(
        tta_targets,
        tta_preds,
        labels=list(range(num_classes)),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(tta_targets, tta_preds, labels=list(range(num_classes)))

    trained_at = datetime.now(timezone.utc).isoformat()
    elapsed_sec = round(time.time() - t0, 2)

    # Save inference-ready self-describing checkpoint (pure Python primitives + tensors)
    torch.save(
        {
            "model_state": {k: v.cpu() for k, v in model.state_dict().items()},
            "class_names": class_names,
            "arch": str(args.arch),
            "backend": "timm",
            "img_size": int(args.img_size),
            "mean": list(mean),
            "std": list(std),
            "val_acc": float(max(0.0, best_val_acc)),
            "val_macro_f1": float(max(0.0, best_val_f1)),
            "test_acc": float(test_acc),
            "test_macro_f1": float(test_f1),
            "test_tta_acc": float(test_tta_acc),
            "test_tta_macro_f1": float(test_tta_f1),
            "trained_at": trained_at,
        },
        save_path,
    )

    metrics = {
        "arch": args.arch,
        "img_size": args.img_size,
        "num_classes": num_classes,
        "class_names": class_names,
        "epochs_completed": len(history),
        "elapsed_seconds": elapsed_sec,
        "best_val_acc": float(max(0.0, best_val_acc)),
        "best_val_macro_f1": float(max(0.0, best_val_f1)),
        "test_loss": float(test_loss),
        "test_acc": float(test_acc),
        "test_macro_f1": float(test_f1),
        "test_tta_acc": float(test_tta_acc),
        "test_tta_macro_f1": float(test_tta_f1),
        "trained_at": trained_at,
        "history": history,
        "classification_report_tta": report,
    }
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    (output_dir / "progress.json").write_text(
        json.dumps(
            {
                "status": "done",
                "arch": str(args.arch),
                "img_size": int(args.img_size),
                "epoch": len(history),
                "total_epochs": int(args.epochs),
                "best_val_acc": float(max(0.0, best_val_acc)),
                "best_val_macro_f1": float(max(0.0, best_val_f1)),
                "test_acc": float(test_acc),
                "test_macro_f1": float(test_f1),
                "test_tta_acc": float(test_tta_acc),
                "test_tta_macro_f1": float(test_tta_f1),
                "elapsed_seconds": elapsed_sec,
                "updated_at": trained_at,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    if history:
        plot_training_curves(history, output_dir / "training_curves.png")
    plot_confusion_matrix(cm, class_names, output_dir / "confusion_matrix.png")

    print("\n🏆 HOÀN TẤT HUẤN LUYỆN!")
    print(f"   • Thời gian: {elapsed_sec:.1f}s")
    print(f"   • Best Val Acc: {best_val_acc:.4f} | Best Val Macro F1: {best_val_f1:.4f}")
    print(f"   • Test Acc: {test_acc:.4f} | Test Macro F1: {test_f1:.4f}")
    print(f"   • Test TTA(3x) Acc: {test_tta_acc:.4f} | Test TTA Macro F1: {test_tta_f1:.4f}")
    print(f"   • Model đã lưu tại: {save_path}")
    print(f"   • Báo cáo & biểu đồ tại: {output_dir}")
    return metrics


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    train_model(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
