"""Round 4: Train Swin-Small on 7-dataset pool & build validation-tuned ConvNeXt + Swin ensemble."""

from __future__ import annotations

from collections import Counter
import copy
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import shutil
import time

import numpy as np
from sklearn.metrics import classification_report, f1_score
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

SEED = 404
SWIN_ARCH = "swin_small_patch4_window7_224.ms_in22k_ft_in1k"
SWIN_IMG_SIZE = 224
CONVNEXT_ARCH = "convnext_small.fb_in22k_ft_in1k"
CONVNEXT_IMG_SIZE = 288
BATCH_SIZE = 32
EPOCHS = 8  # Ep1 warmup, Ep2-6 full fine-tune (MixUp/CutMix), Ep7-8 clean cooldown

DATA_DIR = Path("/content/dataset_r2")
R3_MODEL = Path("/content/waste_classifier_r3.pth")
R4_MODEL = Path("/content/waste_classifier_r4_swin.pth")
ENS_FP16_MODEL = Path("/content/waste_classifier_ensemble_fp16.pth")
BEST_MODEL = Path("/content/waste_classifier.pth")
PROGRESS_JSON = Path("/content/r4_progress.json")
BENCH_JSON = Path("/content/r4_ensemble_benchmark.json")

HARD_CLASS_BOOST = {
    "general trash": 1.5,
    "plastic waste": 1.35,
    "light bulbs": 1.25,
    "paper waste": 1.25,
    "cardboard waste": 1.25,
}


def write_json(path: Path, payload: dict) -> None:
    payload["updated_at"] = datetime.now(timezone.utc).isoformat()
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def eval_2view_probs(
    ckpt_path: Path,
    split_dir: Path,
    device: torch.device,
    use_amp: bool,
) -> tuple[np.ndarray, list[int], dict]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    class_names = list(ckpt["class_names"])
    arch = str(ckpt["arch"])
    img_size = int(ckpt.get("img_size", 224))
    mean = tuple(float(x) for x in ckpt.get("mean", (0.485, 0.456, 0.406)))
    std = tuple(float(x) for x in ckpt.get("std", (0.229, 0.224, 0.225)))

    model = timm.create_model(arch, pretrained=False, num_classes=len(class_names))
    state = {
        k: v.float() if torch.is_tensor(v) and v.is_floating_point() else v
        for k, v in ckpt["model_state"].items()
    }
    model.load_state_dict(state, strict=True)
    model = model.to(device).eval()

    resize_e = int(round(img_size * 1.14))
    tf_orig = transforms.Compose(
        [transforms.Resize(resize_e), transforms.CenterCrop(img_size), transforms.ToTensor(), transforms.Normalize(mean, std)]
    )
    tf_flip = transforms.Compose(
        [transforms.Resize(resize_e), transforms.CenterCrop(img_size), transforms.RandomHorizontalFlip(1.0), transforms.ToTensor(), transforms.Normalize(mean, std)]
    )
    ds = datasets.ImageFolder(str(split_dir), transform=tf_orig)
    bs = 32 if img_size <= 224 else 24

    def _run(tf):
        vds = copy.copy(ds)
        vds.transform = tf
        loader = DataLoader(vds, batch_size=bs, shuffle=False, num_workers=2, pin_memory=use_amp)
        chunks, tgts = [], []
        with torch.no_grad():
            for x, y in loader:
                x = x.to(device, non_blocking=use_amp)
                with torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                    out = model(x)
                chunks.append(torch.softmax(out.float(), dim=1).cpu().numpy())
                tgts.extend(y.tolist())
        return np.concatenate(chunks, axis=0), tgts

    p0, targets = _run(tf_orig)
    p1, _ = _run(tf_flip)
    return 0.5 * (p0 + p1), targets, ckpt


def score_probs(probs: np.ndarray, targets: list[int], class_names: list[str] | None = None) -> dict:
    preds = probs.argmax(axis=1).tolist()
    acc = sum(int(a == b) for a, b in zip(preds, targets)) / max(1, len(targets))
    f1 = float(f1_score(targets, preds, average="macro", zero_division=0))
    out: dict = {"acc": round(float(acc), 5), "macro_f1": round(float(f1), 5)}
    if class_names:
        rep = classification_report(targets, preds, target_names=class_names, output_dict=True, zero_division=0)
        out["per_class_f1"] = {c: round(float(rep[c]["f1-score"]), 4) for c in class_names if c in rep}
    return out


def main() -> None:
    t0 = time.time()
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    train_dir = DATA_DIR / "train"
    val_dir = DATA_DIR / "val"
    test_dir = DATA_DIR / "test"

    write_json(PROGRESS_JSON, {"status": "initializing", "arch": SWIN_ARCH, "device": str(device)})

    raw_train = datasets.ImageFolder(str(train_dir))
    class_names = list(raw_train.classes)
    num_classes = len(class_names)

    model = timm.create_model(SWIN_ARCH, pretrained=True, num_classes=num_classes, drop_path_rate=0.2)
    cfg = getattr(model, "pretrained_cfg", None) or getattr(model, "default_cfg", None) or {}
    mean = tuple(float(x) for x in cfg.get("mean", (0.485, 0.456, 0.406)))
    std = tuple(float(x) for x in cfg.get("std", (0.229, 0.224, 0.225)))
    model = model.to(device)

    resize_e = int(round(SWIN_IMG_SIZE * 1.14))
    tf_main = transforms.Compose(
        [
            transforms.RandomResizedCrop(SWIN_IMG_SIZE, scale=(0.7, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.TrivialAugmentWide(),
            transforms.ColorJitter(0.2, 0.2, 0.2, 0.05),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
            transforms.RandomErasing(p=0.2),
        ]
    )
    tf_cool = transforms.Compose(
        [
            transforms.RandomResizedCrop(SWIN_IMG_SIZE, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(0.12, 0.12, 0.12, 0.02),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )
    tf_eval = transforms.Compose(
        [transforms.Resize(resize_e), transforms.CenterCrop(SWIN_IMG_SIZE), transforms.ToTensor(), transforms.Normalize(mean, std)]
    )

    val_ds = datasets.ImageFolder(str(val_dir), transform=tf_eval)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=use_amp)

    mixup_fn = Mixup(mixup_alpha=0.2, cutmix_alpha=0.5, prob=0.5, switch_prob=0.5, label_smoothing=0.1, num_classes=num_classes)
    mixup_crit = SoftTargetCrossEntropy()
    ce_warmup = nn.CrossEntropyLoss(label_smoothing=0.1)
    ce_cool = nn.CrossEntropyLoss(label_smoothing=0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    cls_ids = {id(p) for p in model.get_classifier().parameters()}

    def _make_loader(tf, boost_hard: bool, drop_last: bool) -> DataLoader:
        ds = datasets.ImageFolder(str(train_dir), transform=tf)
        cnts = Counter(ds.targets)
        cw = {}
        for k, v in cnts.items():
            mult = HARD_CLASS_BOOST.get(class_names[k], 1.0) if boost_hard else 1.0
            cw[k] = ((1.0 / max(1, v)) ** 0.35) * mult
        sampler = WeightedRandomSampler(torch.DoubleTensor([cw[t] for t in ds.targets]), len(ds), replacement=True)
        return DataLoader(ds, batch_size=BATCH_SIZE, sampler=sampler, num_workers=2, pin_memory=use_amp, drop_last=drop_last)

    def _eval_val(m: nn.Module) -> tuple[float, float]:
        m.eval()
        preds, tgts = [], []
        with torch.no_grad():
            for x, y in val_loader:
                x = x.to(device, non_blocking=use_amp)
                with torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                    out = m(x)
                preds.extend(out.argmax(1).cpu().tolist())
                tgts.extend(y.tolist())
        acc = sum(int(a == b) for a, b in zip(preds, tgts)) / max(1, len(tgts))
        f1 = float(f1_score(tgts, preds, average="macro", zero_division=0))
        return acc, f1

    best_f1, best_acc = -1.0, -1.0
    best_wts = copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})
    history = []
    ema = None
    loader = _make_loader(tf_main, boost_hard=False, drop_last=True)

    for epoch in range(EPOCHS):
        if epoch == 0:
            phase = "warmup"
            for p in model.parameters():
                p.requires_grad = id(p) in cls_ids
            opt = optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3, weight_decay=1e-2)
            sched = None
        elif epoch == 1:
            phase = "finetune"
            for p in model.parameters():
                p.requires_grad = True
            opt = optim.AdamW(
                [
                    {"params": [p for p in model.parameters() if id(p) not in cls_ids], "lr": 4e-5},
                    {"params": [p for p in model.parameters() if id(p) in cls_ids], "lr": 2e-4},
                ],
                weight_decay=1e-2,
            )
            sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=5, eta_min=5e-6)
            ema = ModelEmaV2(model, decay=0.999, device=device)
        elif epoch == 6:
            phase = "cooldown"
            loader = _make_loader(tf_cool, boost_hard=True, drop_last=False)
            opt = optim.AdamW(
                [
                    {"params": [p for p in model.parameters() if id(p) not in cls_ids], "lr": 1e-5},
                    {"params": [p for p in model.parameters() if id(p) in cls_ids], "lr": 3e-5},
                ],
                weight_decay=1e-2,
            )
            sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=2, eta_min=1e-6)

        model.train()
        tot_loss, seen_n = 0.0, 0
        for x, y in tqdm(loader, desc=f"R4 Swin {epoch+1}/{EPOCHS} [{phase}]", leave=False):
            x, y = x.to(device, non_blocking=use_amp), y.to(device, non_blocking=use_amp)
            opt.zero_grad(set_to_none=True)
            if phase == "finetune" and x.size(0) % 2 == 0:
                xm, ym = mixup_fn(x, y)
                with torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                    loss = mixup_crit(model(xm), ym)
            else:
                crit = ce_warmup if phase == "warmup" else ce_cool
                with torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                    loss = crit(model(x), y)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            if ema is not None:
                ema.update(model)
            tot_loss += float(loss.item()) * x.size(0)
            seen_n += x.size(0)
        if sched is not None:
            sched.step()

        va, vf = _eval_val(model)
        eval_src, chosen = "live", model.state_dict()
        if ema is not None:
            ea, ef = _eval_val(ema.module)
            if (ef, ea) >= (vf, va):
                va, vf, eval_src, chosen = ea, ef, "ema", ema.module.state_dict()

        if (vf, va) > (best_f1, best_acc):
            best_f1, best_acc = vf, va
            best_wts = copy.deepcopy({k: v.cpu() for k, v in chosen.items()})
            torch.save(
                {
                    "model_state": best_wts,
                    "class_names": class_names,
                    "arch": SWIN_ARCH,
                    "backend": "timm",
                    "img_size": SWIN_IMG_SIZE,
                    "mean": list(mean),
                    "std": list(std),
                    "val_acc": float(best_acc),
                    "val_macro_f1": float(best_f1),
                    "trained_at": datetime.now(timezone.utc).isoformat(),
                },
                R4_MODEL,
            )

        row = {
            "epoch": epoch + 1,
            "phase": phase,
            "eval_source": eval_src,
            "train_loss": round(tot_loss / max(1, seen_n), 5),
            "val_acc": round(va, 5),
            "val_macro_f1": round(vf, 5),
        }
        history.append(row)
        print(f"R4 Swin Ep {epoch+1}/{EPOCHS} [{phase}|{eval_src}] loss={row['train_loss']:.4f} val_acc={va:.4f} val_f1={vf:.4f}")
        write_json(
            PROGRESS_JSON,
            {
                "status": "training",
                "arch": SWIN_ARCH,
                "epoch": epoch + 1,
                "total_epochs": EPOCHS,
                "best_val_acc": round(best_acc, 5),
                "best_val_macro_f1": round(best_f1, 5),
                "history": history,
            },
        )

    # Validation-optimized Ensemble Blending (ConvNeXt-Small R3 + Swin-Small R4)
    write_json(PROGRESS_JSON, {"status": "ensemble_eval", "epoch": EPOCHS, "history": history})
    p_val_r3, val_targets, r3_ckpt = eval_2view_probs(R3_MODEL, val_dir, device, use_amp)
    p_val_r4, _, r4_ckpt = eval_2view_probs(R4_MODEL, val_dir, device, use_amp)

    best_w, best_ens_val_f1, best_ens_val_acc = 0.55, -1.0, -1.0
    for w in [0.35, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75]:
        sc = score_probs(w * p_val_r3 + (1.0 - w) * p_val_r4, val_targets)
        if (sc["macro_f1"], sc["acc"]) > (best_ens_val_f1, best_ens_val_acc):
            best_w, best_ens_val_f1, best_ens_val_acc = w, sc["macro_f1"], sc["acc"]

    # Final unbiased test evaluation on /content/dataset_r2/test
    p_test_r3, test_targets, _ = eval_2view_probs(R3_MODEL, test_dir, device, use_amp)
    p_test_r4, _, _ = eval_2view_probs(R4_MODEL, test_dir, device, use_amp)
    p_test_ens = best_w * p_test_r3 + (1.0 - best_w) * p_test_r4

    res_r3 = score_probs(p_test_r3, test_targets, class_names)
    res_r4 = score_probs(p_test_r4, test_targets, class_names)
    res_ens = score_probs(p_test_ens, test_targets, class_names)

    winner = "ensemble" if (res_ens["macro_f1"], res_ens["acc"]) > (res_r3["macro_f1"], res_r3["acc"]) else "round3"
    if winner == "ensemble":
        ens_payload = {
            "backend": "timm_ensemble",
            "arch": f"ensemble(convnext_small@{CONVNEXT_IMG_SIZE} + swin_small@{SWIN_IMG_SIZE})",
            "class_names": class_names,
            "members": [
                {
                    "arch": str(r3_ckpt["arch"]),
                    "img_size": int(r3_ckpt.get("img_size", CONVNEXT_IMG_SIZE)),
                    "mean": list(r3_ckpt.get("mean", [0.485, 0.456, 0.406])),
                    "std": list(r3_ckpt.get("std", [0.229, 0.224, 0.225])),
                    "weight": float(best_w),
                    "model_state": {k: v.half() if torch.is_tensor(v) and v.is_floating_point() else v for k, v in r3_ckpt["model_state"].items()},
                },
                {
                    "arch": str(r4_ckpt["arch"]),
                    "img_size": int(r4_ckpt.get("img_size", SWIN_IMG_SIZE)),
                    "mean": list(r4_ckpt.get("mean", [0.485, 0.456, 0.406])),
                    "std": list(r4_ckpt.get("std", [0.229, 0.224, 0.225])),
                    "weight": float(1.0 - best_w),
                    "model_state": {k: v.half() if torch.is_tensor(v) and v.is_floating_point() else v for k, v in r4_ckpt["model_state"].items()},
                },
            ],
            "val_acc": float(best_ens_val_acc),
            "val_macro_f1": float(best_ens_val_f1),
            "test_acc": float(res_ens["acc"]),
            "test_macro_f1": float(res_ens["macro_f1"]),
            "test_tta_acc": float(res_ens["acc"]),
            "test_tta_macro_f1": float(res_ens["macro_f1"]),
            "trained_at": datetime.now(timezone.utc).isoformat(),
        }
        torch.save(ens_payload, ENS_FP16_MODEL)
        shutil.copy2(ENS_FP16_MODEL, BEST_MODEL)

    bench = {
        "status": "done",
        "winner": winner,
        "best_convnext_weight": best_w,
        "best_swin_weight": round(1.0 - best_w, 4),
        "elapsed_minutes": round((time.time() - t0) / 60.0, 2),
        "val_ensemble": {"acc": best_ens_val_acc, "macro_f1": best_ens_val_f1},
        "test_r3_convnext": res_r3,
        "test_r4_swin": res_r4,
        "test_ensemble": res_ens,
        "ensemble_fp16_mb": round(ENS_FP16_MODEL.stat().st_size / (1024 * 1024), 2) if ENS_FP16_MODEL.exists() else None,
        "r4_history": history,
    }
    write_json(BENCH_JSON, bench)
    write_json(PROGRESS_JSON, bench)
    print(f"DONE R4 | winner={winner} | r3_f1={res_r3['macro_f1']:.4f} | r4_swin_f1={res_r4['macro_f1']:.4f} | ens_acc={res_ens['acc']:.4f} ens_f1={res_ens['macro_f1']:.4f}")


if __name__ == "__main__":
    main()
