"""Kaggle Notebooks GPU Trainer: 7 Datasets + ConvNeXt-Small@288 + Swin-Small@224 Ensemble.

Designed for Kaggle Notebooks (GPU T4 / P100, Internet ON):
- Stores raw zips and standardized images in /kaggle/temp so /kaggle/working stays compact.
- Auto-detects any attached datasets under /kaggle/input/ before downloading missing ones.
- Trains Model A (ConvNeXt-Small @ 288, 12 epochs incl. 3-epoch clean cooldown with hard-class boost).
- Trains Model B (Swin-Small @ 224, 8 epochs incl. 2-epoch clean cooldown with hard-class boost).
- Tunes ensemble weight on val split, benchmarks Solo vs Ensemble on test split, plots confusion matrix.
- Saves permanent FP16 artifacts to /kaggle/working/ (Output tab).
"""

from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import copy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile

for pkg, mod in [
    ("timm", "timm"),
    ("scikit-learn", "sklearn"),
    ("tqdm", "tqdm"),
    ("pillow", "PIL"),
    ("matplotlib", "matplotlib"),
    ("datasets", "datasets"),
]:
    try:
        __import__(mod)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps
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

SEED = 42
MAX_PER_CLASS = 3500
MAX_IMAGE_SIZE = 512

CONVNEXT_ARCH = "convnext_small.fb_in22k_ft_in1k"
CONVNEXT_IMG_SIZE = 288
CONVNEXT_BATCH = 24
CONVNEXT_GRAD_ACCUM = 2
CONVNEXT_EPOCHS = 12  # Ep1 warmup, Ep2-9 MixUp/CutMix, Ep10-12 clean cooldown

SWIN_ARCH = "swin_small_patch4_window7_224.ms_in22k_ft_in1k"
SWIN_IMG_SIZE = 224
SWIN_BATCH = 32
SWIN_EPOCHS = 8  # Ep1 warmup, Ep2-6 MixUp/CutMix, Ep7-8 clean cooldown

IS_KAGGLE = Path("/kaggle").exists()
OUT_DIR = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("./outputs_kaggle")
SCRATCH_ROOT = Path("/kaggle/temp/waste_data") if IS_KAGGLE else Path("/tmp/waste_data")
RAW_DIR = SCRATCH_ROOT / "raw"
DATA_DIR = SCRATCH_ROOT / "dataset"

CONVNEXT_FP16_PATH = OUT_DIR / "waste_classifier_convnext_fp16.pth"
SWIN_FP16_PATH = OUT_DIR / "waste_classifier_swin_fp16.pth"
ENSEMBLE_FP16_PATH = OUT_DIR / "waste_classifier_ensemble_fp16.pth"
BEST_MODEL_PATH = OUT_DIR / "waste_classifier.pth"
PROGRESS_JSON = OUT_DIR / "progress.json"
REPORT_JSON = OUT_DIR / "benchmark_report.json"
CM_PNG = OUT_DIR / "confusion_matrix.png"

HARD_CLASS_BOOST = {
    "general trash": 1.5,
    "plastic waste": 1.35,
    "light bulbs": 1.25,
    "paper waste": 1.25,
    "cardboard waste": 1.25,
}

CANONICAL_MAP = {
    # E-waste
    "e waste": "E-waste", "ewaste": "E-waste", "electronic waste": "E-waste", "electronics": "E-waste",
    "keyboard": "E-waste", "microwave": "E-waste", "mobile": "E-waste", "mouse": "E-waste",
    "pcb": "E-waste", "player": "E-waste", "printer": "E-waste", "television": "E-waste", "washing machine": "E-waste",
    # Automobile wastes
    "automobile wastes": "automobile wastes", "automobile waste": "automobile wastes",
    "auto waste": "automobile wastes", "auto wastes": "automobile wastes",
    # Battery waste
    "battery waste": "battery waste", "battery": "battery waste", "batteries": "battery waste",
    # Cardboard waste
    "cardboard": "cardboard waste", "cardboard waste": "cardboard waste",
    "cardboard boxes": "cardboard waste", "cardboard packaging": "cardboard waste",
    # General trash
    "trash": "general trash", "general trash": "general trash", "miscellaneous trash": "general trash",
    "other": "general trash", "misc trash": "general trash",
    "styrofoam cups": "general trash", "styrofoam food containers": "general trash",
    # Glass waste
    "glass waste": "glass waste", "glass": "glass waste",
    "brown glass": "glass waste", "green glass": "glass waste", "white glass": "glass waste",
    "glass beverage bottles": "glass waste", "glass cosmetic containers": "glass waste", "glass food jars": "glass waste",
    # Light bulbs
    "light bulbs": "light bulbs", "light bulb": "light bulbs", "bulbs": "light bulbs", "bulb": "light bulbs",
    # Metal waste
    "metal waste": "metal waste", "metal": "metal waste",
    "aerosol cans": "metal waste", "aluminum food cans": "metal waste",
    "aluminum soda cans": "metal waste", "steel food cans": "metal waste",
    # Organic waste
    "organic waste": "organic waste", "organic": "organic waste", "biological": "organic waste",
    "food organics": "organic waste", "vegetation": "organic waste", "food waste": "organic waste",
    "coffee grounds": "organic waste", "eggshells": "organic waste", "tea bags": "organic waste",
    # Paper waste
    "paper waste": "paper waste", "paper": "paper waste",
    "magazines": "paper waste", "newspaper": "paper waste", "office paper": "paper waste", "paper cups": "paper waste",
    # Plastic waste
    "plastic waste": "plastic waste", "plastic": "plastic waste",
    "disposable plastic cutlery": "plastic waste", "plastic cup lids": "plastic waste",
    "plastic detergent bottles": "plastic waste", "plastic food containers": "plastic waste",
    "plastic shopping bags": "plastic waste", "plastic soda bottles": "plastic waste",
    "plastic straws": "plastic waste", "plastic trash bags": "plastic waste", "plastic water bottles": "plastic waste",
    # Textile waste
    "textile waste": "textile waste", "textile trash": "textile waste", "textile": "textile waste",
    "clothes": "textile waste", "shoes": "textile waste", "clothing": "textile waste",
}

VALID_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
SKIP_DIRS = {"__MACOSX", "standardized_256", "standardized_384"}
NESTED_SPLIT_DIRS = {"default", "real_world", "images"}

KAGGLE_SOURCES = {
    "custom9": "wasifmahmood01/custom-waste-classification-dataset",
    "garbage12": "mostafaabla/garbage-classification",
    "realwaste": "joebeachcapital/realwaste",
    "household30": "alistairking/recyclable-and-household-waste-classification",
    "ewaste10": "akshat103/e-waste-image-dataset",
    "garbage_v2": "sumn2u/garbage-classification-v2",
    "trashnet": "feyzazkefe/trashnet",
}
PRIORITY = {
    "realwaste": 0,
    "ewaste10": 1,
    "household30": 2,
    "custom9": 3,
    "garbage12": 4,
    "garbage_v2": 5,
    "trashnet": 6,
    "hf_omasteam": 7,
}


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload["updated_at"] = datetime.now(timezone.utc).isoformat()
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def norm_label(raw: str) -> str | None:
    key = " ".join(raw.strip().lower().replace("_", " ").replace("-", " ").split())
    return CANONICAL_MAP.get(key)


def to_fp16_state(state_dict: dict) -> dict:
    return {
        k: v.cpu().half() if torch.is_tensor(v) and v.is_floating_point() else (v.cpu() if torch.is_tensor(v) else v)
        for k, v in state_dict.items()
    }


def prepare_7_datasets() -> tuple[list[str], dict]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    source_dirs: dict[str, Path] = {}

    # 1. Auto-detect any already-attached Kaggle Input datasets
    kaggle_input = Path("/kaggle/input")
    if kaggle_input.exists():
        for child in kaggle_input.iterdir():
            if not child.is_dir():
                continue
            cname = child.name.lower()
            for src_name, slug in KAGGLE_SOURCES.items():
                slug_tail = slug.split("/")[-1].lower()
                if cname == slug_tail or slug_tail in cname:
                    if src_name not in source_dirs:
                        source_dirs[src_name] = child
                        print(f"Attached /kaggle/input match: {src_name} -> {child}")

    # 2. Download any remaining sources via public Kaggle download endpoint
    for name, slug in KAGGLE_SOURCES.items():
        if name in source_dirs:
            continue
        ext_dir = RAW_DIR / name
        if ext_dir.exists() and any(ext_dir.iterdir()):
            source_dirs[name] = ext_dir
            continue
        zip_path = RAW_DIR / f"{name}.zip"
        url = f"https://www.kaggle.com/api/v1/datasets/download/{slug}"
        try:
            print(f"Downloading {name} ({slug})...")
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=180) as r, open(zip_path, "wb") as f:
                shutil.copyfileobj(r, f, length=1024 * 1024)
            ext_dir.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(ext_dir)
            zip_path.unlink(missing_ok=True)
            source_dirs[name] = ext_dir
            print(f"Ready: {name}")
        except Exception as exc:
            print(f"Skipped {name}: {exc}")

    # 3. Fallback to Hugging Face if fewer than 3 Kaggle sources succeeded
    if len(source_dirs) < 3:
        try:
            from datasets import load_dataset

            hf_dir = RAW_DIR / "hf_omasteam"
            if not (hf_dir.exists() and any(hf_dir.iterdir())):
                print("Fallback: loading omasteam/waste-garbage-management-dataset from HF...")
                ds = load_dataset("omasteam/waste-garbage-management-dataset", split="train")
                names = ds.features["label"].names
                for i, row in enumerate(tqdm(ds, desc="Export HF")):
                    c = norm_label(names[row["label"]])
                    if not c:
                        continue
                    d = hf_dir / c
                    d.mkdir(parents=True, exist_ok=True)
                    ImageOps.exif_transpose(row["image"]).convert("RGB").save(d / f"hf_{i:06d}.jpg", "JPEG", quality=92)
            source_dirs["hf_omasteam"] = hf_dir
        except Exception as exc:
            print(f"HF fallback failed: {exc}")

    if not source_dirs:
        raise RuntimeError("No datasets available. Ensure Internet is ON or attach datasets in Kaggle Input.")

    # 4. Collect & deduplicate with SHA-256
    write_json(PROGRESS_JSON, {"status": "deduplicating", "sources": list(source_dirs.keys())})
    seen: set[str] = set()
    records: list[tuple[Path, str, str, str]] = []
    for src_name, src_path in source_dirs.items():
        for root, dirs, files in os.walk(src_path):
            dirs[:] = [d for d in dirs if not d.startswith(".") and d not in SKIP_DIRS]
            rp = Path(root)
            c = norm_label(rp.name)
            if c is None and rp.name.lower() in NESTED_SPLIT_DIRS:
                c = norm_label(rp.parent.name)
            if not c:
                continue
            for fn in files:
                if fn.startswith(".") or fn.startswith("._"):
                    continue
                fp = rp / fn
                if fp.suffix.lower() not in VALID_EXTS:
                    continue
                try:
                    dig = hashlib.sha256(fp.read_bytes()).hexdigest()
                except OSError:
                    continue
                if dig in seen:
                    continue
                seen.add(dig)
                records.append((fp, c, src_name, dig))

    print(f"Total unique images: {len(records)} from {list(source_dirs.keys())}")
    rng = random.Random(SEED)
    groups: dict[tuple[str, str], list[tuple[Path, str, str, str]]] = defaultdict(list)
    for r in records:
        groups[(r[1], r[2])].append(r)

    splits: dict[str, list[tuple[Path, str, str, str]]] = {"train": [], "val": [], "test": []}
    for items in groups.values():
        rng.shuffle(items)
        n = len(items)
        if n < 3:
            splits["train"].extend(items)
            continue
        nt = max(1, int(round(n * 0.075)))
        nv = max(1, int(round(n * 0.075)))
        splits["test"].extend(items[:nt])
        splits["val"].extend(items[nt : nt + nv])
        splits["train"].extend(items[nt + nv :])

    # Soft cap train images per class prioritizing real-world sources
    by_cls = defaultdict(list)
    for r in splits["train"]:
        by_cls[r[1]].append(r)
    capped_train = []
    for _, items in by_cls.items():
        if len(items) <= MAX_PER_CLASS:
            capped_train.extend(items)
        else:
            by_s = defaultdict(list)
            for r in items:
                by_s[r[2]].append(r)
            picked = []
            for s in sorted(by_s, key=lambda x: PRIORITY.get(x, 99)):
                rng.shuffle(by_s[s])
                picked.extend(by_s[s][: max(0, MAX_PER_CLASS - len(picked))])
            capped_train.extend(picked)
    splits["train"] = capped_train

    for sp in ("train", "val", "test"):
        d = DATA_DIR / sp
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    def save_img(args: tuple[Path, Path]) -> bool:
        fp, dst = args
        try:
            with Image.open(fp) as im:
                im = ImageOps.exif_transpose(im).convert("RGB")
                w, h = im.size
                if max(w, h) > MAX_IMAGE_SIZE:
                    sc = MAX_IMAGE_SIZE / float(max(w, h))
                    im = im.resize((max(1, int(round(w * sc))), max(1, int(round(h * sc)))), Image.Resampling.LANCZOS)
                dst.parent.mkdir(parents=True, exist_ok=True)
                im.save(dst, "JPEG", quality=92, optimize=True)
            return True
        except Exception:
            return False

    tasks = [(r[0], DATA_DIR / sp / r[1] / f"{r[2]}_{r[3][:12]}.jpg") for sp, rs in splits.items() for r in rs]
    with ThreadPoolExecutor(max_workers=8) as ex:
        saved = list(tqdm(ex.map(save_img, tasks), total=len(tasks), desc="Standardize RGB"))
    shutil.rmtree(RAW_DIR, ignore_errors=True)

    raw_train = datasets.ImageFolder(str(DATA_DIR / "train"))
    class_names = list(raw_train.classes)
    stats = {
        "sources": list(source_dirs.keys()),
        "unique_images": len(records),
        "saved_images": sum(saved),
        "train_size": len(splits["train"]),
        "val_size": len(splits["val"]),
        "test_size": len(splits["test"]),
        "classes": class_names,
    }
    print(f"Dataset ready: {stats}")
    return class_names, stats


def train_backbone(
    name: str,
    arch: str,
    img_size: int,
    batch_size: int,
    grad_accum: int,
    epochs: int,
    warmup_epochs: int,
    cooldown_epochs: int,
    ft_backbone_lr: float,
    ft_head_lr: float,
    cool_backbone_lr: float,
    cool_head_lr: float,
    save_fp16_path: Path,
    class_names: list[str],
    device: torch.device,
    use_amp: bool,
    also_update_best: bool = False,
) -> dict:
    num_classes = len(class_names)
    model = timm.create_model(arch, pretrained=True, num_classes=num_classes, drop_path_rate=0.2)
    cfg = getattr(model, "pretrained_cfg", None) or getattr(model, "default_cfg", None) or {}
    mean = tuple(float(x) for x in cfg.get("mean", (0.485, 0.456, 0.406)))
    std = tuple(float(x) for x in cfg.get("std", (0.229, 0.224, 0.225)))
    model = model.to(device)

    resize_e = int(round(img_size * 1.14))
    tf_main = transforms.Compose(
        [
            transforms.RandomResizedCrop(img_size, scale=(0.68, 1.0)),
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
            transforms.RandomResizedCrop(img_size, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(0.12, 0.12, 0.12, 0.02),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )
    tf_eval = transforms.Compose(
        [transforms.Resize(resize_e), transforms.CenterCrop(img_size), transforms.ToTensor(), transforms.Normalize(mean, std)]
    )

    val_ds = datasets.ImageFolder(str(DATA_DIR / "val"), transform=tf_eval)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=use_amp)

    def _make_loader(tf, boost_hard: bool, drop_last: bool) -> DataLoader:
        ds = datasets.ImageFolder(str(DATA_DIR / "train"), transform=tf)
        cnts = Counter(ds.targets)
        cw = {}
        for k, v in cnts.items():
            mult = HARD_CLASS_BOOST.get(class_names[k], 1.0) if boost_hard else 1.0
            cw[k] = ((1.0 / max(1, v)) ** 0.35) * mult
        sampler = WeightedRandomSampler(torch.DoubleTensor([cw[t] for t in ds.targets]), len(ds), replacement=True)
        return DataLoader(ds, batch_size=batch_size, sampler=sampler, num_workers=2, pin_memory=use_amp, drop_last=drop_last)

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

    mixup_fn = Mixup(mixup_alpha=0.2, cutmix_alpha=0.5, prob=0.5, switch_prob=0.5, label_smoothing=0.1, num_classes=num_classes)
    mixup_crit = SoftTargetCrossEntropy()
    ce_warmup = nn.CrossEntropyLoss(label_smoothing=0.1)
    ce_cool = nn.CrossEntropyLoss(label_smoothing=0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    cls_ids = {id(p) for p in model.get_classifier().parameters()}

    ft_end = epochs - cooldown_epochs
    loader = _make_loader(tf_main, boost_hard=False, drop_last=True)
    ema = None
    best_f1, best_acc = -1.0, -1.0
    history = []

    for epoch in range(epochs):
        if epoch == 0 and warmup_epochs > 0:
            phase = "warmup"
            for p in model.parameters():
                p.requires_grad = id(p) in cls_ids
            opt = optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3, weight_decay=1e-2)
            sched = None
        elif epoch == warmup_epochs:
            phase = "finetune"
            for p in model.parameters():
                p.requires_grad = True
            opt = optim.AdamW(
                [
                    {"params": [p for p in model.parameters() if id(p) not in cls_ids], "lr": ft_backbone_lr},
                    {"params": [p for p in model.parameters() if id(p) in cls_ids], "lr": ft_head_lr},
                ],
                weight_decay=1e-2,
            )
            sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, ft_end - warmup_epochs), eta_min=5e-6)
            ema = ModelEmaV2(model, decay=0.999, device=device)
        elif epoch == ft_end:
            phase = "cooldown"
            loader = _make_loader(tf_cool, boost_hard=True, drop_last=False)
            opt = optim.AdamW(
                [
                    {"params": [p for p in model.parameters() if id(p) not in cls_ids], "lr": cool_backbone_lr},
                    {"params": [p for p in model.parameters() if id(p) in cls_ids], "lr": cool_head_lr},
                ],
                weight_decay=1e-2,
            )
            sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, cooldown_epochs), eta_min=1e-6)

        model.train()
        opt.zero_grad(set_to_none=True)
        tot_loss, seen_n = 0.0, 0
        for step, (x, y) in enumerate(tqdm(loader, desc=f"{name} Ep {epoch+1}/{epochs} [{phase}]", leave=False)):
            x, y = x.to(device, non_blocking=use_amp), y.to(device, non_blocking=use_amp)
            if phase == "finetune" and x.size(0) % 2 == 0:
                xm, ym = mixup_fn(x, y)
                with torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                    loss = mixup_crit(model(xm), ym) / grad_accum
            else:
                crit = ce_warmup if phase == "warmup" else ce_cool
                with torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                    loss = crit(model(x), y) / grad_accum
            scaler.scale(loss).backward()
            if (step + 1) % grad_accum == 0 or (step + 1) == len(loader):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                if ema is not None:
                    ema.update(model)
            tot_loss += float(loss.item()) * grad_accum * x.size(0)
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
            payload = {
                "backend": "timm",
                "arch": arch,
                "class_names": class_names,
                "img_size": img_size,
                "mean": list(mean),
                "std": list(std),
                "model_state": to_fp16_state(chosen),
                "val_acc": float(best_acc),
                "val_macro_f1": float(best_f1),
                "trained_at": datetime.now(timezone.utc).isoformat(),
            }
            torch.save(payload, save_fp16_path)
            if also_update_best:
                torch.save(payload, BEST_MODEL_PATH)

        row = {
            "epoch": epoch + 1,
            "phase": phase,
            "eval_source": eval_src,
            "train_loss": round(tot_loss / max(1, seen_n), 5),
            "val_acc": round(va, 5),
            "val_macro_f1": round(vf, 5),
        }
        history.append(row)
        print(f"{name} Ep {epoch+1}/{epochs} [{phase}|{eval_src}] loss={row['train_loss']:.4f} val_acc={va:.4f} val_f1={vf:.4f}")
        write_json(
            PROGRESS_JSON,
            {
                "status": f"training_{name.lower()}",
                "model": name,
                "arch": arch,
                "epoch": epoch + 1,
                "total_epochs": epochs,
                "best_val_acc": round(best_acc, 5),
                "best_val_macro_f1": round(best_f1, 5),
                "history": history,
            },
        )

    del model, ema, opt, sched
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {"arch": arch, "img_size": img_size, "best_val_acc": round(best_acc, 5), "best_val_macro_f1": round(best_f1, 5), "history": history}


def eval_2view_probs(ckpt_path: Path, split_dir: Path, device: torch.device, use_amp: bool) -> tuple[np.ndarray, list[int], dict]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    class_names = list(ckpt["class_names"])
    arch = str(ckpt["arch"])
    img_size = int(ckpt.get("img_size", 224))
    mean = tuple(float(x) for x in ckpt.get("mean", (0.485, 0.456, 0.406)))
    std = tuple(float(x) for x in ckpt.get("std", (0.229, 0.224, 0.225)))

    model = timm.create_model(arch, pretrained=False, num_classes=len(class_names))
    state = {k: v.float() if torch.is_tensor(v) and v.is_floating_point() else v for k, v in ckpt["model_state"].items()}
    model.load_state_dict(state, strict=True)
    model = model.to(device).eval()

    resize_e = int(round(img_size * 1.14))
    tf_orig = transforms.Compose([transforms.Resize(resize_e), transforms.CenterCrop(img_size), transforms.ToTensor(), transforms.Normalize(mean, std)])
    tf_flip = transforms.Compose([transforms.Resize(resize_e), transforms.CenterCrop(img_size), transforms.RandomHorizontalFlip(1.0), transforms.ToTensor(), transforms.Normalize(mean, std)])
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


def save_confusion_matrix(probs: np.ndarray, targets: list[int], class_names: list[str], out_path: Path) -> None:
    preds = probs.argmax(axis=1).tolist()
    cm = confusion_matrix(targets, preds, labels=list(range(len(class_names))))
    fig, ax = plt.subplots(figsize=(10, 8.5))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Greens)
    ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        ylabel="Nhãn thực tế",
        xlabel="Nhãn dự đoán",
        title="Ma trận nhầm lẫn (7-dataset test set)",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    thresh = cm.max() / 2.0 if cm.size and cm.max() > 0 else 0.5
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            val = int(cm[i, j])
            ax.text(j, i, str(val), ha="center", va="center", color="white" if val > thresh else "black", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    t0 = time.time()
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    print(f"Device: {device} | AMP: {use_amp} | PyTorch: {torch.__version__} | OUT_DIR: {OUT_DIR}")
    if use_amp:
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # Stage 1: 7-dataset ingestion
    class_names, ds_stats = prepare_7_datasets()

    # Stage 2: Model A — ConvNeXt-Small @ 288
    cn_info = train_backbone(
        name="ConvNeXt",
        arch=CONVNEXT_ARCH,
        img_size=CONVNEXT_IMG_SIZE,
        batch_size=CONVNEXT_BATCH,
        grad_accum=CONVNEXT_GRAD_ACCUM,
        epochs=CONVNEXT_EPOCHS,
        warmup_epochs=1,
        cooldown_epochs=3,
        ft_backbone_lr=3e-5,
        ft_head_lr=1.2e-4,
        cool_backbone_lr=1.2e-5,
        cool_head_lr=4e-5,
        save_fp16_path=CONVNEXT_FP16_PATH,
        class_names=class_names,
        device=device,
        use_amp=use_amp,
        also_update_best=True,
    )

    # Stage 3: Model B — Swin-Small @ 224
    sw_info = train_backbone(
        name="Swin",
        arch=SWIN_ARCH,
        img_size=SWIN_IMG_SIZE,
        batch_size=SWIN_BATCH,
        grad_accum=1,
        epochs=SWIN_EPOCHS,
        warmup_epochs=1,
        cooldown_epochs=2,
        ft_backbone_lr=4e-5,
        ft_head_lr=2e-4,
        cool_backbone_lr=1e-5,
        cool_head_lr=3e-5,
        save_fp16_path=SWIN_FP16_PATH,
        class_names=class_names,
        device=device,
        use_amp=use_amp,
        also_update_best=False,
    )

    # Stage 4: Validation-tuned Ensemble Blending + Final Test Benchmark
    p_val_cn, val_targets, cn_ckpt = eval_2view_probs(CONVNEXT_FP16_PATH, DATA_DIR / "val", device, use_amp)
    p_val_sw, _, sw_ckpt = eval_2view_probs(SWIN_FP16_PATH, DATA_DIR / "val", device, use_amp)

    best_w, best_ens_val_f1, best_ens_val_acc = 0.55, -1.0, -1.0
    for w in [0.35, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75]:
        sc = score_probs(w * p_val_cn + (1.0 - w) * p_val_sw, val_targets)
        if (sc["macro_f1"], sc["acc"]) > (best_ens_val_f1, best_ens_val_acc):
            best_w, best_ens_val_f1, best_ens_val_acc = w, sc["macro_f1"], sc["acc"]

    p_test_cn, test_targets, _ = eval_2view_probs(CONVNEXT_FP16_PATH, DATA_DIR / "test", device, use_amp)
    p_test_sw, _, _ = eval_2view_probs(SWIN_FP16_PATH, DATA_DIR / "test", device, use_amp)
    p_test_ens = best_w * p_test_cn + (1.0 - best_w) * p_test_sw

    res_cn = score_probs(p_test_cn, test_targets, class_names)
    res_sw = score_probs(p_test_sw, test_targets, class_names)
    res_ens = score_probs(p_test_ens, test_targets, class_names)

    # Attach exact test metrics to individual FP16 checkpoints too
    for path, res in [(CONVNEXT_FP16_PATH, res_cn), (SWIN_FP16_PATH, res_sw)]:
        ck = torch.load(path, map_location="cpu", weights_only=True)
        ck["test_acc"] = float(res["acc"])
        ck["test_macro_f1"] = float(res["macro_f1"])
        ck["test_tta_acc"] = float(res["acc"])
        ck["test_tta_macro_f1"] = float(res["macro_f1"])
        torch.save(ck, path)

    ens_payload = {
        "backend": "timm_ensemble",
        "arch": f"ensemble(convnext_small@{CONVNEXT_IMG_SIZE} + swin_small@{SWIN_IMG_SIZE})",
        "class_names": class_names,
        "members": [
            {
                "arch": CONVNEXT_ARCH,
                "img_size": CONVNEXT_IMG_SIZE,
                "mean": list(cn_ckpt.get("mean", [0.485, 0.456, 0.406])),
                "std": list(cn_ckpt.get("std", [0.229, 0.224, 0.225])),
                "weight": float(best_w),
                "model_state": cn_ckpt["model_state"],
            },
            {
                "arch": SWIN_ARCH,
                "img_size": SWIN_IMG_SIZE,
                "mean": list(sw_ckpt.get("mean", [0.485, 0.456, 0.406])),
                "std": list(sw_ckpt.get("std", [0.229, 0.224, 0.225])),
                "weight": float(1.0 - best_w),
                "model_state": sw_ckpt["model_state"],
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
    torch.save(ens_payload, ENSEMBLE_FP16_PATH)

    # Promote strict winner to /kaggle/working/waste_classifier.pth
    scores = {"ensemble": res_ens, "convnext": res_cn, "swin": res_sw}
    winner = max(scores.keys(), key=lambda k: (scores[k]["macro_f1"], scores[k]["acc"]))
    winner_map = {
        "ensemble": (ENSEMBLE_FP16_PATH, p_test_ens),
        "convnext": (CONVNEXT_FP16_PATH, p_test_cn),
        "swin": (SWIN_FP16_PATH, p_test_sw),
    }
    winner_src, winner_probs = winner_map[winner]
    shutil.copy2(winner_src, BEST_MODEL_PATH)
    save_confusion_matrix(winner_probs, test_targets, class_names, CM_PNG)

    report = {
        "status": "done",
        "winner": winner,
        "best_convnext_weight": best_w,
        "best_swin_weight": round(1.0 - best_w, 4),
        "elapsed_minutes": round((time.time() - t0) / 60.0, 2),
        "dataset": ds_stats,
        "val_ensemble": {"acc": best_ens_val_acc, "macro_f1": best_ens_val_f1},
        "test_convnext": res_cn,
        "test_swin": res_sw,
        "test_ensemble": res_ens,
        "convnext_history": cn_info["history"],
        "swin_history": sw_info["history"],
        "artifacts_mb": {
            "waste_classifier.pth": round(BEST_MODEL_PATH.stat().st_size / (1024 * 1024), 2),
            "waste_classifier_convnext_fp16.pth": round(CONVNEXT_FP16_PATH.stat().st_size / (1024 * 1024), 2),
            "waste_classifier_swin_fp16.pth": round(SWIN_FP16_PATH.stat().st_size / (1024 * 1024), 2),
            "waste_classifier_ensemble_fp16.pth": round(ENSEMBLE_FP16_PATH.stat().st_size / (1024 * 1024), 2),
        },
    }
    write_json(REPORT_JSON, report)
    write_json(PROGRESS_JSON, report)
    print(f"DONE | winner={winner} | cn_f1={res_cn['macro_f1']:.4f} | sw_f1={res_sw['macro_f1']:.4f} | ens_acc={res_ens['acc']:.4f} ens_f1={res_ens['macro_f1']:.4f}")
    print(f"Artifacts saved permanently in {OUT_DIR}")


if __name__ == "__main__":
    main()
