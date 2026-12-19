"""Round 2 Colab GPU Trainer: 7 merged datasets + 288x288 warm-start fine-tuning."""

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
    ("datasets", "datasets"),
]:
    try:
        __import__(mod)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

import numpy as np
from PIL import Image, ImageOps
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

SEED = 102
IMG_SIZE = 288
BATCH_SIZE = 24
GRAD_ACCUM = 2  # Effective batch size = 48
EPOCHS = 10
MAX_PER_CLASS = 3500
MAX_IMAGE_SIZE = 512
ARCH = "convnext_small.fb_in22k_ft_in1k"

DATA_DIR = Path("/content/dataset_r2")
RAW_DIR = Path("/content/raw_r2")
R1_MODEL = Path("/content/waste_classifier_r1.pth")
R2_MODEL = Path("/content/waste_classifier_r2.pth")
BEST_MODEL = Path("/content/waste_classifier.pth")
PROGRESS_JSON = Path("/content/r2_progress.json")
FINAL_CMP_JSON = Path("/content/final_comparison.json")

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


def write_progress(payload: dict) -> None:
    payload["updated_at"] = datetime.now(timezone.utc).isoformat()
    PROGRESS_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def norm_label(raw: str) -> str | None:
    key = " ".join(raw.strip().lower().replace("_", " ").replace("-", " ").split())
    return CANONICAL_MAP.get(key)


def main() -> None:
    t_start = time.time()
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    gpu_name = torch.cuda.get_device_name(0) if use_amp else "CPU"
    write_progress({"status": "downloading_datasets", "device": str(device), "gpu": gpu_name, "img_size": IMG_SIZE})

    # Backup Round 1 checkpoint if not already backed up
    if BEST_MODEL.exists() and not R1_MODEL.exists():
        shutil.copy2(BEST_MODEL, R1_MODEL)

    # Download all 7 Kaggle datasets (skip already cached or 403/429 failures)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    source_dirs: dict[str, Path] = {}

    # Also reuse Round 1's already standardized /content/dataset if present
    r1_ds = Path("/content/dataset")
    if r1_ds.exists() and (r1_ds / "train").exists():
        source_dirs["r1_pool"] = r1_ds
        print("Reusing existing /content/dataset pool")

    for name, slug in KAGGLE_SOURCES.items():
        if name in ("custom9", "garbage12", "realwaste") and "r1_pool" in source_dirs:
            # Already merged in Round 1 pool — skip re-downloading 7.4 GB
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

    # Collect & SHA-256 deduplicate across all sources
    write_progress({"status": "deduplicating", "sources": list(source_dirs.keys()), "img_size": IMG_SIZE})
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

    print(f"Round 2 unique images: {len(records)} from {list(source_dirs.keys())}")
    rng = random.Random(SEED)
    groups: dict[tuple[str, str], list[tuple[Path, str, str, str]]] = defaultdict(list)
    for r in records:
        groups[(r[1], r[2])].append(r)

    # 85 / 7.5 / 7.5 stratified split for maximum training diversity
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

    # Soft cap per class prioritizing real-world & diverse datasets
    by_cls = defaultdict(list)
    for r in splits["train"]:
        by_cls[r[1]].append(r)
    capped_train = []
    for c, items in by_cls.items():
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
                    im = im.resize(
                        (max(1, int(round(w * sc))), max(1, int(round(h * sc)))),
                        Image.Resampling.LANCZOS,
                    )
                dst.parent.mkdir(parents=True, exist_ok=True)
                im.save(dst, "JPEG", quality=92, optimize=True)
            return True
        except Exception:
            return False

    tasks = [(r[0], DATA_DIR / sp / r[1] / f"{r[2]}_{r[3][:12]}.jpg") for sp, rs in splits.items() for r in rs]
    with ThreadPoolExecutor(max_workers=8) as ex:
        saved = list(tqdm(ex.map(save_img, tasks), total=len(tasks), desc="Standardize R2"))
    shutil.rmtree(RAW_DIR, ignore_errors=True)
    print(f"Saved {sum(saved)}/{len(tasks)} standardized R2 images.")

    # Load model (warm-start from Round 1 if available)
    train_raw = datasets.ImageFolder(str(DATA_DIR / "train"))
    class_names = list(train_raw.classes)
    num_classes = len(class_names)

    warm_started = False
    model = timm.create_model(ARCH, pretrained=not R1_MODEL.exists(), num_classes=num_classes, drop_path_rate=0.2)
    cfg = getattr(model, "pretrained_cfg", None) or getattr(model, "default_cfg", None) or {}
    mean = tuple(float(x) for x in cfg.get("mean", (0.485, 0.456, 0.406)))
    std = tuple(float(x) for x in cfg.get("std", (0.229, 0.224, 0.225)))

    if R1_MODEL.exists():
        r1_ckpt = torch.load(R1_MODEL, map_location="cpu", weights_only=False)
        if list(r1_ckpt.get("class_names", [])) == class_names:
            model.load_state_dict(r1_ckpt["model_state"], strict=True)
            mean = tuple(float(x) for x in r1_ckpt.get("mean", mean))
            std = tuple(float(x) for x in r1_ckpt.get("std", std))
            warm_started = True
            print(f"Warm-started from {R1_MODEL} (all weights loaded)")
    model = model.to(device)

    train_tf = transforms.Compose(
        [
            transforms.RandomResizedCrop(IMG_SIZE, scale=(0.68, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.TrivialAugmentWide(),
            transforms.ColorJitter(0.2, 0.2, 0.2, 0.05),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
            transforms.RandomErasing(p=0.22),
        ]
    )
    resize_e = int(round(IMG_SIZE * 1.14))
    eval_tf = transforms.Compose(
        [
            transforms.Resize(resize_e),
            transforms.CenterCrop(IMG_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )

    train_ds = datasets.ImageFolder(str(DATA_DIR / "train"), transform=train_tf)
    val_ds = datasets.ImageFolder(str(DATA_DIR / "val"), transform=eval_tf)
    test_ds = datasets.ImageFolder(str(DATA_DIR / "test"), transform=eval_tf)
    print(f"R2 splits: train={len(train_ds)} | val={len(val_ds)} | test={len(test_ds)} | classes={num_classes}")

    cnts = Counter(train_ds.targets)
    cw = {k: (1.0 / max(1, v)) ** 0.35 for k, v in cnts.items()}
    sampler = WeightedRandomSampler(torch.DoubleTensor([cw[t] for t in train_ds.targets]), len(train_ds), replacement=True)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=sampler, num_workers=2, pin_memory=use_amp, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=use_amp)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=use_amp)

    mixup_fn = Mixup(mixup_alpha=0.2, cutmix_alpha=0.5, prob=0.5, switch_prob=0.5, label_smoothing=0.1, num_classes=num_classes)
    mixup_crit = SoftTargetCrossEntropy()
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    cls_ids = {id(p) for p in model.get_classifier().parameters()}
    opt = optim.AdamW(
        [
            {"params": [p for p in model.parameters() if id(p) not in cls_ids], "lr": 3e-5},
            {"params": [p for p in model.parameters() if id(p) in cls_ids], "lr": 1e-4},
        ],
        weight_decay=1e-2,
    )
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=1e-6)
    ema = ModelEmaV2(model, decay=0.999, device=device)

    def evaluate(m: nn.Module, loader: DataLoader) -> tuple[float, float]:
        m.eval()
        preds, targets = [], []
        with torch.no_grad():
            for x, y in loader:
                x = x.to(device, non_blocking=use_amp)
                with torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                    out = m(x)
                preds.extend(out.argmax(1).cpu().tolist())
                targets.extend(y.tolist())
        acc = sum(int(a == b) for a, b in zip(preds, targets)) / max(1, len(targets))
        f1 = float(f1_score(targets, preds, average="macro", zero_division=0))
        return acc, f1

    best_f1, best_acc = -1.0, -1.0
    best_wts = copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})
    history = []

    for epoch in range(EPOCHS):
        model.train()
        opt.zero_grad(set_to_none=True)
        tot_loss, seen_n = 0.0, 0
        for step, (x, y) in enumerate(tqdm(train_loader, desc=f"R2 Epoch {epoch+1}/{EPOCHS}", leave=False)):
            x, y = x.to(device, non_blocking=use_amp), y.to(device, non_blocking=use_amp)
            xm, ym = mixup_fn(x, y)
            with torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                loss = mixup_crit(model(xm), ym) / GRAD_ACCUM
            scaler.scale(loss).backward()
            if (step + 1) % GRAD_ACCUM == 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                ema.update(model)
            tot_loss += float(loss.item()) * GRAD_ACCUM * x.size(0)
            seen_n += x.size(0)
        sched.step()

        va, vf = evaluate(model, val_loader)
        ea, ef = evaluate(ema.module, val_loader)
        eval_src, chosen = ("ema", ema.module.state_dict()) if (ef, ea) >= (vf, va) else ("live", model.state_dict())
        if eval_src == "ema":
            va, vf = ea, ef

        if (vf, va) > (best_f1, best_acc):
            best_f1, best_acc = vf, va
            best_wts = copy.deepcopy({k: v.cpu() for k, v in chosen.items()})
            torch.save(
                {
                    "model_state": best_wts,
                    "class_names": class_names,
                    "arch": ARCH,
                    "backend": "timm",
                    "img_size": IMG_SIZE,
                    "mean": list(mean),
                    "std": list(std),
                    "val_acc": float(best_acc),
                    "val_macro_f1": float(best_f1),
                    "trained_at": datetime.now(timezone.utc).isoformat(),
                },
                R2_MODEL,
            )

        row = {
            "epoch": epoch + 1,
            "eval_source": eval_src,
            "train_loss": round(tot_loss / max(1, seen_n), 5),
            "val_acc": round(va, 5),
            "val_macro_f1": round(vf, 5),
        }
        history.append(row)
        print(f"R2 Epoch {epoch+1}/{EPOCHS} [{eval_src}] loss={row['train_loss']:.4f} val_acc={va:.4f} val_f1={vf:.4f}")
        write_progress(
            {
                "status": "training",
                "round": 2,
                "warm_started": warm_started,
                "sources": list(source_dirs.keys()),
                "train_size": len(train_ds),
                "val_size": len(val_ds),
                "test_size": len(test_ds),
                "epoch": epoch + 1,
                "total_epochs": EPOCHS,
                "best_val_acc": round(best_acc, 5),
                "best_val_macro_f1": round(best_f1, 5),
                "history": history,
            }
        )

    # Final Test + 3-view TTA
    model.load_state_dict(best_wts)
    model = model.to(device)
    test_acc, test_f1 = evaluate(model, test_loader)

    tight = max(16, int(round(IMG_SIZE * 0.88)))
    tta_tfs = [
        eval_tf,
        transforms.Compose([transforms.Resize(resize_e), transforms.CenterCrop(IMG_SIZE), transforms.RandomHorizontalFlip(1.0), transforms.ToTensor(), transforms.Normalize(mean, std)]),
        transforms.Compose([transforms.Resize(resize_e), transforms.CenterCrop(tight), transforms.Resize((IMG_SIZE, IMG_SIZE)), transforms.ToTensor(), transforms.Normalize(mean, std)]),
    ]
    probs_all, t_targets = [], []
    with torch.no_grad():
        for vi, tf in enumerate(tta_tfs):
            vds = copy.copy(test_ds)
            vds.transform = tf
            vl = DataLoader(vds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=use_amp)
            ch = []
            for x, y in vl:
                x = x.to(device, non_blocking=use_amp)
                with torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                    ch.append(torch.softmax(model(x).float(), dim=1).cpu().numpy())
                if vi == 0:
                    t_targets.extend(y.tolist())
            probs_all.append(np.concatenate(ch, axis=0))
    t_preds = np.mean(probs_all, axis=0).argmax(axis=1).tolist()
    tta_acc = sum(int(a == b) for a, b in zip(t_preds, t_targets)) / max(1, len(t_targets))
    tta_f1 = float(f1_score(t_targets, t_preds, average="macro", zero_division=0))
    report = classification_report(t_targets, t_preds, target_names=class_names, output_dict=True, zero_division=0)
    per_class_f1 = {c: round(float(report[c]["f1-score"]), 4) for c in class_names if c in report}

    trained_at = datetime.now(timezone.utc).isoformat()
    torch.save(
        {
            "model_state": {k: v.cpu() for k, v in model.state_dict().items()},
            "class_names": class_names,
            "arch": ARCH,
            "backend": "timm",
            "img_size": IMG_SIZE,
            "mean": list(mean),
            "std": list(std),
            "val_acc": float(best_acc),
            "val_macro_f1": float(best_f1),
            "test_acc": float(test_acc),
            "test_macro_f1": float(test_f1),
            "test_tta_acc": float(tta_acc),
            "test_tta_macro_f1": float(tta_f1),
            "trained_at": trained_at,
        },
        R2_MODEL,
    )

    # Compare Round 2 vs Round 1 and promote the winner to /content/waste_classifier.pth
    r1_score = (-1.0, -1.0)
    r1_meta = None
    if R1_MODEL.exists():
        r1_ckpt = torch.load(R1_MODEL, map_location="cpu", weights_only=True)
        r1_meta = {k: v for k, v in r1_ckpt.items() if k != "model_state"}
        r1_score = (float(r1_ckpt.get("test_tta_macro_f1", -1.0)), float(r1_ckpt.get("test_tta_acc", -1.0)))

    r2_score = (float(tta_f1), float(tta_acc))
    winner = "round2" if r2_score >= r1_score else "round1"
    shutil.copy2(R2_MODEL if winner == "round2" else R1_MODEL, BEST_MODEL)

    final_cmp = {
        "status": "done",
        "winner": winner,
        "elapsed_minutes": round((time.time() - t_start) / 60.0, 2),
        "sources": list(source_dirs.keys()),
        "train_size": len(train_ds),
        "val_size": len(val_ds),
        "test_size": len(test_ds),
        "round1": r1_meta,
        "round2": {
            "arch": ARCH,
            "img_size": IMG_SIZE,
            "best_val_acc": round(best_acc, 5),
            "best_val_macro_f1": round(best_f1, 5),
            "test_acc": round(test_acc, 5),
            "test_macro_f1": round(test_f1, 5),
            "test_tta_acc": round(tta_acc, 5),
            "test_tta_macro_f1": round(tta_f1, 5),
            "per_class_f1": per_class_f1,
        },
        "history": history,
    }
    PROGRESS_JSON.write_text(json.dumps(final_cmp, indent=2, ensure_ascii=False), encoding="utf-8")
    FINAL_CMP_JSON.write_text(json.dumps(final_cmp, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"DONE R2 | winner={winner} | tta_acc={tta_acc:.4f} tta_f1={tta_f1:.4f}")

    try:
        from google.colab import files
        files.download(str(BEST_MODEL))
    except Exception as exc:
        print(f"Manual download: {BEST_MODEL} ({exc})")


if __name__ == "__main__":
    main()
