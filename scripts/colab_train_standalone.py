"""Standalone Google Colab GPU trainer for WasteProcessor v2 (12 classes, ConvNeXt-Small)."""
import copy
import hashlib
import os
import random
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

# 1. Install missing lightweight dependencies (keeps Colab's preinstalled CUDA PyTorch)
for pkg, mod in [("timm", "timm"), ("scikit-learn", "sklearn"), ("tqdm", "tqdm"), ("pillow", "PIL"), ("datasets", "datasets")]:
    try:
        __import__(mod)
    except ImportError:
        print(f"Installing {pkg}...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

import numpy as np
import timm
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image, ImageOps
from sklearn.metrics import f1_score
from timm.data import Mixup
from timm.loss import SoftTargetCrossEntropy
from timm.utils import ModelEmaV2
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, transforms
from tqdm import tqdm

# 2. Config & GPU check
SEED = 42
IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 12
WARMUP_EPOCHS = 2
MAX_PER_CLASS = 2500
MAX_IMAGE_SIZE = 512
ARCH = "convnext_small.fb_in22k_ft_in1k"
DATA_DIR = Path("/content/dataset")
RAW_DIR = DATA_DIR / "raw"
SAVE_PATH = Path("/content/waste_classifier.pth")

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
use_amp = device.type == "cuda"
print(f"Device: {device} | AMP: {use_amp} | PyTorch: {torch.__version__}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
else:
    print("WARNING: No CUDA GPU detected! Switch Runtime -> Change runtime type -> T4 GPU.")

# 3. Canonical 12-class taxonomy
CANONICAL_MAP = {
    "e waste": "E-waste", "ewaste": "E-waste", "electronic waste": "E-waste", "electronics": "E-waste",
    "automobile wastes": "automobile wastes", "automobile waste": "automobile wastes", "auto waste": "automobile wastes", "auto wastes": "automobile wastes",
    "battery waste": "battery waste", "battery": "battery waste", "batteries": "battery waste",
    "cardboard": "cardboard waste", "cardboard waste": "cardboard waste",
    "trash": "general trash", "general trash": "general trash", "miscellaneous trash": "general trash", "other": "general trash", "misc trash": "general trash",
    "glass waste": "glass waste", "glass": "glass waste", "brown glass": "glass waste", "green glass": "glass waste", "white glass": "glass waste",
    "light bulbs": "light bulbs", "light bulb": "light bulbs", "bulbs": "light bulbs", "bulb": "light bulbs",
    "metal waste": "metal waste", "metal": "metal waste",
    "organic waste": "organic waste", "organic": "organic waste", "biological": "organic waste", "food organics": "organic waste", "vegetation": "organic waste", "food waste": "organic waste",
    "paper waste": "paper waste", "paper": "paper waste",
    "plastic waste": "plastic waste", "plastic": "plastic waste",
    "textile waste": "textile waste", "textile trash": "textile waste", "textile": "textile waste", "clothes": "textile waste", "shoes": "textile waste", "clothing": "textile waste",
}
VALID_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
KAGGLE_SOURCES = {
    "custom9": "wasifmahmood01/custom-waste-classification-dataset",
    "garbage12": "mostafaabla/garbage-classification",
    "realwaste": "joebeachcapital/realwaste",
}
PRIORITY = {"realwaste": 0, "custom9": 1, "garbage12": 2, "hf_omasteam": 3}

def norm_label(raw):
    k = " ".join(raw.strip().lower().replace("_", " ").replace("-", " ").split())
    return CANONICAL_MAP.get(k)

# 4. Download datasets
RAW_DIR.mkdir(parents=True, exist_ok=True)
source_dirs = {}
failed_any = False

for name, slug in KAGGLE_SOURCES.items():
    ext_dir = RAW_DIR / name
    if ext_dir.exists() and any(ext_dir.iterdir()):
        source_dirs[name] = ext_dir
        print(f"Found cached {name}")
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
    except Exception as e:
        failed_any = True
        print(f"Failed {name}: {e}")

if failed_any or not source_dirs:
    try:
        from datasets import load_dataset
        hf_dir = RAW_DIR / "hf_omasteam"
        if not (hf_dir.exists() and any(hf_dir.iterdir())):
            print("Fallback: loading omasteam/waste-garbage-management-dataset from Hugging Face...")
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
    except Exception as e:
        print(f"HF fallback failed: {e}")

if not source_dirs:
    raise RuntimeError("No datasets could be downloaded.")

# 5. Collect, deduplicate (SHA-256), stratified split 80/10/10, standardize RGB JPEG
seen, records = set(), []
for src_name, src_path in source_dirs.items():
    for root, dirs, files in os.walk(src_path):
        dirs[:] = [d for d in dirs if not d.startswith(".") and d != "__MACOSX"]
        c = norm_label(Path(root).name)
        if not c:
            continue
        for fn in files:
            if fn.startswith(".") or fn.startswith("._"):
                continue
            fp = Path(root) / fn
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

print(f"Unique images found: {len(records)}")
rng = random.Random(SEED)
groups = defaultdict(list)
for r in records:
    groups[(r[1], r[2])].append(r)

splits = {"train": [], "val": [], "test": []}
for items in groups.values():
    rng.shuffle(items)
    n = len(items)
    if n < 3:
        splits["train"].extend(items)
        continue
    nt = max(1, int(round(n * 0.1)))
    nv = max(1, int(round(n * 0.1)))
    splits["test"].extend(items[:nt])
    splits["val"].extend(items[nt:nt + nv])
    splits["train"].extend(items[nt + nv:])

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
            picked.extend(by_s[s][:max(0, MAX_PER_CLASS - len(picked))])
        capped_train.extend(picked)
splits["train"] = capped_train

for sp in ("train", "val", "test"):
    d = DATA_DIR / sp
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True, exist_ok=True)

def save_img(args):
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
    results = list(tqdm(ex.map(save_img, tasks), total=len(tasks), desc="Standardize RGB"))
print(f"Saved {sum(results)}/{len(tasks)} standardized images.")
shutil.rmtree(RAW_DIR, ignore_errors=True)

# 6. Build model & loaders
train_ds_raw = datasets.ImageFolder(str(DATA_DIR / "train"))
class_names = list(train_ds_raw.classes)
num_classes = len(class_names)
model = timm.create_model(ARCH, pretrained=True, num_classes=num_classes, drop_path_rate=0.2)
cfg = getattr(model, "pretrained_cfg", None) or getattr(model, "default_cfg", None) or {}
mean = tuple(float(x) for x in cfg.get("mean", (0.485, 0.456, 0.406)))
std = tuple(float(x) for x in cfg.get("std", (0.229, 0.224, 0.225)))
model = model.to(device)

train_tf = transforms.Compose([
    transforms.RandomResizedCrop(IMG_SIZE, scale=(0.7, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.TrivialAugmentWide(),
    transforms.ColorJitter(0.2, 0.2, 0.2, 0.05),
    transforms.ToTensor(),
    transforms.Normalize(mean, std),
    transforms.RandomErasing(p=0.2),
])
resize_e = int(round(IMG_SIZE * 1.14))
eval_tf = transforms.Compose([
    transforms.Resize(resize_e),
    transforms.CenterCrop(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(mean, std),
])

train_ds = datasets.ImageFolder(str(DATA_DIR / "train"), transform=train_tf)
val_ds = datasets.ImageFolder(str(DATA_DIR / "val"), transform=eval_tf)
test_ds = datasets.ImageFolder(str(DATA_DIR / "test"), transform=eval_tf)
print(f"Splits: train={len(train_ds)} | val={len(val_ds)} | test={len(test_ds)} | classes={num_classes}")

cnts = Counter(train_ds.targets)
cw = {k: (1.0 / max(1, v)) ** 0.35 for k, v in cnts.items()}
sampler = WeightedRandomSampler(torch.DoubleTensor([cw[t] for t in train_ds.targets]), len(train_ds), replacement=True)
train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=sampler, num_workers=2, pin_memory=use_amp, drop_last=True)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=use_amp)
test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=use_amp)

eval_crit = nn.CrossEntropyLoss()
ce_crit = nn.CrossEntropyLoss(label_smoothing=0.1)
mixup_fn = Mixup(mixup_alpha=0.2, cutmix_alpha=0.5, prob=0.5, switch_prob=0.5, label_smoothing=0.1, num_classes=num_classes)
mixup_crit = SoftTargetCrossEntropy()
scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

cls_ids = {id(p) for p in model.get_classifier().parameters()}

def evaluate(m, loader):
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
ema = None

for epoch in range(EPOCHS):
    stage = 1 if epoch < WARMUP_EPOCHS else 2
    if epoch == 0:
        for p in model.parameters():
            p.requires_grad = id(p) in cls_ids
        opt = optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3, weight_decay=1e-2)
        sched = None
    elif epoch == WARMUP_EPOCHS:
        for p in model.parameters():
            p.requires_grad = True
        opt = optim.AdamW([
            {"params": [p for p in model.parameters() if id(p) not in cls_ids], "lr": 2.5e-5},
            {"params": [p for p in model.parameters() if id(p) in cls_ids], "lr": 1e-4},
        ], weight_decay=1e-2)
        sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, EPOCHS - WARMUP_EPOCHS), eta_min=1e-6)
        ema = ModelEmaV2(model, decay=0.999, device=device)

    model.train()
    tot_loss, seen_n = 0.0, 0
    for x, y in tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS} [S{stage}]", leave=False):
        x = x.to(device, non_blocking=use_amp)
        y = y.to(device, non_blocking=use_amp)
        opt.zero_grad(set_to_none=True)
        if stage == 2 and x.size(0) % 2 == 0:
            xm, ym = mixup_fn(x, y)
            with torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                loss = mixup_crit(model(xm), ym)
        else:
            with torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                loss = ce_crit(model(x), y)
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

    va, vf = evaluate(model, val_loader)
    chosen = model.state_dict()
    if ema is not None:
        ea, ef = evaluate(ema.module, val_loader)
        if (ef, ea) >= (vf, va):
            va, vf = ea, ef
            chosen = ema.module.state_dict()
    print(f"Epoch {epoch+1}/{EPOCHS} [S{stage}] loss={tot_loss/max(1,seen_n):.4f} val_acc={va:.4f} val_f1={vf:.4f}")
    if (vf, va) > (best_f1, best_acc):
        best_f1, best_acc = vf, va
        best_wts = copy.deepcopy({k: v.cpu() for k, v in chosen.items()})
        print(f"  -> New best! val_f1={best_f1:.4f} val_acc={best_acc:.4f}")

# 7. Final Test & 3-view TTA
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

print(f"DONE | test_acc={test_acc:.4f} test_f1={test_f1:.4f} | tta_acc={tta_acc:.4f} tta_f1={tta_f1:.4f}")

torch.save({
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
    "trained_at": datetime.now(timezone.utc).isoformat(),
}, SAVE_PATH)
print(f"Saved {SAVE_PATH} ({SAVE_PATH.stat().st_size / (1024*1024):.1f} MB)")

try:
    from google.colab import files
    files.download(str(SAVE_PATH))
except Exception as e:
    print(f"Manual download from Files pane: {SAVE_PATH} ({e})")
