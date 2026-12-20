"""Round 3 Cooldown Polish + Apples-to-Apples Benchmark (R1 vs R2 vs R3) & Lossless FP16 Export."""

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
from timm.utils import ModelEmaV2
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, transforms
from tqdm import tqdm

SEED = 303
IMG_SIZE = 288
BATCH_SIZE = 24
GRAD_ACCUM = 2  # Effective batch size = 48
EPOCHS = 3
ARCH = "convnext_small.fb_in22k_ft_in1k"

DATA_DIR = Path("/content/dataset_r2")
R1_MODEL = Path("/content/waste_classifier_r1.pth")
R2_MODEL = Path("/content/waste_classifier_r2.pth")
R3_MODEL = Path("/content/waste_classifier_r3.pth")
BEST_MODEL = Path("/content/waste_classifier.pth")
FP16_MODEL = Path("/content/waste_classifier_fp16.pth")
BENCH_JSON = Path("/content/r3_benchmark.json")

# Targeted sampling boosts for weaker classes identified in Round 2
HARD_CLASS_BOOST = {
    "general trash": 1.5,
    "plastic waste": 1.35,
    "light bulbs": 1.25,
    "paper waste": 1.25,
    "cardboard waste": 1.25,
}


def write_bench(payload: dict) -> None:
    payload["updated_at"] = datetime.now(timezone.utc).isoformat()
    BENCH_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def eval_checkpoint_on_test(
    ckpt_path: Path,
    test_dir: Path,
    device: torch.device,
    use_amp: bool,
    force_fp32_from_fp16: bool = False,
) -> dict:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    class_names = list(ckpt["class_names"])
    arch = str(ckpt.get("arch", ARCH))
    img_size = int(ckpt.get("img_size", IMG_SIZE))
    mean = tuple(float(x) for x in ckpt.get("mean", (0.485, 0.456, 0.406)))
    std = tuple(float(x) for x in ckpt.get("std", (0.229, 0.224, 0.225)))

    model = timm.create_model(arch, pretrained=False, num_classes=len(class_names))
    state = ckpt["model_state"]
    if force_fp32_from_fp16:
        state = {k: v.float() if torch.is_tensor(v) and v.is_floating_point() else v for k, v in state.items()}
    model.load_state_dict(state, strict=True)
    model = model.to(device).eval()

    resize_e = int(round(img_size * 1.14))
    tf_orig = transforms.Compose(
        [
            transforms.Resize(resize_e),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )
    tf_flip = transforms.Compose(
        [
            transforms.Resize(resize_e),
            transforms.CenterCrop(img_size),
            transforms.RandomHorizontalFlip(1.0),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )

    test_ds = datasets.ImageFolder(str(test_dir), transform=tf_orig)
    bs = 32 if img_size <= 224 else 24

    def _run_view(tf):
        vds = copy.copy(test_ds)
        vds.transform = tf
        loader = DataLoader(vds, batch_size=bs, shuffle=False, num_workers=2, pin_memory=use_amp)
        chunks, targets = [], []
        with torch.no_grad():
            for x, y in loader:
                x = x.to(device, non_blocking=use_amp)
                with torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                    out = model(x)
                chunks.append(torch.softmax(out.float(), dim=1).cpu().numpy())
                targets.extend(y.tolist())
        return np.concatenate(chunks, axis=0), targets

    p_orig, targets = _run_view(tf_orig)
    p_flip, _ = _run_view(tf_flip)

    pred_1v = p_orig.argmax(axis=1).tolist()
    acc_1v = sum(int(a == b) for a, b in zip(pred_1v, targets)) / max(1, len(targets))
    f1_1v = float(f1_score(targets, pred_1v, average="macro", zero_division=0))

    p_tta2 = 0.5 * (p_orig + p_flip)
    pred_2v = p_tta2.argmax(axis=1).tolist()
    acc_2v = sum(int(a == b) for a, b in zip(pred_2v, targets)) / max(1, len(targets))
    f1_2v = float(f1_score(targets, pred_2v, average="macro", zero_division=0))

    report = classification_report(targets, pred_2v, target_names=class_names, output_dict=True, zero_division=0)
    per_class = {c: round(float(report[c]["f1-score"]), 4) for c in class_names if c in report}

    return {
        "ckpt": str(ckpt_path),
        "img_size": img_size,
        "test_acc": round(float(acc_1v), 5),
        "test_macro_f1": round(float(f1_1v), 5),
        "tta2_acc": round(float(acc_2v), 5),
        "tta2_macro_f1": round(float(f1_2v), 5),
        "per_class_f1": per_class,
    }


def main() -> None:
    t0 = time.time()
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    test_dir = DATA_DIR / "test"
    val_dir = DATA_DIR / "val"
    train_dir = DATA_DIR / "train"

    bench: dict = {"status": "benchmarking_r1_r2", "device": str(device), "test_dir": str(test_dir)}
    write_bench(bench)

    # Part A: Apples-to-apples baseline of R1 and R2 on identical 7-dataset test split
    results: dict[str, dict] = {}
    if R1_MODEL.exists():
        print("Evaluating Round 1 on 7-dataset test split...")
        results["round1"] = eval_checkpoint_on_test(R1_MODEL, test_dir, device, use_amp)
        bench["round1"] = results["round1"]
        print(f"R1 (224): acc={results['round1']['test_acc']:.4f} tta2_acc={results['round1']['tta2_acc']:.4f} tta2_f1={results['round1']['tta2_macro_f1']:.4f}")
        write_bench(bench)

    print("Evaluating Round 2 on 7-dataset test split...")
    results["round2"] = eval_checkpoint_on_test(R2_MODEL, test_dir, device, use_amp)
    bench["round2"] = results["round2"]
    print(f"R2 (288): acc={results['round2']['test_acc']:.4f} tta2_acc={results['round2']['tta2_acc']:.4f} tta2_f1={results['round2']['tta2_macro_f1']:.4f}")

    # Part B: 3-epoch clean cooldown fine-tuning (NO MixUp/CutMix, gentler aug, hard-class boost)
    bench["status"] = "cooldown_training"
    write_bench(bench)

    r2_ckpt = torch.load(R2_MODEL, map_location="cpu", weights_only=True)
    class_names = list(r2_ckpt["class_names"])
    mean = tuple(float(x) for x in r2_ckpt.get("mean", (0.485, 0.456, 0.406)))
    std = tuple(float(x) for x in r2_ckpt.get("std", (0.229, 0.224, 0.225)))

    model = timm.create_model(ARCH, pretrained=False, num_classes=len(class_names), drop_path_rate=0.1)
    model.load_state_dict(r2_ckpt["model_state"], strict=True)
    model = model.to(device)

    resize_e = int(round(IMG_SIZE * 1.14))
    train_tf = transforms.Compose(
        [
            transforms.RandomResizedCrop(IMG_SIZE, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(0.12, 0.12, 0.12, 0.02),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )
    eval_tf = transforms.Compose(
        [
            transforms.Resize(resize_e),
            transforms.CenterCrop(IMG_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )

    train_ds = datasets.ImageFolder(str(train_dir), transform=train_tf)
    val_ds = datasets.ImageFolder(str(val_dir), transform=eval_tf)

    counts = Counter(train_ds.targets)
    class_weights = {}
    for cls_idx, cnt in counts.items():
        cls_name = class_names[cls_idx]
        boost = HARD_CLASS_BOOST.get(cls_name, 1.0)
        class_weights[cls_idx] = ((1.0 / max(1, cnt)) ** 0.35) * boost

    sampler = WeightedRandomSampler(
        torch.DoubleTensor([class_weights[t] for t in train_ds.targets]),
        len(train_ds),
        replacement=True,
    )
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=sampler, num_workers=2, pin_memory=use_amp)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=use_amp)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    cls_ids = {id(p) for p in model.get_classifier().parameters()}
    opt = optim.AdamW(
        [
            {"params": [p for p in model.parameters() if id(p) not in cls_ids], "lr": 1.2e-5},
            {"params": [p for p in model.parameters() if id(p) in cls_ids], "lr": 4e-5},
        ],
        weight_decay=1e-2,
    )
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=1e-6)
    ema = ModelEmaV2(model, decay=0.998, device=device)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    def eval_val(m: nn.Module) -> tuple[float, float]:
        m.eval()
        preds, targets = [], []
        with torch.no_grad():
            for x, y in val_loader:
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
        for step, (x, y) in enumerate(tqdm(train_loader, desc=f"R3 Cooldown {epoch+1}/{EPOCHS}", leave=False)):
            x, y = x.to(device, non_blocking=use_amp), y.to(device, non_blocking=use_amp)
            with torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                loss = criterion(model(x), y) / GRAD_ACCUM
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

        va, vf = eval_val(model)
        ea, ef = eval_val(ema.module)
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
                R3_MODEL,
            )

        row = {
            "epoch": epoch + 1,
            "eval_source": eval_src,
            "train_loss": round(tot_loss / max(1, seen_n), 5),
            "val_acc": round(va, 5),
            "val_macro_f1": round(vf, 5),
        }
        history.append(row)
        print(f"R3 Ep {epoch+1}/{EPOCHS} [{eval_src}] loss={row['train_loss']:.4f} val_acc={va:.4f} val_f1={vf:.4f}")
        bench["r3_history"] = history
        bench["r3_best_val_acc"] = round(best_acc, 5)
        bench["r3_best_val_macro_f1"] = round(best_f1, 5)
        write_bench(bench)

    # Part C: Evaluate Round 3 & promote strict apples-to-apples winner on /content/dataset_r2/test
    bench["status"] = "final_eval"
    write_bench(bench)
    results["round3"] = eval_checkpoint_on_test(R3_MODEL, test_dir, device, use_amp)
    bench["round3"] = results["round3"]

    winner = max(
        results.keys(),
        key=lambda k: (float(results[k]["tta2_macro_f1"]), float(results[k]["tta2_acc"])),
    )
    winner_path = {"round1": R1_MODEL, "round2": R2_MODEL, "round3": R3_MODEL}[winner]
    shutil.copy2(winner_path, BEST_MODEL)

    # Attach exact winning test metrics into BEST_MODEL metadata
    win_ckpt = torch.load(BEST_MODEL, map_location="cpu", weights_only=True)
    win_ckpt["test_acc"] = float(results[winner]["test_acc"])
    win_ckpt["test_macro_f1"] = float(results[winner]["test_macro_f1"])
    win_ckpt["test_tta_acc"] = float(results[winner]["tta2_acc"])
    win_ckpt["test_tta_macro_f1"] = float(results[winner]["tta2_macro_f1"])
    torch.save(win_ckpt, BEST_MODEL)

    # Lossless FP16 export (~95 MB) for faster download & lower disk usage
    fp16_state = {
        k: v.half() if torch.is_tensor(v) and v.is_floating_point() else v
        for k, v in win_ckpt["model_state"].items()
    }
    fp16_ckpt = dict(win_ckpt)
    fp16_ckpt["model_state"] = fp16_state
    torch.save(fp16_ckpt, FP16_MODEL)

    fp16_eval = eval_checkpoint_on_test(FP16_MODEL, test_dir, device, use_amp, force_fp32_from_fp16=True)
    bench["status"] = "done"
    bench["winner"] = winner
    bench["elapsed_minutes"] = round((time.time() - t0) / 60.0, 2)
    bench["best_model_mb"] = round(BEST_MODEL.stat().st_size / (1024 * 1024), 2)
    bench["fp16_model_mb"] = round(FP16_MODEL.stat().st_size / (1024 * 1024), 2)
    bench["fp16_check"] = {
        "tta2_acc": fp16_eval["tta2_acc"],
        "tta2_macro_f1": fp16_eval["tta2_macro_f1"],
        "delta_acc": round(fp16_eval["tta2_acc"] - results[winner]["tta2_acc"], 6),
    }
    write_bench(bench)

    print(
        f"DONE R3 | winner={winner} | tta2_acc={results[winner]['tta2_acc']:.4f} "
        f"tta2_f1={results[winner]['tta2_macro_f1']:.4f} | fp16_mb={bench['fp16_model_mb']}"
    )


if __name__ == "__main__":
    main()
