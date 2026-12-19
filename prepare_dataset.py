"""Download, deduplicate, standardize, and split multi-source waste classification datasets."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import sys
import urllib.request
import zipfile

from PIL import Image, ImageOps
from tqdm import tqdm

from waste_taxonomy import CANONICAL_CLASSES, normalize_raw_label

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

KAGGLE_SOURCES: dict[str, str] = {
    "custom9": "wasifmahmood01/custom-waste-classification-dataset",
    "garbage12": "mostafaabla/garbage-classification",
    "realwaste": "joebeachcapital/realwaste",
    "household30": "alistairking/recyclable-and-household-waste-classification",
    "ewaste10": "akshat103/e-waste-image-dataset",
    "garbage_v2": "sumn2u/garbage-classification-v2",
    "trashnet": "feyzazkefe/trashnet",
}

HF_FALLBACK_SOURCE = ("hf_omasteam", "omasteam/waste-garbage-management-dataset")

# Priority order when soft-capping training images per class (real-world & diverse first).
SOURCE_PRIORITY: dict[str, int] = {
    "realwaste": 0,
    "ewaste10": 1,
    "household30": 2,
    "custom9": 3,
    "garbage12": 4,
    "garbage_v2": 5,
    "trashnet": 6,
    "hf_omasteam": 7,
}

# Subfolders to skip (e.g., pre-resized duplicate copies inside garbage_v2).
SKIP_DIRS: set[str] = {"__MACOSX", "standardized_256", "standardized_384"}
# Nested wrapper folders used by datasets like household30 (class/default/*.png, class/real_world/*.png).
NESTED_SPLIT_DIRS: set[str] = {"default", "real_world", "images"}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_file(url: str, dest: Path, label: str) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (WasteProcessor/2.0)"})
    with urllib.request.urlopen(req, timeout=120) as response:
        total = int(response.headers.get("Content-Length", 0) or 0)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("wb") as out_f, tqdm(
            total=total if total > 0 else None,
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
            desc=f"Tải {label}",
        ) as pbar:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                out_f.write(chunk)
                pbar.update(len(chunk))


def download_kaggle_source(name: str, slug: str, raw_root: Path) -> Path:
    extract_dir = raw_root / name
    if extract_dir.exists() and any(extract_dir.iterdir()):
        print(f"ℹ️ Đã có sẵn dữ liệu nguồn '{name}' tại {extract_dir}")
        return extract_dir

    zip_path = raw_root / f"{name}.zip"
    url = f"https://www.kaggle.com/api/v1/datasets/download/{slug}"
    print(f"⬇️ Đang tải nguồn '{name}' ({slug})...")
    _download_file(url, zip_path, name)

    extract_dir.mkdir(parents=True, exist_ok=True)
    print(f"📦 Đang giải nén {zip_path.name}...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_dir)
    zip_path.unlink(missing_ok=True)
    return extract_dir


def download_hf_fallback(raw_root: Path) -> Path:
    """Fallback downloader using Hugging Face datasets (lazy-imported)."""
    source_name, repo_id = HF_FALLBACK_SOURCE
    extract_dir = raw_root / source_name
    if extract_dir.exists() and any(extract_dir.iterdir()):
        return extract_dir

    print(f"⬇️ Fallback: đang tải '{repo_id}' từ Hugging Face...")
    from datasets import load_dataset  # Lazy import to keep base requirements lean

    ds = load_dataset(repo_id, split="train")
    label_feat = ds.features.get("label")
    names = getattr(label_feat, "names", None)

    extract_dir.mkdir(parents=True, exist_ok=True)
    for idx, row in enumerate(tqdm(ds, desc=f"Xuất {source_name}")):
        img = row["image"]
        raw_lbl = row["label"]
        label_str = names[raw_lbl] if names and isinstance(raw_lbl, int) else str(raw_lbl)
        canonical = normalize_raw_label(label_str)
        if not canonical:
            continue
        cls_dir = extract_dir / canonical
        cls_dir.mkdir(parents=True, exist_ok=True)
        rgb = ImageOps.exif_transpose(img).convert("RGB")
        rgb.save(cls_dir / f"hf_{idx:06d}.jpg", format="JPEG", quality=92)
    return extract_dir


def _collect_source_images(source_name: str, source_dir: Path) -> list[tuple[Path, str, str]]:
    """Recursively scan source_dir and return (image_path, canonical_class, source_name)."""
    items: list[tuple[Path, str, str]] = []
    for root, dirs, files in os.walk(source_dir):
        # Skip hidden, macOS metadata, and duplicate-resolution folders
        dirs[:] = [d for d in dirs if not d.startswith(".") and d not in SKIP_DIRS]
        root_path = Path(root)
        canonical = normalize_raw_label(root_path.name)
        if canonical is None and root_path.name.lower() in NESTED_SPLIT_DIRS:
            canonical = normalize_raw_label(root_path.parent.name)
        if canonical is None:
            continue
        for fname in files:
            if fname.startswith(".") or fname.startswith("._"):
                continue
            fpath = root_path / fname
            if fpath.suffix.lower() not in VALID_EXTENSIONS:
                continue
            items.append((fpath, canonical, source_name))
    return items


def _save_standardized_image(
    src_path: Path,
    dest_path: Path,
    max_image_size: int,
) -> bool:
    """Open, exif-transpose, convert to RGB, resize if larger than max_image_size, save JPEG."""
    try:
        with Image.open(src_path) as img:
            img = ImageOps.exif_transpose(img)
            img = img.convert("RGB")
            w, h = img.size
            longest = max(w, h)
            if max_image_size > 0 and longest > max_image_size:
                scale = max_image_size / float(longest)
                new_w = max(1, int(round(w * scale)))
                new_h = max(1, int(round(h * scale)))
                img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            img.save(dest_path, format="JPEG", quality=92, optimize=True)
        return True
    except Exception:
        return False


def _stratified_split(
    records: list[tuple[Path, str, str, str]],
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> dict[str, list[tuple[Path, str, str, str]]]:
    """Stratify records by (class_name, source_name) into train/val/test."""
    rng = random.Random(seed)
    groups: dict[tuple[str, str], list[tuple[Path, str, str, str]]] = defaultdict(list)
    for rec in records:
        _, cls_name, src_name, _ = rec
        groups[(cls_name, src_name)].append(rec)

    splits: dict[str, list[tuple[Path, str, str, str]]] = {
        "train": [],
        "val": [],
        "test": [],
    }
    for group_items in groups.values():
        group_items = list(group_items)
        rng.shuffle(group_items)
        n = len(group_items)
        if n == 1:
            splits["train"].extend(group_items)
            continue
        if n == 2:
            splits["train"].append(group_items[0])
            splits["test"].append(group_items[1])
            continue
        n_test = max(1, int(round(n * test_ratio))) if test_ratio > 0 else 0
        n_val = max(1, int(round(n * val_ratio))) if val_ratio > 0 else 0
        while n - n_test - n_val < 1:
            if n_val > 0:
                n_val -= 1
            elif n_test > 0:
                n_test -= 1
        splits["test"].extend(group_items[:n_test])
        splits["val"].extend(group_items[n_test : n_test + n_val])
        splits["train"].extend(group_items[n_test + n_val :])
    return splits


def _apply_train_cap(
    train_records: list[tuple[Path, str, str, str]],
    max_per_class: int,
    seed: int,
) -> tuple[list[tuple[Path, str, str, str]], int]:
    """Optionally cap train images per class, prioritizing real-world sources."""
    if max_per_class <= 0:
        return train_records, 0

    rng = random.Random(seed)
    by_class: dict[str, list[tuple[Path, str, str, str]]] = defaultdict(list)
    for rec in train_records:
        by_class[rec[1]].append(rec)

    kept: list[tuple[Path, str, str, str]] = []
    capped_out = 0
    for cls_name, items in by_class.items():
        if len(items) <= max_per_class:
            kept.extend(items)
            continue
        by_source: dict[str, list[tuple[Path, str, str, str]]] = defaultdict(list)
        for rec in items:
            by_source[rec[2]].append(rec)
        ordered_sources = sorted(
            by_source.keys(),
            key=lambda s: (SOURCE_PRIORITY.get(s, 99), s),
        )
        selected: list[tuple[Path, str, str, str]] = []
        for src in ordered_sources:
            src_items = list(by_source[src])
            rng.shuffle(src_items)
            need = max_per_class - len(selected)
            if need <= 0:
                break
            selected.extend(src_items[:need])
        capped_out += len(items) - len(selected)
        kept.extend(selected)
    return kept, capped_out


def prepare_dataset(
    source_dirs: dict[str, Path],
    output_dir: Path,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    max_per_class: int = 3000,
    max_image_size: int = 512,
    seed: int = 42,
    workers: int | None = None,
) -> dict:
    """Merge, deduplicate, stratify, validate, and write standardized dataset folders."""
    output_dir = Path(output_dir)
    for split in ("train", "val", "test"):
        split_dir = output_dir / split
        if split_dir.exists():
            shutil.rmtree(split_dir)
        split_dir.mkdir(parents=True, exist_ok=True)

    raw_items: list[tuple[Path, str, str]] = []
    for src_name, src_path in source_dirs.items():
        found = _collect_source_images(src_name, Path(src_path))
        print(f"🔎 Nguồn '{src_name}': tìm thấy {len(found)} ảnh hợp lệ")
        raw_items.extend(found)

    # Deduplicate by raw file SHA-256 to guarantee zero split leakage
    seen_hashes: set[str] = set()
    unique_records: list[tuple[Path, str, str, str]] = []
    duplicate_count = 0
    unreadable_hash_count = 0

    for fpath, cls_name, src_name in tqdm(raw_items, desc="Kiểm tra trùng lặp (SHA-256)"):
        try:
            digest = _sha256_file(fpath)
        except OSError:
            unreadable_hash_count += 1
            continue
        if digest in seen_hashes:
            duplicate_count += 1
            continue
        seen_hashes.add(digest)
        unique_records.append((fpath, cls_name, src_name, digest))

    splits = _stratified_split(unique_records, val_ratio=val_ratio, test_ratio=test_ratio, seed=seed)
    splits["train"], capped_out = _apply_train_cap(splits["train"], max_per_class=max_per_class, seed=seed)

    # Standardize and save images in parallel
    max_workers = workers or min(8, (os.cpu_count() or 2) * 2)
    corrupt_count = unreadable_hash_count
    counts: dict[str, dict[str, int]] = {split: Counter() for split in ("train", "val", "test")}
    source_counts: Counter[str] = Counter()

    tasks: list[tuple[str, str, str, Path, Path]] = []
    for split, recs in splits.items():
        for fpath, cls_name, src_name, digest in recs:
            dest_name = f"{src_name}_{digest[:12]}.jpg"
            dest_path = output_dir / split / cls_name / dest_name
            tasks.append((split, cls_name, src_name, fpath, dest_path))

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_map = {
            executor.submit(_save_standardized_image, fpath, dest_path, max_image_size): (
                split,
                cls_name,
                src_name,
            )
            for split, cls_name, src_name, fpath, dest_path in tasks
        }
        for future in tqdm(as_completed(future_map), total=len(future_map), desc="Chuẩn hóa ảnh RGB JPEG"):
            split, cls_name, src_name = future_map[future]
            ok = future.result()
            if ok:
                counts[split][cls_name] += 1
                source_counts[src_name] += 1
            else:
                corrupt_count += 1

    all_classes = sorted(
        {c for split_counts in counts.values() for c in split_counts.keys()} | set(CANONICAL_CLASSES)
    )
    active_classes = [c for c in all_classes if sum(counts[s].get(c, 0) for s in counts) > 0]
    summary = {
        "sources": list(source_dirs.keys()),
        "total_images": sum(sum(c.values()) for c in counts.values()),
        "total_per_split": {s: sum(c.values()) for s, c in counts.items()},
        "per_split_per_class": {
            s: {cls: int(counts[s].get(cls, 0)) for cls in active_classes}
            for s in ("train", "val", "test")
        },
        "source_counts": dict(source_counts),
        "duplicates_removed": duplicate_count,
        "corrupt_skipped": corrupt_count,
        "train_capped_removed": capped_out,
        "max_image_size": max_image_size,
        "max_per_class": max_per_class,
        "seed": seed,
    }
    summary_path = output_dir / "dataset_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n✅ Hoàn tất chuẩn bị dataset!")
    print(f"   • Tổng ảnh: {summary['total_images']} (train={summary['total_per_split']['train']}, val={summary['total_per_split']['val']}, test={summary['total_per_split']['test']})")
    print(f"   • Đã loại trùng: {duplicate_count} | Bỏ qua lỗi: {corrupt_count} | Giới hạn train: {capped_out}")
    print(f"   • Báo cáo chi tiết: {summary_path}")
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Tải và chuẩn bị dataset phân loại rác thải đa nguồn.")
    parser.add_argument("--output-dir", type=str, default="./dataset", help="Thư mục đầu ra (train/val/test).")
    parser.add_argument(
        "--sources",
        type=str,
        default="custom9,garbage12,realwaste,household30,ewaste10,garbage_v2,trashnet",
        help="Danh sách nguồn Kaggle cách nhau bởi dấu phẩy.",
    )
    parser.add_argument(
        "--local-dirs",
        nargs="*",
        default=None,
        help="Dùng thư mục dữ liệu local dạng NAME=PATH hoặc PATH thay vì tải mạng.",
    )
    parser.add_argument("--val-ratio", type=float, default=0.1, help="Tỉ lệ tập validation.")
    parser.add_argument("--test-ratio", type=float, default=0.1, help="Tỉ lệ tập test.")
    parser.add_argument(
        "--max-per-class",
        type=int,
        default=3500,
        help="Giới hạn mềm số ảnh train mỗi lớp (0 = không giới hạn).",
    )
    parser.add_argument("--max-image-size", type=int, default=512, help="Cạnh dài tối đa sau khi resize.")
    parser.add_argument("--seed", type=int, default=42, help="Seed ngẫu nhiên.")
    parser.add_argument("--workers", type=int, default=0, help="Số luồng xử lý ảnh (0 = tự động).")
    parser.add_argument("--keep-raw", action="store_true", help="Giữ lại thư mục raw sau khi chuẩn hóa.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    output_dir = Path(args.output_dir)
    raw_root = output_dir / "raw"
    source_dirs: dict[str, Path] = {}
    downloaded_raw = False

    if args.local_dirs:
        for idx, entry in enumerate(args.local_dirs):
            if "=" in entry:
                name, path_str = entry.split("=", 1)
            else:
                path_str = entry
                name = Path(path_str).name or f"local{idx}"
            p = Path(path_str)
            if not p.exists():
                print(f"❌ Không tìm thấy thư mục: {p}", file=sys.stderr)
                return 1
            source_dirs[name] = p
    else:
        downloaded_raw = True
        raw_root.mkdir(parents=True, exist_ok=True)
        requested = [s.strip() for s in args.sources.split(",") if s.strip()]
        failed_any = False
        for src_name in requested:
            if src_name not in KAGGLE_SOURCES:
                print(f"⚠️ Bỏ qua nguồn không rõ: {src_name}")
                continue
            try:
                source_dirs[src_name] = download_kaggle_source(src_name, KAGGLE_SOURCES[src_name], raw_root)
            except Exception as exc:
                failed_any = True
                print(f"⚠️ Lỗi tải nguồn Kaggle '{src_name}': {exc}")

        if failed_any or not source_dirs:
            try:
                hf_name, _ = HF_FALLBACK_SOURCE
                source_dirs[hf_name] = download_hf_fallback(raw_root)
            except Exception as exc:
                print(f"⚠️ Fallback Hugging Face cũng lỗi: {exc}")

        if not source_dirs:
            print("❌ Không tải được bất kỳ nguồn dữ liệu nào.", file=sys.stderr)
            return 1

    prepare_dataset(
        source_dirs=source_dirs,
        output_dir=output_dir,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        max_per_class=args.max_per_class,
        max_image_size=args.max_image_size,
        seed=args.seed,
        workers=args.workers or None,
    )

    if downloaded_raw and not args.keep_raw and raw_root.exists():
        print(f"🧹 Đang dọn dẹp thư mục tạm {raw_root}...")
        shutil.rmtree(raw_root, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
