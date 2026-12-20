"""Automated verification tests for WasteProcessor v2."""

from __future__ import annotations

import ast
import io
import json
from pathlib import Path
import subprocess
import sys

from fastapi.testclient import TestClient
import numpy as np
from PIL import Image
import pytest
import torch
from torchvision import models

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ai_processor import AIModel, WasteExpert
import main as app_main
from prepare_dataset import prepare_dataset
from waste_taxonomy import CANONICAL_CLASSES, normalize_raw_label


def _make_rgb_image(path: Path, color: tuple[int, int, int], size: tuple[int, int] = (64, 64), mode: str = "RGB") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if mode == "RGBA":
        img = Image.new("RGBA", size, (*color, 180))
    else:
        img = Image.new(mode, size, color)
    img.save(path)


def test_waste_taxonomy_and_expert():
    assert len(CANONICAL_CLASSES) == 12
    mappings = {
        "E-waste": "E-waste",
        "e_waste": "E-waste",
        "automobile wastes": "automobile wastes",
        "battery": "battery waste",
        "batteries": "battery waste",
        "cardboard": "cardboard waste",
        "trash": "general trash",
        "Miscellaneous Trash": "general trash",
        "brown-glass": "glass waste",
        "green-glass": "glass waste",
        "white-glass": "glass waste",
        "light bulbs": "light bulbs",
        "metal": "metal waste",
        "biological": "organic waste",
        "Food Organics": "organic waste",
        "Vegetation": "organic waste",
        "paper": "paper waste",
        "plastic": "plastic waste",
        "clothes": "textile waste",
        "shoes": "textile waste",
        "Textile Trash": "textile waste",
        # household30 & ewaste10 labels
        "keyboard": "E-waste",
        "microwave": "E-waste",
        "mobile": "E-waste",
        "mouse": "E-waste",
        "PCB": "E-waste",
        "printer": "E-waste",
        "television": "E-waste",
        "washing_machine": "E-waste",
        "cardboard_boxes": "cardboard waste",
        "styrofoam_cups": "general trash",
        "glass_beverage_bottles": "glass waste",
        "aluminum_soda_cans": "metal waste",
        "coffee_grounds": "organic waste",
        "eggshells": "organic waste",
        "newspaper": "paper waste",
        "plastic_water_bottles": "plastic waste",
    }
    for raw, expected in mappings.items():
        assert normalize_raw_label(raw) == expected, f"Failed mapping for {raw}"

    expert = WasteExpert()
    assert len(expert.all_entries()) == 12
    for cls in CANONICAL_CLASSES:
        info = expert.consult(cls)
        assert info["name"]
        assert info["type"]
        assert info["bin_color"]
        assert info["disposal"]
        assert info["eco_tip"]
        assert info["badge_color"].startswith("#")

    unknown = expert.consult("completely_unknown_item")
    assert unknown["label_en"] == "unknown"
    assert unknown["name"] == "Chưa xác định"
    assert unknown["type"] == "N/A"


def test_prepare_dataset_dedup_corrupt_and_split(tmp_path: Path):
    src_a = tmp_path / "src_a"
    src_b = tmp_path / "src_b"
    out_dir = tmp_path / "prepared"

    # Class 1: 6 unique plastic images + 1 exact duplicate + 1 RGBA PNG + 1 corrupt file
    for i in range(6):
        _make_rgb_image(src_a / "plastic" / f"p_{i}.png", (10 + i * 20, 40, 200), size=(700, 350))
    # Exact duplicate of p_0.png in src_b under a different raw folder name
    (src_b / "plastic waste").mkdir(parents=True, exist_ok=True)
    (src_b / "plastic waste" / "dup_p0.png").write_bytes((src_a / "plastic" / "p_0.png").read_bytes())
    # RGBA PNG
    _make_rgb_image(src_b / "plastic waste" / "rgba.png", (90, 120, 240), size=(200, 200), mode="RGBA")
    # Corrupt file
    (src_a / "plastic" / "corrupt.jpg").write_bytes(b"not-a-valid-jpeg")

    # Class 2: 5 unique biological/organic images
    for i in range(5):
        _make_rgb_image(src_a / "biological" / f"b_{i}.jpg", (30, 100 + i * 25, 40), size=(120, 120))

    # Nested household30-style default/ & real_world/ folders + skipped standardized_256 duplicate folder
    _make_rgb_image(src_b / "coffee_grounds" / "default" / "cg1.png", (80, 50, 30), size=(90, 90))
    _make_rgb_image(src_b / "coffee_grounds" / "real_world" / "cg2.png", (95, 60, 35), size=(90, 90))
    _make_rgb_image(src_b / "standardized_256" / "plastic" / "skip_me.jpg", (200, 10, 10), size=(256, 256))

    summary = prepare_dataset(
        source_dirs={"src_a": src_a, "src_b": src_b},
        output_dir=out_dir,
        val_ratio=0.2,
        test_ratio=0.2,
        max_per_class=0,
        max_image_size=512,
        seed=42,
        workers=2,
    )

    assert summary["duplicates_removed"] == 1
    assert summary["corrupt_skipped"] == 1
    assert summary["total_images"] == 14  # 6 + 1 RGBA plastic + 5 organic + 2 nested coffee_grounds (skip standardized_256)
    assert summary["total_per_split"]["train"] > 0
    assert summary["total_per_split"]["val"] > 0
    assert summary["total_per_split"]["test"] > 0
    assert (out_dir / "dataset_summary.json").exists()

    # Check longest edge was resized <= 512 and mode is RGB JPEG
    for jpg in out_dir.rglob("*.jpg"):
        with Image.open(jpg) as im:
            assert im.mode == "RGB"
            assert max(im.size) <= 512


def test_train_resume_and_inference_roundtrip(tmp_path: Path):
    ds_dir = tmp_path / "ds"
    out_dir = tmp_path / "outputs"
    model_path = tmp_path / "waste_classifier.pth"
    classes = ["battery waste", "glass waste", "plastic waste"]

    for split, per_cls in [("train", 4), ("val", 2), ("test", 2)]:
        for ci, cls in enumerate(classes):
            for i in range(per_cls):
                color = (
                    (200, 20 + i * 10, 20)
                    if ci == 0
                    else (20, 200, 20 + i * 10)
                    if ci == 1
                    else (20 + i * 10, 20, 200)
                )
                _make_rgb_image(ds_dir / split / cls / f"{i}.jpg", color, size=(64, 64))

    cmd = [
        sys.executable,
        str(ROOT / "train_model.py"),
        "--data-dir",
        str(ds_dir),
        "--save-path",
        str(model_path),
        "--output-dir",
        str(out_dir),
        "--arch",
        "resnet18",
        "--no-pretrained",
        "--img-size",
        "64",
        "--epochs",
        "2",
        "--warmup-epochs",
        "1",
        "--batch-size",
        "4",
        "--num-workers",
        "0",
        "--no-mixup",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"Training failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"

    assert model_path.exists()
    assert (out_dir / "metrics.json").exists()
    assert (out_dir / "progress.json").exists()
    assert (out_dir / "training_curves.png").exists()
    assert (out_dir / "confusion_matrix.png").exists()
    assert (out_dir / "checkpoint_last.pth").exists()

    # Test --init-weights warm-start for 1 epoch
    r2_model_path = tmp_path / "waste_classifier_r2.pth"
    r2_out_dir = tmp_path / "outputs_r2"
    cmd_warm = cmd.copy()
    cmd_warm[cmd_warm.index(str(model_path))] = str(r2_model_path)
    cmd_warm[cmd_warm.index(str(out_dir))] = str(r2_out_dir)
    cmd_warm[cmd_warm.index("2")] = "1"
    cmd_warm[cmd_warm.index("1")] = "0"
    cmd_warm.extend(["--init-weights", str(model_path)])
    res_warm = subprocess.run(cmd_warm, capture_output=True, text=True, check=False)
    assert res_warm.returncode == 0, f"Warm-start failed:\nSTDOUT:\n{res_warm.stdout}\nSTDERR:\n{res_warm.stderr}"
    assert r2_model_path.exists()
    assert json.loads((r2_out_dir / "progress.json").read_text(encoding="utf-8"))["status"] == "done"

    # Test --resume for 1 extra epoch
    cmd_resume = cmd.copy()
    cmd_resume[cmd_resume.index("2")] = "3"
    cmd_resume.extend(["--resume", str(out_dir / "checkpoint_last.pth")])
    res2 = subprocess.run(cmd_resume, capture_output=True, text=True, check=False)
    assert res2.returncode == 0, f"Resume failed:\nSTDOUT:\n{res2.stdout}\nSTDERR:\n{res2.stderr}"
    metrics = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["epochs_completed"] == 3

    # Test AIModel inference on RGB, RGBA, Grayscale, and NumPy with TTA on/off
    bot = AIModel(str(model_path))
    assert bot.loaded is True
    assert bot.metadata["arch"] == "resnet18"

    for sample in [
        Image.new("RGB", (80, 80), (200, 30, 30)),
        Image.new("RGBA", (80, 80), (30, 200, 30, 128)),
        Image.new("L", (80, 80), 120),
        np.full((80, 80, 3), 180, dtype=np.uint8),
    ]:
        for use_tta in (False, True):
            lbl, conf = bot.predict(sample, use_tta=use_tta)
            assert lbl in classes
            assert 0.0 <= conf <= 1.0
            top_k = bot.predict_top_k(sample, k=3, use_tta=use_tta)
            assert len(top_k) == 3

    # Test FastAPI web app & REST endpoints with loaded model
    expert = WasteExpert()
    app = app_main.create_app(bot, expert)
    client = TestClient(app)

    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "WasteProcessor" in r_home.text

    r_status = client.get("/api/status")
    assert r_status.status_code == 200
    status_json = r_status.json()
    assert status_json["loaded"] is True
    assert len(status_json["guide"]) == 12
    assert status_json["metadata"]["arch"] == "resnet18"

    buf_rgba = io.BytesIO()
    Image.new("RGBA", (80, 80), (20, 20, 200, 255)).save(buf_rgba, format="PNG")
    buf_rgba.seek(0)
    r_pred = client.post(
        "/api/predict",
        files={"file": ("sample.png", buf_rgba.getvalue(), "image/png")},
        data={"use_tta": "true"},
    )
    assert r_pred.status_code == 200
    pj = r_pred.json()
    assert pj["loaded"] is True
    assert pj["prediction"]["label_en"] in classes
    assert len(pj["top_k"]) == 3
    assert pj["inference_ms"] >= 0

    img_file = tmp_path / "batch_test.jpg"
    _make_rgb_image(img_file, (50, 150, 50), size=(64, 64))
    r_batch = client.post(
        "/api/predict-batch",
        files=[
            ("files", ("a.jpg", img_file.read_bytes(), "image/jpeg")),
            ("files", ("b.png", buf_rgba.getvalue(), "image/png")),
        ],
        data={"use_tta": "false"},
    )
    assert r_batch.status_code == 200
    bj = r_batch.json()
    assert bj["summary"]["total"] == 2
    assert len(bj["items"]) == 2

    # Missing model handled gracefully
    empty_client = TestClient(app_main.create_app(AIModel(str(tmp_path / "missing.pth")), expert))
    assert empty_client.get("/api/status").json()["loaded"] is False
    assert (
        empty_client.post(
            "/api/predict",
            files={"file": ("a.jpg", img_file.read_bytes(), "image/jpeg")},
        ).status_code
        == 503
    )


def test_legacy_resnet50_checkpoint_compatibility(tmp_path: Path):
    ckpt_path = tmp_path / "legacy_resnet50.pth"
    classes = ["battery waste", "paper waste"]
    m = models.resnet50(weights=None)
    m.fc = torch.nn.Linear(m.fc.in_features, len(classes))
    torch.save({"model_state": m.state_dict(), "class_names": classes}, ckpt_path)

    bot = AIModel(str(ckpt_path))
    assert bot.loaded is True
    assert "resnet50" in bot.metadata["arch"]
    lbl, conf = bot.predict(Image.new("RGB", (100, 100), (10, 20, 30)))
    assert lbl in classes
    assert 0.0 <= conf <= 1.0


def test_colab_notebook_valid_nbformat_and_syntax():
    nb_path = ROOT / "notebooks" / "train_waste_colab.ipynb"
    assert nb_path.exists()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert nb["metadata"].get("accelerator") == "GPU"

    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) >= 6
    for idx, cell in enumerate(code_cells):
        raw_src = "".join(cell["source"])
        cleaned_lines = [
            line for line in raw_src.splitlines() if not line.lstrip().startswith(("!", "%"))
        ]
        # Remove shell continuation lines after !python ... \
        py_lines = []
        skipping_cont = False
        for line in raw_src.splitlines():
            stripped = line.lstrip()
            if skipping_cont:
                skipping_cont = stripped.endswith("\\")
                continue
            if stripped.startswith(("!", "%")):
                skipping_cont = stripped.endswith("\\")
                continue
            py_lines.append(line)
        ast.parse("\n".join(py_lines), filename=f"colab_cell_{idx}.py")

    standalone_path = ROOT / "scripts" / "colab_train_standalone.py"
    assert standalone_path.exists()
    ast.parse(standalone_path.read_text(encoding="utf-8"), filename="colab_train_standalone.py")

    r2_path = ROOT / "scripts" / "colab_train_r2.py"
    assert r2_path.exists()
    ast.parse(r2_path.read_text(encoding="utf-8"), filename="colab_train_r2.py")

    r3_path = ROOT / "scripts" / "colab_r3_cooldown.py"
    assert r3_path.exists()
    ast.parse(r3_path.read_text(encoding="utf-8"), filename="colab_r3_cooldown.py")

    r4_path = ROOT / "scripts" / "colab_r4_swin_ensemble.py"
    assert r4_path.exists()
    ast.parse(r4_path.read_text(encoding="utf-8"), filename="colab_r4_swin_ensemble.py")

    kaggle_py = ROOT / "scripts" / "kaggle_train_ensemble.py"
    assert kaggle_py.exists()
    ast.parse(kaggle_py.read_text(encoding="utf-8"), filename="kaggle_train_ensemble.py")

    kaggle_nb_path = ROOT / "notebooks" / "train_waste_kaggle.ipynb"
    assert kaggle_nb_path.exists()
    knb = json.loads(kaggle_nb_path.read_text(encoding="utf-8"))
    assert knb["nbformat"] == 4
    assert knb["metadata"]["kaggle"]["isGpuEnabled"] is True


def test_fp16_and_ensemble_checkpoint_loading(tmp_path: Path):
    import timm

    classes = ["battery waste", "general trash", "plastic waste"]
    m1 = timm.create_model("resnet18", pretrained=False, num_classes=len(classes))
    m2 = timm.create_model("resnet18", pretrained=False, num_classes=len(classes))

    fp16_state1 = {k: v.half() if v.is_floating_point() else v for k, v in m1.state_dict().items()}
    fp16_state2 = {k: v.half() if v.is_floating_point() else v for k, v in m2.state_dict().items()}

    # 1. Single FP16 checkpoint
    single_path = tmp_path / "single_fp16.pth"
    torch.save(
        {
            "backend": "timm",
            "arch": "resnet18",
            "img_size": 64,
            "class_names": classes,
            "model_state": fp16_state1,
        },
        single_path,
    )
    bot_single = AIModel(str(single_path))
    assert bot_single.loaded is True
    assert bot_single.metadata["is_ensemble"] is False
    lbl, conf = bot_single.predict(Image.new("RGB", (80, 80), (20, 120, 60)), use_tta=True)
    assert lbl in classes and 0.0 <= conf <= 1.0

    # 2. 2-member FP16 ensemble checkpoint
    ens_path = tmp_path / "ensemble_fp16.pth"
    torch.save(
        {
            "backend": "timm_ensemble",
            "arch": "ensemble(resnet18@64 + resnet18@80)",
            "class_names": classes,
            "members": [
                {"arch": "resnet18", "img_size": 64, "weight": 0.6, "model_state": fp16_state1},
                {"arch": "resnet18", "img_size": 80, "weight": 0.4, "model_state": fp16_state2},
            ],
        },
        ens_path,
    )
    bot_ens = AIModel(str(ens_path))
    assert bot_ens.loaded is True
    assert bot_ens.metadata["is_ensemble"] is True
    assert bot_ens.metadata["num_members"] == 2
    for tta in (False, True):
        top_k = bot_ens.predict_top_k(Image.new("RGBA", (90, 90), (100, 40, 180, 220)), k=3, use_tta=tta)
        assert len(top_k) == 3
        assert top_k[0][0] in classes
