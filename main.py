"""FastAPI server serving the bespoke WasteProcessor web application."""

from __future__ import annotations

import argparse
import io
import os
from pathlib import Path
import time
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps
import uvicorn

from ai_processor import AIModel, WasteExpert

WEB_DIR = Path(__file__).resolve().parent / "web"


def _read_uploaded_rgb(raw_bytes: bytes) -> Image.Image:
    try:
        with Image.open(io.BytesIO(raw_bytes)) as opened:
            return ImageOps.exif_transpose(opened).convert("RGB").copy()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Tệp ảnh không hợp lệ: {exc}") from exc


def create_app(
    ai_bot: AIModel | None = None,
    expert: WasteExpert | None = None,
) -> FastAPI:
    bot = ai_bot
    waste_expert = expert or WasteExpert()

    app = FastAPI(title="WasteProcessor API", version="2.0.0")

    if WEB_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

    @app.get("/")
    async def index() -> FileResponse:
        index_path = WEB_DIR / "index.html"
        if not index_path.exists():
            raise HTTPException(status_code=404, detail="Không tìm thấy giao diện web/index.html")
        return FileResponse(str(index_path))

    @app.get("/api/status")
    async def api_status() -> dict[str, Any]:
        loaded = bool(bot is not None and bot.loaded)
        metadata = dict(bot.metadata) if bot is not None else {"loaded": False, "device": "cpu"}
        classes = list(bot.class_names) if loaded and bot is not None else []
        return {
            "loaded": loaded,
            "metadata": metadata,
            "classes": classes,
            "guide": waste_expert.all_entries(),
        }

    @app.post("/api/predict")
    async def api_predict(
        file: UploadFile = File(...),
        use_tta: bool = Form(True),
    ) -> dict[str, Any]:
        if bot is None or not bot.loaded:
            raise HTTPException(
                status_code=503,
                detail="Chưa tải được mô hình AI (waste_classifier.pth).",
            )
        raw = await file.read()
        rgb = _read_uploaded_rgb(raw)

        t0 = time.perf_counter()
        probs = bot.predict_probs(rgb, use_tta=bool(use_tta))
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        if not probs:
            raise HTTPException(status_code=500, detail="Không thể suy luận trên ảnh này.")

        ranked = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
        top_label, top_conf = ranked[0]
        guidance = waste_expert.consult(top_label)

        top_k = []
        for lbl, p in ranked[:5]:
            info = waste_expert.consult(lbl)
            top_k.append(
                {
                    "label_en": lbl,
                    "name": info["name"],
                    "type": info["type"],
                    "group_key": info["group_key"],
                    "confidence": float(p),
                }
            )

        return {
            "loaded": True,
            "prediction": {"label_en": top_label, "confidence": float(top_conf)},
            "guidance": guidance,
            "top_k": top_k,
            "probs": {k: float(v) for k, v in probs.items()},
            "inference_ms": elapsed_ms,
            "use_tta": bool(use_tta),
            "device": str(bot.device),
        }

    @app.post("/api/predict-batch")
    async def api_predict_batch(
        files: list[UploadFile] = File(...),
        use_tta: bool = Form(True),
    ) -> dict[str, Any]:
        if bot is None or not bot.loaded:
            raise HTTPException(
                status_code=503,
                detail="Chưa tải được mô hình AI (waste_classifier.pth).",
            )
        items: list[dict[str, Any]] = []
        recyclable = 0
        hazardous = 0
        organic = 0

        for uf in files:
            fname = Path(uf.filename or "image.jpg").name
            try:
                raw = await uf.read()
                rgb = _read_uploaded_rgb(raw)
                label_en, conf = bot.predict(rgb, use_tta=bool(use_tta))
                info = waste_expert.consult(label_en)
                if info["group_key"] == "recyclable":
                    recyclable += 1
                elif info["group_key"] in ("hazardous", "ewaste"):
                    hazardous += 1
                elif info["group_key"] == "organic":
                    organic += 1
                items.append(
                    {
                        "filename": fname,
                        "label_en": label_en,
                        "name": info["name"],
                        "type": info["type"],
                        "group_key": info["group_key"],
                        "confidence": float(conf),
                        "bin_color": info["bin_color"],
                    }
                )
            except Exception as exc:
                items.append(
                    {
                        "filename": fname,
                        "label_en": "error",
                        "name": "Lỗi đọc ảnh",
                        "type": "N/A",
                        "group_key": "unknown",
                        "confidence": 0.0,
                        "bin_color": str(getattr(exc, "detail", exc)),
                    }
                )

        return {
            "summary": {
                "total": len(items),
                "recyclable": recyclable,
                "hazardous": hazardous,
                "organic": organic,
            },
            "items": items,
        }

    return app


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Chạy ứng dụng web WasteProcessor (FastAPI).")
    parser.add_argument(
        "--model",
        type=str,
        default=os.environ.get("WASTE_MODEL_PATH", "waste_classifier.pth"),
        help="Đường dẫn tới file model .pth",
    )
    parser.add_argument("--server-name", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    print("Đang khởi động WasteProcessor Web UI...")
    ai_bot = AIModel(model_path=args.model)
    app = create_app(ai_bot=ai_bot, expert=WasteExpert())
    uvicorn.run(app, host=args.server_name, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
