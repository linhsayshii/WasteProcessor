# WasteProcessor v2 — Hệ Thống Phân Loại Rác Thải Thông Minh ♻️

Ứng dụng Trí tuệ nhân tạo (Deep Learning) nhận diện và phân loại **12 nhóm rác thải** qua hình ảnh tĩnh, webcam trực tiếp và phân tích hàng loạt. Hệ thống đưa ra hướng dẫn phân loại, màu thùng rác khuyến nghị và mẹo bảo vệ môi trường bằng tiếng Việt.

---

## ✨ Điểm Mới & Tính Năng Nổi Bật

- **🧠 Độ chính xác cao với `ConvNeXt-Small` (`timm`, pretrained ImageNet-22k)**:
  - Huấn luyện **2 giai đoạn (2-stage)**: Warmup đóng băng backbone → Fine-tune toàn bộ mạng với **Differential Learning Rate** + `CosineAnnealingLR`.
  - Chống overfitting & mất cân bằng lớp: `WeightedRandomSampler`, `TrivialAugmentWide`, `MixUp / CutMix`, `Label Smoothing`, `RandomErasing`, `ModelEmaV2` (EMA) và **AMP FP16** trên CUDA.
  - Suy luận **TTA 3 góc nhìn** (gốc, lật ngang, crop chặt 95%), tự động upcast trọng số **FP16/BF16**, hỗ trợ **Ensemble đa mô hình (`ConvNeXt-Small + Swin-Small`)** và tương thích ngược với checkpoint ResNet50 / ResNet18 cũ.
- **📦 Pipeline dữ liệu đa nguồn (`prepare_dataset.py`)**:
  - Tự động tải, hợp nhất 7 dataset Kaggle công khai (`custom9`, `garbage12`, `realwaste`, `household30`, `ewaste10`, `garbage_v2`, `trashnet`, kèm fallback Hugging Face `omasteam/waste-garbage-management-dataset`).
  - Lọc trùng lặp bằng **SHA-256** (chống rò rỉ train/val/test), bỏ qua ảnh hỏng, chuẩn hóa EXIF → RGB JPEG, chia stratified `train/val/test`.
- **🖥️ Giao diện Web FastAPI + HTML/CSS/JS thiết kế riêng (`main.py`, `web/`)**:
  - Phong cách **Botanical Sorting Studio** (sáng, mặc định) kèm nút chuyển sang **Dark Tech Slate** (tối), tối ưu độ tương phản WCAG AA+, dùng bộ icon SVG đơn sắc và font `Plus Jakarta Sans` + `JetBrains Mono` (`tabular-nums`).
  1. **Phân tích ảnh**: Kéo thả / chọn tệp / dán từ clipboard (`Ctrl/Cmd + V`), bật/tắt TTA 3x, thẻ kết quả màu vật liệu, độ trễ suy luận, cảnh báo tin cậy thấp và biểu đồ xác suất **Top 5**.
  2. **Quét camera**: Quét webcam trực tiếp bằng `getUserMedia`, làm mượt xác suất **EMA theo thời gian**, tự tạm dừng khi chuyển tab và **nhật ký phiên quét**.
  3. **Hàng loạt**: Phân loại nhiều ảnh cùng lúc, hiển thị 4 thẻ KPI tổng hợp, ảnh thu nhỏ, bảng chi tiết và nút **Xuất CSV**.
  4. **Cẩm nang**: Tìm kiếm tức thời, lọc theo nhóm rác, lưới 12 loại rác và bảng thông số mô hình đang chạy.
- **🚀 Sẵn sàng huấn luyện trên GPU đám mây (Kaggle & Google Colab)**:
  - Notebook tự chứa hoàn toàn cho **Kaggle Notebooks** tại [notebooks/train_waste_kaggle.ipynb](notebooks/train_waste_kaggle.ipynb) và **Google Colab** tại [notebooks/train_waste_colab.ipynb](notebooks/train_waste_colab.ipynb) — chỉ cần import notebook, bật GPU và chạy **Run all**.

---

## 🏷️ 12 Nhóm Rác Thải Hỗ Trợ

| Nhãn tiếng Anh | Tên tiếng Việt | Nhóm rác | Thùng rác / Điểm thu gom khuyến nghị |
| :--- | :--- | :--- | :--- |
| `E-waste` | Rác thải Điện tử | Rác Điện Tử | Điểm thu gom rác điện tử (Màu Tím / Chuyên dụng) |
| `automobile wastes` | Phụ tùng Ô tô / Xe máy | Rác Công Nghiệp | Điểm thu gom chuyên dụng / Gara (Màu Xám đậm) |
| `battery waste` | Pin / Ắc quy cũ | Rác Nguy Hại | Thùng rác nguy hại (Màu Đỏ / Điểm thu gom pin) |
| `cardboard waste` | Bìa Carton | Rác Tái Chế | Thùng rác tái chế (Màu Xanh dương) |
| `general trash` | Rác sinh hoạt thông thường | Rác Không Tái Chế | Thùng rác còn lại (Màu Xám / Cam) |
| `glass waste` | Thủy tinh (Chai / Lọ) | Rác Tái Chế | Thùng rác tái chế (Màu Xanh dương) |
| `light bulbs` | Bóng đèn hỏng / vỡ | Rác Nguy Hại | Thùng rác nguy hại (Màu Đỏ / Điểm thu gom chuyên dụng) |
| `metal waste` | Kim loại (Vỏ lon / Sắt thép) | Rác Tái Chế | Thùng rác tái chế (Màu Xanh dương) |
| `organic waste` | Rác Hữu cơ (Thức ăn / Thực vật) | Rác Hữu Cơ | Thùng rác hữu cơ (Màu Xanh lá) |
| `paper waste` | Giấy vụn / Báo / Tài liệu | Rác Tái Chế | Thùng rác tái chế (Màu Xanh dương) |
| `plastic waste` | Nhựa (Chai / Lọ / Túi) | Rác Tái Chế | Thùng rác tái chế (Màu Xanh dương) |
| `textile waste` | Vải / Quần áo / Giày dép | Rác Vải & Tái Sử Dụng | Điểm thu gom quần áo cũ / Thùng tái sử dụng |

---

## 🛠️ Cài Đặt Môi Trường Local

Khuyến nghị **Python 3.10–3.12** (để có đầy đủ wheel PyTorch/timm).

```bash
# Tạo môi trường ảo (dùng uv hoặc venv)
uv venv --python 3.11 .venv
source .venv/bin/activate

# Cài đặt thư viện
pip install -r requirements.txt
```

---

## 📥 Tải Mô Hình Đã Huấn Luyện (Pretrained Weights — GitHub Releases)

Các file trọng số `.pth` được phân phối qua **GitHub Releases** — khuyến nghị dùng bản mới nhất **[`v2.1.0` (Latest — 7 Datasets Kaggle, 100% leak-free)](https://github.com/linhsayshii/WasteProcessor/releases/tag/v2.1.0)** để giữ lịch sử Git nhẹ và tải trực tiếp không giới hạn dung lượng.

Tải nhanh bản thắng cuộc **`ConvNeXt-Small@288` FP16 lossless (khuyến nghị)** về thư mục gốc dự án:

```bash
curl -L -o waste_classifier.pth \
  https://github.com/linhsayshii/WasteProcessor/releases/download/v2.1.0/waste_classifier.pth
```

| Tệp tin (`v2.1.0`) | Định dạng | Kích thước | Mục đích sử dụng |
| :--- | :--- | ---: | :--- |
| [`waste_classifier.pth`](https://github.com/linhsayshii/WasteProcessor/releases/download/v2.1.0/waste_classifier.pth) | FP16 lossless (`.pth`) | 94.45 MiB (99.04 MB) | **Khuyến nghị (Winner)**: `ConvNeXt-Small@288`, chạy trực tiếp `python main.py` (`ai_processor.py` tự upcast lên FP32) |
| [`waste_classifier_convnext_fp16.pth.gz`](https://github.com/linhsayshii/WasteProcessor/releases/download/v2.1.0/waste_classifier_convnext_fp16.pth.gz) | FP16 nén gzip (`.pth.gz`) | 87.44 MiB (91.69 MB) | Tải nhẹ nhất; giải nén bằng `gunzip -c waste_classifier_convnext_fp16.pth.gz > waste_classifier.pth` |
| [`waste_classifier_swin_fp16.pth`](https://github.com/linhsayshii/WasteProcessor/releases/download/v2.1.0/waste_classifier_swin_fp16.pth) | FP16 lossless (`.pth`) | 93.27 MiB (97.80 MB) | `Swin-Small@224` — chạy thử bằng `python main.py --model waste_classifier_swin_fp16.pth` |
| [`waste_classifier_ensemble_fp16.pth`](https://github.com/linhsayshii/WasteProcessor/releases/download/v2.1.0/waste_classifier_ensemble_fp16.pth) | Ensemble FP16 (`.pth`) | 187.73 MiB (196.84 MB) | `0.75×ConvNeXt@288 + 0.25×Swin@224` — chạy bằng `python main.py --model waste_classifier_ensemble_fp16.pth` |
| [`benchmark_report.json`](https://github.com/linhsayshii/WasteProcessor/releases/download/v2.1.0/benchmark_report.json) | JSON | 5.9 KB | Báo cáo chi tiết per-class F1 & lịch sử huấn luyện |
| [`confusion_matrix.png`](https://github.com/linhsayshii/WasteProcessor/releases/download/v2.1.0/confusion_matrix.png) | PNG | 148.3 KB | Ma trận nhầm lẫn trên tập test 7-dataset |
| [`SHA256SUMS.txt`](https://github.com/linhsayshii/WasteProcessor/releases/download/v2.1.0/SHA256SUMS.txt) | Text | — | Kiểm tra toàn vẹn file bằng `shasum -a 256 -c SHA256SUMS.txt` |

**Kết quả benchmark `v2.1.0` (7 datasets Kaggle, `49,392` ảnh lọc trùng SHA-256 → `train=31,959 / val=3,706 / test=3,706`, 100% leak-free):**
- **`ConvNeXt-Small@288` (Winner)**: Val `92.39%` / Test Acc **`92.77%`** / Macro F1 **`92.19%`**
- **`Swin-Small@224`**: Val `91.42%` / Test Acc `92.01%` / Macro F1 `91.36%`
- **`Ensemble (0.75 / 0.25)`**: Val `92.36%` / Test Acc `92.72%` / Macro F1 `92.10%`
- Bản baseline 3-dataset trước đó: Release [`v2.0.0`](https://github.com/linhsayshii/WasteProcessor/releases/tag/v2.0.0) (`ConvNeXt-Small@224` FP16 + FP32, Test TTA `96.18%` trên 3 dataset) · Nguồn gốc output Kaggle: [Kaggle Notebooks Output](https://www.kaggle.com/code/vitlinhhong/wasteprocessor-v2-ensemble/output).

---

## 🚀 Hướng Dẫn Sử Dụng

### Cách 1 (Khuyến nghị): Huấn luyện trên GPU Kaggle Notebooks
Miễn phí **30 giờ GPU/tuần**, chạy nền bằng **Save & Run All (Commit)** và **lưu vĩnh viễn file `.pth` vào tab Output** (không bị mất khi hết phiên).

1. Mở [Kaggle Code](https://www.kaggle.com/code) và đăng nhập.
2. Tạo notebook mới → **File → Import Notebook** → chọn [train_waste_kaggle.ipynb](notebooks/train_waste_kaggle.ipynb).
3. Ở thanh **Settings** bên phải: chọn **Accelerator: GPU T4 x2 (hoặc P100)** và bật **Internet: On**.
4. Nhấn **Save Version → Save & Run All (Commit)**. Sau khi hoàn tất, tải `waste_classifier.pth` (bản thắng cuộc giữa ConvNeXt-Small@288, Swin-Small@224 và **Ensemble**) từ tab **Output**, đặt vào thư mục gốc dự án rồi chạy `python main.py`.

### Cách 2: Huấn luyện trên GPU Google Colab
1. Mở [Google Colab](https://colab.research.google.com/) và đăng nhập tài khoản Google.
2. Upload file `notebooks/train_waste_colab.ipynb`.
3. Vào **Runtime → Change runtime type → T4 GPU → Save**.
4. **Khuyến nghị**: Đặt `MOUNT_DRIVE = True` ở Cell 1 để tự động sao lưu `waste_classifier.pth` sang Google Drive trước khi nhấn **Runtime → Run all**.

### Cách 3: Chuẩn bị dữ liệu & huấn luyện trên máy local

```bash
# 1. Tải & chuẩn hóa dataset đa nguồn (7 bộ dữ liệu Kaggle công khai)
python prepare_dataset.py --output-dir ./dataset --max-per-class 3500

# 2. Huấn luyện (mặc định ConvNeXt-Small, 2-stage, EMA, lưu best model ngay khi có kỷ lục, đánh giá TTA)
python train_model.py --data-dir ./dataset --save-path waste_classifier.pth --output-dir ./outputs

# Warm-start fine-tune ở độ phân giải cao hơn (ví dụ 288x288) từ model đã train
python train_model.py --data-dir ./dataset --init-weights waste_classifier.pth --save-path waste_classifier_r2.pth --img-size 288 --warmup-epochs 0 --epochs 10 --lr 5e-5

# Tiếp tục huấn luyện nếu bị gián đoạn
python train_model.py --data-dir ./dataset --resume outputs/checkpoint_last.pth
```

### Chạy ứng dụng Web (Inference)

```bash
python main.py --model waste_classifier.pth --port 7860
```

Mở trình duyệt tại `http://127.0.0.1:7860`. Các tùy chọn khác:
- `--model`: Đường dẫn file model `.pth` (hoặc đặt biến môi trường `WASTE_MODEL_PATH`).
- `--server-name`: Địa chỉ lắng nghe (mặc định `127.0.0.1`).
- `--port`: Cổng web (mặc định `7860`).

---

## 📂 Cấu Trúc Mã Nguồn

```text
WasteProcessor/
├── waste_taxonomy.py              # 12 nhãn chuẩn, mapping đa nguồn & tri thức tiếng Việt (WasteExpert)
├── prepare_dataset.py             # Tải, gộp, lọc trùng SHA-256, chuẩn hóa RGB JPEG & chia train/val/test
├── train_model.py                 # Trainer 2 giai đoạn với timm, WeightedSampler, MixUp/CutMix, EMA & TTA
├── ai_processor.py                # Engine suy luận (AIModel + TTA 3 góc nhìn + hỗ trợ checkpoint cũ)
├── main.py                        # FastAPI server + REST API (/api/status, /api/predict, /api/predict-batch)
├── web/
│   ├── index.html                 # Giao diện 4 chế độ (Phân tích ảnh, Quét camera, Hàng loạt, Cẩm nang)
│   ├── styles.css                 # Hệ thống màu Botanical Light & Dark Tech Slate, responsive
│   └── app.js                     # Logic drag-drop, clipboard paste, camera EMA, lọc cẩm nang, xuất CSV
├── scripts/
│   ├── colab_train_standalone.py  # Script huấn luyện tự chứa chạy trực tiếp trong 1 cell Colab
│   ├── colab_train_r2.py          # Script Round 2 (7 dataset + 288x288 warm-start)
│   ├── colab_r3_cooldown.py       # Script Round 3 cooldown & benchmark R1/R2/R3 + FP16
│   ├── colab_r4_swin_ensemble.py  # Script Round 4 Swin-Small & Ensemble blending
│   └── kaggle_train_ensemble.py   # Script Kaggle Notebooks end-to-end (ConvNeXt + Swin Ensemble)
├── notebooks/
│   ├── train_waste_kaggle.ipynb   # Notebook tự chứa huấn luyện GPU trên Kaggle Notebooks
│   └── train_waste_colab.ipynb    # Notebook tự chứa huấn luyện trên GPU T4 Google Colab
├── dataset/
│   └── link.txt                   # Link các bộ dữ liệu gốc (Kaggle & Hugging Face)
├── tests/
│   └── test_waste_processor.py    # Bộ test tự động kiểm tra toàn bộ pipeline & API
├── requirements.txt               # Danh sách thư viện phụ thuộc
└── LICENSE                        # MIT License
```

---

## 📝 Nguồn Dữ Liệu

Chi tiết tại [dataset/link.txt](dataset/link.txt):
- `wasifmahmood01/custom-waste-classification-dataset` (9 lớp, ~11.5k ảnh)
- `mostafaabla/garbage-classification` (12 lớp, ~15.5k ảnh)
- `joebeachcapital/realwaste` (9 lớp rác thực tế, ~4.7k ảnh)
- `alistairking/recyclable-and-household-waste-classification` (30 lớp rác gia dụng, ~15k ảnh)
- `akshat103/e-waste-image-dataset` (10 lớp rác điện tử, ~3k ảnh)
- `sumn2u/garbage-classification-v2` (10 lớp, ~20k ảnh — tự bỏ qua `standardized_256`/`standardized_384`)
- `feyzazkefe/trashnet` (6 lớp chuẩn, ~2.5k ảnh)
- Fallback: `omasteam/waste-garbage-management-dataset` (Hugging Face, ~19.7k ảnh)

---
*Dự án Green AI — Vì một môi trường xanh sạch đẹp! 🌿*
