# Hệ Thống Phân Tích Cảm Xúc & Chỉ Báo Stress Giọng Nói Đa Phương Thức Song Ngữ (VI + EN)

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CUDA%20%2F%20CPU-EE4C2C?logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-REST%20API-009688?logo=fastapi&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Compose%20Ready-2496ED?logo=docker&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green.svg)

Hệ thống AI **đa phương thức (Audio + Text + Acoustic)** hỗ trợ **song ngữ Việt – Anh** nhằm nhận diện **4 nhóm cảm xúc** (`Neutral`, `Angry`, `Happy`, `Sad`), ước lượng **chỉ báo kích hoạt âm học / stress proxy** (`Normal` / `Stress`), xác minh người nói (**ECAPA-TDNN**), hiệu chuẩn cá nhân hóa bằng **Z-Score Baseline** và giải thích kết quả minh bạch (**XAI**).

> [!IMPORTANT]
> **Lưu ý về Construct Validity (Giá trị Khái niệm của Nhãn):**
> Nhãn `normal` / `stress` trong tập huấn luyện được ánh xạ từ các lớp **cảm xúc diễn xuất (acted emotions)** của **ViSEC (Tiếng Việt)** và **RAVDESS (Tiếng Anh)** (`neutral`/`calm`/`happy` → `normal`; `angry`/`fearful`/`sad` tùy cấu hình ánh xạ trong manifest). Do đó, điểm số đầu ra là **chỉ báo kích hoạt giọng nói thực nghiệm (Vocal Arousal / Stress Proxy)**, **không phải** phép đo stress sinh lý hay chẩn đoán y khoa/tâm lý lâm sàng.

---

## 1. Điểm Nổi Bật của Hệ Thống

- **Hợp nhất Đa phương thức Song ngữ (VI + EN):** Kết hợp đặc trưng âm học **Whisper-small Encoder** (13-layer learned weighted pooling), ngữ nghĩa lời nói từ **Whisper ASR + XLM-RoBERTa**, và chỉ số vật lý thanh môn **Praat-Parselmouth**.
- **Bộ Phân Loại Cảm Xúc Văn Bản Nâng Cấp (Shared-Prefix Top-6 XLM-R):** Tái sử dụng 6 lớp đầu của `FacebookAI/xlm-roberta-base` và tinh chỉnh 6 lớp cuối + MLP Head trên tổ hợp dữ liệu song ngữ `UIT-VSMEC (VI) + ViSEC (VI) + GoEmotions (EN)` (checkpoint `81.91 MB` fp16, hiệu chuẩn nhiệt độ `T = 1.3281`).
- **Phân Chia Độc Lập Người Nói (Zero Speaker Leakage):** Tất cả tập `train / valid / test` được tách rời hoàn toàn theo mã người nói (`actor_id` / `speaker_id`).
- **Cá Nhân Hóa Z-Score & Xác Minh Sinh Trắc Học:** Trích xuất vector định danh 192 chiều bằng **ECAPA-TDNN**, chặn ghi đè hồ sơ nền (`409 Conflict` khi `overwrite=false`), và tự động gắn cờ người lạ khi độ tương đồng Cosine thấp hơn ngưỡng.
- **Cổng Kiểm Định Chất Lượng Âm Học (Acoustic Quality Gate):** Tự động phát hiện tín hiệu nhiễu/vô thanh không đo được $F_0$, Jitter, Shimmer, HNR — giữ giá trị `null` và trả trạng thái `INSUFFICIENT_AUDIO` thay vì ép về `0.0`.
- **Triển Khai Đầy Đủ Sản Phẩm:** 13 REST API endpoints (**FastAPI + OpenAPI/Swagger**), **Web Dashboard** tương tác thời gian thực (hỗ trợ tải tệp, thu âm trực tiếp `Web Audio API 16 kHz PCM`, chế độ văn bản thuần và `Batch Test Runner`), đóng gói sẵn **Docker Compose & Nginx SSL**.

---

## 2. Kiến Trúc Tổng Thể (Pipeline Architecture)

```mermaid
flowchart LR
    A["Đầu vào: Tệp âm thanh / Micro 16 kHz / Văn bản"] --> B["Streaming Decode & Praat Quality Gate"]
    B --> C1["Whisper-small Encoder (Audio 13 layers)"]
    B --> C2["Whisper ASR → XLM-RoBERTa + Top-6 Text Head"]
    B --> C3["Praat-Parselmouth (F0, Jitter, Shimmer, HNR)"]
    B --> C4["ECAPA-TDNN (192-D Speaker Embedding)"]
    C1 --> D["Gated Multimodal Fusion + Temperature Calibration"]
    C2 --> D
    C3 --> D
    D --> E["Z-Score Baseline & XAI Explanation"]
    C4 --> E
    E --> F["FastAPI Backend (13 Endpoints) & Web Dashboard"]
```

---

## 3. Kết Quả Thực Nghiệm (Verified Metrics)

Toàn bộ kết quả dưới đây được trích trực tiếp từ các tệp đánh giá JSON trong [`docs/metrics/`](docs/metrics/) trên tập **Test độc lập người nói (`n = 935`: 791 mẫu ViSEC VI + 144 mẫu RAVDESS EN)**.

### 3.1. Mô hình Đa phương thức Hợp nhất (`multimodal_whisper_xlmr_gpu`, `best_epoch = 8`)

Tệp nguồn: [`docs/metrics/test_metrics.json`](docs/metrics/test_metrics.json)

| Tác vụ | Tập kiểm thử | Số mẫu | Accuracy | Macro F1 | Ghi chú |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Cảm xúc 4 lớp** (`neu/ang/hap/sad`) | Tổng hợp (VI + EN) | 935 | **66.31%** | **66.44%** | `ang` F1: 75.96%, `sad` F1: 70.78% |
| **Cảm xúc 4 lớp** | Tiếng Việt (ViSEC) | 791 | 63.72% | 63.16% | `ang` Recall: 85.29% |
| **Cảm xúc 4 lớp** | Tiếng Anh (RAVDESS) | 144 | **80.56%** | **79.76%** | `neu` Recall: 95.83% |
| **Stress Proxy 2 lớp** (`normal/stress`) | Tổng hợp (VI + EN) | 935 | **79.25%** | **79.15%** | **Stress Recall: 85.35%** |
| **Stress Proxy 2 lớp** | Tiếng Việt (ViSEC) | 791 | 78.26% | 78.21% | Stress Recall: 87.95% |
| **Stress Proxy 2 lớp** | Tiếng Anh (RAVDESS) | 144 | **84.72%** | **84.03%** | Normal Recall: 95.00% |

### 3.2. Hiệu chuẩn Xác suất (`standalone_1a`, fit trên tập `valid`)

Tệp nguồn: [`docs/metrics/calibration_config.json`](docs/metrics/calibration_config.json)

| Trạng thái trên tập Test (`n = 935`) | Emotion Acc | Emotion F1 | **ECE (Càng thấp càng tốt)** | Stress Acc | Stress F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Trước hiệu chuẩn (Raw Multimodal) | 66.20% | 66.18% | `0.2007` | 79.25% | 79.14% |
| Sau hiệu chuẩn (`calib_1a`, 0 RAM tăng thêm) | 66.20% | 66.18% | **`0.0415`** | **79.36%** | **79.26%** |

> *Ghi chú:* Sai số hiệu chuẩn xác suất (Expected Calibration Error — ECE) giảm gần **5 lần** (`0.2007 → 0.0415`) giúp độ tin cậy (confidence) hiển thị trên Dashboard sát thực tế hơn.

### 3.3. Bộ Phân Loại Cảm Xúc Văn Bản (`xlmr_vsmec_shared_prefix_head`)

Tệp nguồn: [`docs/metrics/text_head_metrics.json`](docs/metrics/text_head_metrics.json) (`Temp = 1.3281`, Val NLL `1.0082 → 0.9833`, `81.91 MB fp16`)

| Tập kiểm thử | Ngôn ngữ | Số mẫu | Accuracy | Macro F1 | Nhận xét |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **UIT-VSMEC** | Tiếng Việt (VI) | 610 | **68.03%** | **67.39%** | Câu văn bản tự nhiên rõ nghĩa |
| **GoEmotions** | Tiếng Anh (EN) | 635 | **73.23%** | **72.67%** | Đáp ứng tốt chế độ Text-Only EN |
| **ViSEC ASR Transcripts** | Tiếng Việt (VI) | 791 | 41.09% | 41.13% | Ảnh hưởng bởi lỗi nhận dạng dấu thanh của Whisper-small |
| **RAVDESS Scripts** | Tiếng Anh (EN) | 144 | 33.33% | 12.50% | Dự đoán **144/144 `neu`** — xác nhận **0% rò rỉ nhãn** (kịch bản trung tính) |

---

## 4. Hình Ảnh Giao Diện & Minh Chứng Kiểm Thử

| Tổng quan Web Dashboard | Tài liệu OpenAPI / Swagger UI (13 endpoints) |
| :---: | :---: |
| ![Web Dashboard Overview](docs/images/01_dashboard_overview.png) | ![Swagger API Docs](docs/images/02_swagger_api_docs.png) |

| Phân tích Tiếng Việt (ViSEC — Giận dữ) | Phân tích Văn bản thuần Song ngữ (Text-Only) |
| :---: | :---: |
| ![Vietnamese Angry Analysis](docs/images/03_vietnamese_angry_analysis.png) | ![Text-Only Emotion](docs/images/04_text_only_emotion.png) |

| Cá nhân hóa ECAPA-TDNN & Z-Score Baseline | Kiểm thử hàng loạt (Batch Test Runner) |
| :---: | :---: |
| ![ECAPA Z-Score Calibration](docs/images/05_ecapa_zscore_calibration.png) | ![Batch Test Runner](docs/images/06_batch_test_runner.png) |

---

## 5. Cấu Trúc Thư Mục

```text
CD_KHDL/
├── api/                        # FastAPI backend (13 REST endpoints, bảo mật & middleware)
├── configs/                    # Cấu hình HyperPyYAML (suy luận & huấn luyện)
├── data/                       # Script chuẩn bị dữ liệu & manifest JSON (không chứa WAV thô)
│   ├── manifests*/             # Phân chia train/valid/test độc lập người nói
│   ├── baseline_profiles/      # Thư mục lưu hồ sơ sinh trắc học cục bộ (được gitignore)
│   └── collected_benchmark/    # Dữ liệu phản hồi người dùng cục bộ (được gitignore)
├── docs/                       # Tài liệu triển khai, ảnh demo & metrics JSON xác thực
│   ├── DEPLOYMENT.md
│   ├── images/
│   └── metrics/
├── examples/audio/             # 4 tệp WAV mẫu song ngữ nhỏ (VI + EN) để thử nhanh
├── frontend/                   # Web Dashboard (HTML5, CSS3, ES6+, Web Audio API)
├── nginx/                      # Cấu hình Reverse Proxy SSL cho VPS
├── notebooks/                  # Notebooks huấn luyện GPU trên Google Colab
├── results/                    # Vị trí đặt checkpoint mô hình đã huấn luyện (được gitignore)
├── src/                        # Lõi AI: multimodal, text head, acoustic, speaker, pipeline
├── tests/                      # Bộ kiểm thử tự động 5 giai đoạn & đánh giá mô hình
├── calibrate_multimodal.py     # Script hiệu chuẩn Temperature & Logit Adjustment
├── train*.py                   # Scripts huấn luyện các mô hình âm thanh, đa phương thức & text
├── Dockerfile                  # Đóng gói container sản phẩm
├── docker-compose.yml          # Khởi chạy nhanh bằng Docker Compose
├── requirements.txt            # Danh sách phụ thuộc Python
├── .env.example                # Mẫu biến môi trường (không chứa bí mật)
└── LICENSE                     # Giấy phép MIT
```

---

## 6. Cài Đặt & Chạy Thử

> [!NOTE]
> **Yêu cầu cấu hình & lưu ý lần chạy đầu:**
> - **Môi trường:** Python **3.11+**, RAM khuyến nghị **8–16 GB**, dung lượng ổ đĩa trống tối thiểu **6–8 GB**.
> - **Không bắt buộc GPU:** Mặc định `configs/hparams_inference.yaml` sử dụng `device: cpu` để chạy trên mọi máy tính. Nếu máy có GPU NVIDIA CUDA, đổi sang `device: cuda` để tăng tốc suy luận.
> - **Kết nối Internet ở lần đầu:** Cần mạng để tải checkpoint từ [Release `v1.0.0`](https://github.com/teamcho123-lgtm/CD_KHDL/releases/tag/v1.0.0) (~1.45 GB) và tải cache backbone công khai từ Hugging Face / SpeechBrain (`whisper-small`, `xlm-roberta-base`, `spkrec-ecapa-voxceleb`). Từ lần chạy thứ 2 trở đi, hệ thống hoạt động offline hoàn toàn.

### 6.1. Cài đặt môi trường cục bộ

**Linux / macOS (Bash):**

```bash
git clone https://github.com/teamcho123-lgtm/CD_KHDL.git
cd CD_KHDL

python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
```

**Windows (PowerShell):**

```powershell
git clone https://github.com/teamcho123-lgtm/CD_KHDL.git
cd CD_KHDL

python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

### 6.2. Tải trọng số mô hình (1 lệnh tự động)

Vì các tệp trọng số `.pt` vượt quá giới hạn **100 MB** của GitHub nên được lưu tại mục **Releases (`v1.0.0`)** của repository thay vì đưa trực tiếp vào Git. Chỉ cần chạy:

```bash
python download_models.py
```

Script sẽ tự động tải (kèm thanh tiến trình và kiểm tra **SHA-256**) 3 tệp vào đúng thư mục:

```text
results/multimodal_bilingual_gpu/1986/
├── multimodal_classifier.pt     # Checkpoint đa phương thức Whisper + XLM-R + Acoustic (~1.37 GB)
├── text_emotion_head.pt         # Checkpoint Shared-Prefix Top-6 XLM-R Text Head (~81.9 MB)
└── calibration_config.json      # Tự copy từ docs/metrics/ nếu đã có sẵn cục bộ (~5 KB)
```

> Ngoài ra, có thể huấn luyện lại trực tiếp bằng GPU qua:
> - `python train_multimodal_gpu.py` (hoặc notebook [`notebooks/train_multimodal_bilingual_colab.ipynb`](notebooks/train_multimodal_bilingual_colab.ipynb))
> - `python train_text_emotion_vsmec.py`
> - `python calibrate_multimodal.py`

### 6.3. Khởi động Web Dashboard & API

```bash
uvicorn api.main:app --host 127.0.0.1 --port 8000
```

- **Web Dashboard:** `http://127.0.0.1:8000`
- **Tài liệu Swagger UI:** `http://127.0.0.1:8000/docs`
- **Batch Test Runner** trên giao diện tự động nạp sẵn **4 mẫu âm thanh song ngữ** từ [`examples/audio/`](examples/audio/) (`vi_happy_demo.wav`, `vi_angry_demo.wav`, `en_calm_demo.wav`, `en_angry_demo.wav`) để thử ngay mà không cần tải bộ dữ liệu gốc.

### 6.4. Chạy bằng Docker Compose

```bash
docker compose up -d --build
```

Xem thêm hướng dẫn triển khai VPS Linux + Nginx SSL tại [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md).

### 6.5. Hướng dẫn sử dụng chi tiết trên Web Dashboard

Sau khi mở **`http://127.0.0.1:8000`** (đảm bảo huy hiệu trạng thái hiển thị `API Sẵn sàng · Đủ Model`), bạn có thể sử dụng đầy đủ 5 chức năng chính:

1. **Tải tệp âm thanh (Audio Upload):**
   - Hỗ trợ **WAV, MP3, M4A, AAC, FLAC, OGG, WebM** (dung lượng tối đa **20 MiB**, thời lượng **0.5 giây – 300 giây**).
   - Có thể kéo thả trực tiếp 4 tệp mẫu song ngữ trong [`examples/audio/`](examples/audio/) để kiểm chứng nhanh.
   - Tùy chọn nhập `user_id` đã đăng ký hoặc bật tự động nhận diện người nói (`identify_speaker`).
2. **Thu âm trực tiếp (Microphone):**
   - Ghi âm trực tiếp trên trình duyệt theo chuẩn **WAV PCM 16 kHz Mono**.
   - *Lưu ý:* Trình duyệt chỉ cấp quyền micro khi truy cập qua `http://127.0.0.1:8000`, `http://localhost:8000` hoặc tên miền có **HTTPS**.
3. **Phân tích Văn bản thuần (Text-Only Mode):**
   - Nhập trực tiếp câu tiếng Việt hoặc tiếng Anh (`1–500` ký tự) để phân loại 4 cảm xúc (`Neutral`, `Angry`, `Happy`, `Sad`) bằng mô hình **Shared-Prefix Top-6 XLM-R**.
4. **Cá nhân hóa Baseline (ECAPA-TDNN + Z-Score):**
   - Vào mục đăng ký Baseline, nhập `user_id` hợp lệ (chỉ gồm chữ, số, `_`, `-`, dài tối đa 64 ký tự — regex `^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$`) và tải 1 đoạn giọng bình tĩnh rõ ràng (**≥ 1 giây**).
   - Khi phân tích mẫu mới kèm cùng `user_id`, hệ thống xác minh danh tính bằng **Cosine Similarity** và tính độ lệch **Z-Score** so với giọng nền cá nhân.
5. **Kiểm thử hàng loạt (Batch Test Runner):**
   - Mặc định nạp sẵn **4 mẫu song ngữ** (`2 VI + 2 EN`) từ `examples/audio/`; tích chọn các mẫu và bấm chạy để đối chiếu độ chính xác Stress, Cảm xúc hợp nhất và Cảm xúc lời nói.

#### Xử lý nhanh lỗi thường gặp

| Hiện tượng / Mã lỗi | Nguyên nhân | Cách khắc phục |
| :--- | :--- | :--- |
| `/health` báo `degraded` (`stress_model_ready: false`) | Chưa tải đủ tệp trọng số `.pt` | Chạy `python download_models.py` rồi khởi động lại Uvicorn |
| Kết quả trả `INSUFFICIENT_AUDIO` | Đoạn âm thanh quá ngắn, im lặng hoặc nhiễu không đo được $F_0$/Praat | Dùng tệp giọng nói rõ hơn, thời lượng `≥ 1s`, ít tạp âm nền |
| HTTP `409 Conflict` khi đăng ký Baseline | `user_id` đã tồn tại (chống ghi đè mặc định) | Bật tùy chọn ghi đè (`overwrite=true`) hoặc gọi `DELETE /api/v1/baseline/{user_id}` |
| HTTP `403 Forbidden` khi truy cập từ máy khác | Chế độ mặc định không có `API_KEY` chỉ mở cho `127.0.0.1` | Đặt biến `API_KEY` trong `.env` và gửi header `X-API-Key` |

---

## 7. Danh Sách REST API Endpoints (13 Endpoints)

| Phương thức | Đường dẫn | Chức năng |
| :--- | :--- | :--- |
| `GET` | `/health/live` | Liveness probe (kiểm tra tiến trình đang chạy) |
| `GET` | `/health` | Readiness probe (kiểm tra trạng thái nạp model) |
| `GET` | `/health/ready` | Alias của `/health` |
| `POST` | `/api/v1/register-baseline` | Đăng ký hồ sơ giọng bình tĩnh cá nhân (`overwrite=false` mặc định) |
| `GET` | `/api/v1/baseline/{user_id}` | Kiểm tra trạng thái hồ sơ baseline của `user_id` |
| `DELETE` | `/api/v1/baseline/{user_id}` | Xóa hồ sơ baseline của `user_id` |
| `POST` | `/api/v1/analyze-text` | Phân tích cảm xúc văn bản thuần song ngữ (VI / EN) |
| `POST` | `/api/v1/analyze-stress` | Phân tích âm thanh đa phương thức (cảm xúc, stress proxy, Z-score, XAI) |
| `GET` | `/api/v1/samples` | Lấy danh sách mẫu âm thanh thử nghiệm |
| `GET` | `/api/v1/sample-audio/{sample_id}` | Phát/tải tệp âm thanh mẫu theo ID |
| `POST` | `/api/v1/analyze-sample/{sample_id}` | Chạy phân tích trực tiếp trên một mẫu theo ID |
| `POST` | `/api/v1/benchmarks/submit` | Ghi nhận phản hồi đánh giá từ người dùng |
| `GET` | `/api/v1/benchmarks/stats` | Thống kê kết quả phản hồi thực tế |

**Cơ chế bảo mật & giới hạn tài nguyên tích hợp:**
- Chế độ mặc định không đặt `API_KEY` chỉ cho phép kết nối **loopback** (`127.0.0.1`, `::1`). Khi đặt `API_KEY`, mọi request `/api/v1/*` bắt buộc kèm `X-API-Key` hoặc `Authorization: Bearer`.
- Giới hạn dung lượng tải lên **20 MiB** (chặn trước multipart parser với mã `413`), giới hạn thời lượng âm thanh **300 giây** (`streaming sample cap`), kiểm tra `user_id` bằng Regex chống path traversal (`^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$`).

---

## 8. Kiểm Thử Tự Động

```bash
# Kiểm tra cú pháp Python
python -m py_compile src/*.py api/*.py tests/*.py data/*.py

# Bộ kiểm thử 5 giai đoạn
python tests/test_phase1.py   # Tiền xử lý & Trích xuất đặc trưng Praat
python tests/test_phase2.py   # Phân chia dataset & Zero Speaker Leakage
python tests/test_phase3.py   # Đánh giá checkpoint & Metrics
python tests/test_phase4.py   # Baseline cá nhân, Overwrite Guard & XAI
python tests/test_phase5.py   # Bảo mật API, Quality Gate, Chunking & E2E
```

---

## 9. Giấy Phép

Phát hành theo giấy phép **MIT** — xem chi tiết tại [`LICENSE`](LICENSE).
