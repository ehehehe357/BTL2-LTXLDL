# Bài tập lớn cuối kỳ — Inside Airbnb (Prague)

**Môn học:** Lập trình xử lý dữ liệu (UET.DSE2049), học kỳ 1, năm học 2026–2027.

**Đề bài chính thức:** [Bài tập lớn Inside Airbnb](https://courses.iaidev.com/programming-for-data-processing/2627-1/projects/project_airbnb.html).

---

## Thông tin nhóm

- **Mã lớp:** DSE2049_5
- **Nhóm/Mã nhóm:** Nhóm 11/DSE2049-C05-G11-prague 
- **Thành phố được phân công:** Prague (Cộng hòa Séc)
- **Bên đặt hàng phân tích:** Chính quyền Thành phố & Sở Du lịch Prague
- **Đơn vị tiền tệ:** CZK (Koruna Séc)
- **Bốn mốc dữ liệu:** 2025-09-23 | 2025-12-27 | 2026-03-29 | 2026-06-27

| Họ tên | Msv | Công việc phụ trách |
|---|---|---|
| Lê Quỳnh Chi | 25022800 | `src/download.py`, `src/export_ids.py`, `run_pipeline.py` |
| Thăng Đại Nam | 25022956 |  `src/qa.py` — Kiểm soát chất lượng & báo cáo QA |
| Nguyễn Mạnh Quân | 25022998 | `src/llm.py`, `src/estimate_cost.py` |
| Hà Duy Kiên | 25022884 |  `src/baseline.py`, `src/evaluate.py`, `src/viz.py` |
| Nguyễn Lê Mai Phương | 25022986 |  `src/kpi.py`, báo cáo PDF, `README.md` |

---

## Cài đặt và chạy

### 1. Yêu cầu môi trường

- **Python:** 3.14.0 (xem `.python-version`)
- **Hệ điều hành:** Windows / macOS / Linux

### 2. Clone và dựng môi trường

```bash
git clone https://github.com/uet-iai-notebook-labs-2026/2627-LTXLDL-Airbnb-dse2049_5-nhom11.git
cd 2627-LTXLDL-Airbnb-dse2049_5-nhom11

# Tạo môi trường ảo
python -m venv .venv

# Kích hoạt môi trường ảo
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

# Cài thư viện
pip install -r requirements.txt
```

### 3. Cấu hình API key (Gemini)

Tạo file `.env` ở thư mục gốc (không commit lên Git):

```bash
cp .env.example .env
```

Mở file `.env` và điền API key thật:

```
GEMINI_API_KEY=your_actual_api_key_here
```

> Lấy API key miễn phí tại [Google AI Studio](https://aistudio.google.com/). Nhóm dùng model `gemini-3.1-flash-lite`.

### 4. Cấu hình thành phố và tham số

Toàn bộ tham số pipeline nằm trong [`configs/prague.yaml`](configs/prague.yaml):

- `llm.model`: Model Gemini sử dụng (mặc định `gemini-3.1-flash-lite`)
- `llm.sample_size`: Số review gửi lên LLM (mặc định `1000`)
- `llm.aspects`: 7 khía cạnh phân tích (vị trí, sạch sẽ, chủ nhà, giá trị, tiện nghi, độ ồn, an toàn)
- `qa.price_max_czk`: Ngưỡng giá tối đa để lọc ngoại lai

### 5. Chạy toàn bộ pipeline bằng một lệnh

```bash
# Chạy đầy đủ từ đầu (bao gồm tải dữ liệu và gọi LLM API):
python run_pipeline.py --config configs/prague.yaml

# Bỏ qua bước tải dữ liệu (nếu data/processed/ đã có sẵn):
python run_pipeline.py --config configs/prague.yaml --skip-download

# Bỏ qua tải dữ liệu VÀ không gọi API LLM (đọc từ cache đã lưu — cách giảng viên chấm bài):
python run_pipeline.py --config configs/prague.yaml --skip-download --skip-llm
```

> Lần đầu chạy không có cache: pipeline tốn ~15–20 phút (giới hạn 15 RPM của Free Tier).  
> Chạy với `--skip-llm` (đọc cache): toàn bộ 8 bước hoàn tất trong **~68 giây**.

### 6. Chạy kiểm thử đơn vị

```bash
python -m unittest discover tests
# Kết quả mong đợi: Ran 35 tests ... OK
```

---

## Cấu trúc thư mục

```
.
├── configs/
│   └── prague.yaml          # Cấu hình thành phố, snapshot, QA, LLM, KPI
├── data/
│   ├── raw/                 # Dữ liệu gốc (không commit — đã có trong .gitignore)
│   └── processed/           # Dữ liệu đã lọc, cache LLM, kết quả KPI
├── figures/                 # 5 biểu đồ PNG xuất từ src/viz.py
├── reports/                 # Báo cáo QA, kết quả đánh giá mô hình
├── samples/
│   ├── hand_labels.csv      # 100 dòng gán nhãn tay (Ground Truth)
│   ├── listing_ids.csv      # Danh sách listing được phân công
│   └── review_ids.csv       # Danh sách review (1.000 LLM + 100 hand_label)
├── src/
│   ├── download.py          # Tải & lọc dữ liệu thô từ Inside Airbnb
│   ├── qa.py                # Kiểm soát chất lượng, làm sạch dữ liệu
│   ├── llm.py               # Pipeline Gemini LLM — phân tích cảm xúc & khía cạnh
│   ├── baseline.py          # Phân loại cơ sở dựa trên từ khóa (không dùng AI)
│   ├── evaluate.py          # Đánh giá LLM vs Baseline vs Ground Truth (F1, Accuracy)
│   ├── kpi.py               # Tính 8 chỉ số KPI theo khu vực và thời gian
│   ├── viz.py               # Trực quan hóa 5 biểu đồ (GIS, xu hướng, chính sách...)
│   ├── estimate_cost.py     # Dự toán chi phí API Gemini cho toàn TP. Prague
│   └── export_ids.py        # Xuất danh sách ID từ file phân công Excel
├── tests/
│   ├── test_baseline.py     # Unit test cho baseline.py
│   └── test_evaluate.py     # Unit test cho evaluate.py
├── run_pipeline.py          # Điều phối toàn bộ 8 bước pipeline
├── requirements.txt         # Thư viện Python (phiên bản cụ thể)
├── AI_USAGE.md              # Khai báo minh bạch việc sử dụng AI
└── .env.example             # Mẫu file biến môi trường
```

---

## Các tệp kết quả chính sau khi chạy pipeline

| Đường dẫn | Nội dung |
|---|---|
| `data/processed/llm_cache.jsonl` | 1.000 kết quả phân tích LLM (sentiment + aspects) |
| `data/processed/llm_sentiment_summary.csv` | Bảng phẳng 1.000 dòng cung cấp cho KPI |
| `data/processed/baseline_cache.jsonl` | Kết quả phân loại cơ sở (heuristic NLP) |
| `data/processed/listings_qa.csv.gz` | Dữ liệu listing đầy đủ kèm cờ QA |
| `data/processed/listings_clean.csv.gz` | Dữ liệu listing sạch (loại dòng có lỗi) |
| `data/processed/kpi_catalog.csv` | Danh mục 8 chỉ số KPI |
| `data/processed/kpi_*.csv` | Dữ liệu chi tiết từng KPI theo khu vực/thời gian |
| `reports/qa_report.csv` | Báo cáo kiểm soát chất lượng 4 mốc |
| `reports/eval_summary.csv` | Tổng hợp chỉ số F1/Accuracy LLM vs Baseline |
| `reports/error_analysis.csv` | Phân tích chi tiết dự đoán sai |
| `figures/01_spatial_gis_price_distribution.png` | Bản đồ phân bổ giá phòng theo quận |
| `figures/02_eval_llm_vs_baseline.png` | So sánh hiệu năng LLM vs Baseline |
| `figures/03_temporal_kpi_trends.png` | Xu hướng KPI theo thời gian (4 mốc) |
| `figures/04_llm_sentiment_and_complaints.png` | Phân bổ cảm xúc & khía cạnh LLM |
| `figures/05_policy_hotspots.png` | Điểm nóng chính sách Airbnb |

---

## Nộp bài

Sau khi hoàn tất, tạo tag và push:

```bash
git tag final
git push origin final
```

Ghi commit SHA được nộp vào báo cáo. Thời hạn, cách đăng ký và lịch vấn đáp xem tại đề bài và Canvas.
