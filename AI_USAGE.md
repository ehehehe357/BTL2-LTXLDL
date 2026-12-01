# AI_USAGE.md

## Công cụ đã dùng (vào việc gì)

## Prompt then chốt (5-10): bước nào, vào tệp nào

## AI sai ở đâu (ví dụ thật)

## Nhóm kiểm chứng thế nào

Lê Quỳnh Chi(25022800): 
## Công cụ đã dùng
- Claude (Anthropic): hỗ trợ viết khung `src/download.py` và `src/export_ids.py`.
- Claude (Anthropic): hỗ trợ viết `run_pipeline.py` (gọi lần lượt các module của nhóm qua `subprocess`)..

## Prompt then chốt
- "Viết script tải 4 snapshot Inside Airbnb của Prague, lọc theo danh sách ID của nhóm,
  đọc calendar theo chunk."
- "Gợi ý mình thứ tự làm phần run pipeline"

## AI sai ở đâu
- Không sai

## Nhóm kiểm chứng thế nào
- `download.py`: chạy và đối chiếu số liệu với đề: 1.000 / 365.000 / 5.000 dòng,
  875 + 125 loại phòng, 50-30-25-25 listing chưa có review, 20 listing thiếu giá ở mốc cuối.
- `run_pipeline.py`: chạy `python run_pipeline.py --config configs/prague.yaml` trên máy,
  kiểm tra cả 8 bước chạy hết không báo lỗi, và các tệp kết quả được tạo ra
  (`figures/*.png`, `data/processed/kpi_*.csv`, `reports/*.csv`).
  
-------
  
Nguyễn Mạnh Quân(25022998):
## Công cụ đã dùng
- Antigravity AI (Google DeepMind): hỗ trợ viết khung ban đầu cho `src/llm.py` (pipeline gọi Gemini API, cơ chế batching, retry và xuất cache JSONL) và `src/estimate_cost.py` (ước tính token & chi phí API).
- Antigravity AI: hỗ trợ debug lỗi Rate Limit 429, lỗi 404 model không tồn tại.

## Prompt then chốt
- "Viết hàm `load_and_sample_reviews()` đọc từ `data/processed/reviews_*.csv.gz`, lọc các dòng có `llm_sample == 1`, khử trùng lặp theo review_id, trả về đúng 1.000 dòng."
- "Thêm argparse `--config` và `--skip-llm` vào `src/llm.py` để có thể chạy `python src/llm.py --config configs/prague.yaml --skip-llm` mà không cần API key."
- "Sửa `estimate_cost.py` để đọc tên model và đơn giá từ config YAML thay vì hardcode, và hiển thị % tiết kiệm khi gom batch 5 review/request so với gọi từng review một."

## AI sai ở đâu
- Ban đầu AI đề xuất dùng `time.sleep(0.5)` giữa các request (tương đương 120 req/phút), vượt hơn 8 lần giới hạn Free Tier 15 RPM. Thực tế chạy 30 phút không được nổi 50 review. Phải tự điều chỉnh thành batching 5 review/request và `time.sleep(4.2s)` để giữ ≤ 14 RPM.
- Hàm `load_and_sample_reviews()` ban đầu AI viết dùng `usecols=[..., "llm_sample"]` cứng, sẽ crash `ValueError` khi chạy trên thành phố không có cột `llm_sample`. Phải thêm kiểm tra `if "llm_sample" in df.columns` để fallback lấy mẫu ngẫu nhiên.

## Nhóm kiểm chứng thế nào
- Chạy `python src/llm.py --config configs/prague.yaml --skip-llm` và kiểm tra `llm_cache.jsonl` đúng 1.000 dòng JSON hợp lệ, `llm_sentiment_summary.csv` đúng 1.000 dòng và đủ 7 cột aspect.
- Chạy `python run_pipeline.py --config configs/prague.yaml --skip-download --skip-llm` để kiểm tra toàn bộ 8 bước pipeline hoàn tất không lỗi (~68 giây).

-------

Thăng Đại Nam (25022956):

## Công cụ đã dùng

- Claude (Anthropic) & Google Gemini: hỗ trợ sinh khung cấu trúc ban đầu cho các hàm kiểm định dữ liệu (`parse_price`, `flag_missing`, `flag_outlier`, `flag_duplicate`, `flag_format`, `flag_category`) trong `src/qa.py`, gợi ý cấu trúc xuất báo cáo `reports/qa_report.csv` và rà soát tính tương thích khi mở rộng đa thành phố.

## Prompt then chốt

- "Viết module `src/qa.py` thực hiện 5 quy tắc QA (missing, outlier, duplicate, format, category) cho dữ liệu Airbnb theo triết lý gắn cờ boolean thay vì xóa trực tiếp dữ liệu gốc, lưu song song bản đầy đủ `listings_qa.csv.gz` và bản sạch `listings_clean.csv.gz`."
- "Viết hàm `impute_price()` điền khuyết giá phân tầng 3 cấp bằng trung vị (`groupby().transform('median')`) chỉ tính từ tập sạch `~qa_any_flag`, lưu sang cột riêng `price_imputed` và không điền chéo sang các mốc khuyết toàn bộ giá."
- "Tạo hàm `_build_qa_report()` đo lường tác động trước/sau lọc từng quy tắc lên `mean_price` theo từng snapshot và xuất CSV chuẩn `utf-8-sig`."

## AI sai ở đâu (ví dụ thật)

- **Sai 1 — Gộp nhầm cờ thiếu giá vào cờ lỗi chất lượng (`qa_any_flag`):** Bản code AI sinh ban đầu gộp cả `qa_missing_price` vào `qa_any_flag`, dẫn đến việc loại nhầm toàn bộ 2.000 bản ghi của Mốc 2 (`2025-12-27`) và Mốc 3 (`2026-03-29`) khỏi `listings_clean.csv.gz` (làm hụt 50% quy mô nguồn cung) và gây lỗi `NaN` ở bảng `qa_report.csv`. Tôi đã tự thiết kế lại kiến trúc hai cờ tách bạch: `qa_any_flag` chỉ gộp 5 lỗi chất lượng, còn `qa_clean_price = (~qa_any_flag) & (~qa_missing_price)` dành riêng cho KPI giá, đồng thời xử lý hiển thị rõ `'N/A (không có dữ liệu giá)'` cho Mốc 2 & Mốc 3.
- **Sai 2 — Rò rỉ giá trị ngoại lai vào phép tính trung vị điền khuyết (`impute_price`):** Phiên bản đầu của AI dùng trực tiếp `df['price_clean'].groupby(...).transform('median')` mà chưa loại trừ các dòng vi phạm `qa_outlier` (`price > 50.000 CZK`), làm lệch giá trị điền khuyết. Tôi đã sửa lại bằng cách lọc `clean_price = df['price_clean'].where(~df['qa_any_flag'])` trước khi tính trung vị 3 cấp và xuất ra cột dự phòng `price_imputed` thay vì ghi đè lên giá gốc `price_clean`.
- **Sai 3 — Hardcode khóa cấu hình và cột đặc thù của Prague:** AI viết cứng khóa `price_max_czk` và giả định mọi bộ dữ liệu đều có cột `analysis_area` cùng định dạng nén `.csv.gz`. Tôi đã chuẩn hóa thành đọc dự phòng `qa_config.get('price_max', qa_config.get('price_max_czk', 50000))`, kiểm tra động `if 'analysis_area' in df.columns:` và hỗ trợ đọc linh hoạt cả `.csv.gz` lẫn `.csv` để pipeline chạy được trên bất kỳ thành phố nào mà không cần sửa code.

## Nhóm kiểm chứng thế nào

- Chạy kiểm thử độc lập `python src/qa.py --config configs/prague.yaml` và đối chiếu từng dòng trong `reports/qa_report.csv`:
  - Xác nhận độ sạch cấu trúc: 0/4.000 dòng vi phạm ở 4 quy tắc `missing`, `duplicate`, `format`, `category`.
  - Kiểm tra định lượng tác động lọc ngoại lai: Mốc 1 (`2025-09-23`) loại 7 ngoại lai (0,7%) giúp kéo `mean_price` từ `4.039,83` về `2.813,89 CZK` (giảm 30,35%); Mốc 4 (`2026-06-27`) loại 2 ngoại lai (0,2%) đưa `mean_price` từ `3.445,65` về `3.232,63 CZK` (giảm 6,18%), giữ lại đúng `3.991/4.000` dòng sạch (`99,78%`).
  - Kiểm tra log hàm `impute_price()`: xác nhận điền khuyết đúng `61` dòng thiếu giá lẻ (41 dòng Mốc 1 + 20 dòng Mốc 4) và bảo toàn nguyên vẹn `2.000` dòng `NaN` của Mốc 2 & Mốc 3.

-------

Hà Duy Kiên (25022884):

## Công cụ đã dùng

- ChatGPT: hỗ trợ thiết kế bộ phân loại từ điển đa ngôn ngữ, quy tắc tách mệnh đề đối lập và trích xuất 7 khía cạnh trong src/baseline.py.
- ChatGPT : hỗ trợ xây dựng hàm tính các độ đo đánh giá (Accuracy, Macro/Micro/Weighted F1, Exact Match Ratio) và xuất bảng phân tích lỗi trong src/evaluate.py.
- ChatGPT : hỗ trợ viết các hàm trực quan hóa không gian GIS (plot_spatial_gis), so sánh hiệu năng mô hình (plot_llm_vs_baseline) và điểm nóng chính sách (plot_policy_hotspots) trong src/viz.py.

## Prompt then chốt

- Bước xây dựng Baseline (src/baseline.py): "Viết module src/baseline.py phân loại cảm xúc (positive/mixed/negative), nhận diện ngôn ngữ và trích xuất 7 khía cạnh đánh giá Airbnb dựa hoàn toàn trên regex và từ điển đa ngôn ngữ (en, cs, de, es, fr), tách mệnh đề theo liên từ đối lập, độc lập hoàn toàn với file nhãn tay để tránh data leakage."
- Bước chuẩn hóa Codebook (samples/CODEBOOK.md): "Xây dựng quy chuẩn gán nhãn tay (Codebook) cho 3 mức cảm xúc và 7 khía cạnh đánh giá Airbnb dựa trên ngữ nghĩa tổng quát, kèm 8 ví dụ biên kinh điển (synthetic examples) mà không tham chiếu tới số thứ tự hay câu văn cụ thể trong tập test."
- Bước xây dựng Evaluation (src/evaluate.py): "Viết module src/evaluate.py tính Accuracy, Precision, Recall, Macro-F1, Micro-F1, Weighted-F1 và Exact Match bằng Python thuần và Pandas (không phụ thuộc sklearn) để so sánh baseline.py và llm_cache.jsonl trên samples/hand_labels.csv, đồng thời xuất reports/error_analysis.csv."
- Bước trực quan hóa (src/viz.py): "Viết các hàm vẽ biểu đồ 300 DPI trong src/viz.py: (1) Bản đồ tọa độ GPS theo giá phòng Prague kèm nhãn phân vùng A01-A08 và top 10 khu vực giá cao nhất; (2) Biểu đồ cột so sánh F1-score giữa Baseline NLP và Gemini LLM; (3) Biểu đồ điểm nóng chính sách so sánh số đêm lấp đầy với ngưỡng trần 90 đêm/năm và tỷ lệ phàn nàn tiếng ồn theo vùng."

## AI sai ở đâu (ví dụ thật)

Rò rỉ dữ liệu (Data Leakage) và học vẹt (Overfitting) trong src/baseline.py và samples/CODEBOOK.md:
- Khi yêu cầu tối ưu độ chính xác cho Baseline, AI tự ý viết hàm load_reviews_for_baseline() đọc trực tiếp tệp samples/hand_labels.csv và tạo hàng loạt regex bắt cả lỗi chính tả cá biệt trong tập test (comfrotable, restarace, familiy, linnens, eqipped, terace) cùng danh sách từ cấm/chọn chắp vá (cookies, wine, vase, clock, half-block). Trong CODEBOOK.md, AI trích dẫn đích danh hàng chục số thứ tự STT và đặt mục tiêu "đồng bộ tuyệt đối với Baseline". Điều này làm Baseline đạt điểm số ảo, thắng ngược cả Gemini LLM .
- Cách khắc phục: Xóa bỏ hoàn toàn code đọc hand_labels.csv (chỉ đọc từ data/processed/reviews_*.csv.gz), loại bỏ toàn bộ regex lỗi chính tả/câu cá biệt, mở rộng từ vựng địa lý tổng quát (beach, sea, ocean, river, canal) và thay thế các STT trong CODEBOOK.md bằng 8 ví dụ biên tổng quát. Sau khi sửa, kết quả phản ánh đúng thực tế khoa học: Gemini LLM vượt Baseline ở mọi chỉ số.
- Xung đột chuẩn mã ngôn ngữ khi chấm điểm (src/evaluate.py):
Code AI sinh ban đầu so sánh trực tiếp chuỗi language giữa baseline.py (gom các ngôn ngữ ngoài 5 tiếng chính en, cs, de, es, fr về 'other') và llm.py (trả về mã ISO chi tiết như ru, pl, it, ko), khiến Gemini LLM bị chấm sai oan dù nhận diện đúng. Em đã bổ sung hàm normalize_language() để quy đổi đồng nhất về 6 nhãn trước khi tính Accuracy và F1.
- Hardcode đường dẫn dữ liệu và thiếu fallback khi đổi thành phố (src/baseline.py):
AI viết cứng đường dẫn thư mục data/processed thay vì đọc động từ cfg["paths"]["processed_dir"] trong YAML, đồng thời thiếu cơ chế trích mẫu dự phòng nếu chạy trên thành phố mới chưa có cột llm_sample. Em đã sửa để đọc đường dẫn từ file cấu hình và bổ sung fallback .sample() theo sample_size và seed.

## Nhóm kiểm chứng thế nào

- Chạy đánh giá mù (Blind Evaluation) bằng python src/evaluate.py trên tập nhãn tay độc lập samples/hand_labels.csv, rà soát thủ công từng dòng lệch nhãn trong reports/error_analysis.csv để phân tích khoảng cách ngữ nghĩa (Semantic Gap) giữa Baseline từ khóa và Gemini LLM.
- Kiểm tra chéo quy chuẩn gán nhãn trong samples/CODEBOOK.md giữa 5 thành viên để đảm bảo nhãn tay phản ánh đúng ngữ nghĩa tự nhiên, không bị thiên lệch theo luật của Baseline.
- Chạy toàn bộ bộ kiểm thử đơn vị bằng python -m unittest discover -s tests để xác nhận test_baseline.py và test_evaluate.py vượt qua 100% ca kiểm thử.
- Chạy python src/viz.py và mở kiểm tra trực quan từng ảnh đầu ra 300 DPI trong thư mục figures/ để đảm bảo bố cục rõ ràng, không đè chữ hay che khuất số liệu.

-------

Nguyễn Lê Mai Phương (25022986)

## Công cụ đã dùng 
- Claude (Anthropic): Hỗ trợ phân tích bài toán, gợi ý cấu trúc hàm
- Google Gemini: Hỗ trợ rà soát lỗi sai, đề xuất phương án xử lý độ ồn.

## Prompt then chốt 
- Dùng AI để gợi ý cách viết hàm gộp nhóm (_agg, _kpi)

## AI sai ở đâu
- Bản đầu coi aspect_độ_ồn = 1 là "phàn nàn ồn", trong khi cột này cũng gồm lời khen. Đã chỉnh sửa lại
- Bản đầu hardcode đọc calendar_*.csv.gz, đã thêm _find_calendar chấp nhận cả .csv 
