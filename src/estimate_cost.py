"""src/estimate_cost.py — Dự toán chi phí API LLM (Gemini) cho toàn bộ thành phố."""
import glob
import gzip
import csv
import yaml
import pandas as pd
from pathlib import Path

# ==============================================================================
# 1. ĐỌC CẤU HÌNH THỰC TẾ TỪ YAML & ĐƠN GIÁ MÔ HÌNH
# ==============================================================================
# Hàm nạp cấu hình từ file YAML
def load_config(config_path: str = "configs/prague.yaml") -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)                                       # Đọc nội dung file YAML


# Đơn giá Gemini chính thức theo mô hình nhóm sử dụng (USD / 1M tokens)
# Tra cứu trên Google AI Studio (ngày nộp bài): $0.25/1M input, $1.50/1M output
PRICING = {
    "gemini-3.1-flash-lite": {"input": 0.25, "output": 1.50},         # Model chính thức nhóm lựa chọn
}
DEFAULT_PRICE = {"input": 0.25, "output": 1.50}                       # Dự phòng đơn giá mặc định nếu gặp model lạ

BATCH_SIZE = 5                                                        # Gom 5 review vào 1 request (đồng bộ với llm.py)


# ==============================================================================
# 2. HÀM TÍNH TOÁN TOKEN ƯỚC LƯỢNG
# ==============================================================================
# Quy đổi số ký tự sang token theo chuẩn NLP quốc tế (1 token ≈ 4 ký tự)
def estimate_tokens(text: str) -> int:
    return max(1, int(len(text) / 4)) if text else 0                 # Tối thiểu 1 token nếu chuỗi không rỗng


# ==============================================================================
# 3. THỐNG KÊ TRÊN 1.000 REVIEW MẪU CỦA NHÓM (đọc từ data/processed)
# ==============================================================================
# Hàm tính toán số lượng token trung bình trên tập mẫu (an toàn khi đổi thành phố)
def analyze_sample_reviews(processed_dir: str, aspects: list,
                           sample_size: int = 1000, seed: int = 42) -> dict:
    files = sorted(Path(processed_dir).glob("reviews_*.csv.gz"))      # Tìm các file review đã tải về
    if not files:
        raise FileNotFoundError(f"Không tìm thấy file reviews nào trong {processed_dir}.")

    dfs = [pd.read_csv(f, low_memory=False) for f in files]          # Đọc từng file review
    df_all = pd.concat(dfs, ignore_index=True).drop_duplicates(subset=["id"], keep="first")  # Gộp và bỏ trùng

    # Lấy mẫu an toàn: ưu tiên cờ llm_sample nếu có, nếu sang thành phố mới thì sample ngẫu nhiên
    if "llm_sample" in df_all.columns and (df_all["llm_sample"] == 1).any():
        sample_df = df_all[df_all["llm_sample"] == 1].copy()          # Lọc 1.000 review mẫu có sẵn cờ của nhóm
    else:
        sample_df = df_all.dropna(subset=["comments"]).copy()         # Bỏ các review rỗng nội dung
        if len(sample_df) > sample_size:
            sample_df = sample_df.sample(n=sample_size, random_state=seed)  # Lấy ngẫu nhiên đúng sample_size mẫu

    comments = sample_df["comments"].dropna().astype(str).tolist()    # Danh sách các câu đánh giá dạng chuỗi
    if not comments:                                                  # Chống lỗi ZeroDivisionError nếu rỗng
        raise ValueError(f"Không có nội dung comments hợp lệ trong {processed_dir}.")

    # Mẫu prompt batch gồm 5 reviews gửi cùng lúc (khớp với prompt trong llm.py)
    batch_prompt_template = f"""Bạn là chuyên gia phân tích dữ liệu du lịch. Hãy phân tích từng bài đánh giá phòng Airbnb dưới đây:

[NỘI DUNG {BATCH_SIZE} BÀI REVIEW]

Với MỖI bài đánh giá (khớp đúng theo ID):
1. review_id: Đúng mã ID của bài đánh giá đó.
2. language: Mã ngôn ngữ ISO (ví dụ: 'en', 'cs', 'vi').
3. sentiment: Cảm xúc chung (positive, mixed, negative).
4. aspects: Các khía cạnh liên quan trong danh sách {aspects}."""

    fixed_prompt_tokens = estimate_tokens(batch_prompt_template) + 60  # Token phần prompt cố định + 60 token overhead

    # Tính token của từng comment trong mẫu
    comment_tokens = [estimate_tokens(c) for c in comments]
    avg_comment_tokens = sum(comment_tokens) / len(comment_tokens)    # Độ dài trung bình của 1 comment (an toàn chia)

    # 1 request gom BATCH_SIZE reviews: input = prompt_cố_định + (BATCH_SIZE * avg_comment)
    tokens_per_request_input = fixed_prompt_tokens + BATCH_SIZE * avg_comment_tokens
    # Output: mỗi review trả về JSON ~30 token × BATCH_SIZE
    tokens_per_request_output = 30 * BATCH_SIZE

    # Số lượng request thực tế cần gọi để xử lý mẫu
    num_requests_sample = (len(comments) + BATCH_SIZE - 1) // BATCH_SIZE

    return {
        "num_samples": len(comments),
        "num_requests": num_requests_sample,
        "avg_input_per_request": tokens_per_request_input,
        "avg_output_per_request": tokens_per_request_output,
        "total_input_tokens": tokens_per_request_input * num_requests_sample,
        "total_output_tokens": tokens_per_request_output * num_requests_sample,
        # Chi phí giả định nếu KHÔNG gom batch (gọi từng review lẻ):
        "total_input_no_batch": (fixed_prompt_tokens + avg_comment_tokens) * len(comments),
        "total_output_no_batch": 30 * len(comments),
    }


# ==============================================================================
# 4. THỐNG KÊ TỔNG DỮ LIỆU THỰC TẾ TOÀN THÀNH PHỐ QUA CÁC MỐC
# ==============================================================================
# Hàm đếm tổng số lượng bài review duy nhất trên toàn thành phố từ dữ liệu thô
def count_city_total_reviews(raw_dir: str) -> tuple:
    raw_files = sorted(glob.glob(f"{raw_dir}/*/reviews.csv.gz"))      # Tìm tất cả file reviews.csv.gz trong raw
    total_raw_rows = 0                                                # Đếm tổng số dòng thô
    unique_ids = set()                                                # Tập hợp định danh duy nhất của review
    for fpath in raw_files:
        with gzip.open(fpath, "rt", encoding="utf-8", errors="ignore") as f:
            reader = csv.DictReader(f)                                # Đọc dữ liệu dạng từ điển
            for row in reader:
                total_raw_rows += 1                                   # Tăng biến đếm dòng thô
                unique_ids.add(row.get("id"))                         # Thêm ID vào tập duy nhất
    return total_raw_rows, len(unique_ids)                            # Trả về (tổng dòng, số review duy nhất)


# ==============================================================================
# 5. HÀM CHÍNH: PHÓNG CHIẾU CHI PHÍ & IN BẢNG BÁO CÁO
# ==============================================================================
def main(config_path: str = "configs/prague.yaml"):
    cfg = load_config(config_path)                                    # Nạp cấu hình
    city = cfg.get("city", "Prague").title()                          # Tên thành phố
    llm_cfg = cfg.get("llm", {})                                      # Nhóm cấu hình LLM
    model_name = llm_cfg.get("model", "gemini-3.1-flash-lite")        # Tên model LLM
    aspects = llm_cfg.get("aspects", [])                              # Danh sách khía cạnh
    sample_size = llm_cfg.get("sample_size", 1000)                    # Cỡ mẫu
    seed = llm_cfg.get("seed", 42)                                    # Seed ngẫu nhiên
    processed_dir = cfg.get("paths", {}).get("processed_dir", "data/processed")  # Thư mục processed
    raw_dir = cfg.get("paths", {}).get("raw_dir", "data/raw")        # Thư mục raw

    price = PRICING.get(model_name, DEFAULT_PRICE)                    # Lấy bảng giá ứng với model
    PRICE_IN = price["input"]                                         # Giá 1M token input (USD)
    PRICE_OUT = price["output"]                                       # Giá 1M token output (USD)

    print(f"Model: {model_name} | Đơn giá: ${PRICE_IN}/1M input, ${PRICE_OUT}/1M output")
    print(f"Batch size: {BATCH_SIZE} reviews/request\n")

    print(f"Đang tính toán số liệu token từ {sample_size} mẫu...")
    s = analyze_sample_reviews(processed_dir, aspects, sample_size=sample_size, seed=seed)  # Thống kê mẫu

    print(f"Đang thống kê dữ liệu toàn TP. {city} trong {raw_dir}...")
    total_raw_rows, total_unique = count_city_total_reviews(raw_dir)  # Thống kê dữ liệu thô toàn thành phố

    # Phóng chiếu cho toàn thành phố
    num_requests_full = (total_unique + BATCH_SIZE - 1) // BATCH_SIZE  # Số request toàn thành phố khi gom batch
    proj_in  = s["avg_input_per_request"]  * num_requests_full        # Tổng token input toàn thành phố
    proj_out = s["avg_output_per_request"] * num_requests_full       # Tổng token output toàn thành phố

    # Chi phí mẫu 1.000 review
    c_s_in  = (s["total_input_tokens"]  / 1_000_000) * PRICE_IN       # Chi phí input mẫu (USD)
    c_s_out = (s["total_output_tokens"] / 1_000_000) * PRICE_OUT      # Chi phí output mẫu (USD)
    c_s     = c_s_in + c_s_out                                        # Tổng chi phí mẫu (USD)

    # Chi phí phóng chiếu toàn thành phố
    c_f_in  = (proj_in  / 1_000_000) * PRICE_IN                       # Chi phí input toàn thành phố (USD)
    c_f_out = (proj_out / 1_000_000) * PRICE_OUT                      # Chi phí output toàn thành phố (USD)
    c_f     = c_f_in + c_f_out                                        # Tổng chi phí toàn thành phố (USD)

    # So sánh chi phí nếu KHÔNG gom batch (chạy đơn lẻ từng review)
    c_no_batch_in  = (s["total_input_no_batch"]  / 1_000_000) * PRICE_IN  * (total_unique / s["num_samples"])
    c_no_batch_out = (s["total_output_no_batch"] / 1_000_000) * PRICE_OUT * (total_unique / s["num_samples"])
    c_no_batch = c_no_batch_in + c_no_batch_out                       # Tổng chi phí không batch
    saving_pct = (c_no_batch - c_f) / c_no_batch * 100 if c_no_batch > 0 else 0  # % chi phí tiết kiệm được

    W = 80
    print("\n" + "=" * W)
    print(f"BẢNG DỰ TOÁN CHI PHÍ {model_name.upper()} — TOÀN THÀNH PHỐ {city.upper()}")
    print("=" * W)
    print(f"| Hạng mục | Mẫu {s['num_samples']:,} review ({s['num_requests']} request) | Toàn TP. ({total_unique:,} review, {num_requests_full:,} request) |")
    print("|---|---|---|")
    print(f"| Mô hình sử dụng | {model_name} | {model_name} |")
    print(f"| Batch size | {BATCH_SIZE} review/request | {BATCH_SIZE} review/request |")
    print(f"| Input tokens TB / request | {s['avg_input_per_request']:.0f} tokens | {s['avg_input_per_request']:.0f} tokens |")
    print(f"| Output tokens TB / request | {s['avg_output_per_request']:.0f} tokens | {s['avg_output_per_request']:.0f} tokens |")
    print(f"| Tổng Token Input | {s['total_input_tokens']:,.0f} | {proj_in:,.0f} (~{proj_in/1e6:.2f}M) |")
    print(f"| Tổng Token Output | {s['total_output_tokens']:,.0f} | {proj_out:,.0f} (~{proj_out/1e6:.2f}M) |")
    print(f"| Chi phí Input (USD) | ${c_s_in:.4f} | ${c_f_in:.2f} |")
    print(f"| Chi phí Output (USD) | ${c_s_out:.4f} | ${c_f_out:.2f} |")
    print(f"| **TỔNG CHI PHÍ (USD)** | **${c_s:.4f}** | **${c_f:.2f}** (~{c_f*25400:,.0f} VNĐ) |")
    print("=" * W)
    print(f"\n💡 Nếu gọi từng review 1 (không batch): ~${c_no_batch:.2f} USD")
    print(f"   Nhờ gom {BATCH_SIZE} review/request → Tiết kiệm ~{saving_pct:.1f}% chi phí token!")
    print("=" * W)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Dự toán chi phí API Gemini cho toàn thành phố từ file config.")
    ap.add_argument("--config", default="configs/prague.yaml",
                    help="Đường dẫn file config YAML")
    args = ap.parse_args()
    main(config_path=args.config)
