"""run_pipeline.py — Điều phối chạy toàn bộ quy trình Inside Airbnb từ đầu đến cuối."""
import argparse
import subprocess
import sys
import time
from pathlib import Path
import yaml                                                           # Đọc cấu hình YAML động từ config

ROOT = Path(__file__).resolve().parent                                # Thư mục gốc của dự án


# Hàm thực thi từng bước trong quy trình độc lập qua tiến trình con
def run_step(name, script, args):
    cmd = [sys.executable, str(ROOT / "src" / script), *args]         # Lệnh gọi script Python tương ứng trong thư mục src/
    print(f"\n{'=' * 70}\n[{name}] {script} {' '.join(args)}\n{'=' * 70}", flush=True)
    t0 = time.time()                                                  # Bắt đầu bấm giờ bước chạy
    result = subprocess.run(cmd, cwd=ROOT)                            # Thực thi lệnh tại thư mục gốc
    if result.returncode != 0:                                        # Kiểm tra mã lỗi trả về
        sys.exit(f"\n[LỖI] Bước '{name}' thất bại (mã {result.returncode}). Pipeline dừng.")
    print(f"[{name}] xong sau {time.time() - t0:.1f}s", flush=True)  # Báo cáo thời gian hoàn thành bước


# Hàm điều phối chính toàn bộ pipeline 8 bước
def main():
    ap = argparse.ArgumentParser(description="Chạy toàn bộ pipeline Inside Airbnb")
    ap.add_argument("--config", required=True, help="File cấu hình, ví dụ configs/prague.yaml")
    ap.add_argument("--skip-llm", action="store_true",
                    help="Không gọi API Gemini, chỉ dùng kết quả đã lưu trong cache")
    ap.add_argument("--skip-download", action="store_true",
                    help="Bỏ qua bước tải/lọc (dùng khi data/processed đã có sẵn)")
    ap.add_argument("--skip-eval", action="store_true",
                    help="Bỏ qua bước evaluate (dùng khi chạy thành phố mới chưa có hand_labels.csv)")
    args = ap.parse_args()                                            # Parse các tham số dòng lệnh

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)                                       # Nạp cấu hình từ file YAML
    raw_dir = ROOT / cfg.get("paths", {}).get("raw_dir", "data/raw")  # Lấy đường dẫn raw_dir động từ config

    cfg_args = ["--config", str(Path(args.config))]                   # Tham số config dùng chung cho các module
    t_all = time.time()                                               # Bắt đầu bấm giờ toàn bộ pipeline

    # Bước 1: Tải và lọc dữ liệu thô
    if not args.skip_download:
        run_step("1/8 download", "download.py", cfg_args)
    else:
        print("[1/8 download] bỏ qua (--skip-download)")

    # Bước 2: Kiểm soát chất lượng và làm sạch dữ liệu (QA)
    run_step("2/8 qa", "qa.py", cfg_args)

    # Bước 3: Phân tích đánh giá bằng mô hình ngôn ngữ lớn (LLM)
    llm_args = cfg_args + (["--skip-llm"] if args.skip_llm else [])
    run_step("3/8 llm", "llm.py", llm_args)

    # Bước 4: Chạy bộ phân loại cơ sở dựa trên từ khóa (Baseline)
    run_step("4/8 baseline", "baseline.py", cfg_args)

    # Bước 5: Đánh giá mô hình LLM vs Baseline trên tập nhãn tay (chỉ chạy khi có file nhãn tay và không bị bỏ qua)
    if not args.skip_eval and (ROOT / "samples" / "hand_labels.csv").exists():
        run_step("5/8 evaluate", "evaluate.py", cfg_args)
    else:
        print("[5/8 evaluate] bỏ qua (--skip-eval hoặc chưa có file hand_labels.csv)")

    # Bước 6: Tính toán các chỉ số hoạt động cốt lõi (KPI)
    run_step("6/8 kpi", "kpi.py", cfg_args)

    # Bước 7: Trực quan hóa dữ liệu và xuất biểu đồ ra figures/ (Viz)
    run_step("7/8 viz", "viz.py", cfg_args)

    # Bước 8: Dự toán chi phí API cho toàn thành phố (kiểm tra thư mục raw_dir động theo config)
    if raw_dir.exists() and list(raw_dir.glob("*/reviews.csv.gz")):
        run_step("8/8 estimate_cost", "estimate_cost.py", cfg_args)
    else:
        print(f"[8/8 estimate_cost] bỏ qua: chưa có dữ liệu reviews thô trong {raw_dir}")

    print(f"\nHoàn tất toàn bộ pipeline sau {time.time() - t_all:.1f}s.")
    print("Kết quả: data/processed/ (kpi_*.csv, llm_*), reports/ (qa_report.csv, eval_*.csv), figures/*.png")


if __name__ == "__main__":
    main()
