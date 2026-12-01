"""
src/viz.py — Module Trực quan hóa dữ liệu 3 góc độ (Không gian, Thời gian, LLM & Evaluation)
Xuất biểu đồ chuẩn xuất bản (300 DPI) vào thư mục figures/*.png.

Nội dung bao gồm:
1. Không gian (GIS)  : Bản đồ phân bố tọa độ & mặt bằng giá phòng theo khu vực/phân vùng (A01-A08).
2. Đánh giá mô hình  : So sánh định lượng Baseline (Heuristic NLP) vs Gemini LLM trên Ground Truth.
3. Thời gian (4 mốc) : Biến động quy mô nguồn cung, tỷ lệ lấp đầy/khóa lịch & giá trung vị qua các quý.
4. Phân tích LLM     : Phân bố cảm xúc du khách và tỷ lệ phàn nàn theo 7 khía cạnh đánh giá.
"""

import argparse
import logging
from pathlib import Path
import sys
from typing import Optional

# Thêm thư mục gốc vào sys.path để chạy trực tiếp từ bất kỳ thư mục nào
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Cấu hình thẩm mỹ chuẩn xuất bản (Publication-ready), ưu tiên font hỗ trợ tiếng Việt tốt trên Windows
plt.rcParams.update({
    "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"],
    "axes.edgecolor": "#CCCCCC",
    "axes.linewidth": 0.8,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9.5,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def _load_clean_listings(config: dict) -> pd.DataFrame:
    """Đọc dữ liệu listings đã qua QA (tự động gọi qa.run_qa)."""
    try:
        from src.qa import run_qa
    except ImportError:
        from qa import run_qa

    df = run_qa(config)
    return df[~df["qa_any_flag"]].copy()


# ==============================================================================
# 1. GÓC ĐỘ KHÔNG GIAN (GIS SPATIAL DISTRIBUTION)
# ==============================================================================
def plot_spatial_gis(df_clean: pd.DataFrame, config: dict, out_dir: Path):
    """
    Vẽ biểu đồ GIS 2 panel cho mốc chụp mới nhất có giá sạch:
    - Panel trái: Bản đồ tọa độ GPS (Longitude vs Latitude) tô màu theo giá phòng & gắn nhãn A01-A08.
    - Panel phải: Top 10 khu vực (neighbourhood_cleansed) có giá trung vị cao nhất kèm cỡ mẫu n.
    """
    currency = config.get("currency", "CZK")
    city = config.get("city", "prague").title()

    df_price = df_clean[df_clean["qa_clean_price"]].copy()
    if df_price.empty:
        logger.warning("[Viz-Spatial] Không có dữ liệu giá sạch để vẽ bản đồ GIS.")
        return

    latest_snap = sorted(df_price["snapshot"].unique())[-1]
    sub = df_price[df_price["snapshot"] == latest_snap].copy()

    # Giới hạn thang màu theo phân vị 5% - 95% để tránh outlier làm bệt màu bản đồ
    vmin, vmax = sub["price_clean"].quantile([0.05, 0.95])

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(15.5, 6.5), gridspec_kw={"width_ratios": [1.3, 1]}
    )

    # Panel trái: Bản đồ tọa độ GPS
    sc = ax1.scatter(
        sub["longitude"],
        sub["latitude"],
        c=sub["price_clean"],
        cmap="YlOrRd",
        vmin=vmin,
        vmax=vmax,
        s=24,
        alpha=0.80,
        edgecolors="none",
    )
    cbar = plt.colorbar(sc, ax=ax1, fraction=0.038, pad=0.03)
    cbar.set_label(f"Giá niêm yết ({currency}/đêm)", fontsize=10)

    if "analysis_area" in sub.columns:
        centroids = (
            sub.groupby("analysis_area")[["longitude", "latitude"]]
            .median()
            .reset_index()
        )
        label_offsets = {
            "A04": (-0.012, 0.009),   # Lên trên - sang trái
            "A07": (0.008, 0.010),    # Lên trên - sang phải (tách khỏi A08)
            "A02": (-0.006, 0.003),   # Giữ cao hơn A01 một chút
            "A01": (-0.010, -0.006),  # Kéo A01 xuống dưới - sang trái
            "A05": (-0.005, -0.009),  # Kéo A05 xuống dưới - sang trái để tách hẳn khỏi A06
            "A06": (0.014, -0.004),   # Đẩy A06 sang phải
        }
        for _, row in centroids.iterrows():
            area_name = str(row["analysis_area"])  # Tên phân vùng (ví dụ: A01, A02,...)
            dx, dy = label_offsets.get(area_name, (0.0, 0.0))  # Lấy khoảng dịch bù tọa độ nếu có
            ax1.text(
                row["longitude"] + dx,  # Kinh độ trung vị cộng khoảng dịch
                row["latitude"] + dy,   # Vĩ độ trung vị cộng khoảng dịch
                area_name,              # Nhãn tên phân vùng
                fontsize=8,             # Cỡ chữ 8 giúp hiển thị gọn gàng
                fontweight="bold",      # Chữ in đậm nổi bật
                color="#1A1A1A",        # Màu chữ đen xám đậm
                ha="center",            # Căn ngang giữa
                va="center",            # Căn dọc giữa
                bbox=dict(
                    boxstyle="round,pad=0.18",  # Hộp bo góc đệm vừa vặn 0.18
                    facecolor="white",          # Nền trắng
                    edgecolor="#666666",        # Viền xám trung tính
                    alpha=0.88,                 # Độ trong suốt 88%
                ),
            )

    ax1.set_title(f"Phân bố không gian giá phòng {city} (Mốc {latest_snap})")
    ax1.set_xlabel("Kinh độ (Longitude)")
    ax1.set_ylabel("Vĩ độ (Latitude)")
    ax1.grid(True, linestyle="--", alpha=0.35)

    # Panel phải: Top 10 khu vực theo giá trung vị (lọc n >= 15 để tránh ngoại lai đơn lẻ)
    area_col = config.get("kpi", {}).get("area_col", "neighbourhood_cleansed")  # Cột khu vực
    area_stats = (
        sub.groupby(area_col)
        .agg(median_price=("price_clean", "median"), count=("id", "nunique"))
    )  # Thống kê giá trung vị và cỡ mẫu
    filtered_areas = area_stats[area_stats["count"] >= 15]  # Nâng ngưỡng cỡ mẫu lên >= 15 tránh nhiễu Praha 13, 14
    if len(filtered_areas) < 5:  # Nếu không đủ 5 vùng thì dự phòng về ngưỡng >= 3
        filtered_areas = area_stats[area_stats["count"] >= 3]
    if len(filtered_areas) < 5:  # Nếu vẫn chưa đủ thì lấy toàn bộ
        filtered_areas = area_stats

    top_areas = filtered_areas.sort_values("median_price", ascending=True).tail(10)

    colors = plt.cm.YlOrRd(np.linspace(0.35, 0.85, len(top_areas)))
    bars = ax2.barh(
        top_areas.index,
        top_areas["median_price"],
        color=colors,
        edgecolor="#555555",
        height=0.65,
    )
    ax2.set_title(f"Top {len(top_areas)} khu vực có giá trung vị cao nhất ({latest_snap})")
    ax2.set_xlabel(f"Giá trung vị ({currency}/đêm)")
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    ax2.set_xlim(0, top_areas["median_price"].max() * 1.26)

    for bar, (_, r) in zip(bars, top_areas.iterrows()):
        ax2.text(
            bar.get_width() + top_areas["median_price"].max() * 0.02,
            bar.get_y() + bar.get_height() / 2,
            f"{r['median_price']:,.0f} (n={int(r['count'])})",
            va="center",
            fontsize=8.5,
            color="#222222",
        )

    plt.tight_layout()
    out_path = out_dir / "01_spatial_gis_price_distribution.png"
    plt.savefig(out_path)
    plt.close(fig)
    logger.info(f"[Viz] Đã xuất biểu đồ không gian GIS: {out_path}")


# ==============================================================================
# 2. SO SÁNH HIỆU NĂNG GEMINI LLM VS BASELINE NLP
# ==============================================================================
def plot_llm_vs_baseline(report_dir: Path, out_dir: Path):
    """
    Vẽ biểu đồ 2 panel so sánh định lượng Baseline (Heuristic NLP) vs Gemini LLM:
    - Panel trái: Các chỉ số tổng hợp (Sentiment Macro-F1, Accuracy, Aspects Macro/Micro-F1, Exact Match, Language Accuracy).
    - Panel phải: F1-score chi tiết trên từng khía cạnh trong 7 khía cạnh đánh giá.
    """
    summary_path = report_dir / "eval_summary.csv"
    aspects_path = report_dir / "eval_aspects_detail.csv"

    if not summary_path.exists() or not aspects_path.exists():
        logger.warning("[Viz-Eval] Chưa có file reports/eval_*.csv. Hãy chạy src/evaluate.py trước.")
        return

    df_sum = pd.read_csv(summary_path)
    df_asp = pd.read_csv(aspects_path)

    if df_sum.empty or df_asp.empty:
        logger.warning("[Viz-Eval] Dữ liệu đánh giá trống.")
        return

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(15.5, 6.2), gridspec_kw={"width_ratios": [1.05, 1.15]}
    )
    palette = ["#6C8EBF", "#E06666"]

    # Panel trái: Chỉ số tổng hợp
    metric_map = {
        "sentiment_macro_f1": "Sentiment\nMacro-F1",
        "sentiment_accuracy": "Sentiment\nAccuracy",
        "aspects_macro_f1": "Aspects\nMacro-F1",
        "aspects_micro_f1": "Aspects\nMicro-F1",
        "aspects_exact_match": "Aspects\nExact Match",
        "language_accuracy": "Language\nAccuracy",
    }
    available_metrics = [m for m in metric_map if m in df_sum.columns]
    x = np.arange(len(available_metrics))
    n_models = len(df_sum)
    width = 0.36 if n_models > 1 else 0.5

    for idx, (_, row) in enumerate(df_sum.iterrows()):
        vals = [row[m] * 100 for m in available_metrics]
        offset = (idx - (n_models - 1) / 2) * width
        bars = ax1.bar(
            x + offset,
            vals,
            width=width,
            label=row["model"],
            color=palette[idx % len(palette)],
            edgecolor="#333333",
            linewidth=0.7,
        )
        for b in bars:
            val = b.get_height()  # Lấy giá trị phần trăm của cột
            label_text = "100%" if val >= 99.95 else f"{val:.1f}%"  # Định dạng 100% gọn gàng tránh đè nhãn
            ax1.text(
                b.get_x() + b.get_width() / 2,  # Tọa độ X giữa cột
                val + 1.2,                      # Tọa độ Y phía trên đỉnh cột
                label_text,                     # Nội dung nhãn hiển thị
                ha="center",                    # Căn giữa theo chiều ngang
                va="bottom",                    # Căn chân theo chiều dọc
                fontsize=7.3,                   # Giảm cỡ chữ xuống 7.3 giúp 2 nhãn 100% không chạm sát nhau
                fontweight="bold",              # In đậm giá trị
            )

    ax1.set_title("So sánh hiệu năng tổng thể: Baseline vs Gemini LLM")  # Tiêu đề panel trái
    ax1.set_xticks(x)  # Vị trí trục X
    ax1.set_xticklabels([metric_map[m] for m in available_metrics])  # Nhãn tên các độ đo
    ax1.set_ylabel("Điểm số (%)")  # Đơn vị trục Y
    ax1.set_ylim(0, 122)  # Tăng trần trục Y lên 122 để nhãn không bị chạm khung legend
    ax1.grid(axis="y", linestyle="--", alpha=0.35)  # Đường lưới ngang
    ax1.legend(loc="upper left", ncol=2, frameon=True, fontsize=8.5)  # Đưa legend lên góc trên bên trái

    # Panel phải: F1-score theo từng khía cạnh
    aspect_order = ["vị trí", "sạch sẽ", "chủ nhà", "giá trị", "tiện nghi", "độ ồn", "an toàn"]
    models = df_asp["model"].unique().tolist()
    x_asp = np.arange(len(aspect_order))
    width_asp = 0.36 if len(models) > 1 else 0.5

    for idx, model_name in enumerate(models):
        sub_m = df_asp[df_asp["model"] == model_name].set_index("aspect")
        f1_vals = [
            sub_m.loc[a, "f1"] * 100 if a in sub_m.index else 0.0 for a in aspect_order
        ]
        offset = (idx - (len(models) - 1) / 2) * width_asp
        bars = ax2.bar(
            x_asp + offset,
            f1_vals,
            width=width_asp,
            label=model_name,
            color=palette[idx % len(palette)],
            edgecolor="#333333",
            linewidth=0.7,
        )
        for b in bars:
            ax2.text(
                b.get_x() + b.get_width() / 2,
                b.get_height() + 1.2,
                f"{b.get_height():.1f}",
                ha="center",
                va="bottom",
                fontsize=7.8,
            )

    ax2.set_title("So sánh F1-Score (%) trên từng khía cạnh đánh giá")  # Tiêu đề panel phải
    ax2.set_xticks(x_asp)  # Vị trí trục X
    ax2.set_xticklabels([a.title() for a in aspect_order])  # Nhãn khía cạnh viết hoa
    ax2.set_ylabel("F1-Score (%)")  # Đơn vị trục Y
    ax2.set_ylim(0, 122)  # Tăng trần trục Y lên 122 tránh đè nhãn cột An Toàn
    ax2.grid(axis="y", linestyle="--", alpha=0.35)  # Đường lưới ngang
    ax2.legend(loc="upper right", ncol=2, frameon=True, fontsize=8.5)  # Đưa legend lên góc trên bên phải

    plt.tight_layout()
    out_path = out_dir / "02_eval_llm_vs_baseline.png"
    plt.savefig(out_path)
    plt.close(fig)
    logger.info(f"[Viz] Đã xuất biểu đồ so sánh LLM vs Baseline: {out_path}")


# ==============================================================================
# 3. GÓC ĐỘ THỜI GIAN (BIẾN ĐỘNG KPI QUA 4 QUÝ)
# ==============================================================================
def plot_temporal_kpi_trends(processed_dir: Path, config: dict, out_dir: Path, df_clean: Optional[pd.DataFrame] = None):
    """
    Vẽ diễn biến theo thời gian qua 4 mốc chụp:
    - Panel trái: Quy mô nguồn cung listing hoạt động theo phân vùng (A01-A08).
    - Panel giữa: Tỷ lệ ngày không còn trống trên lịch 365 ngày (%).
    - Panel phải: So sánh giá trung vị giữa các mốc có dữ liệu giá (Mốc 1 vs Mốc 4).
    Tự động tính toán KPI nếu chưa có sẵn file data/processed/kpi_*.csv.
    """
    supply_file = processed_dir / "kpi_supply.csv"
    unavail_file = processed_dir / "kpi_unavailable_rate.csv"
    price_file = processed_dir / "kpi_median_price.csv"

    # Tự động tính toán KPI nếu chưa có file kpi_supply.csv
    if not supply_file.exists():
        try:
            from src.kpi import run_kpi
        except ImportError:
            from kpi import run_kpi
        logger.info("[Viz-Temporal] Chưa tìm thấy kpi_supply.csv, tự động tính toán toàn bộ KPI...")
        run_kpi(config, df=df_clean)

    if not supply_file.exists():
        logger.warning("[Viz-Temporal] Không thể tạo hoặc đọc kpi_supply.csv — bỏ qua biểu đồ thời gian.")
        return

    df_sup = pd.read_csv(supply_file)

    # Xác định loại phân vùng động (ưu tiên analysis_area nếu có, fallback về neighbourhood_cleansed)
    has_analysis = "analysis_area" in df_sup["area_type"].values
    target_area_type = (
        "analysis_area"
        if has_analysis
        else config.get("kpi", {}).get("area_col", "neighbourhood_cleansed")
    )
    area_label = "Phân vùng (A01-A08)" if target_area_type == "analysis_area" else "Khu vực / Quận"

    # Lấy tối đa 8 khu vực tiêu biểu (với Prague có đúng 8 vùng A01-A08 thì lấy trọn vẹn 100%)
    top_areas = (
        df_sup[df_sup["area_type"] == target_area_type]
        .groupby("area")["value"]
        .mean()
        .sort_values(ascending=False)
        .head(8)
        .index.tolist()
    )

    if target_area_type == "analysis_area":
        top_areas = sorted(top_areas)

    n_panels = 3 if price_file.exists() else 2
    fig, axes = plt.subplots(1, n_panels, figsize=(6.2 * n_panels, 5.6))

    # Panel 1: Quy mô nguồn cung
    ax1 = axes[0]
    sub_sup = df_sup[
        (df_sup["area_type"] == target_area_type) & (df_sup["area"].isin(top_areas))
    ]
    for area in top_areas:
        s = sub_sup[sub_sup["area"] == area].sort_values("period")
        ax1.plot(s["period"], s["value"], marker="o", linewidth=2, label=area)

    ax1.set_title(f"Quy mô nguồn cung theo {area_label} (4 mốc)")  # Bỏ .lower() để giữ đúng định dạng A01-A08
    ax1.set_xlabel("Mốc chụp (Snapshot)")  # Nhãn trục X
    ax1.set_ylabel("Số listing hoạt động")  # Nhãn trục Y
    ax1.tick_params(axis="x", rotation=20)  # Xoay nhãn mốc 20 độ
    ax1.grid(True, linestyle="--", alpha=0.35)  # Đường lưới
    ax1.legend(title=area_label, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=4, fontsize=8)  # Đưa legend xuống dưới không đè đường dữ liệu

    # Panel 2: Tỷ lệ ngày không còn trống
    ax2 = axes[1]
    if unavail_file.exists():
        df_un = pd.read_csv(unavail_file)
        sub_un = df_un[
            (df_un["area_type"] == target_area_type) & (df_un["area"].isin(top_areas))
        ]
        for area in top_areas:
            s = sub_un[sub_un["area"] == area].sort_values("period")
            ax2.plot(s["period"], s["value"], marker="s", linewidth=2, label=area)
        ax2.set_title("Tỷ lệ ngày không còn trống 365 ngày (%)")  # Tiêu đề panel giữa
        ax2.set_xlabel("Mốc chụp (Snapshot)")  # Nhãn trục X
        ax2.set_ylabel("Tỷ lệ không trống (%)")  # Nhãn trục Y
        ax2.tick_params(axis="x", rotation=20)  # Xoay nhãn mốc 20 độ
        ax2.grid(True, linestyle="--", alpha=0.35)  # Đường lưới
        ax2.legend(title=area_label, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=4, fontsize=8)  # Đưa legend xuống dưới không đè đường dữ liệu

    # Panel 3: So sánh giá trung vị giữa các mốc có dữ liệu giá (Mốc 1 vs Mốc 4)
    if price_file.exists():
        ax3 = axes[2]
        currency = config.get("currency", "CZK")
        df_pr = pd.read_csv(price_file)
        sub_pr = df_pr[
            (df_pr["area_type"] == target_area_type) & (df_pr["area"].isin(top_areas))
        ]
        periods = sorted(sub_pr["period"].unique())
        x = np.arange(len(top_areas))
        w = 0.36 if len(periods) > 1 else 0.5
        bar_colors = ["#5C9EAD", "#E07A5F"]

        for idx, per in enumerate(periods):
            s = sub_pr[sub_pr["period"] == per].set_index("area")
            vals = [s.loc[a, "value"] if a in s.index else 0.0 for a in top_areas]
            offset = (idx - (len(periods) - 1) / 2) * w
            ax3.bar(
                x + offset,
                vals,
                width=w,
                label=str(per),
                color=bar_colors[idx % len(bar_colors)],
                edgecolor="#333333",
                linewidth=0.7,
            )

        ax3.set_title(f"Giá trung vị ({currency}/đêm) các mốc có giá")  # Tiêu đề panel phải
        ax3.set_xticks(x)  # Vị trí trục X
        ax3.set_xticklabels(top_areas, rotation=25 if target_area_type != "analysis_area" else 0)  # Nhãn khu vực
        ax3.set_xlabel(area_label)  # Nhãn trục X
        ax3.set_ylabel(f"Giá trung vị ({currency})")  # Nhãn trục Y
        ax3.grid(axis="y", linestyle="--", alpha=0.35)  # Đường lưới ngang
        max_pr = sub_pr["value"].max() if not sub_pr.empty else 1000  # Tìm giá trị lớn nhất của cột
        ax3.set_ylim(0, max_pr * 1.18)  # Nâng trần trục Y thêm 18% để cột A07 cách xa khung legend
        ax3.legend(title="Mốc chụp", loc="upper right")  # Đặt legend ở góc trên bên phải

    plt.tight_layout()
    out_path = out_dir / "03_temporal_kpi_trends.png"
    plt.savefig(out_path)
    plt.close(fig)
    logger.info(f"[Viz] Đã xuất biểu đồ xu hướng thời gian: {out_path}")


# ==============================================================================
# 4. GÓC ĐỘ LLM (PHÂN BỐ CẢM XÚC & KHÍA CẠNH PHÀN NÀN)
# ==============================================================================
def plot_llm_sentiment_aspects(config: dict, out_dir: Path):
    """Vẽ phân bố cảm xúc và tỷ lệ nhắc đến 7 khía cạnh (tách riêng nhóm Negative/Mixed)."""
    summary_csv = Path(
        config.get("llm", {}).get("summary_csv", "data/processed/llm_sentiment_summary.csv")
    )
    if not summary_csv.exists():
        logger.warning(f"[Viz-LLM] Không thấy {summary_csv} — bỏ qua biểu đồ LLM.")
        return

    df_llm = pd.read_csv(summary_csv)
    if df_llm.empty:
        return

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(15, 5.8), gridspec_kw={"width_ratios": [0.85, 1.25]}
    )

    # Panel trái: Phân bố cảm xúc tổng thể
    sent_order = ["positive", "mixed", "negative"]
    sent_colors = ["#4CAF50", "#FFB74D", "#E53935"]
    counts = [int((df_llm["sentiment"] == s).sum()) for s in sent_order]
    pcts = [c / len(df_llm) * 100 for c in counts]

    bars = ax1.bar(
        ["Tích cực\n(Positive)", "Hỗn hợp\n(Mixed)", "Tiêu cực\n(Negative)"],
        pcts,
        color=sent_colors,
        width=0.52,
        edgecolor="#333333",
    )
    for b, c in zip(bars, counts):
        ax1.text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + 1.2,
            f"{b.get_height():.1f}%\n({c})",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )
    ax1.set_title(f"Phân bố cảm xúc du khách (n = {len(df_llm):,} reviews)")
    ax1.set_ylabel("Tỷ lệ (%)")
    ax1.set_ylim(0, max(pcts) * 1.24 if pcts else 100)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel phải: Tỷ lệ nhắc tới từng khía cạnh
    aspects = config.get("llm", {}).get(
        "aspects",
        ["vị trí", "sạch sẽ", "chủ nhà", "giá trị", "tiện nghi", "độ ồn", "an toàn"],
    )
    neg_df = df_llm[df_llm["sentiment"].isin(["mixed", "negative"])]

    all_rates = []
    neg_rates = []
    valid_aspects = []
    for asp in aspects:
        col = "aspect_" + asp.replace(" ", "_")
        if col in df_llm.columns:
            valid_aspects.append(asp.title())
            all_rates.append(df_llm[col].mean() * 100)
            neg_rates.append(neg_df[col].mean() * 100 if len(neg_df) > 0 else 0.0)

    y = np.arange(len(valid_aspects))
    h = 0.36
    bars_all = ax2.barh(
        y - h / 2,
        all_rates,
        height=h,
        label="Tất cả reviews",
        color="#5C9EAD",
        edgecolor="#333333",
    )
    bars_neg = ax2.barh(
        y + h / 2,
        neg_rates,
        height=h,
        label="Nhóm phàn nàn (Mixed / Negative)",
        color="#E06666",
        edgecolor="#333333",
    )

    max_rate = max(all_rates + neg_rates) if (all_rates or neg_rates) else 100
    ax2.set_xlim(0, max_rate * 1.18)

    for b in bars_all:
        ax2.text(
            b.get_width() + max_rate * 0.015,
            b.get_y() + b.get_height() / 2,
            f"{b.get_width():.1f}%",
            va="center",
            fontsize=8,
        )
    for b in bars_neg:
        ax2.text(
            b.get_width() + max_rate * 0.015,
            b.get_y() + b.get_height() / 2,
            f"{b.get_width():.1f}%",
            va="center",
            fontsize=8,
            color="#990000",
        )

    ax2.set_yticks(y)
    ax2.set_yticklabels(valid_aspects)
    ax2.invert_yaxis()
    ax2.set_xlabel("Tỷ lệ review nhắc đến khía cạnh (%)")
    ax2.set_title("Tần suất khía cạnh được nhắc đến & Điểm nóng phàn nàn")
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    ax2.legend(loc="lower right")

    plt.tight_layout()
    out_path = out_dir / "04_llm_sentiment_and_complaints.png"
    plt.savefig(out_path)
    plt.close(fig)
    logger.info(f"[Viz] Đã xuất biểu đồ cảm xúc & khía cạnh LLM: {out_path}")

# ==============================================================================
# 4b. GÓC ĐỘ CHÍNH SÁCH (THƯƠNG MẠI HÓA, TRẦN 90 NGÀY & ĐIỂM NÓNG TIẾNG ỒN)
# ==============================================================================
def plot_policy_hotspots(
    processed_dir: Path,
    config: dict,
    out_dir: Path,
    df_clean: Optional[pd.DataFrame] = None,
):
    """
    Vẽ biểu đồ 3 panel phục vụ trực tiếp các đề xuất chính sách:
    - Panel 1: Tỷ lệ chủ nhà thương mại (>=2 căn) & Tỷ lệ nguyên căn theo vùng (mốc mới nhất).
    - Panel 2: Số đêm lấp đầy TB/năm so với ngưỡng Trần 90 ngày/năm (mốc mới nhất).
    - Panel 3: Tỷ lệ review phàn nàn về độ ồn theo vùng (gộp mọi năm, kèm cỡ mẫu n).
    """
    multi_file = processed_dir / "kpi_multi_host_share.csv"
    entire_file = processed_dir / "kpi_entire_home_share.csv"
    occ_file = processed_dir / "kpi_occupancy.csv"
    noise_file = processed_dir / "kpi_noise_complaint_rate.csv"

    # Tự động chạy KPI nếu chưa có file đầu vào
    if not multi_file.exists():
        try:
            from src.kpi import run_kpi
        except ImportError:
            from kpi import run_kpi
        logger.info("[Viz-Policy] Chưa thấy kpi_multi_host_share.csv, tự động tính KPI...")
        run_kpi(config, df=df_clean)

    if not multi_file.exists() or not occ_file.exists():
        logger.warning("[Viz-Policy] Thiếu file KPI thương mại hóa/lấp đầy — bỏ qua biểu đồ 05.")
        return

    df_multi = pd.read_csv(multi_file)
    df_entire = pd.read_csv(entire_file) if entire_file.exists() else pd.DataFrame()
    df_occ = pd.read_csv(occ_file)
    df_noise = pd.read_csv(noise_file) if noise_file.exists() else pd.DataFrame()

    # Chọn cấp phân vùng động: ưu tiên analysis_area (A01-A08), fallback về neighbourhood_cleansed
    has_analysis = "analysis_area" in df_multi["area_type"].values
    target_area_type = (
        "analysis_area"
        if has_analysis
        else config.get("kpi", {}).get("area_col", "neighbourhood_cleansed")
    )
    area_label = "Phân vùng (A01-A08)" if target_area_type == "analysis_area" else "Khu vực / Quận"
    latest_snap = sorted(df_multi["period"].astype(str).unique())[-1]

    # Xác định danh sách vùng hiển thị (tối đa 8 vùng, lọc nhiễu mẫu nhỏ khi đổi thành phố)
    sub_multi_all = df_multi[
        (df_multi["area_type"] == target_area_type)
        & (df_multi["period"].astype(str) == latest_snap)
    ].copy()
    if target_area_type == "analysis_area":
        areas = sorted(sub_multi_all["area"].unique().tolist())
    else:
        valid = sub_multi_all[sub_multi_all["n"] >= 15]
        if len(valid) < 5:
            valid = sub_multi_all[sub_multi_all["n"] >= 3]
        if valid.empty:
            valid = sub_multi_all
        areas = valid.sort_values("n", ascending=False).head(8)["area"].tolist()

    if not areas:
        logger.warning("[Viz-Policy] Không có vùng hợp lệ để vẽ biểu đồ chính sách.")
        return

    n_panels = 3 if not df_noise.empty else 2
    fig, axes = plt.subplots(1, n_panels, figsize=(6.5 * n_panels, 5.8))
    x = np.arange(len(areas))
    rot = 0 if target_area_type == "analysis_area" else 28

    # ---- Panel 1: Chủ nhà thương mại & Tỷ lệ nguyên căn ----
    ax1 = axes[0]
    s_multi = sub_multi_all.set_index("area")
    multi_vals = [float(s_multi.loc[a, "value"]) if a in s_multi.index else 0.0 for a in areas]

    if not df_entire.empty:
        s_ent = df_entire[
            (df_entire["area_type"] == target_area_type)
            & (df_entire["period"].astype(str) == latest_snap)
        ].set_index("area")
        entire_vals = [float(s_ent.loc[a, "value"]) if a in s_ent.index else 0.0 for a in areas]
        w = 0.36
        b1 = ax1.bar(
            x - w / 2, multi_vals, width=w,
            label=f"Chủ thương mại (≥{config.get('kpi', {}).get('commercial_threshold', 2)} căn)",
            color="#E06666", edgecolor="#333333", linewidth=0.7,
        )
        b2 = ax1.bar(
            x + w / 2, entire_vals, width=w,
            label="Căn hộ nguyên căn",
            color="#5C9EAD", edgecolor="#333333", linewidth=0.7,
        )
        for bars in (b1, b2):
            for b in bars:
                ax1.text(
                    b.get_x() + b.get_width() / 2, b.get_height() + 1.2,
                    f"{b.get_height():.0f}%", ha="center", va="bottom", fontsize=7.5,
                )
    else:
        b1 = ax1.bar(x, multi_vals, width=0.55, color="#E06666", edgecolor="#333333", linewidth=0.7)
        for b in b1:
            ax1.text(
                b.get_x() + b.get_width() / 2, b.get_height() + 1.2,
                f"{b.get_height():.1f}%", ha="center", va="bottom", fontsize=8,
            )

    ax1.set_title(f"Mức độ thương mại hóa theo vùng ({latest_snap})")
    ax1.set_xticks(x)
    ax1.set_xticklabels(areas, rotation=rot)
    ax1.set_xlabel(area_label)
    ax1.set_ylabel("Tỷ lệ (%)")
    ax1.set_ylim(0, 120)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="upper center", ncol=2, frameon=True, fontsize=8.2)

    # ---- Panel 2: Số đêm lấp đầy TB/năm so với Trần 90 ngày ----
    ax2 = axes[1]
    occ_latest = sorted(df_occ["period"].astype(str).unique())[-1]
    s_occ = df_occ[
        (df_occ["area_type"] == target_area_type)
        & (df_occ["period"].astype(str) == occ_latest)
    ].set_index("area")
    occ_vals = [float(s_occ.loc[a, "value"]) if a in s_occ.index else 0.0 for a in areas]
    cap_nights = 90
    bar_colors = ["#D9534F" if v >= cap_nights else "#6C8EBF" for v in occ_vals]

    bars_occ = ax2.bar(x, occ_vals, width=0.55, color=bar_colors, edgecolor="#333333", linewidth=0.7)
    ax2.axhline(
        cap_nights, color="#B71C1C", linestyle="--", linewidth=1.8,
        label=f"Ngưỡng đề xuất: Trần {cap_nights} đêm/năm",
    )
    for b in bars_occ:
        ax2.text(
            b.get_x() + b.get_width() / 2, b.get_height() + 2.0,
            f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold",
        )

    max_occ = max(occ_vals + [cap_nights])
    ax2.set_title(f"Số đêm lấp đầy ước tính/năm ({occ_latest})")
    ax2.set_xticks(x)
    ax2.set_xticklabels(areas, rotation=rot)
    ax2.set_xlabel(area_label)
    ax2.set_ylabel("Số đêm lấp đầy TB (đêm/năm)")
    ax2.set_ylim(0, max_occ * 1.24)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="upper right", frameon=True, fontsize=8.5)

    # ---- Panel 3: Điểm nóng phàn nàn tiếng ồn (LLM, gộp mọi năm) ----
    if n_panels == 3:
        ax3 = axes[2]
        sub_noise = df_noise[
            (df_noise["area_type"] == target_area_type)
            & (df_noise["period"].astype(str) == "ALL")
        ].copy()
        if target_area_type != "analysis_area":
            valid_n = sub_noise[sub_noise["n"] >= 10]
            if len(valid_n) >= 5:
                sub_noise = valid_n
            sub_noise = sub_noise.sort_values("value", ascending=False).head(8)

        sub_noise = sub_noise.sort_values("value", ascending=True)
        y_n = np.arange(len(sub_noise))
        n_bars = len(sub_noise)
        # Tô đỏ đậm cho top 3 vùng có tỷ lệ phàn nàn tiếng ồn cao nhất
        noise_colors = [
            "#D9534F" if idx >= n_bars - 3 else "#8FAADC" for idx in range(n_bars)
        ]

        bars_n = ax3.barh(
            y_n, sub_noise["value"], color=noise_colors, edgecolor="#333333", height=0.62
        )
        max_noise = float(sub_noise["value"].max()) if not sub_noise.empty else 10.0
        ax3.set_xlim(0, max(max_noise * 1.35, 1.0))

        for b, (_, r) in zip(bars_n, sub_noise.iterrows()):
            ax3.text(
                b.get_width() + max(max_noise * 0.02, 0.15),
                b.get_y() + b.get_height() / 2,
                f"{r['value']:.1f}% (n={int(r['n'])})",
                va="center", fontsize=8.2, color="#222222",
            )

        ax3.set_yticks(y_n)
        ax3.set_yticklabels(sub_noise["area"])
        ax3.set_xlabel("Tỷ lệ review phàn nàn độ ồn (%)")
        ax3.set_title("Điểm nóng phàn nàn tiếng ồn theo vùng (LLM)")
        ax3.grid(axis="x", linestyle="--", alpha=0.35)

    plt.tight_layout()
    out_path = out_dir / "05_policy_hotspots.png"
    plt.savefig(out_path)
    plt.close(fig)
    logger.info(f"[Viz] Đã xuất biểu đồ điểm nóng chính sách: {out_path}")

# ==============================================================================
# 5. HÀM ĐIỀU PHỐI CHÍNH
# ==============================================================================
def run_visualization(
    config_path: str = "configs/prague.yaml",
    report_dir: str = "reports",
    figures_dir: str = "figures",
):
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    processed_dir = Path(cfg.get("paths", {}).get("processed_dir", "data/processed"))
    out_dir = Path(figures_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df_clean = _load_clean_listings(cfg)

    # 1. Biểu đồ không gian GIS
    plot_spatial_gis(df_clean, cfg, out_dir)

    # 2. Biểu đồ so sánh LLM vs Baseline
    plot_llm_vs_baseline(Path(report_dir), out_dir)

    # 3. Biểu đồ xu hướng thời gian (4 mốc - tự động đảm bảo có KPI)
    plot_temporal_kpi_trends(processed_dir, cfg, out_dir, df_clean=df_clean)

    # 4. Biểu đồ phân bố cảm xúc & khía cạnh phàn nàn LLM
    plot_llm_sentiment_aspects(cfg, out_dir)

    # 5. Biểu đồ điểm nóng chính sách (Thương mại hóa, Trần 90 ngày, Độ ồn)
    plot_policy_hotspots(processed_dir, cfg, out_dir, df_clean=df_clean)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Chạy pipeline trực quan hóa 3 góc độ")
    parser.add_argument("--config", default="configs/prague.yaml", help="Đường dẫn file YAML")
    parser.add_argument("--report-dir", default="reports", help="Thư mục báo cáo đánh giá")
    parser.add_argument("--figures-dir", default="figures", help="Thư mục xuất ảnh PNG")
    args = parser.parse_args()
    run_visualization(
        config_path=args.config,
        report_dir=args.report_dir,
        figures_dir=args.figures_dir,
    )
