"""
src/evaluate.py — Module đánh giá định lượng (Evaluation) & Phân tích lỗi (Error Analysis)
so sánh giữa Baseline NLP (src/baseline.py) và Gemini LLM (src/llm.py) trên tập Ground Truth
(samples/hand_labels.csv).

Tính toán:
1. Phân loại cảm xúc (Sentiment - Multi-class: positive, mixed, negative):
   - Accuracy, Macro-Precision, Macro-Recall, Macro-F1, Weighted-F1 và F1 từng nhãn.
2. Trích xuất đa khía cạnh (Aspects - Multi-label trên 7 khía cạnh):
   - Precision, Recall, F1 cho từng khía cạnh.
   - Macro-F1, Micro-F1, Exact Match Ratio trên toàn bộ 7 khía cạnh.
3. Nhận diện ngôn ngữ (Language - Multi-class):
   - Accuracy và Macro-F1.
4. Xuất báo cáo chuẩn CSV vào thư mục reports/:
   - reports/eval_summary.csv        : Bảng tổng hợp so sánh Baseline vs Gemini LLM
   - reports/eval_aspects_detail.csv : Bảng chi tiết Precision/Recall/F1 của 7 khía cạnh
   - reports/error_analysis.csv      : Bảng đối chiếu từng dòng và phân tích lỗi sai


"""

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Set, Tuple

import pandas as pd
import yaml

# Thêm thư mục gốc vào sys.path để chạy trực tiếp: python src/evaluate.py
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.baseline import DEFAULT_ASPECTS, analyze_review_baseline

SENTIMENT_CLASSES = ["positive", "mixed", "negative"]

# 5 ngôn ngữ mà baseline.py có thể nhận diện; mọi ngôn ngữ khác → 'other'
BASELINE_KNOWN_LANGS = {"en", "cs", "de", "es", "fr"}


def normalize_language(lang_code: str) -> str:
    """
    Chuẩn hóa mã ngôn ngữ về hệ 6 nhãn của Baseline:
      'en', 'cs', 'de', 'es', 'fr', 'other'

    - baseline.py trả 'other' cho mọi ngôn ngữ ngoài 5 tiếng chính.
    - Gemini LLM có thể trả ISO đầy đủ: 'ru', 'pl', 'it', 'ko'...
    - Hàm này quy đổi tất cả về cùng không gian nhãn trước khi tính metrics,
      tránh chấm sai oan ('ru' của LLM ≠ 'other' của Baseline dù đều đúng).
    """
    code = str(lang_code).strip().lower()
    return code if code in BASELINE_KNOWN_LANGS else "other"


# ==============================================================================
# 1. HÀM TIỆN ÍCH ĐỌC DỮ LIỆU & CHUẨN HÓA NHÃN
# ==============================================================================

def parse_aspects_str(val: Any, allowed_aspects: Optional[List[str]] = None) -> List[str]:
    """Tách chuỗi khía cạnh trong CSV ('vị trí, sạch sẽ') thành list chuẩn đã strip khoảng trắng."""
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return []
    s = str(val).strip()
    if not s or s.lower() == "nan":
        return []
    raw_items = [a.strip().lower() for a in s.split(",") if a.strip()]
    if allowed_aspects:
        allowed_set = set(allowed_aspects)
        return [a for a in allowed_aspects if a in raw_items and a in allowed_set]
    return raw_items


def normalize_aspects_list(val: Any, allowed_aspects: Optional[List[str]] = None) -> List[str]:
    """Chuẩn hóa list khía cạnh đọc từ JSONL cache (phòng ngừa dư khoảng trắng như ' chủ nhà')."""
    if not val:
        return []
    if isinstance(val, str):
        return parse_aspects_str(val, allowed_aspects=allowed_aspects)
    cleaned = [str(a).strip().lower() for a in val if str(a).strip()]
    if allowed_aspects:
        return [a for a in allowed_aspects if a in cleaned]
    return cleaned


def load_ground_truth(
    hand_labels_path: str = "samples/hand_labels.csv",
    allowed_aspects: Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    Đọc file nhãn tay Ground Truth (samples/hand_labels.csv).
    Chỉ giữ các dòng đã được thành viên điền nhãn sentiment hợp lệ.
    """
    path = Path(hand_labels_path)
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy file nhãn tay: {hand_labels_path}")

    df = pd.read_csv(path, encoding="utf-8-sig")
    df["review_id"] = df["review_id"].astype(str).str.strip()
    df["listing_id"] = df["listing_id"].astype(str).str.strip()

    # Lọc các dòng đã có nhãn sentiment hợp lệ (positive / mixed / negative)
    df["sentiment_clean"] = (
        df["sentiment"].fillna("").astype(str).str.strip().str.lower()
    )
    df_labeled = df[df["sentiment_clean"].isin(SENTIMENT_CLASSES)].copy()

    df_labeled["language_clean"] = (
        df_labeled["language"].fillna("en").astype(str).str.strip().str.lower()
        .apply(normalize_language)
    )
    df_labeled["aspects_list"] = df_labeled["aspects"].apply(
        lambda x: parse_aspects_str(x, allowed_aspects=allowed_aspects)
    )
    return df_labeled.reset_index(drop=True)


def load_jsonl_predictions(
    jsonl_path: str, allowed_aspects: Optional[List[str]] = None
) -> Dict[str, Dict[str, Any]]:
    """Đọc kết quả dự đoán từ file JSONL (llm_cache.jsonl hoặc baseline_cache.jsonl)."""
    preds: Dict[str, Dict[str, Any]] = {}
    path = Path(jsonl_path)
    if not path.exists() or path.stat().st_size == 0:
        return preds

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                rid = str(rec.get("review_id", "")).strip()
                if not rid:
                    continue
                preds[rid] = {
                    "review_id": rid,
                    "language": normalize_language(str(rec.get("language", "en"))),
                    "sentiment": str(rec.get("sentiment", "positive")).strip().lower(),
                    "aspects": normalize_aspects_list(
                        rec.get("aspects", []), allowed_aspects=allowed_aspects
                    ),
                }
            except Exception:
                continue
    return preds


# ==============================================================================
# 2. HÀM TÍNH TOÁN CHỈ SỐ ĐÁNH GIÁ (PURE PYTHON / PANDAS - KHÔNG PHỤ THUỘC SKLEARN)
# ==============================================================================

def compute_multiclass_metrics(
    y_true: List[str], y_pred: List[str], labels: List[str]
) -> Dict[str, Any]:
    """
    Tính Accuracy, Precision, Recall, Macro-F1, Weighted-F1 và F1 từng lớp cho bài toán Multi-class.
    Chỉ tính trung bình Macro trên các lớp thực sự xuất hiện trong Ground Truth hoặc dự đoán (active classes)
    và đồng thời cung cấp cả Macro trên toàn bộ tập nhãn cố định.
    """
    n = len(y_true)
    if n == 0:
        return {}

    correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)
    accuracy = correct / n

    per_class: Dict[str, Dict[str, float]] = {}
    active_labels: List[str] = []

    for lbl in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == lbl and p == lbl)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != lbl and p == lbl)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == lbl and p != lbl)
        support = sum(1 for t in y_true if t == lbl)

        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

        per_class[lbl] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "support": support,
        }
        if support > 0 or (tp + fp) > 0:
            active_labels.append(lbl)

    eval_labels = active_labels if active_labels else labels
    macro_prec = sum(per_class[l]["precision"] for l in eval_labels) / len(eval_labels)
    macro_rec = sum(per_class[l]["recall"] for l in eval_labels) / len(eval_labels)
    macro_f1 = sum(per_class[l]["f1"] for l in eval_labels) / len(eval_labels)

    weighted_f1 = (
        sum(per_class[l]["f1"] * per_class[l]["support"] for l in labels) / n
        if n > 0
        else 0.0
    )

    return {
        "accuracy": round(accuracy, 4),
        "macro_precision": round(macro_prec, 4),
        "macro_recall": round(macro_rec, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "per_class": per_class,
    }


def compute_multilabel_aspect_metrics(
    y_true_lists: List[List[str]],
    y_pred_lists: List[List[str]],
    aspect_labels: List[str],
) -> Dict[str, Any]:
    """
    Tính Precision, Recall, F1 cho từng khía cạnh (Multi-label classification),
    cùng với Macro-F1, Micro-F1 và Exact Match Ratio trên toàn bộ 7 khía cạnh.
    """
    n = len(y_true_lists)
    if n == 0:
        return {}

    per_aspect: Dict[str, Dict[str, Any]] = {}
    total_tp, total_fp, total_fn = 0, 0, 0
    active_aspects: List[str] = []

    for asp in aspect_labels:
        tp = sum(
            1 for t_list, p_list in zip(y_true_lists, y_pred_lists)
            if (asp in t_list) and (asp in p_list)
        )
        fp = sum(
            1 for t_list, p_list in zip(y_true_lists, y_pred_lists)
            if (asp not in t_list) and (asp in p_list)
        )
        fn = sum(
            1 for t_list, p_list in zip(y_true_lists, y_pred_lists)
            if (asp in t_list) and (asp not in p_list)
        )
        support = sum(1 for t_list in y_true_lists if asp in t_list)

        total_tp += tp
        total_fp += fp
        total_fn += fn

        prec = tp / (tp + fp) if (tp + fp) > 0 else (1.0 if support == 0 else 0.0)
        rec = tp / (tp + fn) if (tp + fn) > 0 else (1.0 if (tp + fp) == 0 else 0.0)
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

        per_aspect[asp] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "support": support,
            "tp": tp,
            "fp": fp,
            "fn": fn,
        }
        if support > 0 or (tp + fp) > 0:
            active_aspects.append(asp)

    eval_aspects = active_aspects if active_aspects else aspect_labels
    macro_prec = sum(per_aspect[a]["precision"] for a in eval_aspects) / len(eval_aspects)
    macro_rec = sum(per_aspect[a]["recall"] for a in eval_aspects) / len(eval_aspects)
    macro_f1 = sum(per_aspect[a]["f1"] for a in eval_aspects) / len(eval_aspects)

    micro_prec = (
        total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    )
    micro_rec = (
        total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    )
    micro_f1 = (
        2 * micro_prec * micro_rec / (micro_prec + micro_rec)
        if (micro_prec + micro_rec) > 0
        else 0.0
    )

    exact_matches = sum(
        1 for t_list, p_list in zip(y_true_lists, y_pred_lists)
        if set(t_list) == set(p_list)
    )
    exact_match_ratio = exact_matches / n

    return {
        "macro_precision": round(macro_prec, 4),
        "macro_recall": round(macro_rec, 4),
        "macro_f1": round(macro_f1, 4),
        "micro_precision": round(micro_prec, 4),
        "micro_recall": round(micro_rec, 4),
        "micro_f1": round(micro_f1, 4),
        "exact_match_ratio": round(exact_match_ratio, 4),
        "per_aspect": per_aspect,
    }


# ==============================================================================
# 3. HÀM ĐIỀU PHỐI ĐÁNH GIÁ & XUẤT BÁO CÁO PHÂN TÍCH LỖI
# ==============================================================================

def evaluate_model_predictions(
    model_name: str,
    df_gt: pd.DataFrame,
    preds_map: Dict[str, Dict[str, Any]],
    aspect_labels: List[str],
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Đánh giá một mô hình (Baseline hoặc Gemini LLM) trên tập Ground Truth."""
    matched_rows = []
    for _, row in df_gt.iterrows():
        rid = str(row["review_id"]).strip()
        if rid in preds_map:
            matched_rows.append((row, preds_map[rid]))

    if not matched_rows:
        return {}, []

    y_true_sent = [r["sentiment_clean"] for r, _ in matched_rows]
    y_pred_sent = [p["sentiment"] for _, p in matched_rows]

    y_true_lang = [r["language_clean"] for r, _ in matched_rows]
    y_pred_lang = [p["language"] for _, p in matched_rows]

    y_true_asp = [r["aspects_list"] for r, _ in matched_rows]
    y_pred_asp = [p["aspects"] for _, p in matched_rows]

    all_langs = sorted(list(set(y_true_lang) | set(y_pred_lang)))

    sent_metrics = compute_multiclass_metrics(y_true_sent, y_pred_sent, SENTIMENT_CLASSES)
    lang_metrics = compute_multiclass_metrics(y_true_lang, y_pred_lang, all_langs)
    asp_metrics = compute_multilabel_aspect_metrics(y_true_asp, y_pred_asp, aspect_labels)

    summary = {
        "model": model_name,
        "evaluated_samples": len(matched_rows),
        "sentiment_accuracy": sent_metrics["accuracy"],
        "sentiment_macro_precision": sent_metrics["macro_precision"],
        "sentiment_macro_recall": sent_metrics["macro_recall"],
        "sentiment_macro_f1": sent_metrics["macro_f1"],
        "sentiment_weighted_f1": sent_metrics["weighted_f1"],
        "aspects_macro_precision": asp_metrics["macro_precision"],
        "aspects_macro_recall": asp_metrics["macro_recall"],
        "aspects_macro_f1": asp_metrics["macro_f1"],
        "aspects_micro_precision": asp_metrics["micro_precision"],
        "aspects_micro_recall": asp_metrics["micro_recall"],
        "aspects_micro_f1": asp_metrics["micro_f1"],
        "aspects_exact_match": asp_metrics["exact_match_ratio"],
        "language_accuracy": lang_metrics["accuracy"],
        "language_macro_f1": lang_metrics["macro_f1"],
    }

    aspect_detail_rows = []
    for asp, m in asp_metrics["per_aspect"].items():
        aspect_detail_rows.append(
            {
                "model": model_name,
                "aspect": asp,
                "precision": m["precision"],
                "recall": m["recall"],
                "f1": m["f1"],
                "support": m["support"],
                "tp": m["tp"],
                "fp": m["fp"],
                "fn": m["fn"],
            }
        )

    return summary, aspect_detail_rows


def build_error_analysis_table(
    df_gt: pd.DataFrame,
    baseline_preds: Dict[str, Dict[str, Any]],
    llm_preds: Dict[str, Dict[str, Any]],
) -> pd.DataFrame:
    """
    Xây dựng bảng Error Analysis chi tiết trên các dòng có sự khác biệt
    giữa nhãn tay (Ground Truth) và Baseline hoặc Gemini LLM.
    """
    error_rows: List[Dict[str, Any]] = []

    for _, row in df_gt.iterrows():
        rid = str(row["review_id"]).strip()
        gt_sent = row["sentiment_clean"]
        gt_asp = row["aspects_list"]
        gt_asp_str = ", ".join(gt_asp)

        b_pred = baseline_preds.get(rid, {})
        b_sent = b_pred.get("sentiment", "")
        b_asp = b_pred.get("aspects", [])
        b_asp_str = ", ".join(b_asp)

        l_pred = llm_preds.get(rid, {})
        l_sent = l_pred.get("sentiment", "")
        l_asp = l_pred.get("aspects", [])
        l_asp_str = ", ".join(l_asp)

        b_sent_err = (b_sent != gt_sent) if b_pred else False
        b_asp_err = (set(b_asp) != set(gt_asp)) if b_pred else False

        l_sent_err = (l_sent != gt_sent) if l_pred else False
        l_asp_err = (set(l_asp) != set(gt_asp)) if l_pred else False

        if b_sent_err or b_asp_err or l_sent_err or l_asp_err:
            err_types = []
            if b_sent_err:
                err_types.append(f"Baseline_Sent({b_sent}!={gt_sent})")
            if b_asp_err:
                fp_b = [a for a in b_asp if a not in gt_asp]
                fn_b = [a for a in gt_asp if a not in b_asp]
                err_types.append(f"Baseline_Asp(FP={fp_b}, FN={fn_b})")
            if l_sent_err:
                err_types.append(f"LLM_Sent({l_sent}!={gt_sent})")
            if l_asp_err:
                fp_l = [a for a in l_asp if a not in gt_asp]
                fn_l = [a for a in gt_asp if a not in l_asp]
                err_types.append(f"LLM_Asp(FP={fp_l}, FN={fn_l})")

            error_rows.append(
                {
                    "stt": row.get("stt", ""),
                    "assigned_to": row.get("assigned_to", ""),
                    "review_id": rid,
                    "gt_sentiment": gt_sent,
                    "baseline_sentiment": b_sent,
                    "llm_sentiment": l_sent if l_pred else "N/A",
                    "gt_aspects": gt_asp_str,
                    "baseline_aspects": b_asp_str,
                    "llm_aspects": l_asp_str if l_pred else "N/A",
                    "error_summary": " | ".join(err_types),
                    "comments": str(row.get("comments", ""))[:300],
                }
            )

    return pd.DataFrame(error_rows)


def run_evaluation(
    config_path: str = "configs/prague.yaml",
    hand_labels_path: str = "samples/hand_labels.csv",
    report_dir: str = "reports",
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Chạy toàn bộ quy trình đánh giá Baseline vs Gemini LLM và xuất báo cáo CSV."""
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    llm_cfg = cfg.get("llm", {})
    allowed_aspects = llm_cfg.get("aspects", DEFAULT_ASPECTS)
    llm_cache_path = llm_cfg.get("cache", "data/processed/llm_cache.jsonl")

    df_gt = load_ground_truth(hand_labels_path, allowed_aspects=allowed_aspects)
    print(
        f"\n=== ĐÁNH GIÁ MÔ HÌNH TRÊN GROUND TRUTH ({len(df_gt)} dòng đã gán nhãn) ==="
    )

    # 1. Tạo dự đoán trực tiếp từ Baseline NLP cho toàn bộ dòng trong Ground Truth
    baseline_preds: Dict[str, Dict[str, Any]] = {}
    for _, row in df_gt.iterrows():
        rid = str(row["review_id"]).strip()
        baseline_preds[rid] = analyze_review_baseline(
            text=row["comments"],
            review_id=rid,
            listing_id=row["listing_id"],
            allowed_aspects=allowed_aspects,
        )
        # Chuẩn hóa language về hệ 6 nhãn của Baseline, giống Ground Truth và LLM
        baseline_preds[rid]["language"] = normalize_language(baseline_preds[rid]["language"])

    # 2. Đọc dự đoán từ Gemini LLM cache (nếu có)
    llm_preds = load_jsonl_predictions(llm_cache_path, allowed_aspects=allowed_aspects)

    summaries: List[Dict[str, Any]] = []
    aspect_details: List[Dict[str, Any]] = []

    b_sum, b_asp = evaluate_model_predictions(
        "Baseline (Heuristic NLP)", df_gt, baseline_preds, allowed_aspects
    )
    if b_sum:
        summaries.append(b_sum)
        aspect_details.extend(b_asp)

    l_sum, l_asp = evaluate_model_predictions(
        f"Gemini LLM ({llm_cfg.get('model', 'gemini')})",
        df_gt,
        llm_preds,
        allowed_aspects,
    )
    if l_sum:
        summaries.append(l_sum)
        aspect_details.extend(l_asp)
    else:
        print(
            f"[Lưu ý] File {llm_cache_path} hiện chưa có dữ liệu khớp với Ground Truth "
            "(chờ cập nhật cache từ module LLM)."
        )

    df_summary = pd.DataFrame(summaries)
    df_aspects = pd.DataFrame(aspect_details)
    df_errors = build_error_analysis_table(df_gt, baseline_preds, llm_preds)

    out_dir = Path(report_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_csv = out_dir / "eval_summary.csv"
    aspects_csv = out_dir / "eval_aspects_detail.csv"
    errors_csv = out_dir / "error_analysis.csv"

    df_summary.to_csv(summary_csv, index=False, encoding="utf-8-sig")
    df_aspects.to_csv(aspects_csv, index=False, encoding="utf-8-sig")
    df_errors.to_csv(errors_csv, index=False, encoding="utf-8-sig")

    print("\n--- BẢNG TỔNG HỢP CHỈ SỐ (SUMMARY METRICS) ---")
    if not df_summary.empty:
        print(df_summary.to_string(index=False))

    print("\n--- CHI TIẾT F1 THEO 7 KHÍA CẠNH (PER-ASPECT METRICS) ---")
    if not df_aspects.empty:
        print(df_aspects.to_string(index=False))

    print(
        f"\nĐã xuất báo cáo đánh giá tại:\n"
        f"  - {summary_csv}\n"
        f"  - {aspects_csv}\n"
        f"  - {errors_csv} ({len(df_errors)} dòng lệch nhãn)"
    )

    return df_summary, df_aspects, df_errors


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Đánh giá Baseline NLP và Gemini LLM so với Ground Truth"
    )
    parser.add_argument(
        "--config",
        default="configs/prague.yaml",
        help="Đường dẫn file cấu hình YAML",
    )
    parser.add_argument(
        "--hand-labels",
        default="samples/hand_labels.csv",
        help="Đường dẫn file nhãn tay Ground Truth",
    )
    parser.add_argument(
        "--report-dir",
        default="reports",
        help="Thư mục lưu kết quả đánh giá CSV",
    )
    args = parser.parse_args()
    run_evaluation(
        config_path=args.config,
        hand_labels_path=args.hand_labels,
        report_dir=args.report_dir,
    )
