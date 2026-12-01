"""
tests/test_evaluate.py — Unit tests cho module Đánh giá (src/evaluate.py)
Tác giả: Nhóm 11
"""

import sys
import unittest
from pathlib import Path
import pandas as pd

# Thêm thư mục gốc dự án vào sys.path để import src
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.baseline import DEFAULT_ASPECTS
from src.evaluate import (
    SENTIMENT_CLASSES,
    compute_multiclass_metrics,
    compute_multilabel_aspect_metrics,
    evaluate_model_predictions,
    normalize_aspects_list,
    parse_aspects_str,
)


class TestAspectsParsing(unittest.TestCase):
    """Kiểm thử hàm parse và chuẩn hóa khía cạnh (aspects)."""

    def test_parse_aspects_str_valid(self):
        s = "vị trí, sạch sẽ, chủ nhà"
        res = parse_aspects_str(s, allowed_aspects=DEFAULT_ASPECTS)
        self.assertEqual(res, ["vị trí", "sạch sẽ", "chủ nhà"])

    def test_parse_aspects_str_filter_unallowed(self):
        s = "vị trí, đồ ăn ngon, sạch sẽ"
        res = parse_aspects_str(s, allowed_aspects=DEFAULT_ASPECTS)
        self.assertIn("vị trí", res)
        self.assertIn("sạch sẽ", res)
        self.assertNotIn("đồ ăn ngon", res)

    def test_parse_aspects_str_empty_or_none(self):
        self.assertEqual(parse_aspects_str(None), [])
        self.assertEqual(parse_aspects_str(""), [])
        self.assertEqual(parse_aspects_str("nan"), [])

    def test_normalize_aspects_list_strip_spaces(self):
        raw = [" vị trí ", "chủ nhà  ", "  tiện nghi"]
        res = normalize_aspects_list(raw, allowed_aspects=DEFAULT_ASPECTS)
        self.assertEqual(res, ["vị trí", "chủ nhà", "tiện nghi"])


class TestComputeMulticlassMetrics(unittest.TestCase):
    """Kiểm thử hàm tính toán chỉ số Multi-class (Sentiment / Language)."""

    def test_perfect_accuracy(self):
        y_true = ["positive", "negative", "mixed", "positive"]
        y_pred = ["positive", "negative", "mixed", "positive"]
        metrics = compute_multiclass_metrics(y_true, y_pred, SENTIMENT_CLASSES)
        self.assertEqual(metrics["accuracy"], 1.0)
        self.assertEqual(metrics["macro_f1"], 1.0)
        self.assertEqual(metrics["weighted_f1"], 1.0)

    def test_known_metrics_calculation(self):
        # 4 mẫu: 2 positive, 1 mixed, 1 negative
        y_true = ["positive", "positive", "mixed", "negative"]
        y_pred = ["positive", "negative", "mixed", "negative"]  # Sai 1 positive thành negative
        metrics = compute_multiclass_metrics(y_true, y_pred, SENTIMENT_CLASSES)
        self.assertEqual(metrics["accuracy"], 0.75)
        self.assertIn("macro_precision", metrics)
        self.assertIn("macro_recall", metrics)
        self.assertIn("macro_f1", metrics)

    def test_empty_input(self):
        metrics = compute_multiclass_metrics([], [], SENTIMENT_CLASSES)
        self.assertEqual(metrics, {})


class TestComputeMultilabelAspectMetrics(unittest.TestCase):
    """Kiểm thử hàm tính toán chỉ số Multi-label (7 Khía cạnh)."""

    def test_perfect_aspect_match(self):
        y_true = [["vị trí", "sạch sẽ"], ["chủ nhà"]]
        y_pred = [["vị trí", "sạch sẽ"], ["chủ nhà"]]
        res = compute_multilabel_aspect_metrics(y_true, y_pred, ["vị trí", "sạch sẽ", "chủ nhà"])
        self.assertEqual(res["exact_match_ratio"], 1.0)
        self.assertEqual(res["micro_f1"], 1.0)
        self.assertEqual(res["macro_f1"], 1.0)

    def test_partial_aspect_match(self):
        y_true = [["vị trí", "sạch sẽ"]]
        y_pred = [["vị trí", "tiện nghi"]]  # Đúng vị trí (TP), thiếu sạch sẽ (FN), thừa tiện nghi (FP)
        res = compute_multilabel_aspect_metrics(
            y_true, y_pred, ["vị trí", "sạch sẽ", "tiện nghi"]
        )
        self.assertEqual(res["exact_match_ratio"], 0.0)
        self.assertEqual(res["per_aspect"]["vị trí"]["tp"], 1)
        self.assertEqual(res["per_aspect"]["sạch sẽ"]["fn"], 1)
        self.assertEqual(res["per_aspect"]["tiện nghi"]["fp"], 1)

    def test_empty_lists(self):
        res = compute_multilabel_aspect_metrics([], [], DEFAULT_ASPECTS)
        self.assertEqual(res, {})


class TestEvaluateModelPredictions(unittest.TestCase):
    """Kiểm thử tích hợp hàm evaluate_model_predictions trên dữ liệu giả lập."""

    def test_evaluate_predictions_workflow(self):
        df_gt = pd.DataFrame(
            [
                {
                    "review_id": "1",
                    "sentiment_clean": "positive",
                    "language_clean": "en",
                    "aspects_list": ["vị trí", "sạch sẽ"],
                },
                {
                    "review_id": "2",
                    "sentiment_clean": "mixed",
                    "language_clean": "cs",
                    "aspects_list": ["chủ nhà"],
                },
            ]
        )
        preds_map = {
            "1": {
                "sentiment": "positive",
                "language": "en",
                "aspects": ["vị trí", "sạch sẽ"],
            },
            "2": {
                "sentiment": "mixed",
                "language": "cs",
                "aspects": ["chủ nhà"],
            },
        }
        summary, details = evaluate_model_predictions(
            model_name="MockModel",
            df_gt=df_gt,
            preds_map=preds_map,
            aspect_labels=["vị trí", "sạch sẽ", "chủ nhà"],
        )
        self.assertEqual(summary["model"], "MockModel")
        self.assertEqual(summary["evaluated_samples"], 2)
        self.assertEqual(summary["sentiment_accuracy"], 1.0)
        self.assertEqual(summary["language_accuracy"], 1.0)
        self.assertEqual(summary["aspects_exact_match"], 1.0)
        self.assertGreater(len(details), 0)


if __name__ == "__main__":
    unittest.main()
