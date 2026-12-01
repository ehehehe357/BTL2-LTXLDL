"""
tests/test_baseline.py — Unit tests cho module Baseline NLP (src/baseline.py)
Tác giả: Nhóm 11
"""

import sys
import unittest
from pathlib import Path

# Thêm thư mục gốc dự án vào sys.path để import src
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.baseline import (
    DEFAULT_ASPECTS,
    analyze_review_baseline,
    classify_sentiment,
    clean_html_text,
    detect_language,
    extract_aspects,
    split_clauses,
)


class TestCleanHtmlText(unittest.TestCase):
    """Kiểm thử hàm làm sạch thẻ HTML và chuẩn hóa chuỗi."""

    def test_strip_html_tags(self):
        html_input = "Great place!<br/><br/>Very close to the metro.<p>Clean room.</p>"
        expected = "Great place! Very close to the metro. Clean room."
        self.assertEqual(clean_html_text(html_input), expected)

    def test_html_entities(self):
        text = "Fast &amp; easy check-in &lt;3"
        self.assertEqual(clean_html_text(text), "Fast & easy check-in <3")

    def test_none_and_empty(self):
        self.assertEqual(clean_html_text(None), "")
        self.assertEqual(clean_html_text(""), "")
        self.assertEqual(clean_html_text("   "), "")


class TestDetectLanguage(unittest.TestCase):
    """Kiểm thử hàm nhận diện ngôn ngữ chủ đạo."""

    def test_english(self):
        text = "The apartment was amazing, very clean and close to the subway."
        self.assertEqual(detect_language(text), "en")

    def test_czech(self):
        text = "Krásný, čistý byt v centru Prahy. Hostitel byl velmi milý a ochotný. Doporučuji!"
        self.assertEqual(detect_language(text), "cs")

    def test_german(self):
        text = "Die Wohnung war sehr sauber und liegt in einer guten Lage. Alles war perfekt."
        self.assertEqual(detect_language(text), "de")

    def test_spanish(self):
        text = "El apartamento está muy bien situado, limpio y con todo lo necesario. Muy recomendable."
        self.assertEqual(detect_language(text), "es")

    def test_french(self):
        text = "Très bel appartement, bien situé et très propre. L'hôte est très sympathique."
        self.assertEqual(detect_language(text), "fr")

    def test_non_latin_other(self):
        # Tiếng Nga / Cyrillic
        text = "Отличная квартира в центре Праги! Очень чисто, уютно и гостеприимно."
        self.assertEqual(detect_language(text), "other")


class TestSentimentClassification(unittest.TestCase):
    """Kiểm thử hàm phân loại cảm xúc (positive, mixed, negative)."""

    def test_positive_review(self):
        text = "Wonderful stay! The flat was perfectly clean and the host was very friendly. Highly recommend!"
        self.assertEqual(classify_sentiment(text), "positive")

    def test_severe_negative_review(self):
        text = "Disgusting and dirty place. The host was rude and there were bedbugs. Terrible experience!"
        self.assertEqual(classify_sentiment(text), "negative")

    def test_mixed_review_with_contrast(self):
        text = "Great location near the tram, but the apartment was very noisy and cold at night."
        self.assertEqual(classify_sentiment(text), "mixed")

    def test_negated_complaint(self):
        text = "We had no problems during our stay. Everything was spotless and easy."
        self.assertEqual(classify_sentiment(text), "positive")

    def test_resolved_minor_issue(self):
        text = "The shower broke on day one, but the host immediately fixed it. Great stay overall!"
        self.assertEqual(classify_sentiment(text), "positive")

    def test_empty_text_default_positive(self):
        self.assertEqual(classify_sentiment(""), "positive")


class TestExtractAspects(unittest.TestCase):
    """Kiểm thử hàm trích xuất 7 khía cạnh chuẩn."""

    def test_location_aspect(self):
        text = "Just a 5-minute walk to the old town square and close to the metro station."
        aspects = extract_aspects(text)
        self.assertIn("vị trí", aspects)

    def test_cleanliness_aspect(self):
        text = "The bathroom was spotless, and the bedroom was extremely clean."
        aspects = extract_aspects(text)
        self.assertIn("sạch sẽ", aspects)

    def test_host_aspect(self):
        text = "Jan is a fantastic host! Very communicative and flexible with check-in."
        aspects = extract_aspects(text)
        self.assertIn("chủ nhà", aspects)

    def test_amenities_aspect(self):
        text = "Equipped with fast wifi, dishwasher, washing machine and a fully stocked kitchen."
        aspects = extract_aspects(text)
        self.assertIn("tiện nghi", aspects)

    def test_noise_aspect(self):
        text = "Situated in a very quiet street, we had a good night of peaceful sleep."
        aspects = extract_aspects(text)
        self.assertIn("độ ồn", aspects)

    def test_safety_aspect(self):
        text = "Very safe neighborhood with secure keycard entry at the entrance."
        aspects = extract_aspects(text)
        self.assertIn("an toàn", aspects)

    def test_value_aspect(self):
        text = "Great value for money. Very affordable price for such a central stay."
        aspects = extract_aspects(text)
        self.assertIn("giá trị", aspects)

    def test_multiple_aspects_combined(self):
        text = "Clean room in an ideal central location, great host and quiet atmosphere!"
        aspects = extract_aspects(text)
        self.assertIn("vị trí", aspects)
        self.assertIn("sạch sẽ", aspects)
        self.assertIn("chủ nhà", aspects)
        self.assertIn("độ ồn", aspects)


class TestAnalyzeReviewBaseline(unittest.TestCase):
    """Kiểm thử hàm bao phủ trả về toàn bộ kết quả phân tích theo schema chuẩn."""

    def test_schema_structure(self):
        res = analyze_review_baseline(
            text="Clean room, perfect location!",
            review_id="12345",
            listing_id="67890",
        )
        self.assertEqual(res["review_id"], "12345")
        self.assertEqual(res["listing_id"], "67890")
        self.assertIn(res["language"], ["en", "cs", "de", "es", "fr", "other"])
        self.assertIn(res["sentiment"], ["positive", "mixed", "negative"])
        self.assertIsInstance(res["aspects"], list)


if __name__ == "__main__":
    unittest.main()
