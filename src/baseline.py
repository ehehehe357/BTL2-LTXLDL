"""
src/baseline.py — Bộ phân loại Heuristic & Lexicon NLP (Baseline) tổng quát cho đánh giá Airbnb.

Nguyên tắc thiết kế:
- Hoàn toàn dựa trên quy tắc ngôn ngữ học tổng quát (General Hospitality NLP Heuristics)
  và từ điển từ vựng đa ngôn ngữ.
- ĐỘC LẬP HOÀN TOÀN với tập kiểm thử đối chứng (samples/hand_labels.csv) — không rò rỉ dữ liệu.
- KHÔNG hardcode tên thành phố, không khớp cụ thể các câu văn hay lỗi chính tả cá biệt.
- Chạy tổng quát cho mọi thành phố khi thay đổi file cấu hình YAML (--config).
- Đầu ra đồng bộ cấu trúc JSONL với src/llm.py và bảng đánh giá src/evaluate.py:
  + language  : 'en', 'cs', 'de', 'es', 'fr', 'other'
  + sentiment : 'positive', 'mixed', 'negative'
  + aspects   : Danh sách con của 7 khía cạnh chuẩn
"""

import argparse
import html
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Pattern

import pandas as pd
import yaml

DEFAULT_ASPECTS = [
    "vị trí",
    "sạch sẽ",
    "chủ nhà",
    "giá trị",
    "tiện nghi",
    "độ ồn",
    "an toàn",
]

# ==============================================================================
# 1. TỪ ĐIỂN NHẬN DIỆN NGÔN NGỮ (ISO 639-1 STOPWORDS & FUNCTION WORDS)
# ==============================================================================

NON_LATIN_SCRIPT_RE = re.compile(
    r"[\u0400-\u04FF"  # Cyrillic (Nga, Ukraina...)
    r"\u4E00-\u9FFF"   # CJK (Trung, Nhật Kanji)
    r"\u3040-\u30FF"   # Hiragana & Katakana (Nhật)
    r"\uAC00-\uD7AF"   # Hangul (Hàn)
    r"\u0600-\u06FF"   # Arabic
    r"\u0590-\u05FF"   # Hebrew
    r"\u0E00-\u0E7F]"  # Thai
)

LANG_STOPWORDS: Dict[str, Pattern] = {
    "en": re.compile(
        r"\b(?:the|and|was|were|is|are|very|with|for|we|our|stay|stayed|apartment|"
        r"place|flat|host|location|clean|great|nice|good|everything|would|recommend|"
        r"had|have|has|from|this|that|there|you|in|to|of|it)\b",
        re.IGNORECASE,
    ),
    "cs": re.compile(
        r"\b(?:byt|pobyt|čistý|čisté|lokace|lokalita|velmi|děkujeme|doporučuji|"
        r"bylo|byl|byla|jsme|jsem|vše|všechno|super|skvělé|skvělý|hostitel|"
        r"ubytování|klidné|blízko|centra|prostorný|určitě)\b",
        re.IGNORECASE,
    ),
    "de": re.compile(
        r"\b(?:und|war|waren|die|der|das|den|dem|ein|eine|einer|sehr|sauber|"
        r"wohnung|lage|wir|uns|unser|mit|für|von|auf|ist|sind|alles|super|"
        r"immer|wieder|gastgeber|zentral|empfehlen|perfekt|schön|ruhig|gut)\b",
        re.IGNORECASE,
    ),
    "es": re.compile(
        r"\b(?:el|la|los|las|un|una|muy|limpio|limpia|ubicación|apartamento|"
        r"piso|todo|bien|con|para|por|estuvo|está|estaba|nos|nuestra|"
        r"anfitrión|excelente|perfecto|cerca|centro|recomiendo|gracias|pero)\b",
        re.IGNORECASE,
    ),
    "fr": re.compile(
        r"\b(?:le|la|les|un|une|des|très|propre|appartement|bien|situé|"
        r"séjour|nous|avons|était|est|dans|avec|pour|sur|tout|parfait|"
        r"emplacement|hôte|accueil|proche|centre|recommande|merci|mais)\b",
        re.IGNORECASE,
    ),
    "other_latin": re.compile(
        r"\b(?:het|een|van|wij|heel|schoon|locatie|"  # Dutch
        r"molto|pulito|appartamento|posizione|soggiorno|consiglio|"  # Italian
        r"muito|limpo|localização|ótimo|recomendo|"  # Portuguese
        r"bardzo|czysto|mieszkanie|lokalizacja|polecam)\b",  # Polish
        re.IGNORECASE,
    ),
}


def clean_html_text(text: Any) -> str:
    """Làm sạch thẻ HTML (<br/>, &amp;...) và chuẩn hóa khoảng trắng."""
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""
    s = html.unescape(str(text))
    s = re.sub(r"<br\s*/?>", " ", s, flags=re.IGNORECASE)
    s = re.sub(r"<[^>]+>", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def detect_language(text: str) -> str:
    """
    Nhận diện ngôn ngữ chủ đạo (Dominant Language) theo mã ISO 639-1:
    'en', 'cs', 'de', 'es', 'fr', 'other'.
    """
    cleaned = clean_html_text(text)
    if not cleaned:
        return "en"

    # Kiểm tra bảng chữ cái phi Latin (Nga, Hàn, Trung, Nhật, Thái...)
    non_latin_chars = len(NON_LATIN_SCRIPT_RE.findall(cleaned))
    alpha_chars = sum(1 for ch in cleaned if ch.isalpha())
    if alpha_chars > 0 and (non_latin_chars / alpha_chars) >= 0.15:
        return "other"

    scores: Dict[str, int] = {}
    for lang, pattern in LANG_STOPWORDS.items():
        scores[lang] = len(pattern.findall(cleaned))

    best_lang = max(scores, key=lambda k: scores[k])
    best_score = scores[best_lang]

    if best_score == 0:
        if re.search(r"[řěůčšžŘĚŮČŠŽ]", cleaned):
            return "cs"
        return "en"

    if scores["en"] >= best_score:
        return "en"

    if best_lang == "other_latin":
        return "other"

    return best_lang


# ==============================================================================
# 2. QUY TẮC PHÂN LOẠI CẢM XÚC (CLAUSE-BASED SENTIMENT ANALYSIS)
# ==============================================================================

# Liên từ đối lập tách mệnh đề đa ngôn ngữ
CONTRAST_SPLIT_RE = re.compile(
    r"\b(?:but|however|although|unfortunately|though|"
    r"ale|avšak|bohužel|"
    r"aber|jedoch|leider|obwohl|"
    r"pero|sin\s+embargo|lamentablemente|aunque|"
    r"mais|cependant|malheureusement|pourtant)\b",
    re.IGNORECASE,
)

# Phủ định điểm chê (Negated Complaint -> Tích cực)
NEGATED_COMPLAINT_RE = re.compile(
    r"\b(?:not\s+bothered|no\s+problems?|no\s+issues?|"
    r"without\s+(?:any\s+)?(?:problems?|issues?|complications?|doubts?)|"
    r"nothing\s+to\s+(?:fault|complain|criticize)|"
    r"not\b[^.!?;]{0,25}\bcriticize|can'?t\s+go\s+wrong|"
    r"kein(?:e)?\s+problem(?:e)?|sans\s+probl[èe]me|sin\s+problemas?|bez\s+probl[ée]m[ůu])\b",
    re.IGNORECASE,
)

# Sự cố nhỏ đã được khắc phục (Resolved Minor Issue)
RESOLVED_MINOR_ISSUE_RE = re.compile(
    r"\b(?:(?:broke|broken|problems?|issues?)\b[^.!?;]{0,50}\b"
    r"(?:quickly\s+|immediately\s+)?(?:fixed|solved|resolved|replaced))\b",
    re.IGNORECASE,
)

# Phàn nàn nghiêm trọng (Severe Negative)
SEVERE_NEG_RE = re.compile(
    r"\b(?:dirty|filthy|rude|terrible|worst|poor|inadequate|unacceptable|horrible|"
    r"disgusting|scam|unsafe|dangerous|cockroach(?:es)?|bedbugs?|mold|"
    r"not\s+(?:very\s+)?(?:comfortable|clean|safe|working)|"
    r"špinav[ýéá]|hrozn[ýé]|katastrofa|"
    r"schmutzig|dreckig|furchtbar|schrecklich|"
    r"sucio|horrible|pésimo|"
    r"sale|horrible|épouvantable)\b",
    re.IGNORECASE,
)

# Từ khóa chê thông thường (General Negative)
GENERAL_NEG_RE = re.compile(
    r"\b(?:bad|noisy|loud|smell|smelled|smelly|odor|broken|broke|"
    r"issues?|problems?|uncomfortable|cold|hot|slow|missing|lacking|"
    r"špatn[ýé]|hluk|hlučn[ýé]|zápach|"
    r"schlecht|laut|lärm|geruch|"
    r"malo|ruido|ruidoso|olor|"
    r"mauvais|bruit|bruyant|odeur)\b",
    re.IGNORECASE,
)

# Từ khóa khen (Positive Lexicon)
POS_LEXICON_RE = re.compile(
    r"\b(?:great|good|nice|lovely|amazing|wonderful|perfect|perfectly|excellent|"
    r"awesome|fantastic|fabulous|super|superb|terrific|magnificent|gorgeous|"
    r"charming|beautiful|beautifully|clean|spotless|spotlessly|"
    r"comfortable|comfy|cozy|cosy|spacious|quiet|peaceful|"
    r"friendly|kind|helpful|welcoming|welcome|accommodating|responsive|"
    r"courteous|hospitality|easy|convenient|pleasant|enjoyed|enjoy|loved|liked|"
    r"satisfied|recommend|recommended|best|ideal|ideally|"
    r"skvěl[ýéá]|výborn[ýéá]|perfektn[íě]|krásn[ýéá]|čist[ýéá]|doporučuji|spokojen[iý]|"
    r"toll|wunderbar|sauber|freundlich|hilfsbereit|perfekt|schön|empfehle|empfehlenswert|"
    r"excelente|perfecto|genial|limpio|amable|recomiendo|recomendable|encantó|"
    r"parfait|magnifique|propre|sympathique|serviable|recommande|agréable)\b",
    re.IGNORECASE,
)

# Câu chốt khuyên ở (Strong Positive Anchor)
STRONG_ANCHOR_RE = re.compile(
    r"\b(?:recommend(?:ed)?|10/10|100%|"
    r"will\s+be\s+back|stay\s+(?:here\s+|there\s+)?again|come\s+back|can'?t\s+go\s+wrong|"
    r"doporučuji|empfehlen|recomiendo|recommande)\b",
    re.IGNORECASE,
)


def split_clauses(text: str) -> List[str]:
    """Tách bài đánh giá thành các mệnh đề theo dấu ngắt câu và liên từ đối lập."""
    cleaned = clean_html_text(text)
    if not cleaned:
        return []

    raw_sentences = re.split(r"[.!?;:\n]+", cleaned)
    clauses: List[str] = []

    for sent in raw_sentences:
        sent = sent.strip()
        if not sent:
            continue
        sub_parts = CONTRAST_SPLIT_RE.split(sent)
        for part in sub_parts:
            part = part.strip(" ,-\t")
            if part:
                clauses.append(part)

    return clauses


def classify_sentiment(text: str) -> str:
    """Phân loại cảm xúc ('positive', 'mixed', 'negative') tổng quát."""
    cleaned = clean_html_text(text)
    if not cleaned:
        return "positive"

    working_text = RESOLVED_MINOR_ISSUE_RE.sub(" ", cleaned)
    clauses = split_clauses(working_text)
    if not clauses:
        return "positive"

    n_pos = 0
    n_neg = 0
    n_severe = 0

    for clause in clauses:
        if NEGATED_COMPLAINT_RE.search(clause):
            n_pos += 1
            continue

        has_severe = bool(SEVERE_NEG_RE.search(clause))
        has_general_neg = bool(GENERAL_NEG_RE.search(clause))
        has_negated_pos = bool(
            re.search(
                r"\b(?:not|never|hardly|wasn'?t|weren'?t|isn'?t|aren'?t)\s+(?:very\s+|so\s+|really\s+)?"
                r"(?:clean|comfortable|friendly|helpful|good|great|nice|quiet|safe|working)\b",
                clause,
                re.IGNORECASE,
            )
        )

        if has_severe or has_negated_pos:
            n_neg += 1
            n_severe += 1
        elif has_general_neg:
            n_neg += 1
        elif POS_LEXICON_RE.search(clause):
            n_pos += 1

    has_strong_anchor = bool(STRONG_ANCHOR_RE.search(cleaned)) and not bool(
        re.search(r"\b(?:not|never|don'?t|would\s+not|wouldn'?t)\s+recommend\b", cleaned, re.IGNORECASE)
    )

    if n_neg == 0:
        return "positive"
    if n_pos == 0 and n_neg > 0:
        return "negative"

    total = n_pos + n_neg
    neg_ratio = n_neg / total if total > 0 else 0.0

    if n_severe >= 1:
        if neg_ratio >= 0.80 and not has_strong_anchor:
            return "negative"
        return "mixed"

    if neg_ratio <= 0.20:
        return "positive"

    if n_neg == 1 and (has_strong_anchor or n_pos >= 3):
        return "positive"

    if neg_ratio >= 0.80:
        return "negative"

    return "mixed"


# ==============================================================================
# 3. TỪ ĐIỂN & QUY TẮC TRÍCH XUẤT 7 KHÍA CẠNH TỔNG QUÁT
# ==============================================================================

# 3.1. VỊ TRÍ (Location, Transport & Geography)
LOCATION_WHITELIST_RE = re.compile(
    r"\b(?:"
    r"locations?|located|situated|central|centrally|center|centre|downtown|"
    r"heart\s+of|old\s+town|squares?|"
    r"neighborhoods?|neighbourhoods?|areas?|districts?|zones?|"
    r"walk|walked|walking|walkable|on\s+foot|close\s+to|close\s+by|near|nearby|"
    r"proximity|minutes?\s+(?:away|from|walk)|steps?\s+away|accessible|"
    r"easy\s+to\s+(?:access|get|reach|find)|"
    r"metro|subway|underground|trams?|tramways?|bus|buses|stations?|stops?|"
    r"transport|transportation|transit|airport|trains?|"
    r"supermarkets?|grocery|markets?|restaurants?|bars?|pubs?|cafes?|cafés?|bistros?|shops?|stores?|"
    r"attractions?|sights?|sightseeing|sites|"
    r"parks?|beach(?:es)?|sea|ocean|coast|river|canal|"
    # Đa ngôn ngữ (cs, de, es, fr)
    r"lokalita|lokace|centrum|centru|blízko|stanice|zastávka|"
    r"lage|zentral|zentrum|nähe|fußläufig|u-bahn|straßenbahn|bahnhof|"
    r"ubicación|céntrico|cerca|estación|tranvía|"
    r"emplacement|quartier|proche|métro"
    r")\b",
    re.IGNORECASE,
)

# 3.2. SẠCH SẼ (Cleanliness & Hygiene)
CLEANLINESS_WHITELIST_RE = re.compile(
    r"\b(?:"
    r"clean|cleaned|cleanliness|spotless|spotlessly|tidy|hygienic|fresh|neat|"
    r"dirty|filthy|dust|dusty|stains?|smell|smelled|smelly|odors?|mold|hairs?|"
    r"bugs?|insects?|unclean|messy|"
    # Đa ngôn ngữ (cs, de, es, fr)
    r"čist[ýéá]|čistota|špinav[ýéá]|zápach|"
    r"sauber|sauberkeit|ordentlich|schmutzig|dreckig|geruch|"
    r"limpio|limpia|limpieza|impecable|sucio|olor|"
    r"propre|propreté|impeccable|sale|odeur"
    r")\b",
    re.IGNORECASE,
)

# 3.3. CHỦ NHÀ (Host, Staff & Service)
HOST_DIRECT_EVIDENCE_RE = re.compile(
    r"\b(?:"
    r"communicate|communicated|communication|communicative|communicator|"
    r"responses?|responded|responsive|responsiveness|reply|replied|"
    r"quick\s+to\s+answer|answer\s+(?:any\s+|our\s+)?questions?|"
    r"available\s+to\s+help|readily\s+available|reachable|"
    r"helped?\s+(?:us|me)|ready\s+to\s+help|for\s+your\s+help|"
    r"tips|suggestions|recommendations|advice|guidebook|"
    r"hospitality|hospitable|super\s*host|"
    r"made\s+us\s+feel\s+(?:welcome|at\s+home)|"
    # Đa ngôn ngữ (cs, de, es, fr)
    r"hostitel(?:ka|é)?|majitel(?:ka|é)?|komunikace|"
    r"gastgeber(?:in)?|kommunikation|hilfsbereit|"
    r"anfitri[óo]n(?:a|es)?|comunicación|hospitalidad|"
    r"hôte(?:s|sse)?|accueil"
    r")\b",
    re.IGNORECASE,
)

HOST_ROLE_OR_PRONOUN_RE = re.compile(
    r"\b(?:"
    r"(?:hosts?|owners?|staff|crew|managers?|reception|front\s+desk)\b"
    r"[^.!?;]{0,35}\b"
    r"(?:great|amazing|wonderful|excellent|perfect|best|super|friendly|kind|nice|"
    r"helpful|welcoming|welcome|accommodating|courteous|rude|unfriendly|responsive)"
    r"|"
    r"(?:great|amazing|wonderful|excellent|perfect|best|super|friendly|kind|nice|"
    r"helpful|welcoming|accommodating|courteous|rude|unfriendly|responsive)\s+"
    r"(?:hosts?|owners?|staff|crew|managers?|reception|front\s+desk)"
    r")\b",
    re.IGNORECASE,
)

HOST_NAMED_PERSON_RE = re.compile(
    r"\b(?!(?:The|This|That|It|Everything|Apartment|Appartement|Flat|Place|Room|Rooms|"
    r"Location|Stay|Staying|Check|Communication|Area|Building|Kitchen|Bed)\b)"
    r"[A-Z][a-z]+\s+(?:and\s+[A-Z][a-z]+\s+)?(?:was|were|is|are)\s+"
    r"(?:(?i:so|very|super|really)\s+)?"
    r"(?i:kind|helpful|friendly|accommodating|responsive|welcoming)\b"
)

VERB_TO_HOST_RE = re.compile(r"\bto\s+host\s+(?:a\s+lot\s+of|many|\d+)\b", re.IGNORECASE)

# 3.4. GIÁ TRỊ (Value for Money & Pricing)
VALUE_BLACKLIST_RE = re.compile(
    r"\b(?:worth\s+visiting|best\s+choice)\b",
    re.IGNORECASE,
)

VALUE_WHITELIST_RE = re.compile(
    r"\b(?:"
    r"value|value\s+for\s+money|good\s+value|great\s+value|"
    r"price|priced|worth|"
    r"affordable|cheap|inexpensive|expensive|overpriced|reasonable|budget|cost|"
    # Đa ngôn ngữ (cs, de, es, fr)
    r"cena|poměr\s+cena|levn[ýéá]|drah[ýéá]|"
    r"preis|preis-leistungsverhältnis|preiswert|günstig|teuer|"
    r"precio|calidad-precio|barato|caro|económico|"
    r"prix|qualité-prix|abordable|cher"
    r")\b",
    re.IGNORECASE,
)

# 3.5. TIỆN NGHI (Amenities, Furniture & Equipment)
AMENITY_BLACKLIST_RE = re.compile(
    r"\b(?:lockbox|keybox)\b",
    re.IGNORECASE,
)

AMENITY_WHITELIST_RE = re.compile(
    r"\b(?:"
    r"beds?|bedding|mattress(?:es)?|pillows?|duvets?|blankets?|linens?|sheets?|"
    r"sofas?|couch(?:es)?|tables?|chairs?|wardrobes?|closets?|curtains?|"
    r"kitchens?|kitchenettes?|fridges?|refrigerators?|freezers?|microwaves?|ovens?|"
    r"stoves?|cookers?|kettles?|coffee|coffee\s+machines?|tea|"
    r"dishes|plates|pots|pans|utensils|"
    r"bathrooms?|showers?|bathtubs?|toilets?|hot\s+water|water\s+pressure|"
    r"towels?|shampoo|soap|hairdryers?|hair\s+dryers?|"
    r"washing\s+machines?|washers?|dryers?|iron|"
    r"wifi|wi-fi|internet|tvs?|televisions?|ac|a/c|air\s+conditioning|"
    r"heating|heaters?|radiators?|fans?|"
    r"parking|garage|elevators?|lifts?|balcon(?:y|ies)|terraces?|patios?|pools?|gyms?|"
    r"amenities|amenity|facilities|facility|equipment|equipped|"
    r"well-equipped|furnished|well-furnished|"
    # Đa ngôn ngữ (cs, de, es, fr)
    r"vybaven[íýá]|kuchyn[ěi]|postel(?:e|i)?|koupeln[ayě]|sprch[ay]|parkován[í]|výtah|"
    r"ausstattung|ausgestattet|küche|bett(?:en)?|badezimmer|dusche|parkplatz|aufzug|balkon|"
    r"equipado|equipamiento|cocina|cama|baño|ducha|aparcamiento|ascensor|terraza|"
    r"équipé|équipement|cuisine|lit|salle\s+de\s+bain|douche|ascenseur"
    r")\b",
    re.IGNORECASE,
)

AMENITY_EVERYTHING_RE = re.compile(
    r"\b(?:has|had|have|with|equipped\s+with|provided|got|provides?)\b"
    r"(?![^.!?;]{0,30}\b(?:information|info|tips|help|advice|recommendations|suggestions|answers)\b)"
    r"[^.!?;]{0,20}\b(?:everything|all|what)\b"
    r"(?![^.!?;]{0,20}\b(?:information|info|tips|help|advice|to\s+know)\b)"
    r"[^.!?;]{0,20}\b(?:need(?:ed)?|ask\s+for|wish\s+for|necessary)\b",
    re.IGNORECASE,
)

# 3.6. ĐỘ ỒN (Noise Level & Quietness)
NOISE_WHITELIST_RE = re.compile(
    r"\b(?:"
    r"quiet|peaceful|silent|silence|calm|tranquil|soundproof|"
    r"noise|noisy|loud|sound|street\s+noise|traffic\s+noise|"
    # Đa ngôn ngữ (cs, de, es, fr)
    r"klid(?:n[ýéá])?|tich[ýéá]|ticho|hluk|hlučn[ýéá]|"
    r"ruhig|ruhe|leise|lärm|laut|"
    r"tranquilo|tranquilidad|silencioso|ruido|ruidoso|"
    r"calme|tranquille|silencieux|bruit|bruyant"
    r")\b",
    re.IGNORECASE,
)

# 3.7. AN TOÀN (Safety & Security)
SAFETY_BLACKLIST_RE = re.compile(
    r"\b(?:lockbox|keybox)\b",
    re.IGNORECASE,
)

SAFETY_WHITELIST_RE = re.compile(
    r"\b(?:"
    r"safe|safety|secure|security|locked\s+gate|gated|guards?|cctv|cameras?|alarms?|"
    r"feel\s+safe|felt\s+(?:very\s+)?safe|dangerous|sketchy|unsafe|"
    # Đa ngôn ngữ (cs, de, es, fr)
    r"bezpečn[ýéá]|bezpečí|"
    r"sicher|sicherheit|"
    r"seguro|seguridad|"
    r"sécurité|sûr|sécurisé"
    r")\b",
    re.IGNORECASE,
)


def extract_aspects(text: str, allowed_aspects: Optional[List[str]] = None) -> List[str]:
    """Trích xuất danh sách khía cạnh chuẩn."""
    cleaned = clean_html_text(text)
    if not cleaned:
        return []

    target_aspects = allowed_aspects if allowed_aspects else DEFAULT_ASPECTS
    found: List[str] = []

    if "vị trí" in target_aspects:
        if LOCATION_WHITELIST_RE.search(cleaned):
            found.append("vị trí")

    if "sạch sẽ" in target_aspects:
        if CLEANLINESS_WHITELIST_RE.search(cleaned):
            found.append("sạch sẽ")

    if "chủ nhà" in target_aspects:
        host_text = VERB_TO_HOST_RE.sub(" ", cleaned)
        if (
            HOST_DIRECT_EVIDENCE_RE.search(host_text)
            or HOST_ROLE_OR_PRONOUN_RE.search(host_text)
            or HOST_NAMED_PERSON_RE.search(host_text)
        ):
            found.append("chủ nhà")

    if "giá trị" in target_aspects:
        val_text = VALUE_BLACKLIST_RE.sub(" ", cleaned)
        if VALUE_WHITELIST_RE.search(val_text):
            found.append("giá trị")

    if "tiện nghi" in target_aspects:
        amen_text = AMENITY_BLACKLIST_RE.sub(" ", cleaned)
        if AMENITY_WHITELIST_RE.search(amen_text) or AMENITY_EVERYTHING_RE.search(amen_text):
            found.append("tiện nghi")

    if "độ ồn" in target_aspects:
        if NOISE_WHITELIST_RE.search(cleaned):
            found.append("độ ồn")

    if "an toàn" in target_aspects:
        safe_text = SAFETY_BLACKLIST_RE.sub(" ", cleaned)
        if SAFETY_WHITELIST_RE.search(safe_text):
            found.append("an toàn")

    return found


def analyze_review_baseline(
    text: str,
    review_id: Any = "",
    listing_id: Any = "",
    allowed_aspects: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Phân tích 1 bài đánh giá bằng Baseline tổng quát và trả về dict chuẩn schema."""
    cleaned = clean_html_text(text)
    return {
        "review_id": str(review_id).strip() if review_id is not None else "",
        "listing_id": str(listing_id).strip() if listing_id is not None else "",
        "language": detect_language(cleaned),
        "sentiment": classify_sentiment(cleaned),
        "aspects": extract_aspects(cleaned, allowed_aspects=allowed_aspects),
    }


# ==============================================================================
# 4. PIPELINE CHẠY BASELINE TRÊN TẬP DỮ LIỆU ĐÁNH GIÁ (KHÔNG ĐỌC HAND LABELS)
# ==============================================================================

def load_reviews_for_baseline(config: Dict[str, Any]) -> pd.DataFrame:
    """
    Tải các bài đánh giá cần chạy Baseline từ thư mục data/processed:
    - Tuyệt đối KHÔNG đọc file samples/hand_labels.csv để tránh Data Leakage.
    - Lọc các bài đánh giá có llm_sample == 1 theo cấu hình bài toán.
    """
    processed_dir = config.get("paths", {}).get("processed_dir", "data/processed")
    processed_files = sorted(Path(processed_dir).glob("reviews_*.csv.gz"))
    if not processed_files:
        raise FileNotFoundError(
            f"Không tìm thấy dữ liệu reviews trong {processed_dir}/."
        )

    proc_parts: List[pd.DataFrame] = []
    for f in processed_files:
        df_part = pd.read_csv(f, low_memory=False)
        if "llm_sample" in df_part.columns:
            df_part = df_part[df_part["llm_sample"] == 1]
        if {"id", "listing_id", "comments"}.issubset(df_part.columns):
            part_clean = df_part[["id", "listing_id", "comments"]].rename(
                columns={"id": "review_id"}
            )
            part_clean["review_id"] = part_clean["review_id"].astype(str).str.strip()
            part_clean["listing_id"] = part_clean["listing_id"].astype(str).str.strip()
            proc_parts.append(part_clean)

    if not proc_parts:
        raise ValueError("Không có dòng đánh giá nào thỏa mãn điều kiện lọc llm_sample == 1.")

    df_combined = pd.concat(proc_parts, ignore_index=True)
    df_combined = df_combined.dropna(subset=["comments"])
    df_combined = df_combined.drop_duplicates(subset=["review_id"], keep="first")

    # Lưới an toàn (Fallback): Khi đổi sang thành phố mới chưa có cột llm_sample,
    # tự động trích mẫu theo cấu hình sample_size và seed để tránh quét hàng trăm nghìn dòng
    sample_size = config.get("llm", {}).get("sample_size", 1000)
    seed = config.get("llm", {}).get("seed", 42)
    if len(df_combined) > sample_size:
        df_combined = df_combined.sample(n=sample_size, random_state=seed)

    return df_combined.reset_index(drop=True)


def run_baseline(
    config_path: str = "configs/prague.yaml",
    output_jsonl: Optional[str] = None,
) -> pd.DataFrame:
    """Chạy Baseline NLP trên tập mẫu đánh giá và lưu kết quả JSONL."""
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # Tự động lấy đường dẫn file output theo processed_dir trong config nếu không truyền
    if output_jsonl is None:
        processed_dir = cfg.get("paths", {}).get("processed_dir", "data/processed")
        output_jsonl = str(Path(processed_dir) / "baseline_cache.jsonl")

    allowed_aspects = cfg.get("llm", {}).get("aspects", DEFAULT_ASPECTS)
    df_reviews = load_reviews_for_baseline(cfg)

    records: List[Dict[str, Any]] = []
    out_path = Path(output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with open(out_path, "w", encoding="utf-8") as fw:
        for _, row in df_reviews.iterrows():
            rec = analyze_review_baseline(
                text=row["comments"],
                review_id=row["review_id"],
                listing_id=row["listing_id"],
                allowed_aspects=allowed_aspects,
            )
            records.append(rec)
            fw.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(
        f"[Baseline] Đã phân tích {len(records):,} đánh giá và lưu vào: {output_jsonl}"
    )
    return pd.DataFrame(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Chạy bộ phân loại Baseline NLP độc lập")
    parser.add_argument(
        "--config",
        default="configs/prague.yaml",
        help="Đường dẫn tới file cấu hình YAML",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Đường dẫn file JSONL đầu ra của Baseline (mặc định theo processed_dir trong config)",
    )
    args = parser.parse_args()
    run_baseline(config_path=args.config, output_jsonl=args.output)
