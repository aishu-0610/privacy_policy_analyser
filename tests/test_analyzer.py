"""Quick checks. Run:  python -m pytest -q"""
from src.analyzer import evidence_spans, find_vague, readability, risk_score, split_paragraphs
from src.config import CATEGORIES
from src.preprocess import clean_text


def test_clean_text_keeps_negation():
    assert "not" in clean_text("We do NOT sell your data").split()
    assert clean_text("Email us at a@b.com") == "email emailaddr"


def test_split_glues_headings_to_next_paragraph():
    text = "Sharing\nWe share your data with partners who help us run the service and send offers.\n\n" \
           "Security\nWe protect your data with encryption and strict access controls for staff."
    paras = split_paragraphs(text)
    assert len(paras) == 2
    assert paras[0].startswith("Sharing")


def test_vague_terms_found():
    phrases = [v[2].lower() for v in find_vague("We may share data from time to time with certain partners.")]
    assert phrases == ["may", "from time to time", "certain"]


def test_evidence_finds_bigrams():
    text = "We share data with third parties."
    spans = evidence_spans(text, ["third parti"])
    assert [text[s:e] for s, e in spans] == ["third parties"]


def test_readability_easy_text():
    assert readability("The cat sat on the mat. It was happy.")["flesch_reading_ease"] > 80


def test_risk_score_bounds():
    empty = {c: [] for c in CATEGORIES}
    r = risk_score(empty, {"percentile": 90.0})
    assert 0 <= r["score"] <= 10 and r["level"] in {"Low", "Medium", "High"}
