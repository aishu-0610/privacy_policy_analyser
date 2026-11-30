"""Turns a raw privacy policy into a report. Used by the Streamlit app.

analyze(text) does 5 things:
  1. split the policy into paragraphs
  2. predict the categories of every paragraph (final model)
  3. find the words behind each prediction (evidence highlighting)
  4. reading time + difficulty, and a vagueness score
  5. an overall risk score with the reasons behind it
"""
import html
import json
import re
from dataclasses import dataclass, field

import joblib
import numpy as np

from src.config import CATEGORIES, EXPLAINER_MODEL, FINAL_MODEL, MODELS_DIR, SHORT_NAMES
from src.preprocess import clean_text, normalise_token

VAGUE_REFERENCE = MODELS_DIR / "vagueness_reference.json"
READING_WPM = 238  # average adult silent reading speed (words per minute)

# Vague terms, grouped like the taxonomy of Reidenberg et al. (2016),
# "Ambiguity in privacy policies and the impact of regulation".
VAGUE_TERMS = {
    "condition": ["depending on", "as necessary", "as needed", "as appropriate", "as applicable",
                  "if necessary", "when necessary", "where appropriate", "in some cases",
                  "at our discretion", "at our sole discretion", "from time to time", "reasonably"],
    "generalisation": ["generally", "mostly", "typically", "commonly", "usually", "normally",
                       "often", "largely", "primarily"],
    "modality": ["may", "might", "could", "would", "likely", "possibly", "probably", "periodically"],
    "quantifier": ["certain", "some", "various", "a variety of", "several", "many", "such as",
                   "including but not limited to", "and similar", "etc"],
}
_VAGUE_RE = re.compile(
    r"\b(" + "|".join(sorted((re.escape(t) for ts in VAGUE_TERMS.values() for t in ts), key=len, reverse=True))
    + r")\b",
    re.IGNORECASE,
)

# Categories a careful user wants to SEE in a policy. If missing -> warning.
IMPORTANT = ["User Choice/Control", "User Access, Edit and Deletion", "Data Retention", "Data Security"]
# Categories where being present is the warning
WARN_IF_PRESENT = ["Third Party Sharing/Collection"]
CHECKLIST = [c for c in CATEGORIES if c not in ("Introductory/Generic", "Practice not covered")]


# ---------- 1. paragraphs ----------
def split_paragraphs(text: str, min_words: int = 12, max_words: int = 250) -> list[str]:
    """Split on blank lines (or single lines if there are none). Short lines such as
    headings are glued to the next paragraph. Very long blocks are cut at sentence ends."""
    text = text.replace("\r\n", "\n").strip()
    blocks = [b.strip() for b in re.split(r"\n\s*\n", text) if b.strip()]
    if len(blocks) <= 2 and text.count("\n") > 3:
        blocks = [b.strip() for b in text.split("\n") if b.strip()]

    merged, buffer = [], ""
    for b in blocks:
        buffer = f"{buffer} {b}".strip() if buffer else b
        if len(buffer.split()) >= min_words:
            merged.append(buffer)
            buffer = ""
    if buffer:
        if merged:
            merged[-1] += " " + buffer
        else:
            merged.append(buffer)

    out = []
    for p in merged:
        if len(p.split()) <= max_words:
            out.append(p)
            continue
        chunk = ""
        for sent in re.split(r"(?<=[.!?])\s+", p):
            if chunk and len((chunk + " " + sent).split()) > max_words // 2:
                out.append(chunk)
                chunk = sent
            else:
                chunk = f"{chunk} {sent}".strip()
        if chunk:
            out.append(chunk)
    return out


# ---------- 4. vagueness + readability ----------
def find_vague(text: str) -> list[tuple[int, int, str]]:
    return [(m.start(), m.end(), m.group(0)) for m in _VAGUE_RE.finditer(text)]


def vagueness_density(text: str) -> float:
    """Vague terms per 100 words."""
    words = max(len(text.split()), 1)
    return 100 * len(find_vague(text)) / words


def build_vagueness_reference(policy_texts: list[str]) -> dict:
    """Densities of the 115 OPP-115 policies. Lets us say 'vaguer than X% of policies'."""
    densities = sorted(vagueness_density(t) for t in policy_texts)
    ref = {"densities": [round(d, 3) for d in densities]}
    VAGUE_REFERENCE.write_text(json.dumps(ref))
    return ref


def vagueness_percentile(density: float) -> float:
    if not VAGUE_REFERENCE.exists():
        return float("nan")
    ref = np.array(json.loads(VAGUE_REFERENCE.read_text())["densities"])
    return float(100 * (ref < density).mean())


def count_syllables(word: str) -> int:
    """Rough English syllable count: groups of vowels, minus a silent final 'e'."""
    word = word.lower()
    groups = re.findall(r"[aeiouy]+", word)
    n = len(groups)
    if word.endswith("e") and not word.endswith(("le", "ee")) and n > 1:
        n -= 1
    return max(n, 1)


def readability(text: str) -> dict:
    """Flesch Reading Ease = 206.835 - 1.015 x (words / sentence) - 84.6 x (syllables / word).
    Higher = easier. Most privacy policies land in 'college level'."""
    words = re.findall(r"[A-Za-z]+", text)
    n_words = max(len(words), 1)
    n_sent = max(len(re.findall(r"[.!?]+(?:\s|$)", text)), 1)
    n_syll = sum(count_syllables(w) for w in words)
    ease = 206.835 - 1.015 * (n_words / n_sent) - 84.6 * (n_syll / n_words)
    grade = 0.39 * (n_words / n_sent) + 11.8 * (n_syll / n_words) - 15.59  # Flesch-Kincaid grade
    if ease >= 60:
        level = "Easy (school level)"
    elif ease >= 50:
        level = "Fairly difficult (high school level)"
    elif ease >= 30:
        level = "Difficult (college level)"
    else:
        level = "Very difficult (graduate level)"
    return {"words": n_words, "reading_minutes": round(n_words / READING_WPM, 1),
            "flesch_reading_ease": round(ease, 1), "grade": round(grade, 1), "difficulty": level}


# ---------- 3. evidence ----------
def _token_spans(text: str):
    """(stem, start, end) for every word the model can see, in reading order."""
    spans, taken = [], []
    # emails and links became the tokens "emailaddr" / "urladdr" during cleaning
    for pattern, token in ((r"\S+@\S+\.\S+", "emailaddr"), (r"https?://\S+|www\.\S+", "urladdr")):
        for m in re.finditer(pattern, text):
            spans.append((token, m.start(), m.end()))
            taken.append((m.start(), m.end()))
    for m in re.finditer(r"[A-Za-z]+", text):
        if any(s <= m.start() < e for s, e in taken):
            continue
        t = normalise_token(m.group(0))
        if t:
            spans.append((t, m.start(), m.end()))
    return sorted(spans, key=lambda x: x[1])


def evidence_spans(text: str, features: list[str]) -> list[tuple[int, int]]:
    """Locate unigram and bigram features (e.g. 'share' or 'third parti') in the original text."""
    toks = _token_spans(text)
    wanted = set(features)
    found = []
    for i, (t, s, e) in enumerate(toks):
        if t in wanted:
            found.append((s, e))
        if i + 1 < len(toks) and f"{t} {toks[i + 1][0]}" in wanted:
            found.append((s, toks[i + 1][2]))
    return found


@dataclass
class Paragraph:
    text: str
    labels: list[str]
    probs: dict
    evidence: dict = field(default_factory=dict)   # category -> top words
    spans: dict = field(default_factory=dict)      # category -> [(start, end)]
    vague: list = field(default_factory=list)      # [(start, end, phrase)]


class PolicyAnalyzer:
    def __init__(self, threshold: float = 0.5):
        bundle = joblib.load(FINAL_MODEL)
        self.model_name = bundle["name"]
        self.model = bundle["model"]
        self.explainer = joblib.load(EXPLAINER_MODEL)
        self.threshold = threshold
        vec = self.explainer.named_steps["vec"]
        self.vocab = np.array(vec.get_feature_names_out())
        self.coefs = np.vstack([est.coef_[0] for est in self.explainer.named_steps["clf"].estimators_])

    # ---------- 2. predictions ----------
    def _probabilities(self, cleaned: list[str]) -> np.ndarray:
        if hasattr(self.model, "predict_proba"):
            return self.model.predict_proba(cleaned)
        # models without probabilities (e.g. LinearSVM): squash the score into 0..1
        return 1 / (1 + np.exp(-self.model.decision_function(cleaned)))

    def _top_words(self, x_row, cat_idx: int, k: int = 5) -> list[str]:
        """contribution of a word = its TF-IDF value in this paragraph x the model's weight."""
        x = x_row.tocoo()
        contrib = x.data * self.coefs[cat_idx, x.col]
        order = np.argsort(contrib)[::-1]
        return [self.vocab[x.col[j]] for j in order[:k] if contrib[j] > 0]

    def analyze(self, text: str) -> dict:
        paras = split_paragraphs(text)
        if not paras:
            raise ValueError("No text found.")
        cleaned = [clean_text(p) for p in paras]
        probs = self._probabilities(cleaned)
        X = self.explainer.named_steps["vec"].transform(cleaned)

        results = []
        for i, p in enumerate(paras):
            labels = [c for c, pr in zip(CATEGORIES, probs[i]) if pr >= self.threshold]
            para = Paragraph(p, labels, {c: round(float(pr), 3) for c, pr in zip(CATEGORIES, probs[i])},
                             vague=find_vague(p))
            for c in labels:
                words = self._top_words(X[i], CATEGORIES.index(c))
                para.evidence[c] = words
                para.spans[c] = evidence_spans(p, words)
            results.append(para)

        summary = {c: [i for i, r in enumerate(results) if c in r.labels] for c in CATEGORIES}
        read = readability(text)
        density = vagueness_density(text)
        vague = {"per_100_words": round(density, 2), "percentile": round(vagueness_percentile(density), 0),
                 "top_phrases": _top_phrases([v[2] for r in results for v in r.vague])}
        risk = risk_score(summary, vague)
        return {"model": self.model_name, "paragraphs": results, "summary": summary,
                "readability": read, "vagueness": vague, "risk": risk}


def _top_phrases(phrases: list[str], k: int = 6) -> list[tuple[str, int]]:
    counts = {}
    for p in phrases:
        counts[p.lower()] = counts.get(p.lower(), 0) + 1
    return sorted(counts.items(), key=lambda kv: -kv[1])[:k]


# ---------- 5. risk ----------
def risk_score(summary: dict, vague: dict) -> dict:
    """A simple rule based score (0 = safe, 10 = risky). Every point has a written reason,
    so the score can always be explained."""
    score, reasons = 0, []
    sharing = len(summary["Third Party Sharing/Collection"])
    if sharing:
        score += 2
        reasons.append(f"+2 shares data with third parties ({sharing} paragraph{'s' * (sharing > 1)})")
        if sharing >= 3:
            score += 1
            reasons.append("+1 third party sharing is described in many places")
    points = {"User Choice/Control": 2, "User Access, Edit and Deletion": 2, "Data Retention": 1,
              "Data Security": 1}
    for cat, pts in points.items():
        if not summary[cat]:
            score += pts
            reasons.append(f"+{pts} no paragraph about {SHORT_NAMES[cat].lower()}")
    pct = vague["percentile"]
    if pct == pct:  # not NaN
        if pct >= 75:
            score += 2
            reasons.append(f"+2 vaguer than {pct:.0f}% of the 115 OPP-115 policies")
        elif pct >= 50:
            score += 1
            reasons.append(f"+1 vaguer than {pct:.0f}% of the 115 OPP-115 policies")
    score = min(score, 10)
    level = "Low" if score <= 3 else "Medium" if score <= 6 else "High"
    return {"score": score, "level": level, "reasons": reasons}


# ---------- display helper ----------
def highlight_html(text: str, evidence: list[tuple[int, int]], vague: list[tuple[int, int, str]]) -> str:
    """Evidence words in yellow, vague words underlined red. Returns safe HTML."""
    marks = [""] * len(text)
    for s, e in evidence:
        for k in range(s, e):
            marks[k] = "ev"
    for s, e, _ in vague:
        for k in range(s, e):
            marks[k] = "both" if marks[k] == "ev" else "vg"
    style = {"ev": "background:#fff3a8;border-radius:3px;",
             "vg": "text-decoration:underline wavy #d9534f;",
             "both": "background:#fff3a8;text-decoration:underline wavy #d9534f;"}
    out, k = [], 0
    while k < len(text):
        m, j = marks[k], k
        while j < len(text) and marks[j] == m:
            j += 1
        chunk = html.escape(text[k:j])
        out.append(f'<span style="{style[m]}">{chunk}</span>' if m else chunk)
        k = j
    return "".join(out)


def text_from_html(page: str) -> str:
    """Pull readable text out of a policy web page (used by 'paste a link')."""
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(page, "html.parser")
    for tag in soup(["script", "style", "nav", "header", "footer", "noscript"]):
        tag.decompose()
    parts = [el.get_text(" ", strip=True) for el in soup.find_all(["h1", "h2", "h3", "h4", "p", "li"])]
    return "\n\n".join(p for p in parts if p)
