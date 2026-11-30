"""Text cleaning used for training AND for the app, so both see the same input."""
import re

from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# Negations change the meaning of a privacy sentence completely
# ("we sell your data" vs "we do NOT sell your data"), so we keep them.
NEGATIONS = {"no", "not", "nor", "never", "none", "cannot", "without"}
# scikit-learn's stop list also contains "third" and "first", which would turn
# "third party" / "first party" into just "party". Those words matter here, so we keep them.
KEEP = NEGATIONS | {"third", "first"}
STOPWORDS = set(ENGLISH_STOP_WORDS) - KEEP

_stemmer = PorterStemmer()
_URL = re.compile(r"https?://\S+|www\.\S+")
_EMAIL = re.compile(r"\S+@\S+\.\S+")
_WORD = re.compile(r"[a-z]+")


def normalise_token(word: str) -> str | None:
    """Lowercase + stem one word. Returns None for stopwords and 1 letter words."""
    word = word.lower()
    if word in STOPWORDS or len(word) < 2:
        return None
    return _stemmer.stem(word)


def clean_text(text: str) -> str:
    """lowercase -> replace URLs/emails -> keep letters only -> drop stopwords -> stem."""
    text = str(text).lower()
    text = _EMAIL.sub(" emailaddr ", text)
    text = _URL.sub(" urladdr ", text)
    text = text.replace("can't", "cannot").replace("n't", " not")
    tokens = (normalise_token(w) for w in _WORD.findall(text))
    return " ".join(t for t in tokens if t)
