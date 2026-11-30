"""Model builders. Every model is a Pipeline: vectorizer -> one classifier per category."""
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import StackingClassifier, VotingClassifier
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.config import RANDOM_STATE


def vectorizer(kind: str = "tfidf", **kwargs):
    """kind = 'bow' (word counts) or 'tfidf' (counts weighted by how rare a word is)."""
    if kind == "bow":
        return CountVectorizer(**kwargs)
    return TfidfVectorizer(**kwargs)


# Base classifiers. class_weight="balanced" makes mistakes on rare categories
# (e.g. Do Not Track, 31 paragraphs) cost more, so the model does not ignore them.
def naive_bayes(alpha: float = 1.0):
    return MultinomialNB(alpha=alpha)


def logistic_regression(C: float = 1.0):
    return LogisticRegression(C=C, class_weight="balanced", max_iter=2000, random_state=RANDOM_STATE)


def linear_svm(C: float = 1.0):
    return LinearSVC(C=C, class_weight="balanced", max_iter=5000, random_state=RANDOM_STATE)


def pipeline(vec, clf) -> Pipeline:
    """OneVsRest trains one yes/no classifier per category -> multi label output."""
    return Pipeline([("vec", vec), ("clf", OneVsRestClassifier(clf, n_jobs=-1))])


def _base_estimators(params: dict):
    """The three tuned models, each with probabilities (needed for soft voting/stacking).
    LinearSVC gives no probabilities, so we calibrate it with CalibratedClassifierCV."""
    return [
        ("nb", naive_bayes(params["nb_alpha"])),
        ("lr", logistic_regression(params["lr_C"])),
        ("svm", CalibratedClassifierCV(linear_svm(params["svm_C"]), cv=3)),
    ]


def soft_voting(vec_params: dict, params: dict) -> Pipeline:
    """Average the 3 models' probabilities for each category, predict yes if > 0.5."""
    clf = VotingClassifier(_base_estimators(params), voting="soft")
    return pipeline(TfidfVectorizer(**vec_params), clf)


def stacking(vec_params: dict, params: dict) -> Pipeline:
    """A small logistic regression learns how much to trust each model."""
    clf = StackingClassifier(
        _base_estimators(params),
        final_estimator=LogisticRegression(class_weight="balanced", max_iter=2000),
        stack_method="predict_proba",
        cv=3,
    )
    return pipeline(TfidfVectorizer(**vec_params), clf)
