"""Shared paths and settings for the whole project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = ROOT / "data" / "raw" / "Polisis_Benchmark"
PROCESSED_CSV = ROOT / "data" / "processed" / "opp115_majority.csv"

MODELS_DIR = ROOT / "models"
FINAL_MODEL = MODELS_DIR / "final_model.joblib"
EXPLAINER_MODEL = MODELS_DIR / "explainer_lr.joblib"

REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

RANDOM_STATE = 42
TEST_SIZE = 0.2      # share of POLICIES (not paragraphs) kept aside for the final test
N_FOLDS = 5          # GroupKFold folds used for tuning and model selection

# The 12 OPP-115 categories used in this project (10 main categories,
# with "Other" split into its 3 sub categories, same as the Polisis paper).
CATEGORIES = [
    "First Party Collection/Use",
    "Third Party Sharing/Collection",
    "User Choice/Control",
    "User Access, Edit and Deletion",
    "Data Retention",
    "Data Security",
    "Policy Change",
    "Do Not Track",
    "International and Specific Audiences",
    "Privacy contact information",
    "Introductory/Generic",
    "Practice not covered",
]

# Short, friendly names for charts and the app
SHORT_NAMES = {
    "First Party Collection/Use": "Data collection",
    "Third Party Sharing/Collection": "Third party sharing",
    "User Choice/Control": "Your choices",
    "User Access, Edit and Deletion": "Access & deletion",
    "Data Retention": "Data retention",
    "Data Security": "Data security",
    "Policy Change": "Policy changes",
    "Do Not Track": "Do Not Track",
    "International and Specific Audiences": "Children & regions",
    "Privacy contact information": "Contact info",
    "Introductory/Generic": "Introduction",
    "Practice not covered": "Other practices",
}
