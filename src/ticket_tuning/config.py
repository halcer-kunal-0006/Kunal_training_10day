"""Shared constants: seed, column roles and file names."""

SEED = 42
CV_FOLDS = 5

ID_COL = "ticket_id"
TARGET = "category"
TIME_COL = "created_at"
TEXT_COLS = ["subject", "description"]
CATEGORICAL_COLS = ["channel", "customer_tier"]

# Allow-list: the pipeline drops every other column, including post-outcome ones.
FEATURES = TEXT_COLS + CATEGORICAL_COLS
REQUIRED_COLS = [ID_COL, TARGET, TIME_COL] + FEATURES

MISSING_LABELS = {"", "n/a", "na", "none", "null", "nan", "-"}

DATA_FILE = "tickets.csv.gz"
SPLIT_FILE = "split.json"
SPLIT_PARTS = ("train", "val", "test")

NAIVE_MODEL = "majority_class"
