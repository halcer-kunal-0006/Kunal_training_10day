"""One preprocessing + classifier pipeline, parametrized by a ModelConfig."""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder

from .config import CATEGORICAL_COLS, SEED, TEXT_COLS
from .spec import ModelConfig


def join_text(frame: pd.DataFrame) -> pd.Series:
    """Merge the text columns into one string per row. Nulls become empty text."""
    return frame.astype(object).fillna("").astype(str).agg(" ".join, axis=1)


def fill_categories(frame: pd.DataFrame) -> pd.DataFrame:
    """Give categoricals one dtype, so an all-null column behaves like any other."""
    return frame.astype(object).where(frame.notna(), "missing").astype(str)


def build_pipeline(config: ModelConfig) -> Pipeline:
    text = Pipeline([
        ("join", FunctionTransformer(join_text)),
        ("tfidf", TfidfVectorizer(ngram_range=config.ngram_range, min_df=config.min_df,
                                  sublinear_tf=config.sublinear_tf)),
    ])
    blocks = [("text", text, TEXT_COLS)]
    if config.use_categorical:
        categorical = Pipeline([
            ("fill", FunctionTransformer(fill_categories)),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ])
        blocks.append(("categorical", categorical, CATEGORICAL_COLS))
    # sklearn >= 1.10 replaced C with alpha, where alpha == 1 / C.
    model = LogisticRegression(alpha=1 / config.C, class_weight=config.class_weight,
                               max_iter=1000, random_state=SEED)
    return Pipeline([("features", ColumnTransformer(blocks, remainder="drop")), ("model", model)])
