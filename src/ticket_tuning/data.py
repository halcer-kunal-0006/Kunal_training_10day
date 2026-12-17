"""Load tickets and apply the frozen split, failing loudly on bad input."""
import gzip
import json
import zlib
from collections import Counter
from pathlib import Path

import pandas as pd

from .config import (ID_COL, MISSING_LABELS, REQUIRED_COLS, SPLIT_PARTS,
                     TARGET, TEXT_COLS, TIME_COL)


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise ValueError(f"data file not found: {path}")
    text_cols = {col: str for col in [ID_COL, TARGET, *TEXT_COLS]}
    try:
        df = pd.read_csv(path, dtype=text_cols)
    except pd.errors.EmptyDataError:
        raise ValueError(f"data file is empty: {path}") from None
    except (gzip.BadGzipFile, EOFError, zlib.error) as exc:
        raise ValueError(f"data file could not be read: {path} ({exc})") from None
    if df.empty:
        raise ValueError(f"data file is empty: {path}")
    missing = [col for col in REQUIRED_COLS if col not in df.columns]
    if missing:
        raise ValueError(f"missing required columns: {missing}")
    return df


def load_dataset(path: str | Path) -> pd.DataFrame:
    """Read the CSV, normalize labels, drop rows with no label or no valid time."""
    df = _read_csv(Path(path))
    ids = df[ID_COL]
    if ids.isna().any() or ids.str.strip().eq("").any():
        raise ValueError(f"{ID_COL} contains blank values")
    if ids.duplicated().any():
        raise ValueError(f"{ID_COL} must be unique")

    df[TARGET] = df[TARGET].str.strip().str.lower()
    has_label = df[TARGET].notna() & ~df[TARGET].isin(MISSING_LABELS)
    has_time = pd.to_datetime(df[TIME_COL], errors="coerce", format="mixed").notna()
    df = df[has_label & has_time].reset_index(drop=True)
    if df.empty:
        raise ValueError("no usable rows: every row lacks a label or a valid timestamp")
    return df


def _read_split_ids(path: Path) -> dict[str, list[str]]:
    if not path.is_file():
        raise ValueError(f"split file not found: {path}")
    try:
        split = json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        raise ValueError(f"split file is not valid JSON: {exc}") from None
    if not isinstance(split, dict) or set(split) != set(SPLIT_PARTS):
        raise ValueError(f"split file must contain exactly these parts: {list(SPLIT_PARTS)}")
    for name, ids in split.items():
        if not isinstance(ids, list) or not ids:
            raise ValueError(f"split part '{name}' is empty or not a list")
    return {name: [str(i) for i in split[name]] for name in SPLIT_PARTS}


def load_split(df: pd.DataFrame, path: str | Path) -> dict[str, pd.DataFrame]:
    """Return train/val/test frames. The split must cover the data exactly once."""
    split = _read_split_ids(Path(path))
    counts = Counter(i for ids in split.values() for i in ids)
    repeated = sorted(i for i, n in counts.items() if n > 1)
    if repeated:
        raise ValueError(f"{len(repeated)} ids appear more than once in the split: {repeated[:5]}")
    known = set(df[ID_COL])
    unknown = sorted(counts.keys() - known)
    if unknown:
        raise ValueError(f"{len(unknown)} split ids are not in the data: {unknown[:5]}")
    unassigned = sorted(known - counts.keys())
    if unassigned:
        raise ValueError(f"{len(unassigned)} data rows are not assigned to a split: {unassigned[:5]}")

    indexed = df.set_index(ID_COL, drop=False)
    parts = {name: indexed.loc[ids].reset_index(drop=True) for name, ids in split.items()}
    train_labels = set(parts["train"][TARGET])
    for name in ("val", "test"):
        unseen = sorted(set(parts[name][TARGET]) - train_labels)
        if unseen:
            raise ValueError(f"classes in {name} are missing from train: {unseen}")
    return parts
