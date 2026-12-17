"""Loading, cleaning and split validation, including bad input."""
import json

import pandas as pd
import pytest

from ticket_tuning.data import load_dataset, load_split


def write(tmp_path, df):
    path = tmp_path / "t.csv"
    df.to_csv(path, index=False)
    return path


def test_missing_file(tmp_path):
    with pytest.raises(ValueError, match="not found"):
        load_dataset(tmp_path / "nope.csv")


def test_zero_byte_file(tmp_path):
    path = tmp_path / "t.csv"
    path.touch()
    with pytest.raises(ValueError, match="empty"):
        load_dataset(path)


def test_header_only(tmp_path, frame):
    with pytest.raises(ValueError, match="empty"):
        load_dataset(write(tmp_path, frame.iloc[:0]))


def test_missing_column(tmp_path, frame):
    with pytest.raises(ValueError, match="channel"):
        load_dataset(write(tmp_path, frame.drop(columns="channel")))


def test_duplicate_ids(tmp_path, frame):
    frame.loc[1, "ticket_id"] = frame.loc[0, "ticket_id"]
    with pytest.raises(ValueError, match="unique"):
        load_dataset(write(tmp_path, frame))


def test_null_id(tmp_path, frame):
    frame.loc[1, "ticket_id"] = None
    with pytest.raises(ValueError, match="blank"):
        load_dataset(write(tmp_path, frame))


def test_numeric_ids_keep_leading_zeros(tmp_path, frame):
    frame["ticket_id"] = [f"{i:05d}" for i in range(len(frame))]
    assert load_dataset(write(tmp_path, frame))["ticket_id"].iloc[0] == "00000"


def test_labels_are_normalized(tmp_path, frame):
    frame.loc[0, "category"] = "  BILLING "
    assert load_dataset(write(tmp_path, frame))["category"].iloc[0] == "billing"


@pytest.mark.parametrize("blank", ["", "   ", "N/A", "none", None])
def test_unlabeled_rows_are_dropped(tmp_path, frame, blank):
    frame.loc[0, "category"] = blank
    assert len(load_dataset(write(tmp_path, frame))) == len(frame) - 1


def test_unreadable_timestamp_is_dropped(tmp_path, frame):
    frame.loc[0, "created_at"] = "not a date"
    assert len(load_dataset(write(tmp_path, frame))) == len(frame) - 1


def test_nothing_usable(tmp_path, frame):
    frame["category"] = None
    with pytest.raises(ValueError, match="no usable rows"):
        load_dataset(write(tmp_path, frame))


@pytest.fixture
def split_of(data_dir):
    df = load_dataset(data_dir / "tickets.csv.gz")
    path = data_dir / "split.json"

    def run(mutate=lambda ids: None):
        ids = json.loads(path.read_text())
        mutate(ids)
        path.write_text(json.dumps(ids))
        return load_split(df, path)

    return run


def test_valid_split_keeps_saved_order(split_of, parts):
    loaded = split_of()
    for name, part in parts.items():
        assert loaded[name]["ticket_id"].tolist() == part["ticket_id"].tolist()


def test_id_missing_from_data(split_of):
    with pytest.raises(ValueError, match="not in the data"):
        split_of(lambda ids: ids["test"].append("ghost"))


def test_data_row_missing_from_split(split_of):
    with pytest.raises(ValueError, match="not assigned"):
        split_of(lambda ids: ids["test"].pop())


def test_overlapping_parts(split_of):
    with pytest.raises(ValueError, match="more than once"):
        split_of(lambda ids: ids["test"].append(ids["train"][0]))


def test_empty_part(split_of):
    def mutate(ids):
        ids["train"] += ids["val"]
        ids["val"] = []
    with pytest.raises(ValueError, match="empty"):
        split_of(mutate)


def test_missing_part(split_of):
    with pytest.raises(ValueError, match="must contain"):
        split_of(lambda ids: ids.pop("val"))


def test_class_unseen_in_train(split_of):
    def mutate(ids):
        moved = [i for i in ids["train"] if i.startswith("bug")]
        ids["train"] = [i for i in ids["train"] if i not in moved]
        ids["val"] += moved
    with pytest.raises(ValueError, match="missing from train"):
        split_of(mutate)


def test_split_file_is_not_json(data_dir):
    path = data_dir / "split.json"
    path.write_text("{oops")
    with pytest.raises(ValueError, match="valid JSON"):
        load_split(load_dataset(data_dir / "tickets.csv.gz"), path)


@pytest.mark.parametrize("content", [b"not gzip at all", b"\x1f\x8b\x08\x00truncated"])
def test_corrupt_gzip_file(tmp_path, content):
    path = tmp_path / "t.csv.gz"
    path.write_bytes(content)
    with pytest.raises(ValueError, match="could not be read"):
        load_dataset(path)
