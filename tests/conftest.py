"""Small deterministic ticket fixtures shared by all tests."""
import json

import pandas as pd
import pytest

WORDS = {
    "billing": "invoice refund payment charge",
    "bug": "crash error broken exception",
    "access": "password login locked sso",
}


def make_frame(per_class: int = 60) -> pd.DataFrame:
    rows = []
    for i in range(per_class):
        for label, vocab in WORDS.items():
            w = vocab.split()
            rows.append({
                "ticket_id": f"{label}-{i}",
                "created_at": "2025-01-01",
                "subject": f"{w[i % 4]} case{i}",
                "description": f"{w[(i + 1) % 4]} {w[(i + 2) % 4]} ref{i}",
                "channel": ["email", "chat"][i % 2],
                "customer_tier": ["free", "pro"][i % 2],
                "category": label,
            })
    return pd.DataFrame(rows)


@pytest.fixture
def frame():
    return make_frame()


@pytest.fixture
def parts(frame):
    return {"train": frame[:120], "val": frame[120:150], "test": frame[150:]}


@pytest.fixture
def data_dir(tmp_path, frame, parts):
    directory = tmp_path / "data"
    directory.mkdir()
    frame.to_csv(directory / "tickets.csv.gz", index=False)
    ids = {name: part["ticket_id"].tolist() for name, part in parts.items()}
    (directory / "split.json").write_text(json.dumps(ids))
    return directory
