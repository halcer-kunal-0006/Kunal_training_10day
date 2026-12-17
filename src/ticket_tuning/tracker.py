"""Append-only experiment log (JSON Lines): one line per finished run."""
import json
from pathlib import Path

from .spec import ModelConfig


class ExperimentLog:
    def __init__(self, path: str | Path):
        self.path = Path(path)

    def records(self) -> list[dict]:
        if not self.path.is_file():
            return []
        out = []
        for number, line in enumerate(self.path.read_text().splitlines(), start=1):
            if not line.strip():
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{self.path} line {number} is not valid JSON "
                                 f"(an interrupted write?): {exc}") from None
        return out

    def find(self, name: str, config: ModelConfig, inputs: dict) -> dict | None:
        """The logged run called name, or None.

        Same name with other settings, or a run made on other data, is an error:
        silently reusing either would report numbers that do not match the setup.
        """
        for rec in self.records():
            if rec["name"] == name:
                if rec["inputs"] != inputs:
                    raise ValueError(f"'{name}' was logged on different data or split")
                if rec["fingerprint"] != config.fingerprint():
                    raise ValueError(f"'{name}' was logged with different settings; "
                                     "give the new run a new name")
                return rec
        return None

    def append(self, record: dict) -> None:
        if not record.get("name"):
            raise ValueError("record needs a name")
        existing = self.records()
        if any(r["name"] == record["name"] for r in existing):
            raise ValueError(f"'{record['name']}' is already logged")
        if existing and existing[0]["inputs"] != record["inputs"]:
            raise ValueError("record was produced from different data or split than the log")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as fh:
            fh.write(json.dumps(record, sort_keys=True) + "\n")
