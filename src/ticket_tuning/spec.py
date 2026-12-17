"""ModelConfig: every knob an experiment may turn, and nothing else.

One frozen object per experiment makes "what changed?" a diff and gives each
run a stable fingerprint, so a result can always be traced to its settings.
"""
import hashlib
import json
import math
from dataclasses import asdict, dataclass, fields, replace

CLASS_WEIGHTS = (None, "balanced")
MAX_NGRAM = 3


@dataclass(frozen=True)
class ModelConfig:
    min_df: int = 2
    ngram_range: tuple[int, int] = (1, 2)
    sublinear_tf: bool = True
    use_categorical: bool = True
    C: float = 1.0
    class_weight: str | None = None
    tune_scale_for: str | None = None  # class whose probabilities get rescaled

    def __post_init__(self):
        low, high = self.ngram_range
        if not 1 <= low <= high <= MAX_NGRAM:
            raise ValueError(f"ngram_range must satisfy 1 <= low <= high <= {MAX_NGRAM}")
        if self.min_df < 1:
            raise ValueError("min_df must be at least 1")
        if not (math.isfinite(self.C) and self.C > 0):
            raise ValueError("C must be a positive, finite number")
        if self.class_weight not in CLASS_WEIGHTS:
            raise ValueError(f"class_weight must be one of {CLASS_WEIGHTS}")
        if self.tune_scale_for is not None and not self.tune_scale_for:
            raise ValueError("tune_scale_for must be a class name or None")
        object.__setattr__(self, "ngram_range", tuple(self.ngram_range))
        object.__setattr__(self, "C", float(self.C))

    def replace(self, **changes) -> "ModelConfig":
        return replace(self, **changes)

    def to_dict(self) -> dict:
        return {**asdict(self), "ngram_range": list(self.ngram_range)}

    @classmethod
    def from_dict(cls, data: dict) -> "ModelConfig":
        unknown = set(data) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"unknown config fields: {sorted(unknown)}")
        return cls(**data)

    def fingerprint(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True)
        return hashlib.sha256(payload.encode()).hexdigest()[:12]


BASELINE = ModelConfig()


def changed_fields(config: ModelConfig, base: ModelConfig = BASELINE) -> dict:
    """Fields where config differs from base, with config's values."""
    mine, theirs = config.to_dict(), base.to_dict()
    return {key: getattr(config, key) for key in mine if mine[key] != theirs[key]}
