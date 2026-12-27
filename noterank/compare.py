"""Two samples in, one similarity score out. No reference gallery or network."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .images import read_sample, prepare
from .contours import original_counts, cleaned_counts
from .patches import patch_vector


@dataclass(frozen=True)
class Comparison:
    contour: float
    local: float

    @property
    def similarity(self):
        return 0.5 * self.contour + 0.5 * self.local


def compare(first, second, *, model=None):
    """Compare files or folders with the primary two-branch model."""
    directory = Path(__file__).resolve().parent / "model" if model is None else Path(model)
    vocab = _load(directory / "vocab.npz", {"mu": (128,), "P": (128, 64), "C": (96, 64)})
    metric = _load(directory / "metric.npz", {"muB": (1024,), "B": (1024, 1024), "muL": (6144,)})
    a, b = (_features(read_sample(path), vocab, metric) for path in (first, second))
    return Comparison(_cosine(a[0], b[0]), _cosine(a[1], b[1]))


def _features(images, vocab, metric):
    clean, height = prepare(images)
    # Learnable contour correction discounts variation seen within writers.
    views = np.concatenate([original_counts(images), cleaned_counts(clean, height)])
    contour = (views - metric["muB"]) @ metric["B"]
    local = patch_vector(clean, height, vocab) - metric["muL"]
    return contour, local


def compare_contours(first, second):
    """Weight-free diagnostic using only the cleaned outline histogram."""
    a, b = (cleaned_counts(*prepare(read_sample(p))) for p in (first, second))
    return _cosine(a, b)


def _cosine(a, b):
    def unit(x):
        length = np.linalg.norm(x)
        if not np.isfinite(length) or length < 1e-12:
            raise ValueError("Insufficient variation for a comparison")
        return x / length

    return float(np.clip(unit(a) @ unit(b), -1, 1))


def _load(path, shapes):
    if not path.is_file():
        raise ValueError(f"Missing {path}. See README.md for model setup or use --contours.")
    with np.load(path, allow_pickle=False) as archive:
        result = {}
        for name, shape in shapes.items():
            if name not in archive:
                raise ValueError(f"Missing {name} in {path}")
            array = archive[name]
            if array.shape != shape or array.dtype.kind != "f" or not np.isfinite(array).all():
                raise ValueError(f"Invalid {name} in {path}")
            result[name] = array
        return result
