import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from stats import bootstrap_ci  # noqa: E402


def test_ci_contains_mean_and_is_deterministic():
    vals = [0.03, 0.035, 0.029, 0.033, 0.031]
    m, lo, hi = bootstrap_ci(vals)
    assert lo <= m <= hi
    assert (m, lo, hi) == bootstrap_ci(vals)


def test_single_value_and_empty():
    assert bootstrap_ci([2.0]) == (2.0, 2.0, 2.0)
    with pytest.raises(ValueError):
        bootstrap_ci([])
