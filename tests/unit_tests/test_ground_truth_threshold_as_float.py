"""The ground-truth threshold must reach the reply analysis as a Python float.

numpy 2.5.3 raises "only 0-dimensional arrays can be converted to Python
scalars" for ``float()`` of a shape ``(1,)`` array. The reply analysis in
``src/anubis/graph.py`` converted exactly such an array, so the comparison to
direct quotes failed on every reply (dev log, 2026-11-28T20:51:52Z).
"""

import json

import pytest

from src.anubis.utils.dataset.style_features import (
    ground_truth_empirical_threshold_as_float,
)


@pytest.mark.parametrize(
    "stored_ground_truth_threshold",
    [
        json.dumps(41.5),
        json.dumps([41.5]),
        json.dumps([[41.5]]),
        41.5,
        [41.5],
    ],
)
def test_every_stored_form_becomes_one_python_float(stored_ground_truth_threshold):
    threshold = ground_truth_empirical_threshold_as_float(stored_ground_truth_threshold)
    assert type(threshold) is float
    assert threshold == 41.5
