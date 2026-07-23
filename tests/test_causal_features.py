from __future__ import annotations

import numpy as np

from wd2_controller.causal_features import causal_temporal_features


def test_temporal_features_do_not_change_when_future_is_modified() -> None:
    timestamps = np.asarray([0, 100_000_000, 200_000_000, 300_000_000], dtype=np.int64)
    features = np.asarray([[0.0], [1.0], [2.0], [3.0]])
    original, max_input = causal_temporal_features(timestamps, features, (0.2,))
    modified = features.copy()
    modified[3] = 1000.0
    counterfactual, _ = causal_temporal_features(timestamps, modified, (0.2,))
    np.testing.assert_allclose(original[:3], counterfactual[:3])
    np.testing.assert_array_equal(max_input, timestamps)


def test_temporal_features_use_only_values_inside_left_looking_window() -> None:
    timestamps = np.asarray([0, 1_000_000_000, 3_000_000_000], dtype=np.int64)
    features = np.asarray([[1.0], [2.0], [10.0]])
    aggregated, _ = causal_temporal_features(timestamps, features, (1.5,))
    # Layout is current, EMA, slope, min, max. At t=3 only the current row is in-window.
    np.testing.assert_allclose(aggregated[2], [10.0, 10.0, 0.0, 10.0, 10.0])
