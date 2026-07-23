"""Causal temporal aggregation for online-replay feature sequences."""

from __future__ import annotations

import numpy as np


DEFAULT_WINDOWS_SECONDS = (0.7, 2.0, 5.0)


def causal_temporal_features(
    timestamps_ns: np.ndarray,
    current_features: np.ndarray,
    windows_seconds: tuple[float, ...] = DEFAULT_WINDOWS_SECONDS,
) -> tuple[np.ndarray, np.ndarray]:
    """Return current/EMA/slope/min/max features using only samples at or before each row."""
    timestamps = np.asarray(timestamps_ns, dtype=np.int64)
    features = np.asarray(current_features, dtype=np.float64)
    if timestamps.ndim != 1 or features.ndim != 2 or len(timestamps) != len(features):
        raise ValueError("timestamps must be 1-D and aligned with 2-D current_features")
    if len(timestamps) and np.any(np.diff(timestamps) < 0):
        raise ValueError("timestamps must be sorted")
    if any(window <= 0 for window in windows_seconds):
        raise ValueError("all windows must be positive")
    blocks = [features]
    for window_seconds in windows_seconds:
        ema = np.empty_like(features)
        slope = np.empty_like(features)
        minimum = np.empty_like(features)
        maximum = np.empty_like(features)
        window_ns = int(window_seconds * 1e9)
        for index, timestamp in enumerate(timestamps):
            start = int(np.searchsorted(timestamps, timestamp - window_ns, side="left"))
            values = features[start : index + 1]
            seconds = (timestamps[start : index + 1] - timestamp) / 1e9
            weights = np.exp(seconds / window_seconds)
            weight_sum = weights.sum()
            ema[index] = np.sum(values * weights[:, None], axis=0) / weight_sum
            centered_time = seconds - np.sum(seconds * weights) / weight_sum
            centered_values = values - np.sum(values * weights[:, None], axis=0) / weight_sum
            denominator = np.sum(weights * centered_time**2)
            slope[index] = (
                np.sum(weights[:, None] * centered_time[:, None] * centered_values, axis=0)
                / denominator
                if denominator > 1e-12
                else 0.0
            )
            minimum[index] = values.min(axis=0)
            maximum[index] = values.max(axis=0)
        blocks.extend((ema, slope, minimum, maximum))
    aggregated = np.concatenate(blocks, axis=1)
    # Current is part of every row, so this is the exact maximum input time.
    max_input_timestamps = timestamps.copy()
    if len(timestamps) and np.any(max_input_timestamps > timestamps):
        raise AssertionError("causal aggregation read a future timestamp")
    return aggregated, max_input_timestamps
