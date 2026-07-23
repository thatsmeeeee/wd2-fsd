from __future__ import annotations

from wd2_controller.data import DrivingClipDataset


def test_target_row_supports_an_oracle_label_inside_a_clip() -> None:
    dataset = DrivingClipDataset.__new__(DrivingClipDataset)
    dataset.target_index = 1
    clip = [{"frame_id": 10}, {"frame_id": 11}, {"frame_id": 12}]
    assert dataset.target_row(clip)["frame_id"] == 11


def test_target_horizon_keeps_only_contiguous_future_labels() -> None:
    dataset = DrivingClipDataset.__new__(DrivingClipDataset)
    dataset.rows = [
        {"session_id": "one", "frame_id": frame, "frame_receipt_ts_ns": frame}
        for frame in range(7)
    ]
    dataset.clip_length = 3
    dataset.stride = 1
    dataset.target_index = -1
    dataset.target_horizon = 3

    clips, targets = dataset._build_clips()

    assert [[row["frame_id"] for row in clip] for clip in clips] == [[0, 1, 2], [1, 2, 3], [2, 3, 4]]
    assert [[row["frame_id"] for row in rows] for rows in targets] == [[2, 3, 4], [3, 4, 5], [4, 5, 6]]
