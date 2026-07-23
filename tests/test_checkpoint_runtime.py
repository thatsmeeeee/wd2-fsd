import pytest

from wd2_controller.checkpoint_runtime import resolve_runtime_config


def checkpoint_config() -> dict:
    return {
        "model": {"feature_dim": 8, "use_minimap": True},
        "data": {
            "image_width": 384,
            "image_height": 216,
            "minimap_box": [0.0, 0.67, 0.16, 1.0],
            "clip_length": 10,
            "target_mode": "event",
        },
        "train": {"device": "auto", "batch_size": 8},
    }


def test_checkpoint_owns_model_and_preprocessing_but_runtime_can_set_device() -> None:
    supplied = {
        "model": {"feature_dim": 8, "use_minimap": True},
        "data": {"image_width": 384, "image_height": 216, "minimap_box": (0.0, 0.67, 0.16, 1.0), "clip_length": 10},
        "train": {"device": "cpu", "batch_size": 2},
    }
    resolved = resolve_runtime_config(checkpoint_config(), supplied)

    assert resolved["model"] == checkpoint_config()["model"]
    assert resolved["data"] == checkpoint_config()["data"]
    assert resolved["train"]["device"] == "cpu"
    assert resolved["train"]["batch_size"] == 2


@pytest.mark.parametrize(
    ("section", "key", "value"),
    [("model", "feature_dim", 16), ("data", "clip_length", 12), ("data", "target_mode", "held")],
)
def test_conflicting_runtime_contract_fails_closed(section: str, key: str, value: object) -> None:
    supplied = {section: {key: value}}

    with pytest.raises(ValueError, match="does not match|model"):
        resolve_runtime_config(checkpoint_config(), supplied)
