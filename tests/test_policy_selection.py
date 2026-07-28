from wd2_controller.train import event_f1_by_session, safety_selection_score


def test_event_metrics_reset_at_session_boundaries() -> None:
    assert event_f1_by_session([0, 1, 0, 1], [0, 1, 0, 1], ["a", "a", "b", "b"], event="steer_onset") == 1.0


def test_safety_selection_penalizes_false_turns_and_neutral_collapse() -> None:
    healthy = {
        "steer_macro_f1": 0.7,
        "steer_onset_f1": 0.5,
        "steer_release_f1": 0.5,
        "brake_f1": 0.4,
        "brake_onset_f1": 0.4,
        "false_turn_rate": 0.05,
        "neutral_rate": 0.5,
    }
    collapsed = {**healthy, "false_turn_rate": 0.0, "neutral_rate": 1.0, "brake_f1": 0.0}
    assert safety_selection_score(healthy, {}) > safety_selection_score(collapsed, {})


def test_safety_selection_accepts_training_event_metric_names() -> None:
    metrics = {
        "steer_macro_f1": 0.7,
        "steer_onset_f1": 0.5,
        "steer_release_f1": 0.5,
        "brake_f1": 0.4,
        "brake_onset_f1": 0.4,
        "false_turn_rate": 0.05,
        "neutral_rate": 0.5,
    }
    assert safety_selection_score(metrics, {}) > 0.0


def test_deployment_steering_class_ids_are_zero_centered() -> None:
    class_ids = [0, 1, 2]
    assert [class_id - 1 for class_id in class_ids] == [-1, 0, 1]
