from wd2_controller.parity import parity_action_vector, parity_target


def test_event_target_and_expert_history_include_short_action_pulses() -> None:
    row = {
        "action": {"steer": 0, "throttle": 1, "brake_reverse": 0, "handbrake": 0},
        "action_pulse_next_window": {"A": True, "S": True},
    }

    target = parity_target(row, "event")

    assert target == {"steer": -1, "throttle": 0, "brake_reverse": 1, "handbrake": 0}
    assert parity_action_vector(row, "event") == [0.0, 1.0, 0.0, 1.0]


def test_held_target_does_not_invent_event_pulses() -> None:
    row = {
        "action": {"steer": 0, "throttle": 1, "brake_reverse": 0, "handbrake": 0},
        "action_pulse_next_window": {"A": True, "S": True},
    }

    assert parity_target(row, "held")["steer"] == 0
    assert parity_action_vector(row, "held") == [1.0, 0.0, 0.0, 0.0]
