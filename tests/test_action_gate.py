import unittest

from wd2_controller.action_gate import ActionGate, KeyboardAction, action_confidence


class ActionGateTest(unittest.TestCase):
    def test_fails_closed_for_invalid_frame(self):
        gate = ActionGate()
        result = gate.decide(KeyboardAction(1, True), frame_valid=False, focused=True, confidence=1.0)
        self.assertFalse(result.allowed)
        self.assertEqual(result.action, KeyboardAction())

    def test_brake_wins_over_throttle(self):
        gate = ActionGate()
        result = gate.decide(KeyboardAction(-1, True, True), frame_valid=True, focused=True, confidence=1.0)
        self.assertTrue(result.allowed)
        self.assertFalse(result.action.throttle)
        self.assertTrue(result.action.brake_reverse)

    def test_manual_takeover_releases_all_keys(self):
        gate = ActionGate()
        result = gate.decide(KeyboardAction(1, True), frame_valid=True, focused=True, confidence=1.0, manual_takeover=True)
        self.assertEqual(result.reason, "manual_takeover")
        self.assertEqual(result.action, KeyboardAction())

    def test_low_confidence_releases_previous_action(self):
        gate = ActionGate(min_confidence=0.8)
        allowed = gate.decide(
            KeyboardAction(1, True), frame_valid=True, focused=True, confidence=0.9
        )
        blocked = gate.decide(
            KeyboardAction(1, True), frame_valid=True, focused=True, confidence=0.79
        )
        self.assertTrue(allowed.allowed)
        self.assertFalse(blocked.allowed)
        self.assertEqual(blocked.reason, "low_confidence")
        self.assertEqual(blocked.action, KeyboardAction())

    def test_complete_action_confidence_includes_key_up_decisions(self):
        confidence = action_confidence([0.1, 0.7, 0.2], [0.9, 0.1])
        self.assertAlmostEqual(confidence.steering, 0.7)
        self.assertAlmostEqual(confidence.throttle, 0.9)
        self.assertAlmostEqual(confidence.brake_reverse, 0.9)
        self.assertAlmostEqual(confidence.minimum, 0.7)

    def test_complete_action_confidence_uses_uncertain_pedal(self):
        confidence = action_confidence([0.01, 0.98, 0.01], [0.51, 0.02])
        self.assertAlmostEqual(confidence.minimum, 0.51)


if __name__ == "__main__":
    unittest.main()
