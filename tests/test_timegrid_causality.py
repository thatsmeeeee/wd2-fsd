import unittest


class TimegridCausalityTest(unittest.TestCase):
    def test_previous_action_precedes_current_target(self):
        actions = [
            [0, 0, 0, 0],  # neutral
            [1, 0, 0, 0],  # W
            [1, 1, 0, 0],  # W + left
            [0, 1, 0, 0],  # left
            [0, 0, 0, 1],  # brake
        ]
        previous = [[0, 0, 0, 0]] + actions[:-1]
        self.assertEqual(previous[0], [0, 0, 0, 0])
        self.assertEqual(previous[1], actions[0])
        self.assertEqual(previous[4], actions[3])
        self.assertNotEqual(previous[4], actions[4])


if __name__ == "__main__":
    unittest.main()
