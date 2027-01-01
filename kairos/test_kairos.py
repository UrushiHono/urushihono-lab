import unittest
from unittest.mock import patch

import numpy as np

import kairos as k


class HistoryTests(unittest.TestCase):
    def test_balanced_exploration(self):
        h = k.History()
        rng = np.random.default_rng(10)
        for _ in range(3):
            self.assertCountEqual([h.explore(("Plateau", "low"), rng)
                                   for _ in k.ACTIONS], k.ACTIONS)

    def test_signed_reward_and_fallback(self):
        h = k.History()
        self.assertEqual(h.choose(), "hold")
        for i, action in enumerate(k.ACTIONS):
            for band, gains in (("high", [0, 1, 2, 4]), ("low", [0, -1, -2, -3])):
                h.observe(k.Event("train", i, "Plateau", band, action, 5, 5 - gains[i]))
        self.assertEqual(h.choose(("Plateau", "low")), "hold")
        self.assertEqual(h.choose(("Plateau", "high")), "hot")
        self.assertEqual(h.choose(("Oscillation", "low")), "hot")
        with self.assertRaises(ValueError):
            h.observe(k.Event("test", 1, "Plateau", "low", "hot", 10, 0))

    def test_no_future_data(self):
        h, train, test = k.experiment(4, 8, 3)
        self.assertEqual(sum(map(len, h.total.values())),
                         sum(r["explore"].diagnosis != "none" for r in train))
        before = repr(dict(h.total)), repr(dict(h.local))
        k.trial(4, "test", 5, h)
        self.assertEqual(before, (repr(dict(h.total)), repr(dict(h.local))))
        self.assertEqual(len(test), 3)

    def test_identical_draws_when_training_length_changes(self):
        a = k.experiment(11, 0, 3)[2]
        b = k.experiment(11, 7, 3)[2]
        for left, right in zip(a, b):
            for p in (*k.ACTIONS, "random", "threshold", "plateau"):
                self.assertEqual(left[p], right[p])
            for event in right.values():
                self.assertEqual(event, right[event.action])

    def test_no_diagnosis_means_no_intervention(self):
        h = k.History()
        with patch.object(k.usd.USD, "_diagnose", return_value=None):
            k.trial(3, "train", 0, h)
            row = k.trial(3, "test", 0, h)
        self.assertFalse(h.total)
        self.assertEqual(set(row), set(k.POLICIES))
        self.assertEqual(set(row.values()), {row["hold"]})

    def test_heating_stops_and_input_is_untouched(self):
        x = np.array([1.0, 2.0])
        z = np.zeros((k.HORIZON, 2))
        z[40:] = 1
        args = x, "Deep Local Minimum"
        self.assertEqual(k.rollout(*args, "hot", z), k.rollout(*args, "hold", z))
        z[0] = 1
        self.assertNotEqual(k.rollout(*args, "hot", z), k.rollout(*args, "hold", z))
        np.testing.assert_array_equal(x, [1.0, 2.0])


if __name__ == "__main__":
    unittest.main()
