import unittest
import numpy as np
from streaming_attacker import BreakAttacker

class StreamingAttackerTests(unittest.TestCase):
    def test_rejects_invalid_warmup_and_cusum_parameters(self):
        with self.assertRaises(ValueError): BreakAttacker(warmup=1)
        with self.assertRaises(ValueError): BreakAttacker(cusum_k=-0.1)
        with self.assertRaises(ValueError): BreakAttacker(variance_k=-0.1)

    def test_variance_shift_raises_monotone_score(self):
        reference = np.tile([-1.0, 1.0], 25)
        unchanged = BreakAttacker(warmup=50)
        shifted = BreakAttacker(warmup=50)
        for value in reference:
            unchanged.tick(value)
            shifted.tick(value)
        baseline = []
        changed = []
        for value in np.tile([-1.0, 1.0], 30):
            unchanged.tick(value)
            baseline.append(unchanged.predict())
        for value in np.tile([-3.0, 3.0], 30):
            shifted.tick(value)
            changed.append(shifted.predict())
        self.assertGreater(changed[-1], baseline[-1])
        self.assertTrue(all(a <= b for a, b in zip(changed, changed[1:])))

    def test_non_finite_observations_are_ignored(self):
        detector = BreakAttacker(warmup=2)
        detector.tick(0.0)
        detector.tick(1.0)
        detector.tick(float("nan"))
        self.assertEqual(detector.predict(), 0.0)

if __name__ == "__main__": unittest.main()
