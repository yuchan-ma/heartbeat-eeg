import unittest

import numpy as np

from models import signflip
from subject import WIN, T, blocks, detect


class Checks(unittest.TestCase):
    def test_triggers(self):
        events = np.array([[10, 0, 5], [20, 0, 6], [35, 0, 7], [56, 0, 8]])
        labs, ids = blocks(events, np.array([9, 10, 19, 20, 35, 56]))
        np.testing.assert_array_equal(labs, [0, 1, 1, 0, 2, 0])
        np.testing.assert_array_equal(ids, [0, 10, 10, 0, 35, 0])
        with self.assertRaises(ValueError):
            blocks(events[:-1], np.array([12]))

    def test_peaks(self):
        fs = 512
        ecg = np.random.default_rng(2).normal(0, 0.01, (4, fs * 30))
        expected = np.arange(1, 30) * fs
        for p in expected:
            ecg[0, p - 20 : p + 21] += np.exp(-(np.arange(-20, 21) ** 2) / 25)
        peaks, _, _ = detect(ecg, fs)
        np.testing.assert_allclose(peaks, expected, atol=2)

    def test_windows(self):
        self.assertEqual(np.sum(T == 0), 1)
        self.assertTrue(T[WIN].min() >= 0.3 and T[WIN].max() < 0.5)

    def test_family(self):
        x = np.random.default_rng(8).normal(size=(15, 6))
        x[:, 1] = 0
        p = signflip(x)
        self.assertEqual(p[1], 1)
        self.assertGreaterEqual(p[0], signflip(x[:, 0]))
        np.testing.assert_equal(p, signflip(-x))
