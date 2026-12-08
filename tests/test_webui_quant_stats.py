"""Quant statistics: known-answer maths and honest labelling. SYNTHETIC series only."""
import math
import random
import unittest

from _load import load

q = load("webui", "quant_stats")
T0 = 1_700_000_000


def bars(closes, step=86400):
    out = []
    for i, c in enumerate(closes):
        out.append((T0 + i * step, c * 1.002, c * 0.998, c, closes[i - 1] if i else c))
    return out


def walk(n, seed=1, vol=0.01, phi=0.0, start=100.0):
    rnd = random.Random(seed)
    px, prev, out = start, 0.0, []
    for _ in range(n):
        r = phi * prev + rnd.gauss(0, vol)
        prev = r
        px *= math.exp(r)
        out.append(px)
    return out


class Maths(unittest.TestCase):
    def test_realised_vol_of_constant_returns_is_zero_and_known_for_alternating(self):
        self.assertAlmostEqual(q.realised_vol([0.01] * 30, 20, 252), 0.0, places=9)
        alt = [0.01, -0.01] * 15
        self.assertAlmostEqual(q.realised_vol(alt, 20, 252), q._std(alt[-20:]) * math.sqrt(252))

    def test_percentile_rank(self):
        self.assertAlmostEqual(q.percentile_rank([1, 2, 3, 4], 3), 0.75)
        self.assertEqual(q.percentile_rank([], 3), None)

    def test_autocorr_detects_a_planted_ar1_and_ignores_noise(self):
        rnd = random.Random(2)
        noise = [rnd.gauss(0, 1) for _ in range(2000)]
        ac, z = q.autocorr(noise)
        self.assertLess(abs(z), 3.5)
        r, prev = [], 0.0
        for e in noise:
            prev = 0.4 * prev + e
            r.append(prev)
        ac, z = q.autocorr(r)
        self.assertGreater(ac, 0.3)
        self.assertGreater(z, 5)

    def test_variance_ratio_above_one_for_persistence_and_near_one_for_noise(self):
        rnd = random.Random(3)
        noise = [rnd.gauss(0, 1) for _ in range(2000)]
        vr, z = q.variance_ratio(noise, 5)
        self.assertAlmostEqual(vr, 1.0, delta=0.2)
        self.assertLess(abs(z), 3.5)
        r, prev = [], 0.0
        for e in noise:
            prev = 0.4 * prev + e
            r.append(prev)
        vr, z = q.variance_ratio(r, 5)
        self.assertGreater(vr, 1.5)
        self.assertGreater(z, 4)

    def test_drift_t_is_zero_for_zero_mean_and_large_for_a_strong_drift(self):
        self.assertAlmostEqual(q.drift_t([0.01, -0.01] * 30)[0], 0.0)
        m, t = q.drift_t([0.01 + (0.001 if i % 2 else -0.001) for i in range(60)])
        self.assertGreater(t, 50)

    def test_efficiency_ratio_extremes(self):
        self.assertAlmostEqual(q.efficiency_ratio([float(i) for i in range(30)], 20), 1.0)
        self.assertAlmostEqual(q.efficiency_ratio([1.0, 2.0] * 20, 20), 0.0)

    def test_moments_of_a_symmetric_series(self):
        rnd = random.Random(4)
        sk, ku = q.moments([rnd.gauss(0, 1) for _ in range(20000)])
        self.assertAlmostEqual(sk, 0.0, delta=0.1)
        self.assertAlmostEqual(ku, 0.0, delta=0.2)


class Labels(unittest.TestCase):
    def test_a_label_needs_two_standard_errors_from_every_test(self):
        self.assertTrue(q.persistence_label(3.0, 2.5).startswith("momentum"))
        self.assertTrue(q.persistence_label(-3.0, -2.5).startswith("reversal"))
        self.assertTrue(q.persistence_label(3.0, 1.0).startswith("no detectable"))
        self.assertTrue(q.persistence_label(1.9, 1.9).startswith("no detectable"))
        self.assertEqual(q.persistence_label(None, None), "not enough data")
        self.assertTrue(q.persistence_label(2.5, None).startswith("momentum"))


class Analyse(unittest.TestCase):
    def test_the_document_has_every_section_and_plain_readings(self):
        d = q.analyse(bars(walk(520)), bars(walk(800, seed=5), 3600), "TEST")
        for k in ("volatility", "typical_move", "stretch", "trend", "persistence", "tails", "position"):
            self.assertIn(k, d)
            self.assertTrue(d[k]["reading"])
        self.assertIn("none of them is used to decide a trade", d["caution"])

    def test_a_random_walk_is_not_called_trending_or_persistent(self):
        wrong = 0
        for seed in range(10):
            d = q.analyse(bars(walk(520, seed=seed)), bars(walk(800, seed=seed + 50), 3600), "T")
            if not d["persistence"]["label_daily"].startswith("no detectable") or abs(d["trend"]["t_stat"]) >= 2:
                wrong += 1
        self.assertLessEqual(wrong, 3)           # about a 5% false-alarm rate per test, so a few of ten series may trip one

    def test_a_planted_trend_is_found(self):
        rnd = random.Random(7)
        px, c = 100.0, []
        for _ in range(520):
            px *= math.exp(0.004 + rnd.gauss(0, 0.005))
            c.append(px)
        d = q.analyse(bars(c), bars(walk(800), 3600), "UP")
        self.assertGreater(d["trend"]["t_stat"], 2)
        self.assertIn("rise", d["trend"]["reading"])
        self.assertGreater(d["stretch"]["z20"], 0)

    def test_too_little_history_reports_an_error_not_a_guess(self):
        d = q.analyse(bars(walk(40)), bars(walk(50), 3600), "SHORT")
        self.assertIn("error", d)
        self.assertNotIn("volatility", d)

    def test_volatility_percentile_orders_high_and_low(self):
        calm = walk(400, seed=8, vol=0.002)
        wild = [calm[-1] * math.exp(0.0) * (1 + 0.05 * (-1) ** i) for i in range(120)]
        d = q.analyse(bars(calm + wild), bars(walk(800), 3600), "V")
        self.assertEqual(d["volatility"]["label"], "high")


if __name__ == "__main__":
    unittest.main()
