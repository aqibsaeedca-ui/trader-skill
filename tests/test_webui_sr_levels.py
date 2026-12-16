"""Support and resistance levels: known-answer swings, zones and honest labelling. SYNTHETIC bars only."""
import unittest

from _load import load

s = load("webui", "sr_levels")
T0 = 1_700_000_000


def bars_from(highs, lows=None, closes=None, step=86400):
    out = []
    for i, h in enumerate(highs):
        lo = lows[i] if lows else h - 2
        c = closes[i] if closes else (h + lo) / 2
        out.append((T0 + i * step, float(h), float(lo), float(c), float(c)))
    return out


def zigzag(n, lo=100.0, hi=120.0, period=10):
    """Highs bounce off hi and lows off lo, so both are hit many times."""
    highs, lows = [], []
    for i in range(n):
        up = (i // (period // 2)) % 2 == 0
        highs.append(hi if (i % (period // 2) == period // 4 and up) else hi - 8)
        lows.append(lo if (i % (period // 2) == period // 4 and not up) else lo + 8)
    return highs, lows


class Swings(unittest.TestCase):
    def test_a_single_peak_is_one_swing_high_and_the_ends_are_never_swings(self):
        b = bars_from([1, 2, 3, 9, 3, 2, 1, 2, 3], [0, 1, 2, 5, 2, 1, 0.5, 1, 2])
        sw = s.swings(b, 2)
        self.assertIn((3, "high", 9.0), sw)
        self.assertTrue(all(2 <= i <= len(b) - 3 for i, _, _ in sw))

    def test_flat_bars_do_not_crash(self):
        self.assertIsInstance(s.swings(bars_from([5] * 12, [4] * 12), 2), list)


class Zones(unittest.TestCase):
    def test_close_points_merge_and_far_points_do_not(self):
        z = s.cluster([(100.0, 1), (100.4, 5), (110.0, 9)], tol=1.0, cap=2.0)
        self.assertEqual([x["touches"] for x in z], [2, 1])
        self.assertAlmostEqual(z[0]["mid"], 100.2)
        self.assertEqual(z[0]["last_index"], 5)

    def test_a_zone_is_never_wider_than_the_cap(self):
        z = s.cluster([(100 + 0.5 * i, i) for i in range(20)], tol=1.0, cap=2.0)
        self.assertTrue(all(x["hi"] - x["lo"] <= 2.0 for x in z))

    def test_atr_of_constant_range(self):
        b = bars_from([12] * 20, [10] * 20, [11] * 20)
        self.assertAlmostEqual(s.atr(b), 2.0)
        self.assertIsNone(s.atr(b[:5]))


class Levels(unittest.TestCase):
    TF = dict(key="1d", name="Daily", k=2, win=400, unit="day")

    def setUp(self):
        h, l = zigzag(160)
        self.bars = bars_from(h, l)

    def test_support_is_below_price_and_resistance_above_with_touch_counts(self):
        d = s.analyse_tf(self.bars, self.TF, 110.0)
        self.assertTrue(d["support"] and d["resistance"])
        self.assertTrue(all(z["mid"] < 110 and z["role"] == "support" for z in d["support"]))
        self.assertTrue(all(z["mid"] > 110 and z["role"] == "resistance" for z in d["resistance"]))
        self.assertGreaterEqual(d["resistance"][0]["touches"], 3)           # the bounce level was hit repeatedly

    def test_nearest_first_on_both_sides(self):
        d = s.analyse_tf(self.bars, self.TF, 110.0)
        self.assertEqual([z["mid"] for z in d["support"]], sorted((z["mid"] for z in d["support"]), reverse=True))
        self.assertEqual([z["mid"] for z in d["resistance"]], sorted(z["mid"] for z in d["resistance"]))

    def test_previous_bar_reference_uses_the_last_completed_bar(self):
        d = s.analyse_tf(self.bars, self.TF, 110.0)
        prev = self.bars[-2]
        got = {r["label"]: r["price"] for r in d["reference"]}
        self.assertEqual(got["previous day high"], prev[1])
        self.assertEqual(got["previous day low"], prev[2])

    def test_too_little_history_reports_an_error_not_a_guess(self):
        d = s.analyse_tf(self.bars[:15], self.TF, 110.0)
        self.assertIn("error", d)
        self.assertNotIn("support", d)

    def test_weak_zones_fill_in_only_when_fewer_than_three_tested_exist(self):
        d = s.analyse_tf(self.bars, self.TF, 110.0)
        for side in (d["support"], d["resistance"]):
            strong = [z for z in side if not z.get("weak")]
            if len(strong) == 3:
                self.assertFalse(any(z.get("weak") for z in side))


class Confluence(unittest.TestCase):
    def test_levels_from_two_timeframes_close_together_agree_and_far_ones_do_not(self):
        tfs = [dict(key="4h", name="4-hour", support=[dict(mid=100.0, role="support", touches=3)], resistance=[], reference=[]),
               dict(key="1d", name="Daily", support=[dict(mid=100.5, role="support", touches=2), dict(mid=80.0, role="support", touches=2)], resistance=[], reference=[])]
        c = s.confluence(tfs, 110.0, 2.0)
        self.assertEqual(len(c), 1)
        self.assertEqual(c[0]["timeframes"], ["4h", "1d"])
        self.assertEqual(c[0]["role"], "support")

    def test_one_timeframe_alone_is_not_confluence(self):
        tfs = [dict(key="1d", name="Daily", support=[dict(mid=100.0, role="support", touches=3), dict(mid=100.2, role="support", touches=2)], resistance=[], reference=[])]
        self.assertEqual(s.confluence(tfs, 110.0, 2.0), [])


class Document(unittest.TestCase):
    def test_build_from_has_all_four_timeframes_and_the_caution(self):
        h, l = zigzag(300)
        bars = bars_from(h, l)
        doc = s.build_from({"4h": bars, "1d": bars, "1w": bars, "1M": bars[:15]}, 110.0, "2026-01-01T00:00Z")
        self.assertEqual([t["key"] for t in doc["timeframes"]], ["4h", "1d", "1w", "1M"])
        self.assertIn("error", doc["timeframes"][3])                       # 15 bars is too few for the monthly rule
        self.assertIn("not shown that a level predicts", doc["caution"])

    def test_a_missing_timeframe_is_an_error_entry(self):
        doc = s.build_from({}, 110.0, "x")
        self.assertTrue(all("error" in t for t in doc["timeframes"]))


if __name__ == "__main__":
    unittest.main()
