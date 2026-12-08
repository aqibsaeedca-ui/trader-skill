"""Order book panel: parsing, depth maths, honest failures. SYNTHETIC books, no network."""
import io
import json
import unittest

from _load import load

ob = load("webui", "orderbook")

RAW = dict(bids=[["99.9", "2.0", 3], ["99.5", "5.0", 1], ["98.0", "10.0", 2], ["90.0", "50.0", 1]], asks=[["100.1", "1.0", 1], ["100.4", "3.0", 2], ["101.5", "20.0", 4]], time="2026-12-08T11:00:00Z")


class Fake:
    def __init__(self, payload):
        self.b = io.BytesIO(json.dumps(payload).encode())

    def read(self, *a):
        return self.b.read(*a)


class Parse(unittest.TestCase):
    def test_sorted_best_first_and_floats(self):
        b, a = ob.parse(dict(bids=[["98", "1", 1], ["99", "2", 1]], asks=[["102", "1", 1], ["101", "2", 1]]))
        self.assertEqual((b[0], a[0]), ((99.0, 2.0), (101.0, 2.0)))

    def test_empty_and_crossed_books_are_rejected(self):
        with self.assertRaises(ValueError):
            ob.parse(dict(bids=[], asks=[["101", "1", 1]]))
        with self.assertRaises(ValueError):
            ob.parse(dict(bids=[["101", "1", 1]], asks=[["100", "1", 1]]))


class Maths(unittest.TestCase):
    def setUp(self):
        self.m = ob.metrics(*ob.parse(RAW))

    def test_mid_spread_and_bands(self):
        self.assertAlmostEqual(self.m["mid"], 100.0)
        self.assertAlmostEqual(self.m["spread"], 0.2)
        b01, b05, b1 = self.m["bands"]
        self.assertEqual((b01["bid_size"], b01["ask_size"]), (2.0, 1.0))                     # +-0.1% of 100 is 99.9 to 100.1
        self.assertAlmostEqual(b01["imbalance"], (2.0 - 1.0) / 3.0)
        self.assertEqual((b05["bid_size"], b05["ask_size"]), (7.0, 4.0))                     # 99.5 and 100.4 are inside 0.5%
        self.assertEqual((b1["bid_size"], b1["ask_size"]), (7.0, 4.0))                       # 98.0 and 101.5 are outside 1%

    def test_walls_are_the_biggest_level_inside_one_percent_only(self):
        self.assertEqual(self.m["biggest_bid_wall"]["price"], 99.5)                          # the 50.0 at 90.0 is far away and ignored
        self.assertEqual(self.m["biggest_ask_wall"]["price"], 100.4)

    def test_ladder_is_cumulative(self):
        self.assertEqual([x["cum"] for x in self.m["bids"]], [2.0, 7.0, 17.0, 67.0])
        self.assertEqual(self.m["asks"][0]["price"], 100.1)


class Fetch(unittest.TestCase):
    def test_ok_document(self):
        d = ob.fetch("BTC-USD", now=1_800_000_000, opener=lambda req, timeout=8: Fake(RAW))
        self.assertEqual((d["status"], d["available"]), ("ok", True))
        self.assertIn("one exchange", d["source"])
        self.assertIn("not used by the decision engine", d["caution"])

    def test_a_failure_is_reported_never_filled_in(self):
        def boom(req, timeout=8):
            raise OSError("no route")
        d = ob.fetch("BTC-USD", now=1_800_000_000, opener=boom)
        self.assertEqual((d["status"], d["available"]), ("unavailable", False))
        self.assertIn("Nothing is estimated", d["message"])
        self.assertNotIn("mid", d)

    def test_a_crossed_book_from_the_exchange_is_unavailable(self):
        d = ob.fetch("BTC-USD", now=1_800_000_000, opener=lambda req, timeout=8: Fake(dict(bids=[["101", "1", 1]], asks=[["100", "1", 1]])))
        self.assertEqual(d["status"], "unavailable")

    def test_gold_has_no_book_and_says_why(self):
        for s in ("GC=F", "xauusd"):
            d = ob.fetch(s)
            self.assertEqual((d["status"], d["available"]), ("none", False))
            self.assertIn("No order book for gold", d["message"])
        self.assertIn("No order book source", ob.fetch("FOO")["message"])


if __name__ == "__main__":
    unittest.main()
