#!/usr/bin/env python3
"""Support and resistance levels for gold (GC=F) on four timeframes: 4-hour, daily, weekly and monthly. Standard library only. Read only: nothing here
places an order and nothing here feeds the decision engine.

How a level is found (the same rule on every timeframe, so they can be compared):
  1. swing highs and swing lows (a bar whose high or low beats k bars on each side) are the raw touch points;
  2. touch points closer than half an ATR of that timeframe are merged into one zone (never wider than two ATR);
  3. a zone is support if it sits below price and resistance if above; its strength is the number of touches, with the last touch date;
  4. the previous completed bar's high, low and close are added as reference levels (prior day / week / month).
Levels from different timeframes that land within half a daily ATR of each other are reported as confluence.

These are descriptions of where price has turned before. This project has not shown that a level predicts a reaction. Delayed Yahoo futures data.
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

SYMBOL = "GC=F"
# name, bar source (interval, range, ttl), swing width k, bars of history used, ATR length
TFS = (
    dict(key="4h", name="4-hour", k=3, win=700, unit="4h bar"),
    dict(key="1d", name="Daily", k=4, win=900, unit="day"),
    dict(key="1w", name="Weekly", k=3, win=520, unit="week"),
    dict(key="1M", name="Monthly", k=2, win=120, unit="month"),
)


def atr(bars, n=14):
    if len(bars) < n + 1:
        return None
    trs = [max(b[1] - b[2], abs(b[1] - a[3]), abs(b[2] - a[3])) for a, b in zip(bars, bars[1:])]
    return sum(trs[-n:]) / n


def swings(bars, k):
    """(index, kind, price) for fractal highs and lows. Needs k bars on each side, so the newest k bars cannot be swings yet."""
    out = []
    for i in range(k, len(bars) - k):
        h, l = bars[i][1], bars[i][2]
        around = [j for j in range(i - k, i + k + 1) if j != i]
        if all(h >= bars[j][1] for j in around):
            out.append((i, "high", h))
        if all(l <= bars[j][2] for j in around):
            out.append((i, "low", l))
    return out


def cluster(points, tol, cap):
    """points: (price, index). Group by price into zones of width <= cap with gaps <= tol."""
    zones = []
    for p, i in sorted(points):
        if zones and p - zones[-1]["pts"][-1][0] <= tol and p - zones[-1]["pts"][0][0] <= cap:
            zones[-1]["pts"].append((p, i))
        else:
            zones.append(dict(pts=[(p, i)]))
    for z in zones:
        prices = [p for p, _ in z["pts"]]
        z["lo"], z["hi"] = min(prices), max(prices)
        z["mid"] = sum(prices) / len(prices)
        z["touches"] = len(prices)
        z["last_index"] = max(i for _, i in z["pts"])
    return zones


def fmt_time(t, unit):
    f = "%Y-%m" if unit == "month" else "%Y-%m-%d %H:00" if unit == "4h bar" else "%Y-%m-%d"
    return time.strftime(f, time.gmtime(t))


def analyse_tf(bars, tf, price):
    """Levels for one timeframe from its bars. bars are (t, high, low, close, open). Raises nothing: too little history is reported."""
    out = dict(key=tf["key"], name=tf["name"], bars=len(bars))
    win = bars[-tf["win"]:]
    a = atr(win)
    if a is None or len(win) < 6 * tf["k"] + 10:
        out["error"] = "not enough %s history for levels (%d bars)" % (tf["name"].lower(), len(bars))
        return out
    sw = swings(win, tf["k"])
    zones = cluster([(p, i) for i, _, p in sw], 0.3 * a, 1.0 * a)
    for z in zones:
        z["last"] = fmt_time(win[z["last_index"]][0], tf["unit"])
        z["age_bars"] = len(win) - 1 - z["last_index"]
        z["dist"] = z["mid"] - price
        z["dist_pct"] = (z["mid"] / price - 1) * 100
        z["dist_atr"] = abs(z["dist"]) / a
        z["role"] = "resistance" if z["mid"] > price else "support"
        z.pop("pts"), z.pop("last_index")
    # the nearest three each side. Zones touched twice or more come first; if fewer than three exist, nearby single-touch swings fill in and are marked weak.
    def pick(role, sign):
        mine = sorted([z for z in zones if z["role"] == role], key=lambda z: sign * z["mid"])
        strong = [z for z in mine if z["touches"] >= 2][:3]
        weak = [z for z in mine if z["touches"] < 2][:3 - len(strong)]
        for z in weak:
            z["weak"] = True
        return sorted(strong + weak, key=lambda z: sign * z["mid"])
    sup, res = pick("support", -1), pick("resistance", 1)
    prev = win[-2]                                              # the last COMPLETED bar (the final bar is still forming)
    ref = [dict(label="previous %s high" % tf["unit"].replace(" bar", ""), price=prev[1]),
           dict(label="previous %s low" % tf["unit"].replace(" bar", ""), price=prev[2]),
           dict(label="previous %s close" % tf["unit"].replace(" bar", ""), price=prev[3])]
    for r in ref:
        r["dist_pct"] = (r["price"] / price - 1) * 100
        r["role"] = "resistance" if r["price"] > price else "support"
    out.update(atr=a, support=sup, resistance=res, reference=ref, swings=len(sw), zones_total=len(zones),
               high=max(b[1] for b in win), low=min(b[2] for b in win), span=win[0][0], spans=fmt_time(win[0][0], tf["unit"]))
    if not sup and not res:
        out["note"] = "No zone has been touched twice or more on this chart."
    return out


def confluence(tfs, price, atr_ref):
    """Levels from two or more timeframes within half a daily ATR of each other."""
    items = []
    for t in tfs:
        for z in t.get("support", []) + t.get("resistance", []):
            items.append((z["mid"], t["key"], "%s %s (%d touches)" % (t["name"], z["role"], z["touches"])))
        for r in t.get("reference", []):
            items.append((r["price"], t["key"], "%s %s" % (t["name"], r["label"])))
    items.sort()
    tol = 0.5 * atr_ref
    groups = []
    for p, k, lab in items:
        if groups and p - groups[-1][-1][0] <= tol:
            groups[-1].append((p, k, lab))
        else:
            groups.append([(p, k, lab)])
    out = []
    for g in groups:
        keys = sorted({k for _, k, _ in g}, key=lambda k: [t["key"] for t in TFS].index(k))
        if len(keys) < 2:
            continue
        mid = sum(p for p, _, _ in g) / len(g)
        out.append(dict(mid=mid, lo=g[0][0], hi=g[-1][0], timeframes=keys, count=len(g), parts=[lab for _, _, lab in g],
                        role="resistance" if mid > price else "support", dist_pct=(mid / price - 1) * 100))
    return sorted(out, key=lambda c: -len(c["timeframes"]))[:8]


def build_from(bars_by_tf, price, asof):
    tfs = [analyse_tf(bars_by_tf[tf["key"]], tf, price) if bars_by_tf.get(tf["key"]) else dict(key=tf["key"], name=tf["name"], error="no bars") for tf in TFS]
    d_atr = next((t["atr"] for t in tfs if t["key"] == "1d" and "atr" in t), None)
    conf = confluence(tfs, price, d_atr) if d_atr else []
    return dict(symbol=SYMBOL, price=price, asof=asof, timeframes=tfs, confluence=conf,
                caution="Levels are where price has turned before, from delayed Yahoo futures data. They are not forecasts, and this project has not shown that a level predicts a reaction. Not used by the decision engine.")


_cache = {}


def build(now=None):
    hit = _cache.get("doc")
    t = time.time() if now is None else now
    if hit and now is None and t - hit[0] < 120:
        return hit[1]
    doc = _build()
    if now is None:
        _cache["doc"] = (t, doc)
    return doc


def _build():
    import gold_intraday as gi
    h1 = gi.get_bars(SYMBOL, "60m", "6mo", 300)
    bars = {"4h": gi.resample(h1, 4), "1d": gi.get_bars(SYMBOL, "1d", "5y", 1800), "1w": gi.get_bars(SYMBOL, "1wk", "10y", 3600), "1M": gi.get_bars(SYMBOL, "1mo", "max", 3600)}
    return build_from(bars, h1[-1][3], time.strftime("%Y-%m-%dT%H:%MZ", time.gmtime(h1[-1][0])))


def main(argv=None):
    import argparse
    import json
    ap = argparse.ArgumentParser(description="Support and resistance for gold on four timeframes.")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    d = build()
    if a.json:
        print(json.dumps(d))
        return 0
    print("GC=F %.2f as of %s" % (d["price"], d["asof"]))
    for t in d["timeframes"]:
        if t.get("error"):
            print(" %-8s %s" % (t["name"], t["error"]))
            continue
        print(" %-8s ATR %.1f" % (t["name"], t["atr"]))
        for z in reversed(t["resistance"]):
            print("    R %9.2f  %d touches  last %s  %+.1f%%" % (z["mid"], z["touches"], z["last"], z["dist_pct"]))
        for z in t["support"]:
            print("    S %9.2f  %d touches  last %s  %+.1f%%" % (z["mid"], z["touches"], z["last"], z["dist_pct"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
