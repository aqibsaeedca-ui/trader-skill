#!/usr/bin/env python3
"""Quant statistics panel. Standard library only. Read only: nothing here places or changes an order, and nothing here feeds the decision engine.

Plain statistics of price history for a market, with a plain reading and an honest label. A statistic that is not clearly different from what a random series
would give is reported as 'no detectable structure', never as an edge. These describe the past; they are not forecasts and not trade signals.

  volatility     realised volatility (20 and 60 days, annualised) and where today's 20-day figure sits in its own two-year history
  typical move   one standard deviation of an hourly and a daily move, in price units (a range of normal, not a prediction)
  stretch        z-score of price against its 20 and 50 day average, and Bollinger %B
  trend          efficiency ratio and a regression t-statistic of the log price over 60 days
  persistence    lag-1 autocorrelation of daily and hourly returns and a variance ratio test, with a two standard error rule
  tails          skew, excess kurtosis, worst and best day, and the one-day 95% historical move
  position       drawdown from the 52-week high and the rank of price inside the year's range
"""
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def _mean(v):
    return sum(v) / len(v)


def _std(v):
    m = _mean(v)
    return math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1)) if len(v) > 1 else 0.0


def log_returns(closes):
    return [math.log(b / a) for a, b in zip(closes, closes[1:]) if a > 0 and b > 0]


def percentile_rank(history, x):
    """Share of the history at or below x, in [0, 1]."""
    return sum(1 for v in history if v <= x) / len(history) if history else None


def realised_vol(rets, n, per_year):
    if len(rets) < n:
        return None
    return _std(rets[-n:]) * math.sqrt(per_year)


def rolling_vols(rets, n, per_year):
    return [_std(rets[i - n:i]) * math.sqrt(per_year) for i in range(n, len(rets) + 1)]


def autocorr(rets, lag=1):
    """Lag-k autocorrelation and its z-score against a no-structure series (standard error 1/sqrt(n))."""
    n = len(rets)
    if n < 30:
        return None, None
    m = _mean(rets)
    den = sum((x - m) ** 2 for x in rets)
    if den <= 0:
        return None, None
    ac = sum((rets[i] - m) * (rets[i - lag] - m) for i in range(lag, n)) / den
    return ac, ac * math.sqrt(n)


def variance_ratio(rets, q=5):
    """Lo and MacKinlay variance ratio for q-period returns with the homoskedastic z-score. VR above 1: positive persistence; below 1: reversal."""
    n = len(rets)
    if n < 10 * q:
        return None, None
    m = _mean(rets)
    v1 = sum((x - m) ** 2 for x in rets) / (n - 1)
    if v1 <= 0:
        return None, None
    agg = [sum(rets[i:i + q]) for i in range(n - q + 1)]
    vq = sum((x - q * m) ** 2 for x in agg) / ((n - q + 1) * q) * (1 - 0.0)
    vr = vq / v1
    z = (vr - 1) / math.sqrt(2 * (2 * q - 1) * (q - 1) / (3 * q * n))
    return vr, z


def drift_t(rets):
    """Average return per bar and its t-statistic (mean over standard error). This is the honest test of a trend: a regression of price LEVELS on time overstates
    significance because levels are strongly autocorrelated, so it is not used."""
    n = len(rets)
    if n < 10:
        return None, None
    s = _std(rets)
    return _mean(rets), (_mean(rets) / (s / math.sqrt(n)) if s else None)


def efficiency_ratio(closes, n):
    seg = closes[-(n + 1):]
    if len(seg) < n + 1:
        return None
    path = sum(abs(b - a) for a, b in zip(seg, seg[1:]))
    return abs(seg[-1] - seg[0]) / path if path else None


def moments(rets):
    n = len(rets)
    if n < 30:
        return None, None
    m, s = _mean(rets), math.sqrt(sum((x - _mean(rets)) ** 2 for x in rets) / n)
    if s == 0:
        return None, None
    skew = sum(((x - m) / s) ** 3 for x in rets) / n
    kurt = sum(((x - m) / s) ** 4 for x in rets) / n - 3.0
    return skew, kurt


def persistence_label(z_ac, z_vr):
    """Momentum or reversal only when the evidence passes two standard errors; otherwise no detectable structure."""
    votes = [z for z in (z_ac, z_vr) if z is not None]
    if not votes:
        return "not enough data"
    if all(z >= 2 for z in votes):
        return "momentum (returns tend to continue)"
    if all(z <= -2 for z in votes):
        return "reversal (returns tend to snap back)"
    return "no detectable structure (looks like a random walk)"


def analyse(daily, hourly, name, per_year=252):
    """daily and hourly are lists of (t, high, low, close, open). per_year: trading days per year of the market (252 for gold, 365 for Bitcoin)."""
    dc = [b[3] for b in daily]
    hc = [b[3] for b in hourly]
    out = dict(name=name, price=dc[-1] if dc else None, asof=time.strftime("%Y-%m-%dT%H:%MZ", time.gmtime(hourly[-1][0])) if hourly else None, bars=dict(daily=len(dc), hourly=len(hc)))
    if len(dc) < 70 or len(hc) < 130:
        out["error"] = "not enough history for these statistics (need about 70 daily and 130 hourly bars)"
        return out
    dr, hr = log_returns(dc), log_returns(hc)
    price = dc[-1]
    # volatility and its place in its own history
    v20, v60 = realised_vol(dr, 20, per_year), realised_vol(dr, 60, per_year)
    hist = rolling_vols(dr, 20, per_year)
    rank = percentile_rank(hist, v20)
    out["volatility"] = dict(vol20=v20, vol60=v60, percentile=rank, label=("high" if rank >= 0.75 else "low" if rank <= 0.25 else "normal"), history_days=len(dr),
                             reading="20-day volatility is %s for this market's own last %d days (percentile %d)." % ("high" if rank >= 0.75 else "low" if rank <= 0.25 else "normal", len(dr), round(rank * 100)))
    sd_d, sd_h = _std(dr[-60:]), _std(hr[-120:])
    out["typical_move"] = dict(hourly_1sd=price * sd_h, daily_1sd=price * sd_d, hourly_pct=sd_h * 100, daily_pct=sd_d * 100,
                               reading="An ordinary hour moves about %.2f and an ordinary day about %.2f (one standard deviation). About two days in three stay inside that." % (price * sd_h, price * sd_d))
    # stretch
    def z(n):
        seg = dc[-n:]
        s = _std(seg)
        return (price - _mean(seg)) / s if s else None
    z20, z50 = z(20), z(50)
    s20 = _std(dc[-20:])
    pctb = (price - (_mean(dc[-20:]) - 2 * s20)) / (4 * s20) if s20 else None
    out["stretch"] = dict(z20=z20, z50=z50, percent_b=pctb,
                          reading=("Price is %.1f standard deviations %s its 20-day average." % (abs(z20), "above" if z20 >= 0 else "below")) + (" That is stretched." if abs(z20) >= 2 else " That is within the normal band."))
    # trend
    er20 = efficiency_ratio(dc, 20)
    slope, t = drift_t(dr[-60:])
    out["trend"] = dict(efficiency20=er20, drift_pct_per_day=(slope * 100 if slope is not None else None), t_stat=t,
                        reading=("Over 60 days the average daily return is %+.2f%% (t = %.1f): %s." % (slope * 100, t if t is not None else 0, "a statistically clear rise" if t and t >= 2 else "a statistically clear fall" if t and t <= -2 else "not clearly different from zero")) +
                        " Efficiency over 20 days is %.2f (1 = a straight line, near 0 = going nowhere)." % (er20 or 0))
    # persistence
    acd, zad = autocorr(dr[-250:])
    ach, zah = autocorr(hr[-500:])
    vr, zvr = variance_ratio(dr[-250:], 5)
    out["persistence"] = dict(daily_autocorr=acd, daily_z=zad, hourly_autocorr=ach, hourly_z=zah, variance_ratio_5d=vr, variance_ratio_z=zvr, label_daily=persistence_label(zad, zvr), label_hourly=persistence_label(zah, None),
                              reading="Daily returns: %s. Hourly returns: %s. A label needs the statistic to be beyond two standard errors; most of the time it is not." % (persistence_label(zad, zvr), persistence_label(zah, None)))
    # tails
    last = dr[-250:]
    sk, ku = moments(last)
    q05 = sorted(last)[int(0.05 * len(last))]
    out["tails"] = dict(skew=sk, excess_kurtosis=ku, worst_day_pct=min(last) * 100, best_day_pct=max(last) * 100, var95_pct=q05 * 100, var95_move=price * (1 - math.exp(q05)),
                        reading="In the last %d days the worst day was %.1f%% and the best %+.1f%%. On 1 day in 20 the fall was at least %.1f%% (about %.2f per unit). %s" % (
                            len(last), min(last) * 100, max(last) * 100, abs(q05) * 100, price * (1 - math.exp(q05)), "Tails are fatter than a bell curve, so big days come more often than a normal model says." if ku and ku > 1 else "Tails are close to a bell curve."))
    # position
    yr = daily[-252:]
    hi, lo = max(b[1] for b in yr), min(b[2] for b in yr)
    out["position"] = dict(year_high=hi, year_low=lo, drawdown_pct=(price / hi - 1) * 100, range_rank=(price - lo) / (hi - lo) if hi > lo else None,
                           reading="Price is %.1f%% below its year high and sits %d%% of the way up the year's range." % ((1 - price / hi) * 100, round((price - lo) / (hi - lo) * 100)))
    out["caution"] = "Statistics of past prices from delayed data. They describe how the market has behaved, not what it will do, and none of them is used to decide a trade."
    return out


_cache = {}


def build(now=None):
    hit = _cache.get("doc")
    t = time.time() if now is None else now
    if hit and now is None and t - hit[0] < 60:
        return hit[1]
    doc = _build(now)
    if now is None:
        _cache["doc"] = (t, doc)
    return doc


def _build(now=None):
    import gold_intraday as gi
    docs = []
    for sym, name, py in (("GC=F", "GOLD (GC=F futures)", 252), ("BTC-USD", "BITCOIN (BTC-USD)", 365)):
        try:
            d = gi.get_bars(sym, "1d", "2y", 1800)
            h = gi.get_bars(sym, "60m", "6mo", 300)
            docs.append(dict(analyse(d, h, name, py), symbol=sym))
        except (Exception, SystemExit) as e:
            docs.append(dict(symbol=sym, name=name, error="could not load the price history: %s" % str(e)[:120]))
    return dict(created=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() if now is None else now)), markets=docs,
                note="Plain statistics, each with a reading. A result is called structure only when it is beyond two standard errors of a random series.")


def main(argv=None):
    import argparse
    import json
    ap = argparse.ArgumentParser(description="Quant statistics for gold and Bitcoin.")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    d = build()
    if a.json:
        print(json.dumps(d))
    else:
        for m in d["markets"]:
            print(m["name"], m.get("error") or "")
            for k in ("volatility", "typical_move", "stretch", "trend", "persistence", "tails", "position"):
                if k in m:
                    print("  %-12s %s" % (k, m[k]["reading"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
