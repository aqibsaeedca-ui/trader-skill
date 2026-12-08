#!/usr/bin/env python3
"""Order book (market depth) for the Command Centre. Standard library only. Read only: nothing here places or changes an order.

Bitcoin: the public aggregated level-2 book of Coinbase's BTC-USD market (no key, no account, nothing about you is sent). It is ONE exchange's book, not the whole
market, and resting orders can be pulled at any moment, so it is shown as context and is NOT used by the decision engine.
Gold: there is no order book to show. Yahoo gold futures carry no depth, and broker depth needs the MT5 connection (market depth), which this console does not have.
Nothing is estimated or invented: when the book cannot be read the panel says so.
"""
import json
import os
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

URL = "https://api.exchange.coinbase.com/products/%s/book?level=2"
PRODUCTS = {"BTC-USD": "BTC-USD"}
TTL = 3.0
BANDS = (0.1, 0.5, 1.0)             # percent from the mid price
_cache = {}


def parse(raw):
    """raw: the exchange's JSON. Returns (bids, asks) as lists of (price, size), best first. Rejects crossed or empty books."""
    bids = sorted(((float(p), float(s)) for p, s, *_ in raw.get("bids", [])), key=lambda x: -x[0])
    asks = sorted(((float(p), float(s)) for p, s, *_ in raw.get("asks", [])), key=lambda x: x[0])
    if not bids or not asks:
        raise ValueError("the book has no bids or no asks")
    if bids[0][0] >= asks[0][0]:
        raise ValueError("the book is crossed (best bid is at or above best ask)")
    return bids, asks


def metrics(bids, asks, levels=10):
    """Depth and imbalance from a parsed book. Imbalance = (bid depth - ask depth) / (bid depth + ask depth) inside each band: a snapshot of resting size, not a forecast."""
    bb, ba = bids[0][0], asks[0][0]
    mid = (bb + ba) / 2.0
    rows = []
    for pct in BANDS:
        lo, hi = mid * (1 - pct / 100.0), mid * (1 + pct / 100.0)
        bd = sum(s for p, s in bids if p >= lo)
        ad = sum(s for p, s in asks if p <= hi)
        bu = sum(p * s for p, s in bids if p >= lo)
        au = sum(p * s for p, s in asks if p <= hi)
        rows.append(dict(band_pct=pct, bid_size=bd, ask_size=ad, bid_usd=bu, ask_usd=au, imbalance=((bd - ad) / (bd + ad)) if (bd + ad) > 0 else None))
    wide_lo, wide_hi = mid * (1 - BANDS[-1] / 100.0), mid * (1 + BANDS[-1] / 100.0)
    wb = max(((p, s) for p, s in bids if p >= wide_lo), key=lambda x: x[1], default=None)
    wa = max(((p, s) for p, s in asks if p <= wide_hi), key=lambda x: x[1], default=None)
    top_b, top_a = bids[:levels], asks[:levels]
    cum_b = cum_a = 0.0
    out_b, out_a = [], []
    for p, s in top_b:
        cum_b += s
        out_b.append(dict(price=p, size=s, cum=cum_b))
    for p, s in top_a:
        cum_a += s
        out_a.append(dict(price=p, size=s, cum=cum_a))
    return dict(best_bid=bb, best_ask=ba, mid=mid, spread=ba - bb, spread_pct=(ba - bb) / mid * 100.0, bands=rows, bids=out_b, asks=out_a,
                biggest_bid_wall=dict(price=wb[0], size=wb[1], distance_pct=(mid - wb[0]) / mid * 100.0) if wb else None,
                biggest_ask_wall=dict(price=wa[0], size=wa[1], distance_pct=(wa[0] - mid) / mid * 100.0) if wa else None,
                levels_bid=len(bids), levels_ask=len(asks))


def fetch(symbol="BTC-USD", now=None, opener=None):
    """The document for the page. Never raises: a failure becomes status 'unavailable' with the reason."""
    now = time.time() if now is None else now
    sym = (symbol or "").upper()
    if sym not in PRODUCTS:
        return dict(symbol=sym, status="none", available=False,
                    message=("No order book for gold. Yahoo gold futures carry no depth, and broker depth needs the MT5 connection (market depth), which this console does not have. "
                             "The MT5 project can supply it later; a licensed CME depth feed is the alternative." if sym in ("GC=F", "XAUUSD") else "No order book source is configured for %s." % sym))
    hit = _cache.get(sym)
    if hit and now - hit[0] < TTL and opener is None:
        return hit[1]
    try:
        req = urllib.request.Request(URL % PRODUCTS[sym], headers={"User-Agent": "trader-console/1.0"})
        raw = json.load((opener or urllib.request.urlopen)(req, timeout=8))
        bids, asks = parse(raw)
        doc = dict(symbol=sym, status="ok", available=True, source="Coinbase Exchange public level-2 book (one exchange, not the whole market)", exchange_time=raw.get("time"),
                   fetched=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now)), **metrics(bids, asks),
                   caution=("Resting orders can be pulled or spoofed in an instant, and this is one exchange's book. Imbalance is a snapshot of size, not a prediction. "
                            "It is shown as context only and is not used by the decision engine."))
    except Exception as e:
        doc = dict(symbol=sym, status="unavailable", available=False, message="The order book could not be read: %s. Nothing is estimated in its place." % str(e)[:140])
    if opener is None:
        _cache[sym] = (now, doc)
    return doc


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="Order book depth for the Command Centre.")
    ap.add_argument("--symbol", default="BTC-USD")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    d = fetch(a.symbol)
    print(json.dumps(d) if a.json else json.dumps({k: d[k] for k in d if k not in ("bids", "asks")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
