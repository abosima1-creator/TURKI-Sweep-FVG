"""الشمعة البالعة (شراء) على 15 دقيقة وساعة ويومي. القواعد مثبتة قبل الاختبار.
1) اتجاه: إغلاق فوق EMA50.  2) تراجع قبلها: الشمعة السابقة حمراء وإغلاقها أقل من إغلاق 3 شموع قبلها.
3) خضراء تبلع جسم السابقة: الافتتاح <= إغلاق السابقة، والإغلاق > افتتاح السابقة.
4) حجمها أعلى من حجم السابقة ومن متوسط 20.
دخول: افتتاح التالية. وقف: تحت قاع الشمعتين. هدف 2R. خروج زمني بعد 15 شمعة. فلتر تكلفة 0.25R.
المقارنة (baseline): أي شمعة فوق EMA50 بنفس الوقف والهدف. التشغيل: python engulfing.py (التطوير فقط)
"""
import numpy as np
import pandas as pd

import strategy as st
from scanner import load_watchlist

# الفريم: (المدة، دقائق الشمعة، الأيام المحجوبة من الآخر)
FRAMES = {"15m": ("60d", 15, 20), "1h": ("730d", 60, 365), "1d": ("10y", 1440, 730)}


def signals(d):
    o, c, v = d["open"], d["close"], d["volume"]
    trend = c > c.ewm(span=50, adjust=False).mean()
    pattern = (
        trend
        & (c.shift(1) < o.shift(1)) & (c.shift(1) < c.shift(4))
        & (c > o) & (o <= c.shift(1)) & (c > o.shift(1))
        & (v > v.shift(1)) & (v > v.shift(1).rolling(20).mean())
    )
    return pattern, trend


def trades(d, sig, market="US"):
    o, low, sig = d["open"].values, d["low"].values, sig.values
    st.MAX_HOLD = 15
    cost = st.COST_BPS[market] / 10000
    rs, i = [], 50
    while i < len(d) - 1:
        if not sig[i]:
            i += 1
            continue
        entry, stop = o[i + 1], min(low[i], low[i - 1])
        if entry <= stop or entry < st.MIN_PRICE[market] or 2 * cost * entry > st.MAX_COST_R * (entry - stop):
            i += 1
            continue
        target = entry + 2 * (entry - stop)
        future = d.iloc[i + 1:]
        out = st.simulate_exit(future, entry, stop, target, market)
        if out is None:
            break
        rs.append(float(out[0]))
        hit = ((future["low"] <= stop) | (future["high"] >= target)).values[:15]
        i += (int(hit.argmax()) + 1 if hit.any() else 15) + 1
    return rs


def main():
    _, us = load_watchlist()
    print(f"{'frame':<6}{'type':<11}{'trades':>8}{'win%':>8}{'avg_r':>9}{'+/-':>7}{'PF':>7}")
    for frame, (period, minutes, hidden) in FRAMES.items():
        res, failed = {"engulfing": [], "baseline": []}, []
        split = (pd.Timestamp.now(tz="America/New_York") - pd.Timedelta(days=hidden)).normalize()
        for t in us:
            try:
                d = st.fetch(t, period, frame, minutes)
                d = d[d.index < split]
                if len(d) < 200:
                    failed.append(t)
                    continue
                pattern, trend = signals(d)
                res["engulfing"] += trades(d, pattern)
                res["baseline"] += trades(d, trend)
            except Exception:
                failed.append(t)
        for name, rs in res.items():
            r = np.array(rs)
            if len(r) < 2:
                print(f"{frame:<6}{name:<11}{len(r):>8}")
                continue
            loss = -r[r < 0].sum()
            pf = r[r > 0].sum() / loss if loss else float("nan")
            margin = 1.96 * r.std(ddof=1) / np.sqrt(len(r))
            print(f"{frame:<6}{name:<11}{len(r):>8}{(r > 0).mean() * 100:>8.1f}{r.mean():>9.3f}{margin:>7.3f}{pf:>7.2f}")
        print(f"{frame} failed: {len(failed)} {failed[:8]}")


if __name__ == "__main__":
    main()
