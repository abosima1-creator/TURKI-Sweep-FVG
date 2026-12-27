"""استراتيجية الاندفاع ثم الرجوع للفجوة (من مقطع MAJED NASDAQ).
القواعد مثبتة قبل الاختبار ولا تُعدّل بعد رؤية النتائج:
1) اندفاع: شمعة صاعدة جسمها >= 1.5 ATR وتترك فجوة صاعدة (قاع الشمعة التالية فوق قمة الشمعة السابقة).
2) دخول: أول رجوع للفجوة خلال 10 شموع، بدون شمعة حمراء جسمها >= 1 ATR خلال الرجوع.
3) وقف تحت الفجوة، هدف 2R.
التشغيل: python displacement.py  -> سنة التطوير فقط، ويقارن كل اليوم مع صباح نيويورك
"""
import numpy as np
import pandas as pd

import strategy as st
from scanner import load_watchlist

BODY_ATR = 1.5
PULLBACK_BARS = 10
RED_BODY_ATR = 1.0
RR = 2.0
MAX_HOLD = 70
COOLDOWN = 5


def find_trades(d, market, session_only=False):
    a = st.atr(d).values
    o, h, l, c = (d[x].values for x in ("open", "high", "low", "close"))
    idx = d.index
    rs, i, n = [], 20, len(d)
    st.MAX_HOLD = MAX_HOLD
    while i < n - PULLBACK_BARS - 2:
        # الاندفاع هي الشمعة i-1، والفجوة تتكون بإغلاق الشمعة i
        body = c[i - 1] - o[i - 1]
        gap_low, gap_high = h[i - 2], l[i]
        if not (a[i - 1] > 0 and body >= BODY_ATR * a[i - 1] and gap_high > gap_low):
            i += 1
            continue
        atr_i, entry_i = a[i - 1], None
        for j in range(i + 1, i + 1 + PULLBACK_BARS):
            if c[j] < o[j] and (o[j] - c[j]) >= RED_BODY_ATR * atr_i:
                break  # رجوع عنيف: نلغي
            if l[j] <= gap_high:  # أول لمس للفجوة
                if c[j] > gap_low:  # لا نشتري لو أُغلقت الفجوة بالكامل
                    entry_i = j
                break
        if entry_i is None:
            i += 1
            continue
        if session_only:
            ts = idx[entry_i].tz_convert("America/New_York")
            if not (9 * 60 + 30 <= ts.hour * 60 + ts.minute < 11 * 60 + 30):
                i += 1
                continue
        entry, stop = float(c[entry_i]), float(gap_low)
        cost = 2 * st.COST_BPS[market] / 10000 * entry
        if entry <= stop or entry < st.MIN_PRICE[market] or cost > st.MAX_COST_R * (entry - stop):
            i += 1
            continue
        target = entry + RR * (entry - stop)
        out = st.simulate_exit(d.iloc[entry_i + 1:], entry, stop, target, market)
        if out is None:
            break
        rs.append(float(out[0]))
        fut = d.iloc[entry_i + 1:entry_i + 1 + MAX_HOLD]
        hit = ((fut["low"] <= stop) | (fut["high"] >= target)).values
        i = entry_i + (int(hit.argmax()) + 1 if hit.any() else MAX_HOLD) + COOLDOWN
    return rs


def report(name, rs):
    r = np.array(rs)
    if len(r) < 2:
        print(f"{name:<22}{len(r):>8}")
        return
    loss = -r[r < 0].sum()
    pf = r[r > 0].sum() / loss if loss else float("nan")
    margin = 1.96 * r.std(ddof=1) / np.sqrt(len(r))
    print(f"{name:<22}{len(r):>8}{(r > 0).mean() * 100:>8.1f}{r.mean():>9.3f}{margin:>7.3f}{pf:>7.2f}")


def main():
    _, us = load_watchlist()
    split = (pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=365)).normalize()
    res = {"all_day": [], "ny_morning": []}
    failed = []
    for t in us:
        try:
            h1 = st.fetch(t, "730d", "1h", 60)
            if len(h1) < 500:
                failed.append(t)
                continue
            dev = h1[h1.index < split]  # السنة الأحدث لا تُلمس
            res["all_day"] += find_trades(dev, "US")
            res["ny_morning"] += find_trades(dev, "US", session_only=True)
        except Exception as e:
            failed.append(f"{t}: {e}")
    print("=== US displacement (development, 1h) ===")
    print(f"{'variant':<22}{'trades':>8}{'win%':>8}{'avg_r':>9}{'+/-':>7}{'PF':>7}")
    for k, v in res.items():
        report(k, v)
    print("failed:", failed)


if __name__ == "__main__":
    main()
