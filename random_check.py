"""هل اختراق الضيق اليومي أحسن من دخول عشوائي؟ (التطوير فقط، بدون شرط نسبة الشمعة)
العشوائي: نفس السهم ونفس السنة ونفس عرض الوقف (بوحدة ATR)، في يوم عشوائي فوق أو تحت المتوسط كما كان الأصل.
يحتاج squeeze_candle.py في نفس المجلد. التشغيل: python random_check.py
"""
import numpy as np
import pandas as pd

import strategy as st
from scanner import load_watchlist
from squeeze_candle import signals

RUNS = 100


def outcome(d, i, stop):
    """R لصفقة إشارتها عند إغلاق الشمعة i، أو None إذا ما تنطبق الشروط."""
    entry = d["open"].iat[i + 1]
    cost = st.COST_BPS["US"] / 10000
    if not entry > stop or entry < st.MIN_PRICE["US"] or 2 * cost * entry > st.MAX_COST_R * (entry - stop):
        return None
    out = st.simulate_exit(d.iloc[i + 1:i + 16], entry, stop, entry + 2 * (entry - stop), "US")
    return None if out is None else float(out[0])


def main():
    st.MAX_HOLD = 15
    rng = np.random.default_rng(7)
    _, us = load_watchlist()
    split = (pd.Timestamp.now(tz="America/New_York") - pd.Timedelta(days=730)).normalize()
    real, rand_sum, rand_n = [], np.zeros(RUNS), np.zeros(RUNS)
    for t in us:
        try:
            d = st.fetch(t, "10y", "1d", 1440)
            d = d[d.index < split]
            if len(d) < 200:
                continue
            sigs, stops = signals(d)
            atr = st.atr(d)
            above = d["close"] > d["close"].ewm(span=50, adjust=False).mean()
            years = d.index.year.values
            last = -1
            for i in np.flatnonzero(sigs["any_breakout"].values):
                if i <= last or i < 50 or i >= len(d) - 16:
                    continue
                r = outcome(d, i, stops.iat[i])
                if r is None:
                    continue
                real.append(r)
                last = i + 15
                width = (d["close"].iat[i] - stops.iat[i]) / atr.iat[i]
                pool = np.flatnonzero((years == years[i]) & (above.values == above.iat[i]) & atr.notna().values)
                pool = pool[(pool >= 50) & (pool < len(d) - 16)]
                if not len(pool):
                    continue
                for k, j in enumerate(rng.choice(pool, RUNS)):
                    x = outcome(d, j, d["close"].iat[j] - width * atr.iat[j])
                    if x is not None:
                        rand_sum[k] += x
                        rand_n[k] += 1
        except Exception as e:
            print(t, e)
    if not real or not rand_n.all():
        print("no trades")
        return
    means = rand_sum / rand_n
    m = float(np.mean(real))
    print(f"breakout: trades={len(real)} avg_r={m:.3f}")
    print(f"random:   avg_r={means.mean():.3f}  (95% of runs: {np.percentile(means, 2.5):.3f} .. {np.percentile(means, 97.5):.3f})")
    print(f"difference={m - means.mean():.3f}  runs beaten={(m > means).mean() * 100:.0f}%")


if __name__ == "__main__":
    main()
