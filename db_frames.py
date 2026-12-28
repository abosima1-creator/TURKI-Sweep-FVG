"""القاع المزدوج على عدة فريمات مقابل دخول عشوائي (أمريكي، التطوير فقط).
يحتاج patterns.py و random_check.py. التشغيل: python db_frames.py
"""
import numpy as np
import pandas as pd

import strategy as st
from scanner import load_watchlist
from patterns import find
from random_check import outcome, RUNS

# الفريم: (المدة، دقائق الشمعة، الأيام المحجوبة)
FRAMES = {"15m": ("60d", 15, 20), "1h": ("730d", 60, 365), "1d": ("10y", 1440, 730)}


def main():
    st.MAX_HOLD = 15
    rng = np.random.default_rng(7)
    _, us = load_watchlist()
    print(f"{'frame':<6}{'trades':>7}{'avg_r':>8}{'random':>8}{'diff':>8}{'beaten%':>9}")
    for frame, (period, minutes, hidden) in FRAMES.items():
        split = (pd.Timestamp.now(tz="America/New_York") - pd.Timedelta(days=hidden)).normalize()
        real, total, count, failed = [], np.zeros(RUNS), np.zeros(RUNS), 0
        for t in us:
            try:
                d = st.fetch(t, period, frame, minutes)
                d = d[d.index < split]
                if len(d) < 200:
                    failed += 1
                    continue
                atr = st.atr(d).values
                above = (d["close"] > d["close"].ewm(span=50, adjust=False).mean()).values
                years = d.index.year.values
                last = -1
                for i, stop in find(d)["double_bottom"]:
                    if i <= last:
                        continue
                    r = outcome(d, i, stop)
                    if r is None:
                        continue
                    real.append(r)
                    last = i + 15
                    width = (d["close"].iat[i] - stop) / atr[i]
                    pool = np.flatnonzero((years == years[i]) & (above == above[i]) & ~np.isnan(atr))
                    pool = pool[(pool >= 50) & (pool < len(d) - 16)]
                    if not len(pool):
                        continue
                    for k, j in enumerate(rng.choice(pool, RUNS)):
                        v = outcome(d, j, d["close"].iat[j] - width * atr[j])
                        if v is not None:
                            total[k] += v
                            count[k] += 1
            except Exception:
                failed += 1
        if not real or not count.all():
            print(f"{frame:<6}{len(real):>7}   (failed: {failed})")
            continue
        means, m = total / count, float(np.mean(real))
        print(f"{frame:<6}{len(real):>7}{m:>8.3f}{means.mean():>8.3f}{m - means.mean():>8.3f}{(m > means).mean() * 100:>9.0f}   (failed: {failed})")


if __name__ == "__main__":
    main()
