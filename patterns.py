"""ثلاثة نماذج صاعدة على اليومي مقابل دخول عشوائي. القواعد مثبتة قبل الاختبار، والسنتين الأخيرة محجوبة.
الراية: صعود 4 ATR خلال 10 شموع، ثم 7 شموع قممها نازلة وتصحح 50% كحد أقصى، ثم اختراق قمة آخر 3. الوقف: قاع الراية.
المثلث الصاعد: 20 شمعة، قمتين متقاربتين (0.5 ATR) وقاع أعلى (0.5 ATR)، ثم إغلاق فوق القمة. الوقف: قاع آخر 10.
القاع المزدوج: قاعين متقاربين (0.5 ATR) خلال 40 شمعة، ثم إغلاق فوق خط العنق. الوقف: القاع الثاني.
يحتاج random_check.py. التشغيل: python patterns.py
"""
import numpy as np
import pandas as pd

import strategy as st
from scanner import load_watchlist
from random_check import outcome, RUNS


def find(d):
    """يرجع {اسم النموذج: [(رقم الشمعة, الوقف)]}."""
    o, h, l, c = (d[x].values for x in ("open", "high", "low", "close"))
    a = st.atr(d).values
    out = {"flag": [], "asc_triangle": [], "double_bottom": []}
    for i in range(50, len(d) - 16):
        x = a[i - 1]
        if not (x > 0 and c[i] > o[i]):
            continue
        # الراية
        top, bottom = h[i - 8], l[i - 18:i - 8].min()
        flag_low = l[i - 7:i].min()
        if (top - bottom >= 4 * x and top >= h[i - 18:i].max()
                and h[i - 3:i].max() < h[i - 7:i - 3].max()
                and top - flag_low <= 0.5 * (top - bottom) and c[i] > h[i - 3:i].max() >= c[i - 1]):
            out["flag"].append((i, min(flag_low, l[i])))
        # المثلث الصاعد
        h1, h2 = h[i - 20:i - 10].max(), h[i - 10:i].max()
        l1, l2 = l[i - 20:i - 10].min(), l[i - 10:i].min()
        if abs(h1 - h2) <= 0.5 * x and l2 - l1 >= 0.5 * x and c[i] > max(h1, h2) >= c[i - 1]:
            out["asc_triangle"].append((i, l2))
        # القاع المزدوج
        p = i - 40 + int(np.argmin(l[i - 40:i - 20]))
        q = i - 15 + int(np.argmin(l[i - 15:i - 2]))
        neck = h[p + 1:q].max()
        if (abs(l[p] - l[q]) <= 0.5 * x and neck - max(l[p], l[q]) >= 2 * x
                and l[q + 1:i + 1].min() > l[q] and c[i] > neck >= c[q:i].max()):
            out["double_bottom"].append((i, l[q]))
    return out


def main():
    st.MAX_HOLD = 15
    rng = np.random.default_rng(7)
    _, us = load_watchlist()
    split = (pd.Timestamp.now(tz="America/New_York") - pd.Timedelta(days=730)).normalize()
    names = ["flag", "asc_triangle", "double_bottom"]
    real = {n: [] for n in names}
    rs, rn = {n: np.zeros(RUNS) for n in names}, {n: np.zeros(RUNS) for n in names}
    for t in us:
        try:
            d = st.fetch(t, "10y", "1d", 1440)
            d = d[d.index < split]
            if len(d) < 200:
                continue
            atr = st.atr(d).values
            above = (d["close"] > d["close"].ewm(span=50, adjust=False).mean()).values
            years = d.index.year.values
            for name, hits in find(d).items():
                last = -1
                for i, stop in hits:
                    if i <= last:
                        continue
                    r = outcome(d, i, stop)
                    if r is None:
                        continue
                    real[name].append(r)
                    last = i + 15
                    width = (d["close"].iat[i] - stop) / atr[i]
                    pool = np.flatnonzero((years == years[i]) & (above == above[i]) & ~np.isnan(atr))
                    pool = pool[(pool >= 50) & (pool < len(d) - 16)]
                    if not len(pool):
                        continue
                    for k, j in enumerate(rng.choice(pool, RUNS)):
                        v = outcome(d, j, d["close"].iat[j] - width * atr[j])
                        if v is not None:
                            rs[name][k] += v
                            rn[name][k] += 1
        except Exception as e:
            print(t, e)
    print(f"{'pattern':<15}{'trades':>7}{'avg_r':>8}{'random':>8}{'diff':>8}{'beaten%':>9}")
    for n in names:
        if not real[n] or not rn[n].all():
            print(f"{n:<15}{len(real[n]):>7}")
            continue
        means, m = rs[n] / rn[n], float(np.mean(real[n]))
        print(f"{n:<15}{len(real[n]):>7}{m:>8.3f}{means.mean():>8.3f}{m - means.mean():>8.3f}{(m > means).mean() * 100:>9.0f}")


if __name__ == "__main__":
    main()
