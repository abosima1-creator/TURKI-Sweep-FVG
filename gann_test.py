"""هل يرتد السعر من مستويات مربع التسعة أكثر من مستويات عشوائية؟ (يومي، أمريكي، السنتين الأخيرة محجوبة)
القمة/القاع: أعلى/أدنى 10 شموع قبلها وبعدها (لا تُستخدم إلا بعد تأكدها). المستويات صالحة 60 يوم.
ارتداد ناجح: بعد أول لمس يتحرك 1 ATR مع الارتداد قبل 1 ATR ضده خلال 10 أيام.
التشغيل: python gann_test.py
"""
import numpy as np
import pandas as pd

import strategy as st
from scanner import load_watchlist

ANGLES = np.array([45, 90, 120, 135, 180, 225, 240, 270, 315, 360], float)
SIDE, VALID, AFTER, RUNS = 10, 60, 10, 100


def score(o, h, l, levels, atr):
    """لكل مستوى دعم: 1 ارتد، 0 انكسر، -1 لم يُلمس أو لم يُحسم."""
    hit = l[None, :VALID] <= levels[:, None]
    first = hit.argmax(1)
    ok = hit.any(1) & (o[first] > levels)
    idx = first[:, None] + np.arange(AFTER + 1)
    down = l[idx] <= (levels - atr)[:, None]
    up = h[idx] >= (levels + atr)[:, None]
    up[:, 0] = False  # لا نعرف ترتيب الحركة داخل شمعة اللمس
    far = AFTER + 1
    t_up = np.where(up.any(1), up.argmax(1), far)
    t_down = np.where(down.any(1), down.argmax(1), far)
    res = np.where(t_up < t_down, 1, 0)
    return np.where(ok & ((t_up < far) | (t_down < far)), res, -1)


def main():
    rng = np.random.default_rng(7)
    _, us = load_watchlist()
    split = (pd.Timestamp.now(tz="America/New_York") - pd.Timedelta(days=730)).normalize()
    tot = {k: np.zeros((RUNS + 1, 2)) for k in ("supports", "targets")}  # الصف 0 = جان
    for t in us:
        try:
            d = st.fetch(t, "10y", "1d", 1440)
            d = d[d.index < split]
            if len(d) < 300:
                continue
            o, h, l = (d[x].values for x in ("open", "high", "low"))
            a = st.atr(d).values
            for i in range(20, len(d) - SIDE - VALID - AFTER - 1):
                s = i + SIDE + 1  # أول شمعة بعد التأكد
                w = slice(s, s + VALID + AFTER + 1)
                for kind, pivot, sign in (("supports", h, 1), ("targets", l, -1)):
                    seg = sign * pivot[i - SIDE:i + SIDE + 1]
                    if sign * pivot[i] < seg.max():
                        continue
                    angles = np.vstack([ANGLES, rng.uniform(30, 375, (RUNS, len(ANGLES)))])
                    root = np.sqrt(pivot[i]) - sign * angles / 180
                    levels = np.where(root > 0, root ** 2, np.nan).ravel()
                    # الأهداف = مقاومة: نقلب إشارة الأسعار
                    low, high = (l[w], h[w]) if sign == 1 else (-h[w], -l[w])
                    r = score(sign * o[w], high, low, sign * levels, a[s - 1]).reshape(RUNS + 1, -1)
                    tot[kind][:, 0] += (r == 1).sum(1)
                    tot[kind][:, 1] += (r >= 0).sum(1)
        except Exception as e:
            print(t, e)
    print(f"{'side':<10}{'touches':>9}{'gann%':>8}{'random%':>9}{'diff':>7}{'beaten%':>9}")
    for kind, v in tot.items():
        if not v[:, 1].all():
            print(kind, "no data")
            continue
        rate = v[:, 0] / v[:, 1] * 100
        g, rnd = rate[0], rate[1:]
        print(f"{kind:<10}{int(v[0, 1]):>9}{g:>8.1f}{rnd.mean():>9.1f}{g - rnd.mean():>7.1f}{(g > rnd).mean() * 100:>9.0f}")


if __name__ == "__main__":
    main()
