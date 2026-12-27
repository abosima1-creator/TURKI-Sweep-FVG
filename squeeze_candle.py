"""زخم ثم سعر ضيق ثم شمعة جسمها 75-85% ثم انفجار (شراء). القواعد مثبتة قبل الاختبار.
1) زخم: صعود 3 ATR أو أكثر خلال 10 شموع.  2) ضيق: 5 شموع بعده مداها كله <= 2 ATR.
3) شمعة خضراء تقفل فوق قمة الضيق، وجسمها 75%-85% من طولها.
دخول: افتتاح التالية. وقف: قاع الضيق. هدف 2R. خروج بعد 15 شمعة. فلتر تكلفة 0.25R.
any_breakout = نفس النموذج بأي شمعة اختراق خضراء. التشغيل: python squeeze_candle.py (التطوير فقط)
"""
import numpy as np
import pandas as pd

import strategy as st
from scanner import load_watchlist

FRAMES = {"1h": ("730d", 60, 365), "1d": ("10y", 1440, 730)}  # المدة، الدقائق، الأيام المحجوبة


def signals(d):
    a = st.atr(d).shift(6)
    high5 = d["high"].shift(1).rolling(5).max()
    low5 = d["low"].shift(1).rolling(5).min()
    momentum = d["close"].shift(6) - d["low"].shift(6).rolling(10).min() >= 3 * a
    breakout = momentum & (high5 - low5 <= 2 * a) & (d["close"] > d["open"]) & (d["close"] > high5)
    body = (d["close"] - d["open"]) / (d["high"] - d["low"]).replace(0, np.nan)
    stop = np.minimum(low5, d["low"])
    return {"75-85%": breakout & body.between(0.75, 0.85), "any_breakout": breakout}, stop


def trades(d, sig, stops):
    o, sig, stops = d["open"].values, sig.values, stops.values
    st.MAX_HOLD = 15
    cost = st.COST_BPS["US"] / 10000
    rs, i = [], 30
    while i < len(d) - 1:
        entry, stop = o[i + 1], stops[i]
        if not sig[i] or not entry > stop or entry < st.MIN_PRICE["US"] or 2 * cost * entry > st.MAX_COST_R * (entry - stop):
            i += 1
            continue
        target = entry + 2 * (entry - stop)
        future = d.iloc[i + 1:]
        out = st.simulate_exit(future, entry, stop, target, "US")
        if out is None:
            break
        rs.append(float(out[0]))
        hit = ((future["low"] <= stop) | (future["high"] >= target)).values[:15]
        i += (int(hit.argmax()) + 1 if hit.any() else 15) + 1
    return rs


def main():
    _, us = load_watchlist()
    print(f"{'frame':<6}{'type':<14}{'trades':>8}{'win%':>8}{'avg_r':>9}{'+/-':>7}{'PF':>7}")
    for frame, (period, minutes, hidden) in FRAMES.items():
        res, failed = {"75-85%": [], "any_breakout": []}, []
        split = (pd.Timestamp.now(tz="America/New_York") - pd.Timedelta(days=hidden)).normalize()
        for t in us:
            try:
                d = st.fetch(t, period, frame, minutes)
                d = d[d.index < split]
                if len(d) < 200:
                    failed.append(t)
                    continue
                sigs, stops = signals(d)
                for name, sig in sigs.items():
                    res[name] += trades(d, sig, stops)
            except Exception:
                failed.append(t)
        for name, rs in res.items():
            r = np.array(rs)
            if len(r) < 2:
                print(f"{frame:<6}{name:<14}{len(r):>8}")
                continue
            loss = -r[r < 0].sum()
            pf = r[r > 0].sum() / loss if loss else float("nan")
            margin = 1.96 * r.std(ddof=1) / np.sqrt(len(r))
            print(f"{frame:<6}{name:<14}{len(r):>8}{(r > 0).mean() * 100:>8.1f}{r.mean():>9.3f}{margin:>7.3f}{pf:>7.2f}")
        print(f"{frame} failed: {len(failed)} {failed[:8]}")


if __name__ == "__main__":
    main()
