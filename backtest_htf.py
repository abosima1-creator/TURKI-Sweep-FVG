"""منطقة يومية + دخول على الساعة، على سنتين.
python backtest_htf.py          -> فترة التطوير (النصف الأول) فقط
python backtest_htf.py --final  -> فترة الحكم (النصف الثاني). شغّلها مرة واحدة بعد تثبيت الإعدادات.
"""
import json
import sys

import numpy as np
import pandas as pd

import strategy as st
from markets import MARKETS
from run_backtest_15m import summarize
from scanner import load_watchlist


def build(h1, d1, cfg):
    d = h1.copy()
    closed = d.index + pd.Timedelta(hours=1)
    ema = d1["close"].ewm(span=50, adjust=False).mean()
    daily = pd.DataFrame({"trend": (d1["close"] > ema).astype(float), "atr": st.atr(d1)})
    daily.index = d1.index + pd.Timedelta(days=1)  # اليومية تُعرف بعد إغلاق يومها
    a = daily.reindex(closed, method="ffill")
    d["trend"], d["atr_d"] = a["trend"].values, a["atr"].values

    prev_low = d1["low"].shift(1).rolling(20).min()
    sweep = (d1["low"] < prev_low) & (d1["close"] > prev_low) & (d1["close"] > d1["open"])
    gap_low = d1["high"].shift(2)
    fvg = d1["low"] > gap_low
    in_zone = np.zeros(len(d), dtype=bool)
    ttl = pd.Timedelta(days=cfg["ttl_days"])
    for i, ts in enumerate(d1.index):
        ready = ts + pd.Timedelta(days=1)
        zones = []
        if sweep.iloc[i]:
            zones.append((d1["low"].iloc[i], max(d1["open"].iloc[i], d1["close"].iloc[i])))
        if fvg.iloc[i]:
            zones.append((gap_low.iloc[i], d1["low"].iloc[i]))
        for lo, hi in zones:
            in_zone |= np.asarray((closed >= ready) & (closed <= ready + ttl) & (d["close"] >= lo) & (d["close"] <= hi))

    avg = d["volume"].replace(0, np.nan).rolling(20, min_periods=10).mean().shift(1)
    d["stop"] = d["close"] - cfg["stop_atr_daily"] * d["atr_d"]
    d["target"] = d["close"] + cfg["rr"] * (d["close"] - d["stop"])
    d["entry"] = (
        in_zone & (d["trend"] == 1) & (d["stop"] > 0)
        & (d["low"] > d["high"].shift(2))
        & (d["close"] > d["high"].shift(1).rolling(8).max())
        & (d["volume"] / avg >= cfg["min_rvol"])
    )
    return d


def main():
    final = "--final" in sys.argv
    sa, us = load_watchlist()
    report = {"period": "final" if final else "development", "markets": {}}
    for market, symbols in (("SA", sa), ("US", us)):
        cfg = MARKETS[market]
        st.MAX_HOLD = cfg["max_hold_bars"]
        rs, failed = [], []
        # تاريخ فاصل ثابت لكل أسهم السوق
        split = (pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=365)).normalize()
        for t in symbols:
            try:
                h1 = st.fetch(t, "730d", "1h", 60)
                d1 = st.fetch(t, "5y", "1d", 1440)
                if len(h1) < 500 or len(d1) < 80:
                    failed.append(t)
                    continue
                d = build(h1, d1, cfg)
                # صفقات التطوير تُحسب من بيانات ما قبل الفاصل فقط
                d = d[d.index >= split] if final else d[d.index < split]
                i = 0
                while i < len(d) - 1:
                    if not d["entry"].iloc[i]:
                        i += 1
                        continue
                    row, future = d.iloc[i], d.iloc[i + 1:]
                    out = st.simulate_exit(future, row["close"], row["stop"], row["target"], market)
                    if out is None:
                        break
                    rs.append(float(out[0]))
                    hit = ((future["low"] <= row["stop"]) | (future["high"] >= row["target"])).values[:st.MAX_HOLD]
                    i += (int(hit.argmax()) + 1 if hit.any() else st.MAX_HOLD) + 1
            except Exception as e:
                failed.append(f"{t}: {e}")
        report["markets"][market] = {**summarize(rs), "failed": failed}

    name = f"backtest_htf_{report['period']}.json"
    with open(name, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
