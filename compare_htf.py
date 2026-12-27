"""يضيف شروط الدخول واحداً واحداً على سنة التطوير فقط. التشغيل: python compare_htf.py"""
import numpy as np
import pandas as pd

import strategy as st
from markets import MARKETS
from backtest_htf import build
from scanner import load_watchlist

STEPS = ["1_trend", "2_+zone", "3_+fvg", "4_+bos", "5_+rvol"]


def conditions(d, d1, cfg):
    closed = d.index + pd.Timedelta(hours=1)
    prev_low = d1["low"].shift(1).rolling(20).min()
    sweep = (d1["low"] < prev_low) & (d1["close"] > prev_low) & (d1["close"] > d1["open"])
    gap_low = d1["high"].shift(2)
    fvg = d1["low"] > gap_low
    zone = np.zeros(len(d), dtype=bool)
    for i, ts in enumerate(d1.index):
        ready = ts + pd.Timedelta(days=1)
        boxes = []
        if sweep.iloc[i]:
            boxes.append((d1["low"].iloc[i], max(d1["open"].iloc[i], d1["close"].iloc[i])))
        if fvg.iloc[i]:
            boxes.append((gap_low.iloc[i], d1["low"].iloc[i]))
        for lo, hi in boxes:
            zone |= np.asarray((closed >= ready) & (closed <= ready + pd.Timedelta(days=cfg["ttl_days"]))
                               & (d["close"] >= lo) & (d["close"] <= hi))
    avg = d["volume"].replace(0, np.nan).rolling(20, min_periods=10).mean().shift(1)
    masks = [
        (d["trend"] == 1) & (d["stop"] > 0),
        pd.Series(zone, index=d.index),
        d["low"] > d["high"].shift(2),
        d["close"] > d["high"].shift(1).rolling(8).max(),
        d["volume"] / avg >= cfg["min_rvol"],
    ]
    out, acc = {}, masks[0]
    for name, m in zip(STEPS, masks):
        acc = acc & m
        out[name] = acc
    return out


def trades(d, entry, market):
    entry, rs, i = entry.values, [], 0
    while i < len(d) - 1:
        if not entry[i]:
            i += 1
            continue
        row, future = d.iloc[i], d.iloc[i + 1:]
        out = st.simulate_exit(future, row["close"], row["stop"], row["target"], market)
        if out is None:
            break
        rs.append(float(out[0]))
        hit = ((future["low"] <= row["stop"]) | (future["high"] >= row["target"])).values[:st.MAX_HOLD]
        i += (int(hit.argmax()) + 1 if hit.any() else st.MAX_HOLD) + 1
    return rs


def main():
    sa, us = load_watchlist()
    split = (pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=365)).normalize()
    for market, symbols in (("SA", sa), ("US", us)):
        cfg = MARKETS[market]
        st.MAX_HOLD = cfg["max_hold_bars"]
        results, failed = {s: [] for s in STEPS}, []
        for t in symbols:
            try:
                h1 = st.fetch(t, "730d", "1h", 60)
                d1 = st.fetch(t, "5y", "1d", 1440)
                if len(h1) < 500 or len(d1) < 80:
                    failed.append(t)
                    continue
                d = build(h1, d1, cfg)
                conds = conditions(d, d1, cfg)
                dev = d.index < split  # السنة الأحدث لا تُلمس
                for name in STEPS:
                    results[name] += trades(d[dev], conds[name][dev], market)
            except Exception as e:
                failed.append(f"{t}: {e}")
        print(f"\n=== {market} (development) ===")
        print(f"{'step':<10}{'trades':>8}{'win%':>8}{'avg_r':>9}{'+/-':>7}{'PF':>7}")
        for name in STEPS:
            r = np.array(results[name])
            if len(r) < 2:
                print(f"{name:<10}{len(r):>8}")
                continue
            loss = -r[r < 0].sum()
            pf = r[r > 0].sum() / loss if loss else float("nan")
            margin = 1.96 * r.std(ddof=1) / np.sqrt(len(r))  # هامش تقريبي
            print(f"{name:<10}{len(r):>8}{(r > 0).mean() * 100:>8.1f}{r.mean():>9.3f}{margin:>7.3f}{pf:>7.2f}")
        print("failed:", failed)


if __name__ == "__main__":
    main()
