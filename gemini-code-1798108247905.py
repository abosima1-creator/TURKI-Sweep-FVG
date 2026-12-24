import numpy as np
import pandas as pd


def add_sweep_and_fvg_features(df: pd.DataFrame, lookback: int = 20) -> pd.DataFrame:
    d = df.copy()
    prev_low = d["low"].shift(1).rolling(lookback).min()

    # مثال مبدئي: كسر قاع سابق ثم إغلاق صاعد داخله (Sweep) + فجوة سعرية صاعدة (FVG)
    d["sweep_bull"] = (d["low"] < prev_low) & (d["close"] > prev_low) & (d["close"] > d["open"])
    d["fvg_bull"] = d["low"] > d["high"].shift(2)

    tr = pd.concat(
        [
            d["high"] - d["low"],
            (d["high"] - d["close"].shift(1)).abs(),
            (d["low"] - d["close"].shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)
    d["atr14"] = tr.rolling(14).mean()
    return d


def run_backtest_15m(
    df: pd.DataFrame,
    horizon: int = 8,          # 8 شموع × 15 دقيقة = ساعتان
    sl_atr_mult: float = 1.0,
    rr: float = 2.0,
    slippage_r: float = 0.05,  # خصم عملي للانزلاق والعمولات بالـ R
) -> dict:
    d = add_sweep_and_fvg_features(df)
    trades = []

    for i in range(25, len(d) - horizon - 1):
        row = d.iloc[i]
        if not (row["sweep_bull"] and row["fvg_bull"]):
            continue

        entry = row["close"]
        atr = row["atr14"]
        if pd.isna(atr) or atr <= 0:
            continue

        sl = entry - sl_atr_mult * atr
        risk = entry - sl
        if risk <= 0:
            continue
        tp = entry + risk * rr

        window = d.iloc[i + 1 : i + 1 + horizon]
        exit_price = window.iloc[-1]["close"]
        outcome = "TIME"

        for _, bar in window.iterrows():
            if bar["low"] <= sl:
                exit_price = sl
                outcome = "SL"
                break
            if bar["high"] >= tp:
                exit_price = tp
                outcome = "TP"
                break

        net_r = ((exit_price - entry) / risk) - slippage_r
        trades.append(net_r)

    if not trades:
        return {"trades": 0, "win_rate": 0.0, "avg_r": 0.0, "pf": 0.0, "max_dd_r": 0.0}

    r_arr = np.array(trades, dtype=float)
    equity = np.cumsum(r_arr)
    peaks = np.maximum.accumulate(equity)
    max_dd_r = float(np.max(peaks - equity))

    gross_win = float(r_arr[r_arr > 0].sum())
    gross_loss = float(abs(r_arr[r_arr < 0].sum()))
    pf = (gross_win / gross_loss) if gross_loss > 0 else np.inf

    return {
        "trades": int(len(r_arr)),
        "win_rate": float((r_arr > 0).mean() * 100),
        "avg_r": float(r_arr.mean()),
        "pf": float(pf),
        "max_dd_r": max_dd_r,
    }