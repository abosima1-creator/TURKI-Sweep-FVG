import numpy as np
import pandas as pd
import yfinance as yf


def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - df["close"].shift(1)).abs(),
            (df["low"] - df["close"].shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(period).mean()


def build_4h_zones(df_1h: pd.DataFrame, lookback: int = 20) -> list[dict]:
    df_4h = (
        df_1h.resample("4h")
        .agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
        .dropna()
    )
    prev_low = df_4h["low"].shift(1).rolling(lookback).min()
    sweep_4h = (df_4h["low"] < prev_low) & (df_4h["close"] > prev_low) & (df_4h["close"] > df_4h["open"])
    fvg_4h = df_4h["low"] > df_4h["high"].shift(2)

    zones = []
    for i in range(lookback + 2, len(df_4h)):
        if bool(sweep_4h.iloc[i]) or bool(fvg_4h.iloc[i]):
            ready_time = df_4h.index[i] + pd.Timedelta(hours=4)
            zones.append({
                "ready_time": ready_time,
                "low": float(df_4h["low"].iloc[i]),
                "high": float(max(df_4h["open"].iloc[i], df_4h["close"].iloc[i])),
            })
    return zones


def prepare_symbol(symbol: str) -> dict | None:
    try:
        df_1h = yf.download(symbol, period="60d", interval="1h", progress=False, auto_adjust=True, threads=False)
        df_5m = yf.download(symbol, period="60d", interval="5m", progress=False, auto_adjust=True, threads=False)
    except Exception:
        return None

    if df_1h is None or df_1h.empty or df_5m is None or df_5m.empty:
        return None

    for d in (df_1h, df_5m):
        if isinstance(d.columns, pd.MultiIndex):
            d.columns = d.columns.get_level_values(0)
        d.columns = [str(c).lower() for c in d.columns]

    df_1h = df_1h.sort_index()
    df_5m = df_5m.sort_index()

    ema50_1h = df_1h["close"].ewm(span=50, adjust=False).mean()
    trend_df = pd.DataFrame({"trend_ok": (df_1h["close"] > ema50_1h).astype(float)}, index=df_1h.index)

    d5 = df_5m.copy()
    d5["atr14"] = compute_atr(d5, 14)
    d5["fvg_5m"] = d5["low"] > d5["high"].shift(2)

    aligned = pd.merge_asof(
        d5[["close"]].sort_index(),
        trend_df.sort_index(),
        left_index=True,
        right_index=True,
        direction="backward",
    )
    d5["trend_ok"] = aligned["trend_ok"].fillna(0.0) > 0.5
    return {"d5": d5, "zones": build_4h_zones(df_1h)}


def sim_trade(window: pd.DataFrame, entry: float, sl: float, risk: float, rr: float, partial_1r: bool, slip: float) -> float:
    tp = entry + risk * rr
    tp1 = entry + risk * 1.0
    exit_price = float(window.iloc[-1]["close"])

    if not partial_1r:
        for _, bar in window.iterrows():
            if float(bar["low"]) <= sl:
                exit_price = sl
                break
            if float(bar["high"]) >= tp:
                exit_price = tp
                break
        return ((exit_price - entry) / risk) - slip

    hit_tp1 = False
    r_parts = []
    for _, bar in window.iterrows():
        low = float(bar["low"])
        high = float(bar["high"])
        if not hit_tp1:
            if low <= sl:
                return -1.0 - slip
            if high >= tp1:
                hit_tp1 = True
                r_parts.append(0.5 * 1.0)
        else:
            if low <= entry:
                r_parts.append(0.5 * 0.0)
                return float(sum(r_parts)) - slip
            if high >= tp:
                r_parts.append(0.5 * rr)
                return float(sum(r_parts)) - slip

    if hit_tp1:
        r_parts.append(0.5 * ((exit_price - entry) / risk))
        return float(sum(r_parts)) - slip
    return ((exit_price - entry) / risk) - slip


def run_split(pack: dict, rr: float, partial_1r: bool, start_ts: pd.Timestamp | None, end_ts: pd.Timestamp | None, horizon: int = 24) -> dict:
    d5, zones = pack["d5"], pack["zones"]
    ttl = pd.Timedelta(days=2)
    trades = []
    last_exit = -1

    for i in range(25, len(d5) - horizon - 1):
        if i <= last_exit:
            continue
        ts = d5.index[i]
        if start_ts is not None and ts < start_ts:
            continue
        if end_ts is not None and ts >= end_ts:
            continue

        row = d5.iloc[i]
        if not (bool(row["fvg_5m"]) and bool(row["trend_ok"])):
            continue

        entry = float(row["close"])
        if not any(z["ready_time"] <= ts <= (z["ready_time"] + ttl) and z["low"] <= entry <= z["high"] for z in zones):
            continue

        atr = float(row["atr14"]) if pd.notna(row["atr14"]) else 0.0
        if atr <= 0:
            continue
        sl = entry - 1.0 * atr
        risk = entry - sl
        if risk <= 0:
            continue

        window = d5.iloc[i + 1 : i + 1 + horizon]
        trades.append(sim_trade(window, entry, sl, risk, rr, partial_1r, 0.05))
        last_exit = i + horizon

    if not trades:
        return {"trades": 0, "win": 0.0, "avg_r": 0.0}
    arr = np.array(trades, dtype=float)
    return {"trades": int(len(arr)), "win": float((arr > 0).mean() * 100), "avg_r": float(arr.mean())}


def eval_market(market: str, symbols: list[str]) -> list[str]:
    packs = {s: p for s in symbols if (p := prepare_symbol(s)) is not None}
    lines = [f"\n================ {market} (Walk-Forward | fetched={len(packs)}/{len(symbols)}) ================"]
    candidates = [
        ("ema50_ttl2d_base", 2.0, False),
        ("partial_1r_rr20",  2.0, True),
    ]

    for name, rr, partial in candidates:
        splits = []
        for label, is_oos in [("FULL", None), ("IS_40d", "is"), ("OOS_20d", "oos")]:
            per_sym = []
            for _, pack in packs.items():
                idx = pack["d5"].index
                cutoff = idx.min() + (idx.max() - idx.min()) * (40.0 / 60.0)
                start_ts = cutoff if is_oos == "oos" else None
                end_ts = cutoff if is_oos == "is" else None
                res = run_split(pack, rr=rr, partial_1r=partial, start_ts=start_ts, end_ts=end_ts)
                if res["trades"] > 0:
                    per_sym.append(res)
            if not per_sym:
                splits.append(f"{label}:0(N/A)")
            else:
                tot = sum(x["trades"] for x in per_sym)
                w_win = sum(x["trades"] * x["win"] for x in per_sym) / tot
                w_avg = sum(x["trades"] * x["avg_r"] for x in per_sym) / tot
                splits.append(f"{label}:{tot}t/{w_win:.1f}%/{w_avg:+.3f}R")
        lines.append(f"  {name:<18} | " + " | ".join(splits))
    return lines


if __name__ == "__main__":
    us = ["NVDA", "AAPL", "TSLA", "MSFT", "META", "AMZN", "GOOGL", "AMD", "PLTR", "SMCI", "AVGO", "CRWD"]
    sa = ["1120.SR", "2222.SR", "2010.SR", "1180.SR", "2381.SR", "3008.SR", "1211.SR", "4190.SR"]
    out = ["=== MTF Walk-Forward Check ==="]
    out.extend(eval_market("US", us))
    out.extend(eval_market("TASI", sa))
    text = "\n".join(out)
    print(text)
    with open("walk_forward_summary.log", "w", encoding="utf-8") as f:
        f.write(text + "\n")
