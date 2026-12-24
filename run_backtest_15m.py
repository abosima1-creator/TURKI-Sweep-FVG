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
    trend_df = pd.DataFrame(
        {
            "trend_ok": (df_1h["close"] > ema50_1h).astype(float),
            "slope_ok": (ema50_1h > ema50_1h.shift(3)).astype(float),
            "ext_ok": (((df_1h["close"] - ema50_1h) / ema50_1h.replace(0, np.nan)).abs() < 0.04).astype(float),
        },
        index=df_1h.index,
    )

    d5 = df_5m.copy()
    d5["atr14"] = compute_atr(d5, 14)
    d5["fvg_5m"] = d5["low"] > d5["high"].shift(2)
    d5["fvg_mid"] = (d5["low"] + d5["high"].shift(2)) / 2.0
    d5["range_5m"] = d5["high"] - d5["low"]
    d5["mss_5m"] = d5["close"] > d5["high"].shift(1).rolling(3).max()

    aligned = pd.merge_asof(
        d5[["close"]].sort_index(),
        trend_df.sort_index(),
        left_index=True,
        right_index=True,
        direction="backward",
    )
    d5["trend_ok"] = aligned["trend_ok"].fillna(0.0) > 0.5
    d5["slope_ok"] = aligned["slope_ok"].fillna(0.0) > 0.5
    d5["ext_ok"] = aligned["ext_ok"].fillna(0.0) > 0.5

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

    # جني جزئي 50% عند 1R والباقي نحو RR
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


SCENARIOS = [
    {"name": "ema50_ttl2d_base",  "ttl": 2, "rr": 2.0, "horizon": 24, "partial": False, "slope": False, "ext": False, "mss": False, "no_ext_bar": False, "mid_entry": False},
    {"name": "slope_and_ext",     "ttl": 2, "rr": 2.0, "horizon": 24, "partial": False, "slope": True,  "ext": True,  "mss": False, "no_ext_bar": False, "mid_entry": False},
    {"name": "mss_confirm",       "ttl": 2, "rr": 2.0, "horizon": 24, "partial": False, "slope": True,  "ext": False, "mss": True,  "no_ext_bar": False, "mid_entry": False},
    {"name": "no_stretch_bar",    "ttl": 2, "rr": 2.0, "horizon": 24, "partial": False, "slope": True,  "ext": False, "mss": False, "no_ext_bar": True,  "mid_entry": False},
    {"name": "partial_1r_rr25",   "ttl": 2, "rr": 2.5, "horizon": 24, "partial": True,  "slope": True,  "ext": False, "mss": False, "no_ext_bar": False, "mid_entry": False},
    {"name": "time_stop_12_rr15", "ttl": 2, "rr": 1.5, "horizon": 12, "partial": False, "slope": True,  "ext": False, "mss": False, "no_ext_bar": False, "mid_entry": False},
]


def run_eval(market: str, symbols: list[str]) -> list[str]:
    packs = {s: p for s in symbols if (p := prepare_symbol(s)) is not None}
    lines = [f"\n================ {market} (v2 Lab | fetched={len(packs)}/{len(symbols)}) ================"]
    rows = []

    for cfg in SCENARIOS:
        per_sym = []
        ttl = pd.Timedelta(days=cfg["ttl"])
        for _, pack in packs.items():
            d5, zones = pack["d5"], pack["zones"]
            trades = []
            last_exit = -1
            for i in range(25, len(d5) - cfg["horizon"] - 1):
                if i <= last_exit:
                    continue
                row = d5.iloc[i]
                if not (bool(row["fvg_5m"]) and bool(row["trend_ok"])):
                    continue
                if cfg["slope"] and not bool(row["slope_ok"]):
                    continue
                if cfg["ext"] and not bool(row["ext_ok"]):
                    continue
                if cfg["mss"] and not bool(row["mss_5m"]):
                    continue
                atr = float(row["atr14"]) if pd.notna(row["atr14"]) else 0.0
                if atr <= 0:
                    continue
                if cfg["no_ext_bar"] and float(row["range_5m"]) > 2.5 * atr:
                    continue

                ts = d5.index[i]
                entry = float(row["fvg_mid"]) if (cfg["mid_entry"] and pd.notna(row["fvg_mid"])) else float(row["close"])
                if not any(z["ready_time"] <= ts <= (z["ready_time"] + ttl) and z["low"] <= entry <= z["high"] for z in zones):
                    continue

                sl = entry - 1.0 * atr
                risk = entry - sl
                if risk <= 0:
                    continue

                window = d5.iloc[i + 1 : i + 1 + cfg["horizon"]]
                net_r = sim_trade(window, entry, sl, risk, cfg["rr"], cfg["partial"], 0.05)
                trades.append(net_r)
                last_exit = i + cfg["horizon"]

            if trades:
                arr = np.array(trades, dtype=float)
                eq = np.cumsum(arr)
                dd = float(np.max(np.maximum.accumulate(eq) - eq))
                gw = float(arr[arr > 0].sum())
                gl = float(abs(arr[arr < 0].sum()))
                pf = (gw / gl) if gl > 0 else float("inf")
                per_sym.append({"trades": len(arr), "win": float((arr > 0).mean() * 100), "avg_r": float(arr.mean()), "pf": pf, "dd": dd})

        if not per_sym:
            rows.append((cfg["name"], 0, 0, 0.0, -999.0, 0.0, 0.0))
            continue
        tot = sum(x["trades"] for x in per_sym)
        w_avg = sum(x["trades"] * x["avg_r"] for x in per_sym) / tot
        w_win = sum(x["trades"] * x["win"] for x in per_sym) / tot
        pfs = [x["pf"] for x in per_sym if np.isfinite(x["pf"])]
        rows.append((cfg["name"], len(per_sym), tot, w_win, w_avg, float(np.mean(pfs)) if pfs else 0.0, max(x["dd"] for x in per_sym)))

    rows.sort(key=lambda r: r[4], reverse=True)
    lines.append(f"{'Scenario':<18} | {'Syms':>4} | {'Trades':>6} | {'Win%':>6} | {'AvgR':>7} | {'AvgPF':>6} | {'WorstDD':>7}")
    lines.append("-" * 74)
    for name, syms, trades, win, avg_r, pf, dd in rows:
        avg_s = "N/A" if avg_r == -999.0 else f"{avg_r:+7.3f}"
        lines.append(f"{name:<18} | {syms:>4} | {trades:>6} | {win:5.1f}% | {avg_s} | {pf:6.2f} | {dd:6.2f}R")
    return lines


if __name__ == "__main__":
    us = ["NVDA", "AAPL", "TSLA", "MSFT", "META", "AMZN", "GOOGL", "AMD", "PLTR", "SMCI", "AVGO", "CRWD"]
    sa = ["1120.SR", "2222.SR", "2010.SR", "1180.SR", "2381.SR", "3008.SR", "1211.SR", "4190.SR"]
    out = ["=== MTF v2 Strengthening Lab ==="]
    out.extend(run_eval("US", us))
    out.extend(run_eval("TASI", sa))
    text = "\n".join(out)
    print(text)
    with open("mtf_v2_summary.log", "w", encoding="utf-8") as f:
        f.write(text + "\n")
