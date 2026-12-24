import numpy as np
import pandas as pd
import yfinance as yf

HTF_CONFIGS = [
    ("30m", "30m", 30),
    ("1h",  "1h",  60),
    ("4h",  "4h",  240),
    ("1d",  "1d",  1440),
]


def normalize_ohlc(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = out.columns.get_level_values(0)
    out.columns = [str(c).lower() for c in out.columns]
    return out.dropna(subset=["open", "high", "low", "close"]).sort_index()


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


def build_zones(df_1h: pd.DataFrame, htf: str, offset_minutes: int, lookback: int = 20) -> list[dict]:
    if htf == "1h":
        src = df_1h.copy()
    elif htf == "4h":
        src = (
            df_1h.resample("4h")
            .agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
            .dropna()
        )
    elif htf == "1d":
        src = (
            df_1h.resample("1D")
            .agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
            .dropna()
        )
    else:
        raw = yf.download(src_sym, period="60d", interval="30m", progress=False, auto_adjust=True, threads=False)
        if raw is None or raw.empty:
            return []
        src = normalize_ohlc(raw)

    if len(src) < lookback + 3:
        return []

    prev_low = src["low"].shift(1).rolling(lookback).min()
    sweep = (src["low"] < prev_low) & (src["close"] > prev_low) & (src["close"] > src["open"])
    fvg = src["low"] > src["high"].shift(2)

    zones = []
    ready_delta = pd.Timedelta(minutes=offset_minutes)
    for i in range(lookback + 2, len(src)):
        if bool(sweep.iloc[i]) or bool(fvg.iloc[i]):
            zones.append({
                "ready_time": src.index[i] + ready_delta,
                "low": float(src["low"].iloc[i]),
                "high": float(max(src["open"].iloc[i], src["close"].iloc[i])),
            })
    return zones


def sim_trade(window: pd.DataFrame, entry: float, sl: float, risk: float, rr: float = 2.0, slip: float = 0.05) -> float:
    tp = entry + risk * rr
    exit_price = float(window.iloc[-1]["close"])
    for _, bar in window.iterrows():
        if float(bar["low"]) <= sl:
            exit_price = sl
            break
        if float(bar["high"]) >= tp:
            exit_price = tp
            break
    return ((exit_price - entry) / risk) - slip


def prepare_symbol(symbol: str) -> dict | None:
    global src_sym
    src_sym = symbol
    try:
        df_1h = yf.download(symbol, period="60d", interval="1h", progress=False, auto_adjust=True, threads=False)
        df_5m = yf.download(symbol, period="60d", interval="5m", progress=False, auto_adjust=True, threads=False)
    except Exception:
        return None

    if df_1h is None or df_1h.empty or df_5m is None or df_5m.empty:
        return None

    h1 = normalize_ohlc(df_1h)
    m5 = normalize_ohlc(df_5m)
    if len(h1) < 55 or len(m5) < 40:
        return None

    ema50_1h = h1["close"].ewm(span=50, adjust=False).mean()
    trend_df = pd.DataFrame({"trend_ok": (h1["close"] > ema50_1h).astype(float)}, index=h1.index)

    m5["atr14"] = compute_atr(m5, 14)
    m5["fvg_5m"] = m5["low"] > m5["high"].shift(2)

    aligned = pd.merge_asof(
        m5[["close"]].sort_index(),
        trend_df.sort_index(),
        left_index=True,
        right_index=True,
        direction="backward",
    )
    m5["trend_ok"] = aligned["trend_ok"].fillna(0.0) > 0.5

    zones_by_htf = {}
    for label, htf, offset_min in HTF_CONFIGS:
        zones_by_htf[label] = build_zones(h1, htf, offset_min)

    return {"m5": m5, "zones_by_htf": zones_by_htf}


def run_market(market: str, symbols: list[str], ttl_hours: int = 48, horizon: int = 24) -> list[str]:
    packs = {s: p for s in symbols if (p := prepare_symbol(s)) is not None}
    lines = [f"\n================ {market} (HTF Matrix | fetched={len(packs)}/{len(symbols)}) ================"]
    ttl = pd.Timedelta(hours=ttl_hours)
    summary = []

    for label, _, _ in HTF_CONFIGS:
        per_sym = []
        for _, pack in packs.items():
            m5 = pack["m5"]
            zones = pack["zones_by_htf"].get(label, [])
            if not zones:
                continue

            trades = []
            last_exit = -1
            for i in range(25, len(m5) - horizon - 1):
                if i <= last_exit:
                    continue
                row = m5.iloc[i]
                if not (bool(row["fvg_5m"]) and bool(row["trend_ok"])):
                    continue
                atr = float(row["atr14"]) if pd.notna(row["atr14"]) else 0.0
                if atr <= 0:
                    continue

                ts = m5.index[i]
                entry = float(row["close"])
                if not any(z["ready_time"] <= ts <= (z["ready_time"] + ttl) and z["low"] <= entry <= z["high"] for z in zones):
                    continue

                sl = entry - 1.0 * atr
                risk = entry - sl
                if risk <= 0:
                    continue

                window = m5.iloc[i + 1 : i + 1 + horizon]
                trades.append(sim_trade(window, entry, sl, risk, rr=2.0, slip=0.05))
                last_exit = i + horizon

            if trades:
                arr = np.array(trades, dtype=float)
                eq = np.cumsum(arr)
                dd = float(np.max(np.maximum.accumulate(eq) - eq))
                gw = float(arr[arr > 0].sum())
                gl = float(abs(arr[arr < 0].sum()))
                pf = (gw / gl) if gl > 0 else float("inf")
                per_sym.append({
                    "trades": len(arr),
                    "win": float((arr > 0).mean() * 100),
                    "avg_r": float(arr.mean()),
                    "pf": pf,
                    "dd": dd,
                })

        if not per_sym:
            summary.append((label, 0, 0, 0.0, -999.0, 0.0, 0.0))
            continue

        tot = sum(x["trades"] for x in per_sym)
        w_win = sum(x["trades"] * x["win"] for x in per_sym) / tot
        w_avg = sum(x["trades"] * x["avg_r"] for x in per_sym) / tot
        pfs = [x["pf"] for x in per_sym if np.isfinite(x["pf"])]
        summary.append((
            label,
            len(per_sym),
            tot,
            w_win,
            w_avg,
            float(np.mean(pfs)) if pfs else 0.0,
            max(x["dd"] for x in per_sym),
        ))

    summary.sort(key=lambda r: r[4], reverse=True)
    lines.append(f"{'HTF':<6} | {'Syms':>4} | {'Trades':>6} | {'Win%':>6} | {'AvgR':>7} | {'AvgPF':>6} | {'WorstDD':>7}")
    lines.append("-" * 62)
    for htf, syms, trades, win, avg_r, pf, dd in summary:
        avg_s = "N/A" if avg_r == -999.0 else f"{avg_r:+7.3f}"
        lines.append(f"{htf:<6} | {syms:>4} | {trades:>6} | {win:5.1f}% | {avg_s} | {pf:6.2f} | {dd:6.2f}R")
    return lines


if __name__ == "__main__":
    us = ["NVDA", "AAPL", "TSLA", "MSFT", "META", "AMZN", "GOOGL", "AMD", "PLTR", "SMCI", "AVGO", "CRWD"]
    sa = ["1120.SR", "2222.SR", "2010.SR", "1180.SR", "2381.SR", "3008.SR", "1211.SR", "4190.SR"]
    out = ["=== HTF Matrix Backtest (30m vs 1h vs 4h vs 1d) ==="]
    out.extend(run_market("US", us))
    out.extend(run_market("TASI", sa))
    text = "\n".join(out)
    print(text)
    with open("htf_matrix_summary.log", "w", encoding="utf-8") as f:
        f.write(text + "\n")
