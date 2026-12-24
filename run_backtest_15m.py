import numpy as np
import pandas as pd
import yfinance as yf


def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta.clip(upper=0.0))
    avg_gain = gain.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.where(avg_loss != 0.0, 100.0)
    rsi = rsi.where(~((avg_gain == 0.0) & (avg_loss == 0.0)), 50.0)
    return rsi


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


def build_4h_demand_zones(df_1h: pd.DataFrame, lookback: int = 20) -> list[dict]:
    """
    تحويل بيانات الساعة إلى 4 ساعات ورصد مناطق الطلب (Sweep أو FVG)
    بدون انحياز مستقبلي (الاعتماد على الشموع المغلقة فقط).
    """
    df_4h = (
        df_1h.resample("4h")
        .agg({
            "open": "first",
            "high": "max",
            "low": "min",
            "close": "last",
            "volume": "sum",
        })
        .dropna()
    )

    prev_low = df_4h["low"].shift(1).rolling(lookback).min()
    sweep_4h = (
        (df_4h["low"] < prev_low)
        & (df_4h["close"] > prev_low)
        & (df_4h["close"] > df_4h["open"])
    )
    fvg_4h = df_4h["low"] > df_4h["high"].shift(2)

    zones = []
    for i in range(lookback + 2, len(df_4h)):
        if bool(sweep_4h.iloc[i]) or bool(fvg_4h.iloc[i]):
            ready_time = df_4h.index[i] + pd.Timedelta(hours=4)
            zone_low = float(df_4h["low"].iloc[i])
            zone_high = float(max(df_4h["open"].iloc[i], df_4h["close"].iloc[i]))
            zones.append({
                "ready_time": ready_time,
                "expire_time": ready_time + pd.Timedelta(days=5),
                "low": zone_low,
                "high": zone_high,
            })
    return zones


def prepare_symbol_data(symbol: str) -> tuple[pd.DataFrame, list[dict]] | None:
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

    zones = build_4h_demand_zones(df_1h)
    if not zones:
        return None

    d5 = df_5m.copy()
    d5["atr14"] = compute_atr(d5, 14)
    d5["rsi14"] = compute_rsi(d5["close"], 14)
    d5["fvg_5m"] = d5["low"] > d5["high"].shift(2)
    return d5, zones


def run_fvg_backtest(
    d5: pd.DataFrame,
    zones: list[dict],
    use_rsi50: bool = False,
    rr: float = 2.0,
    horizon: int = 24,
    sl_atr_mult: float = 1.0,
    slippage_r: float = 0.05,
) -> dict:
    trades = []
    last_exit_idx = -1

    for i in range(25, len(d5) - horizon - 1):
        if i <= last_exit_idx:
            continue

        row = d5.iloc[i]
        if not bool(row["fvg_5m"]):
            continue

        ts = d5.index[i]
        close_price = float(row["close"])

        in_zone = any(
            z["ready_time"] <= ts <= z["expire_time"] and z["low"] <= close_price <= z["high"]
            for z in zones
        )
        if not in_zone:
            continue

        if use_rsi50:
            rsi_val = row["rsi14"]
            if pd.isna(rsi_val) or float(rsi_val) <= 50.0:
                continue

        atr = float(row["atr14"]) if pd.notna(row["atr14"]) else 0.0
        if atr <= 0:
            continue

        entry = close_price
        sl = entry - sl_atr_mult * atr
        risk = entry - sl
        if risk <= 0:
            continue
        tp = entry + risk * rr

        window = d5.iloc[i + 1 : i + 1 + horizon]
        exit_price = float(window.iloc[-1]["close"])
        exit_offset = horizon

        for step, (_, bar) in enumerate(window.iterrows(), start=1):
            if float(bar["low"]) <= sl:
                exit_price = sl
                exit_offset = step
                break
            if float(bar["high"]) >= tp:
                exit_price = tp
                exit_offset = step
                break

        net_r = ((exit_price - entry) / risk) - slippage_r
        trades.append(net_r)
        last_exit_idx = i + exit_offset

    if not trades:
        return {"trades": 0, "win_rate": 0.0, "avg_r": 0.0, "pf": 0.0, "max_dd_r": 0.0}

    r_arr = np.array(trades, dtype=float)
    equity = np.cumsum(r_arr)
    peaks = np.maximum.accumulate(equity)
    max_dd_r = float(np.max(peaks - equity))

    gross_win = float(r_arr[r_arr > 0].sum())
    gross_loss = float(abs(r_arr[r_arr < 0].sum()))
    pf = (gross_win / gross_loss) if gross_loss > 0 else float("inf")

    return {
        "trades": int(len(r_arr)),
        "win_rate": float((r_arr > 0).mean() * 100),
        "avg_r": float(r_arr.mean()),
        "pf": float(pf),
        "max_dd_r": max_dd_r,
    }


def evaluate_market(market_name: str, symbols: list[str], configs: list[tuple[bool, float, str]]) -> list[str]:
    lines = [f"\n================ {market_name} (4H Zones + fvg_5m) ================"]
    cache = {}
    for sym in symbols:
        prepared = prepare_symbol_data(sym)
        if prepared is not None:
            cache[sym] = prepared

    lines.append(f"Fetched symbols with active 4H zones: {len(cache)}/{len(symbols)}")
    summary = []

    for use_rsi, rr, label in configs:
        per_sym = []
        for sym, (d5, zones) in cache.items():
            res = run_fvg_backtest(d5, zones, use_rsi50=use_rsi, rr=rr)
            if res["trades"] > 0:
                per_sym.append(res)

        if not per_sym:
            summary.append((label, 0, 0, 0.0, 0.0, 0.0))
            continue

        total_trades = sum(x["trades"] for x in per_sym)
        weighted_avg_r = sum(x["trades"] * x["avg_r"] for x in per_sym) / total_trades
        weighted_win = sum(x["trades"] * x["win_rate"] for x in per_sym) / total_trades
        worst_dd = max(x["max_dd_r"] for x in per_sym)
        summary.append((label, len(per_sym), total_trades, weighted_win, weighted_avg_r, worst_dd))

    lines.append(f"{'Mode':<26} | {'Syms':>4} | {'Trades':>6} | {'Win%':>6} | {'AvgR':>7} | {'WorstDD':>7}")
    lines.append("-" * 68)
    for label, syms, trades, win, avg_r, dd in summary:
        lines.append(f"{label:<26} | {syms:>4} | {trades:>6} | {win:5.1f}% | {avg_r:+7.3f} | {dd:6.2f}R")
    return lines


if __name__ == "__main__":
    us_symbols = ["NVDA", "AAPL", "TSLA", "MSFT", "META", "AMZN", "GOOGL", "AMD", "PLTR", "SMCI", "AVGO", "CRWD"]
    sa_symbols = ["1120.SR", "2222.SR", "2010.SR", "1180.SR", "2381.SR", "3008.SR", "1211.SR", "4190.SR"]

    configs = [
        (False, 2.0, "fvg_5m (no RSI, RR=2.0)"),
        (True,  2.0, "fvg_5m (RSI>50, RR=2.0)"),
        (True,  1.5, "fvg_5m (RSI>50, RR=1.5)"),
    ]

    output_lines = ["=== MTF Backtest (4H Demand Zones + fvg_5m) ==="]
    output_lines.extend(evaluate_market("US", us_symbols, configs))
    output_lines.extend(evaluate_market("TASI", sa_symbols, configs))

    output = "\n".join(output_lines)
    print(output)
    with open("mtf_backtest_summary.log", "w", encoding="utf-8") as f:
        f.write(output + "\n")
