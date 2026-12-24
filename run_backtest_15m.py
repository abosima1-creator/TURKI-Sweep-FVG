from pathlib import Path
import numpy as np
import pandas as pd
import yfinance as yf


SCENARIOS = [
    {"name": "baseline",     "horizon": 8,  "sl_atr_mult": 1.0, "rr": 2.0, "fvg_window": 3, "min_rvol": None, "ema_span": None},
    {"name": "rr_1_5_sl_1_2", "horizon": 8,  "sl_atr_mult": 1.2, "rr": 1.5, "fvg_window": 3, "min_rvol": None, "ema_span": None},
    {"name": "horizon_12",   "horizon": 12, "sl_atr_mult": 1.0, "rr": 2.0, "fvg_window": 3, "min_rvol": None, "ema_span": None},
    {"name": "fvg_strict",   "horizon": 8,  "sl_atr_mult": 1.0, "rr": 2.0, "fvg_window": 1, "min_rvol": None, "ema_span": None},
    {"name": "rvol_1_2",     "horizon": 8,  "sl_atr_mult": 1.0, "rr": 2.0, "fvg_window": 3, "min_rvol": 1.2,  "ema_span": None},
    {"name": "ema50_trend",  "horizon": 8,  "sl_atr_mult": 1.0, "rr": 2.0, "fvg_window": 3, "min_rvol": None, "ema_span": 50},
]


def prepare_features(df: pd.DataFrame, lookback: int = 20) -> pd.DataFrame:
    d = df.copy()
    d.columns = [str(c).lower() for c in d.columns]
    prev_low = d["low"].shift(1).rolling(lookback).min()

    d["sweep_bull"] = (
        (d["low"] < prev_low)
        & (d["close"] > prev_low)
        & (d["close"] > d["open"])
    )
    d["fvg_now"] = d["low"] > d["high"].shift(2)

    tr = pd.concat(
        [
            d["high"] - d["low"],
            (d["high"] - d["close"].shift(1)).abs(),
            (d["low"] - d["close"].shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)
    d["atr14"] = tr.rolling(14).mean()

    vol_sma20 = d["volume"].rolling(20).mean()
    d["rvol"] = d["volume"] / vol_sma20.replace(0, np.nan)
    d["ema50"] = d["close"].ewm(span=50, adjust=False).mean()
    return d


def run_scenario_on_df(d: pd.DataFrame, cfg: dict, slippage_r: float = 0.05) -> dict:
    horizon = cfg["horizon"]
    sl_atr_mult = cfg["sl_atr_mult"]
    rr = cfg["rr"]
    fvg_window = cfg["fvg_window"]
    min_rvol = cfg["min_rvol"]
    ema_span = cfg["ema_span"]

    fvg_ok = d["fvg_now"].rolling(fvg_window + 1, min_periods=1).max().astype(bool)
    start_idx = max(25, ema_span or 0)
    trades = []

    for i in range(start_idx, len(d) - horizon - 1):
        row = d.iloc[i]
        if not (bool(row["sweep_bull"]) and bool(fvg_ok.iloc[i])):
            continue

        if min_rvol is not None:
            rvol_val = row["rvol"]
            if pd.isna(rvol_val) or float(rvol_val) < min_rvol:
                continue

        if ema_span is not None:
            ema_val = row["ema50"]
            if pd.isna(ema_val) or float(row["close"]) <= float(ema_val):
                continue

        entry = float(row["close"])
        atr = float(row["atr14"]) if pd.notna(row["atr14"]) else 0.0
        if atr <= 0:
            continue

        sl = entry - sl_atr_mult * atr
        risk = entry - sl
        if risk <= 0:
            continue
        tp = entry + risk * rr

        window = d.iloc[i + 1 : i + 1 + horizon]
        exit_price = float(window.iloc[-1]["close"])

        for _, bar in window.iterrows():
            if float(bar["low"]) <= sl:
                exit_price = sl
                break
            if float(bar["high"]) >= tp:
                exit_price = tp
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
    pf = (gross_win / gross_loss) if gross_loss > 0 else float("inf")

    return {
        "trades": int(len(r_arr)),
        "win_rate": float((r_arr > 0).mean() * 100),
        "avg_r": float(r_arr.mean()),
        "pf": float(pf),
        "max_dd_r": max_dd_r,
    }


def load_symbols() -> tuple[list[str], list[str]]:
    default_us = ["AAPL", "NVDA", "TSLA", "MSFT", "GOOGL", "AMD", "META", "AMZN"]
    default_sa = ["1120.SR", "2222.SR", "2010.SR", "1180.SR", "2381.SR", "3008.SR"]

    path = Path("watchlist.txt")
    if not path.exists():
        return default_us, default_sa

    us, sa = [], []
    for line in path.read_text(encoding="utf-8").splitlines():
        sym = line.strip().upper()
        if not sym or sym.startswith("#"):
            continue
        if sym.endswith(".SR"):
            sa.append(sym)
        elif sym.isdigit() and len(sym) == 4:
            sa.append(f"{sym}.SR")
        else:
            us.append(sym)

    return (us or default_us), (sa or default_sa)


def fetch_market_data(symbols: list[str]) -> dict[str, pd.DataFrame]:
    data = {}
    for sym in symbols:
        try:
            df = yf.download(
                sym,
                period="60d",
                interval="15m",
                progress=False,
                auto_adjust=True,
                threads=False,
            )
            if df is None or df.empty or len(df) < 60:
                continue
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            data[sym] = prepare_features(df)
        except Exception as exc:
            print(f"  {sym:<10} | fetch skipped ({exc})")
    return data


def evaluate_all_scenarios(market_name: str, data: dict[str, pd.DataFrame]) -> None:
    print(f"\n================ {market_name} (15m, fetched={len(data)}) ================")
    summary = []

    for cfg in SCENARIOS:
        per_sym = []
        for _, feat_df in data.items():
            res = run_scenario_on_df(feat_df, cfg)
            if res["trades"] > 0:
                per_sym.append(res)

        if not per_sym:
            summary.append((cfg["name"], 0, 0, 0.0, -999.0, 0.0))
            continue

        total_trades = sum(x["trades"] for x in per_sym)
        weighted_avg_r = sum(x["trades"] * x["avg_r"] for x in per_sym) / total_trades
        weighted_win = sum(x["trades"] * x["win_rate"] for x in per_sym) / total_trades
        worst_dd = max(x["max_dd_r"] for x in per_sym)
        summary.append((cfg["name"], len(per_sym), total_trades, weighted_win, weighted_avg_r, worst_dd))

    summary.sort(key=lambda x: x[4], reverse=True)
    print(f"{'Scenario':<15} | {'Syms':>4} | {'Trades':>6} | {'Win%':>6} | {'AvgR':>7} | {'WorstDD':>7}")
    print("-" * 60)
    for name, syms, trades, win, avg_r, dd in summary:
        avg_str = "N/A" if avg_r == -999.0 else f"{avg_r:+7.3f}"
        print(f"{name:<15} | {syms:>4} | {trades:>6} | {win:5.1f}% | {avg_str} | {dd:6.2f}R")


if __name__ == "__main__":
    us_syms, sa_syms = load_symbols()
    print("=== DOWNLOADING DATA (15m, 60d) ===")
    us_data = fetch_market_data(us_syms[:25])
    sa_data = fetch_market_data(sa_syms[:25])

    evaluate_all_scenarios("US", us_data)
    evaluate_all_scenarios("TASI", sa_data)
