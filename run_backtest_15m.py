from pathlib import Path
import numpy as np
import pandas as pd
import yfinance as yf


def add_sweep_and_fvg_features(
    df: pd.DataFrame,
    lookback: int = 20,
    fvg_window: int = 3,
) -> pd.DataFrame:
    d = df.copy()
    d.columns = [str(c).lower() for c in d.columns]
    prev_low = d["low"].shift(1).rolling(lookback).min()

    # كسر قاع سابق ثم إغلاق صاعد داخله (Sweep)
    d["sweep_bull"] = (
        (d["low"] < prev_low)
        & (d["close"] > prev_low)
        & (d["close"] > d["open"])
    )

    # فجوة سعرية صاعدة (FVG) خلال نفس الشمعة أو حتى fvg_window شموع بعدها
    fvg_now = d["low"] > d["high"].shift(2)
    d["fvg_bull"] = fvg_now.rolling(fvg_window + 1, min_periods=1).max().astype(bool)

    # ATR 14
    tr = pd.concat(
        [
            d["high"] - d["low"],
            (d["high"] - d["close"].shift(1)).abs(),
            (d["low"] - d["close"].shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)
    d["atr14"] = tr.rolling(14).mean()

    # RSI 14 (Wilder-style EWM)
    delta = d["close"].diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta.clip(upper=0.0))
    avg_gain = gain.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    avg_loss = loss.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    d["rsi14"] = 100.0 - (100.0 / (1.0 + rs))
    d.loc[avg_loss == 0.0, "rsi14"] = 100.0
    d.loc[(avg_gain == 0.0) & (avg_loss == 0.0), "rsi14"] = 50.0

    # فلاتر المرجعية
    d["ema200"] = d["close"].ewm(span=200, adjust=False).mean()
    vol_sma20 = d["volume"].rolling(20).mean()
    d["rvol"] = d["volume"] / vol_sma20.replace(0, np.nan)
    return d


def run_backtest_15m(
    df: pd.DataFrame,
    filter_mode: str = "none",
    horizon: int = 8,
    sl_atr_mult: float = 1.0,
    rr: float = 2.0,
    slippage_r: float = 0.05,
    min_rsi: float = 50.0,
    min_rvol: float = 1.5,
) -> dict:
    d = add_sweep_and_fvg_features(df)
    trades = []
    start_idx = 200 if filter_mode == "ema_rvol" else 25

    for i in range(start_idx, len(d) - horizon - 1):
        row = d.iloc[i]
        if not (bool(row["sweep_bull"]) and bool(row["fvg_bull"])):
            continue

        if filter_mode == "rsi50":
            rsi_val = row["rsi14"]
            if pd.isna(rsi_val) or float(rsi_val) <= min_rsi:
                continue
        elif filter_mode == "ema_rvol":
            ema_val = row["ema200"]
            rvol_val = row["rvol"]
            if pd.isna(ema_val) or pd.isna(rvol_val):
                continue
            if not (float(row["close"]) > float(ema_val) and float(rvol_val) >= min_rvol):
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
            if df is None or df.empty or len(df) < 50:
                continue
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            data[sym] = df
        except Exception as exc:
            print(f"  {sym:<10} | fetch skipped ({exc})")
    return data


def evaluate_market(name: str, data: dict[str, pd.DataFrame], filter_mode: str) -> None:
    labels = {
        "none": "BASELINE (No filters)",
        "rsi50": "RSI14 > 50",
        "ema_rvol": "EMA200 + RVOL>=1.5",
    }
    mode = labels[filter_mode]
    print(f"--- [{name}] {mode} | fetched={len(data)} ---")

    all_r = []
    used = 0
    for sym, df in data.items():
        res = run_backtest_15m(df, filter_mode=filter_mode)
        if res["trades"] > 0:
            used += 1
            all_r.append(res)
            print(
                f"  {sym:<10} | trades={res['trades']:<3} | win={res['win_rate']:5.1f}% "
                f"| avgR={res['avg_r']:+6.3f} | PF={res['pf']:5.2f} | maxDD={res['max_dd_r']:5.2f}R"
            )

    if not all_r:
        print(f"==> [{name}] {mode} | No trades generated.\n")
        return

    total_trades = sum(x["trades"] for x in all_r)
    weighted_avg_r = sum(x["trades"] * x["avg_r"] for x in all_r) / total_trades
    weighted_win = sum(x["trades"] * x["win_rate"] for x in all_r) / total_trades
    max_dd = max(x["max_dd_r"] for x in all_r)
    print(
        f"==> [{name}] {mode} | symbols={used} | total_trades={total_trades} "
        f"| win={weighted_win:.1f}% | weighted_avgR={weighted_avg_r:+.3f} | worst_sym_DD={max_dd:.2f}R\n"
    )


if __name__ == "__main__":
    us_syms, sa_syms = load_symbols()

    print("=== DOWNLOADING DATA (15m, 60d) ===")
    us_data = fetch_market_data(us_syms[:25])
    sa_data = fetch_market_data(sa_syms[:25])

    for mode in ("none", "rsi50", "ema_rvol"):
        print(f"\n=== US MARKET (15m) - {mode} ===")
        evaluate_market("US", us_data, filter_mode=mode)

    for mode in ("none", "rsi50", "ema_rvol"):
        print(f"\n=== TADAWUL / SAUDI (15m) - {mode} ===")
        evaluate_market("TASI", sa_data, filter_mode=mode)
