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

    d["sweep_bull"] = (
        (d["low"] < prev_low)
        & (d["close"] > prev_low)
        & (d["close"] > d["open"])
    )
    fvg_now = d["low"] > d["high"].shift(2)
    # السماح بظهور FVG خلال نفس الشمعة أو حتى fvg_window شموع بعدها
    d["fvg_bull"] = fvg_now.rolling(fvg_window + 1, min_periods=1).max().astype(bool)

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
    horizon: int = 8,
    sl_atr_mult: float = 1.0,
    rr: float = 2.0,
    slippage_r: float = 0.05,
) -> dict:
    d = add_sweep_and_fvg_features(df)
    trades = []

    for i in range(25, len(d) - horizon - 1):
        row = d.iloc[i]
        if not (bool(row["sweep_bull"]) and bool(row["fvg_bull"])):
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


def evaluate_market(name: str, symbols: list[str]) -> None:
    all_r = []
    used = 0
    for sym in symbols:
        try:
            df = yf.download(sym, period="60d", interval="15m", progress=False, auto_adjust=True)
            if df is None or df.empty or len(df) < 50:
                continue
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            res = run_backtest_15m(df)
            if res["trades"] > 0:
                used += 1
                all_r.append(res)
                print(
                    f"  {sym:<10} | trades={res['trades']:<3} | win={res['win_rate']:5.1f}% "
                    f"| avgR={res['avg_r']:+6.3f} | PF={res['pf']:5.2f} | maxDD={res['max_dd_r']:5.2f}R"
                )
        except Exception as exc:
            print(f"  {sym:<10} | skipped ({exc})")

    if not all_r:
        print(f"[{name}] No trades generated.\n")
        return

    total_trades = sum(x["trades"] for x in all_r)
    weighted_avg_r = sum(x["trades"] * x["avg_r"] for x in all_r) / total_trades
    weighted_win = sum(x["trades"] * x["win_rate"] for x in all_r) / total_trades
    print(
        f"==> [{name}] symbols={used} | total_trades={total_trades} "
        f"| win={weighted_win:.1f}% | weighted_avgR={weighted_avg_r:+.3f}\n"
    )


if __name__ == "__main__":
    us_syms, sa_syms = load_symbols()
    print("=== US MARKET (15m) ===")
    evaluate_market("US", us_syms[:25])
    print("=== TADAWUL / SAUDI (15m) ===")
    evaluate_market("TASI", sa_syms[:25])
