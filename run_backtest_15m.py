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


def compute_daily_vwap(df: pd.DataFrame) -> pd.Series:
    idx = df.index
    if getattr(idx, "tz", None) is not None:
        local_idx = idx.tz_convert("Asia/Riyadh")
    else:
        local_idx = idx
    day_key = local_idx.normalize()
    typical = (df["high"] + df["low"] + df["close"]) / 3.0
    vol = df["volume"].clip(lower=0.0)
    pv = typical * vol
    cum_pv = pv.groupby(day_key).cumsum()
    cum_vol = vol.groupby(day_key).cumsum().replace(0.0, np.nan)
    return cum_pv / cum_vol


def build_4h_demand_zones(df_1h: pd.DataFrame, require_both: bool = False, lookback: int = 20) -> list[dict]:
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
        cond = (bool(sweep_4h.iloc[i]) and bool(fvg_4h.iloc[i])) if require_both else (
            bool(sweep_4h.iloc[i]) or bool(fvg_4h.iloc[i])
        )
        if cond:
            ready_time = df_4h.index[i] + pd.Timedelta(hours=4)
            zones.append({
                "ready_time": ready_time,
                "low": float(df_4h["low"].iloc[i]),
                "high": float(max(df_4h["open"].iloc[i], df_4h["close"].iloc[i])),
            })
    return zones


def in_prime_session(ts: pd.Timestamp, market: str) -> bool:
    t = ts.tz_convert("Asia/Riyadh").time() if getattr(ts, "tz", None) is not None else ts.time()
    mins = t.hour * 60 + t.minute
    if market == "US":
        # 16:45 إلى 22:00 بتوقيت الرياض (يتجاوز أول 15 دقيقة من افتتاح نيويورك)
        return (16 * 60 + 45) <= mins <= (22 * 60)
    # تاسي: 10:15 إلى 15:00 بتوقيت الرياض
    return (10 * 60 + 15) <= mins <= (15 * 60)


def prepare_symbol_data(symbol: str, market: str) -> dict | None:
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
    trend_1h_df = pd.DataFrame({"trend_1h_ok": (df_1h["close"] > ema50_1h).astype(float)}, index=df_1h.index)

    d5 = df_5m.copy()
    d5["atr14"] = compute_atr(d5, 14)
    d5["fvg_5m"] = d5["low"] > d5["high"].shift(2)
    d5["vwap"] = compute_daily_vwap(d5)
    vol_sma20 = d5["volume"].rolling(20).mean()
    d5["rvol"] = d5["volume"] / vol_sma20.replace(0.0, np.nan)

    # مواءمة اتجاه 1H بدون تسريب مستقبلي
    aligned = pd.merge_asof(
        d5[["close"]].sort_index(),
        trend_1h_df.sort_index(),
        left_index=True,
        right_index=True,
        direction="backward",
    )
    d5["trend_1h_ok"] = aligned["trend_1h_ok"].fillna(0.0) > 0.5
    d5["prime_ok"] = [in_prime_session(ts, market) for ts in d5.index]

    return {
        "d5": d5,
        "zones_or": build_4h_demand_zones(df_1h, require_both=False),
        "zones_and": build_4h_demand_zones(df_1h, require_both=True),
    }


def simulate_trade(window: pd.DataFrame, entry: float, sl: float, risk: float, rr: float, use_be_1r: bool, slippage_r: float) -> float:
    tp = entry + risk * rr
    be_level = entry + risk * 1.0
    active_sl = sl
    moved_to_be = False
    exit_price = float(window.iloc[-1]["close"])

    for _, bar in window.iterrows():
        low = float(bar["low"])
        high = float(bar["high"])

        if low <= active_sl:
            exit_price = active_sl
            break
        if high >= tp:
            exit_price = tp
            break
        if use_be_1r and (not moved_to_be) and high >= be_level:
            active_sl = entry
            moved_to_be = True

    return ((exit_price - entry) / risk) - slippage_r


def run_scenario(pack: dict, cfg: dict, horizon: int = 24, sl_atr_mult: float = 1.0, slippage_r: float = 0.05) -> dict:
    d5 = pack["d5"]
    zones = pack["zones_and"] if cfg["zones_mode"] == "and" else pack["zones_or"]
    if not zones:
        return {"trades": 0, "win_rate": 0.0, "avg_r": 0.0, "pf": 0.0, "max_dd_r": 0.0}

    ttl = pd.Timedelta(days=cfg["ttl_days"])
    trades = []
    last_exit_idx = -1

    for i in range(25, len(d5) - horizon - 1):
        if i <= last_exit_idx:
            continue

        row = d5.iloc[i]
        if not bool(row["fvg_5m"]):
            continue

        if cfg["use_vwap_rvol"]:
            if pd.isna(row["vwap"]) or pd.isna(row["rvol"]):
                continue
            if not (float(row["close"]) > float(row["vwap"]) and float(row["rvol"]) >= 1.2):
                continue

        if cfg["use_1h_trend"] and not bool(row["trend_1h_ok"]):
            continue

        if cfg["use_prime"] and not bool(row["prime_ok"]):
            continue

        ts = d5.index[i]
        close_price = float(row["close"])
        active = any(
            z["ready_time"] <= ts <= (z["ready_time"] + ttl) and z["low"] <= close_price <= z["high"]
            for z in zones
        )
        if not active:
            continue

        atr = float(row["atr14"]) if pd.notna(row["atr14"]) else 0.0
        if atr <= 0:
            continue

        entry = close_price
        sl = entry - sl_atr_mult * atr
        risk = entry - sl
        if risk <= 0:
            continue

        window = d5.iloc[i + 1 : i + 1 + horizon]
        net_r = simulate_trade(
            window=window,
            entry=entry,
            sl=sl,
            risk=risk,
            rr=cfg["rr"],
            use_be_1r=cfg["use_be_1r"],
            slippage_r=slippage_r,
        )
        trades.append(net_r)
        last_exit_idx = i + horizon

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


SCENARIOS = [
    {"name": "base_rr20",       "zones_mode": "or",  "ttl_days": 5, "rr": 2.0, "use_be_1r": False, "use_vwap_rvol": False, "use_1h_trend": False, "use_prime": False},
    {"name": "strict_4h_and",   "zones_mode": "and", "ttl_days": 5, "rr": 2.0, "use_be_1r": False, "use_vwap_rvol": False, "use_1h_trend": False, "use_prime": False},
    {"name": "zone_ttl_2d",     "zones_mode": "or",  "ttl_days": 2, "rr": 2.0, "use_be_1r": False, "use_vwap_rvol": False, "use_1h_trend": False, "use_prime": False},
    {"name": "vwap_plus_rvol",  "zones_mode": "or",  "ttl_days": 5, "rr": 2.0, "use_be_1r": False, "use_vwap_rvol": True,  "use_1h_trend": False, "use_prime": False},
    {"name": "ema50_1h_trend",  "zones_mode": "or",  "ttl_days": 5, "rr": 2.0, "use_be_1r": False, "use_vwap_rvol": False, "use_1h_trend": True,  "use_prime": False},
    {"name": "session_prime",   "zones_mode": "or",  "ttl_days": 5, "rr": 2.0, "use_be_1r": False, "use_vwap_rvol": False, "use_1h_trend": False, "use_prime": True},
    {"name": "be_at_1r_rr25",   "zones_mode": "or",  "ttl_days": 5, "rr": 2.5, "use_be_1r": True,  "use_vwap_rvol": False, "use_1h_trend": False, "use_prime": False},
    {"name": "combo_best_stack","zones_mode": "and", "ttl_days": 2, "rr": 2.5, "use_be_1r": True,  "use_vwap_rvol": True,  "use_1h_trend": False, "use_prime": False},
]


def evaluate_market(market_name: str, symbols: list[str]) -> list[str]:
    lines = [f"\n================ {market_name} (MTF Strengthening Lab) ================"]
    packs = {}
    for sym in symbols:
        p = prepare_symbol_data(sym, market_name)
        if p is not None:
            packs[sym] = p

    lines.append(f"Fetched symbols: {len(packs)}/{len(symbols)}")
    rows = []

    for cfg in SCENARIOS:
        per_sym = []
        for _, pack in packs.items():
            res = run_scenario(pack, cfg)
            if res["trades"] > 0:
                per_sym.append(res)

        if not per_sym:
            rows.append((cfg["name"], 0, 0, 0.0, -999.0, 0.0, 0.0))
            continue

        total_trades = sum(x["trades"] for x in per_sym)
        w_avg_r = sum(x["trades"] * x["avg_r"] for x in per_sym) / total_trades
        w_win = sum(x["trades"] * x["win_rate"] for x in per_sym) / total_trades
        finite_pfs = [x["pf"] for x in per_sym if np.isfinite(x["pf"])]
        avg_pf = float(np.mean(finite_pfs)) if finite_pfs else 0.0
        worst_dd = max(x["max_dd_r"] for x in per_sym)
        rows.append((cfg["name"], len(per_sym), total_trades, w_win, w_avg_r, avg_pf, worst_dd))

    rows.sort(key=lambda r: r[4], reverse=True)
    lines.append(f"{'Scenario':<18} | {'Syms':>4} | {'Trades':>6} | {'Win%':>6} | {'AvgR':>7} | {'AvgPF':>6} | {'WorstDD':>7}")
    lines.append("-" * 74)
    for name, syms, trades, win, avg_r, pf, dd in rows:
        avg_str = "N/A" if avg_r == -999.0 else f"{avg_r:+7.3f}"
        lines.append(f"{name:<18} | {syms:>4} | {trades:>6} | {win:5.1f}% | {avg_str} | {pf:6.2f} | {dd:6.2f}R")
    return lines


if __name__ == "__main__":
    us_symbols = ["NVDA", "AAPL", "TSLA", "MSFT", "META", "AMZN", "GOOGL", "AMD", "PLTR", "SMCI", "AVGO", "CRWD"]
    sa_symbols = ["1120.SR", "2222.SR", "2010.SR", "1180.SR", "2381.SR", "3008.SR", "1211.SR", "4190.SR"]

    out_lines = ["=== MTF Strengthening Lab (4H Zones + fvg_5m) ==="]
    out_lines.extend(evaluate_market("US", us_symbols))
    out_lines.extend(evaluate_market("TASI", sa_symbols))

    output = "\n".join(out_lines)
    print(output)
    with open("mtf_backtest_summary.log", "w", encoding="utf-8") as f:
        f.write(output + "\n")
