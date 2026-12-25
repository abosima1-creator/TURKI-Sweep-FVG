import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import yfinance as yf

MTF_RR = float(os.environ.get("MTF_RR", "2.0"))
MTF_SL_ATR_MULT = float(os.environ.get("MTF_SL_ATR_MULT", "1.0"))
MTF_ZONE_TTL_HOURS = int(os.environ.get("MTF_ZONE_TTL_HOURS", "48"))
MAX_RVOL_CAP = float(os.environ.get("MAX_RVOL_CAP", "10.0"))
MIN_ENTRY_RVOL = float(os.environ.get("MIN_ENTRY_RVOL", "1.8"))
MIN_US_PRICE = float(os.environ.get("MIN_US_PRICE", "5.0"))
MIN_SA_PRICE = float(os.environ.get("MIN_SA_PRICE", "10.0"))
LOW_PRICE_OVERRIDE_RVOL = float(os.environ.get("LOW_PRICE_OVERRIDE_RVOL", "5.0"))
MAX_FVG_BARS_AGO = int(os.environ.get("MAX_PREP_FVG_BARS", "5"))
MAX_HOLD_BARS_15M = int(os.environ.get("BT_MAX_HOLD_BARS", "48"))

BASE_SLIPPAGE_BPS = float(os.environ.get("BT_SLIPPAGE_BPS", "5.0"))
LOW_PRICE_SLIPPAGE_BPS = float(os.environ.get("BT_LOW_PRICE_SLIPPAGE_BPS", "25.0"))

DEFAULT_WATCHLIST = [
    ("1120.SR", "SA"),
    ("2222.SR", "SA"),
    ("2381.SR", "SA"),
    ("3008.SR", "SA"),
    ("AAPL", "US"),
    ("NVDA", "US"),
    ("AMZN", "US"),
    ("PANW", "US"),
]


@dataclass
class TradeResult:
    symbol: str
    market: str
    exit_mode: str
    entry_time: str
    entry: float
    stop: float
    tp1: float
    target: float
    exit_price: float
    exit_reason: str
    r_multiple: float
    low_price_flag: bool


def _normalize_ohlc(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = out.columns.get_level_values(0)
    rename_map = {}
    for col in out.columns:
        lc = str(col).lower()
        if lc in ("open", "high", "low", "close", "volume"):
            rename_map[col] = lc
    out = out.rename(columns=rename_map)
    return out.dropna(subset=["open", "high", "low", "close"]).sort_index()


def build_4h_from_1h(df_1h: pd.DataFrame) -> pd.DataFrame:
    return (
        df_1h.resample("4h")
        .agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
        .dropna(subset=["open", "high", "low", "close"])
    )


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


def compute_rvol_series(df: pd.DataFrame, cap: float = MAX_RVOL_CAP) -> pd.Series:
    vol = df["volume"].replace(0, np.nan)
    avg = vol.rolling(20).mean().shift(1)
    raw = (df["volume"] / avg).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return raw.clip(lower=0.0, upper=cap)


def load_symbols_from_watchlist(path: str = "watchlist.txt"):
    search_paths = [path, os.path.join("src", path)] if not os.path.isabs(path) else [path]
    target = next((p for p in search_paths if os.path.exists(p)), None)
    if not target:
        return DEFAULT_WATCHLIST
    items = []
    with open(target, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip().upper()
            if not s or s.startswith("#"):
                continue
            mkt = "SA" if s.endswith(".SR") else "US"
            items.append((s, mkt))
    return items or DEFAULT_WATCHLIST


def _effective_slippage(price: float, market: str, rvol: float) -> tuple[float, bool]:
    floor = MIN_SA_PRICE if market == "SA" else MIN_US_PRICE
    low_flag = bool(price < floor)
    if low_flag and rvol < LOW_PRICE_OVERRIDE_RVOL:
        bps = LOW_PRICE_SLIPPAGE_BPS
    else:
        bps = BASE_SLIPPAGE_BPS
    return price * (bps / 10000.0), low_flag


def build_4h_zone_mask(m15_index: pd.DatetimeIndex, h4: pd.DataFrame) -> pd.Series:
    if h4.empty:
        return pd.Series(False, index=m15_index)
    prev_low = h4["low"].shift(1).rolling(20).min()
    sweep_4h = (h4["low"] < prev_low) & (h4["close"] > prev_low) & (h4["close"] > h4["open"])
    fvg_4h = h4["low"] > h4["high"].shift(2)
    zone_events = h4.index[sweep_4h | fvg_4h]

    ttl = pd.Timedelta(hours=MTF_ZONE_TTL_HOURS)
    mask = pd.Series(False, index=m15_index)
    for ts in zone_events:
        ready_time = ts + pd.Timedelta(hours=4)
        mask |= (m15_index >= ready_time) & (m15_index <= ready_time + ttl)
    return mask


def simulate_trade(
    df_15m: pd.DataFrame,
    entry_idx: int,
    entry_price: float,
    atr_val: float,
    market: str,
    rvol: float,
    exit_mode: str = "partial_1r",
) -> TradeResult | None:
    if atr_val <= 0 or entry_idx + 2 >= len(df_15m):
        return None

    slip, low_flag = _effective_slippage(entry_price, market, rvol)
    adj_entry = entry_price + slip
    risk = MTF_SL_ATR_MULT * atr_val
    if risk <= 0:
        return None

    stop = adj_entry - risk
    tp1 = adj_entry + risk
    target = adj_entry + (risk * MTF_RR)

    active_stop = stop
    tp1_hit = False
    realized_r = 0.0
    exit_price = adj_entry
    exit_reason = "time_exit"

    end_idx = min(len(df_15m) - 1, entry_idx + MAX_HOLD_BARS_15M)
    for j in range(entry_idx + 1, end_idx + 1):
        bar = df_15m.iloc[j]
        low_j = float(bar["low"])
        high_j = float(bar["high"])

        if low_j <= active_stop:
            exit_price = active_stop - slip
            if exit_mode == "partial_1r" and tp1_hit:
                realized_r = 0.5 * 1.0 + 0.5 * ((exit_price - adj_entry) / risk)
                exit_reason = "be_after_1r"
            else:
                realized_r = (exit_price - adj_entry) / risk
                exit_reason = "stop_loss"
            break

        if exit_mode == "partial_1r" and not tp1_hit and high_j >= tp1:
            tp1_hit = True
            active_stop = adj_entry

        if high_j >= target:
            exit_price = target - slip
            if exit_mode == "partial_1r" and tp1_hit:
                realized_r = 0.5 * 1.0 + 0.5 * ((exit_price - adj_entry) / risk)
                exit_reason = "partial_tp2"
            else:
                realized_r = (exit_price - adj_entry) / risk
                exit_reason = "full_tp"
            break
    else:
        last_close = float(df_15m.iloc[end_idx]["close"]) - slip
        exit_price = last_close
        if exit_mode == "partial_1r" and tp1_hit:
            realized_r = 0.5 * 1.0 + 0.5 * ((exit_price - adj_entry) / risk)
            exit_reason = "time_exit_after_1r"
        else:
            realized_r = (exit_price - adj_entry) / risk

    return TradeResult(
        symbol="",
        market=market,
        exit_mode=exit_mode,
        entry_time=str(df_15m.index[entry_idx]),
        entry=round(adj_entry, 4),
        stop=round(stop, 4),
        tp1=round(tp1, 4),
        target=round(target, 4),
        exit_price=round(exit_price, 4),
        exit_reason=exit_reason,
        r_multiple=round(realized_r, 3),
        low_price_flag=low_flag,
    )


def backtest_symbol(
    ticker: str,
    market: str,
    exit_mode: str = "partial_1r",
    failed_tickers: set[str] | None = None,
) -> list[TradeResult]:
    try:
        df_15m = yf.download(
            ticker, period="30d", interval="15m",
            progress=False, auto_adjust=False, threads=False
        )
        df_1h = yf.download(
            ticker, period="60d", interval="1h",
            progress=False, auto_adjust=False, threads=False
        )
    except Exception:
        if failed_tickers is not None:
            failed_tickers.add(ticker)
        return []

    if df_15m is None or df_15m.empty or df_1h is None or df_1h.empty:
        if failed_tickers is not None:
            failed_tickers.add(ticker)
        return []

    m15 = _normalize_ohlc(df_15m)
    h1 = _normalize_ohlc(df_1h)
    if len(m15) < 60 or len(h1) < 55:
        return []

    h4 = build_4h_from_1h(h1)
    zone_active_mask = build_4h_zone_mask(m15.index, h4)

    h1_ema50 = h1["close"].ewm(span=50, adjust=False).mean()
    h1_trend = (h1["close"] > h1_ema50).reindex(m15.index, method="ffill").fillna(False)

    atr14 = compute_atr(m15, 14)
    rvol_s = compute_rvol_series(m15, MAX_RVOL_CAP)

    rolling_low_prev = m15["low"].shift(1).rolling(20).min()
    sweep_cond = (m15["low"] < rolling_low_prev) & (m15["close"] > rolling_low_prev) & (m15["close"] > m15["open"])
    fvg_cond = m15["low"] > m15["high"].shift(2)
    bos_cond = m15["close"] > m15["high"].shift(1).rolling(8).max()

    trades: list[TradeResult] = []
    cooldown_until = -1

    for i in range(25, len(m15) - 3):
        if i <= cooldown_until:
            continue
        if not bool(h1_trend.iloc[i]) or not bool(zone_active_mask.iloc[i]):
            continue
        rvol_i = float(rvol_s.iloc[i])
        if rvol_i < MIN_ENTRY_RVOL:
            continue

        recent_sweep = bool(sweep_cond.iloc[max(0, i - MAX_FVG_BARS_AGO) : i + 1].any())
        recent_fvg = bool(fvg_cond.iloc[max(0, i - MAX_FVG_BARS_AGO) : i + 1].any())
        if not (recent_sweep and recent_fvg and bool(bos_cond.iloc[i])):
            continue

        entry_p = float(m15["close"].iloc[i])
        atr_v = float(atr14.iloc[i]) if pd.notna(atr14.iloc[i]) else 0.0
        floor = MIN_SA_PRICE if market == "SA" else MIN_US_PRICE
        if entry_p < floor and rvol_i < LOW_PRICE_OVERRIDE_RVOL:
            continue

        res = simulate_trade(m15, i, entry_p, atr_v, market, rvol_i, exit_mode=exit_mode)
        if res:
            res.symbol = ticker.replace(".SR", "")
            trades.append(res)
            cooldown_until = i + 8

    return trades


def summarize(trades: list[TradeResult], exit_mode: str) -> dict:
    if not trades:
        return {
            "exit_mode": exit_mode,
            "trades": 0,
            "win_rate_pct": 0.0,
            "avg_r": 0.0,
            "total_r": 0.0,
            "profit_factor": 0.0,
        }
    rs = np.array([t.r_multiple for t in trades], dtype=float)
    wins = rs[rs > 0]
    losses = rs[rs < 0]
    gross_win = float(wins.sum()) if len(wins) else 0.0
    gross_loss = abs(float(losses.sum())) if len(losses) else 0.0
    pf = round(gross_win / gross_loss, 2) if gross_loss > 0 else (99.0 if gross_win > 0 else 0.0)
    return {
        "exit_mode": exit_mode,
        "trades": int(len(trades)),
        "win_rate_pct": round(float((rs > 0).mean() * 100.0), 2),
        "avg_r": round(float(rs.mean()), 3),
        "total_r": round(float(rs.sum()), 3),
        "profit_factor": pf,
    }


def top_symbols_summary(trades: list[TradeResult], limit: int = 5) -> dict:
    by_sym: dict[str, list[float]] = {}
    for t in trades:
        by_sym.setdefault(t.symbol, []).append(t.r_multiple)
    ranked = sorted(
        ((sym, round(float(sum(vals)), 3), len(vals)) for sym, vals in by_sym.items()),
        key=lambda x: x[1],
        reverse=True,
    )
    return {
        "best": [{"symbol": s, "total_r": r, "trades": n} for s, r, n in ranked[:limit]],
        "worst": [{"symbol": s, "total_r": r, "trades": n} for s, r, n in ranked[-limit:]],
    }


def main():
    symbols = load_symbols_from_watchlist("watchlist.txt")
    failed_tickers: set[str] = set()
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "rules": {
            "rr": MTF_RR,
            "sl_atr_mult": MTF_SL_ATR_MULT,
            "zone_ttl_hours": MTF_ZONE_TTL_HOURS,
            "min_entry_rvol": MIN_ENTRY_RVOL,
            "max_rvol_cap": MAX_RVOL_CAP,
            "max_fvg_bars_ago": MAX_FVG_BARS_AGO,
            "min_sa_price": MIN_SA_PRICE,
            "min_us_price": MIN_US_PRICE,
            "low_price_override_rvol": LOW_PRICE_OVERRIDE_RVOL,
        },
        "failed_tickers": [],
        "modes": {},
    }

    for mode in ("full_tp", "partial_1r"):
        all_trades: list[TradeResult] = []
        for sym, mkt in symbols:
            all_trades.extend(backtest_symbol(sym, mkt, exit_mode=mode, failed_tickers=failed_tickers))
        summary = summarize(all_trades, mode)
        summary["by_market"] = {
            "SA": summarize([t for t in all_trades if t.market == "SA"], mode),
            "US": summarize([t for t in all_trades if t.market == "US"], mode),
        }
        summary["symbols_leaders"] = top_symbols_summary(all_trades)
        report["modes"][mode] = summary

    report["failed_tickers"] = sorted(failed_tickers)
    out_path = "src/backtest_15m_report.json" if os.path.isdir("src") else "backtest_15m_report.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(json.dumps({"failed_tickers": report["failed_tickers"], "modes": report["modes"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
