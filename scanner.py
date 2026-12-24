import csv
import json
import os
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import yfinance as yf

EXIT_MODE = os.environ.get("MTF_EXIT_MODE", "full_tp").strip().lower()
if EXIT_MODE not in ("full_tp", "partial_1r"):
    EXIT_MODE = "full_tp"

MTF_RR = 2.0
MTF_SL_ATR_MULT = 1.0
MTF_ZONE_TTL_HOURS = 48
MTF_LOOKBACK_4H = 20

SA_NAMES = {
    "1120": "الراجحي",
    "2222": "أرامكو",
    "2010": "سابك",
    "1180": "الأهلي",
    "2381": "الحفر العربية",
    "3008": "الكثيري",
    "4200": "الدريس",
    "7030": "زين السعودية",
    "1211": "معادن",
    "4002": "المواساة",
    "4190": "جرير",
    "1150": "الإنماء",
}

DEFAULT_SA = [f"{k}.SR" for k in SA_NAMES.keys()]
DEFAULT_US = [
    "AAPL", "NVDA", "TSLA", "MSFT", "META", "AMZN", "GOOGL",
    "PLTR", "AMD", "AVGO", "SMCI", "CRWD", "MSTR", "INUV", "WFF", "YMAT"
]


def load_watchlist(path: str = "watchlist.txt"):
    sa_syms, us_syms = [], []
    if not os.path.exists(path):
        return DEFAULT_SA, DEFAULT_US
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip().upper()
            if not s or s.startswith("#"):
                continue
            if s.endswith(".SR"):
                if s not in sa_syms:
                    sa_syms.append(s)
            else:
                if s not in us_syms:
                    us_syms.append(s)
    return (sa_syms or DEFAULT_SA), (us_syms or DEFAULT_US)


def fetch_finnhub_quote(symbol: str, api_key: str):
    url = f"https://finnhub.io/api/v1/quote?symbol={urllib.parse.quote(symbol)}&token={urllib.parse.quote(api_key)}"
    req = urllib.request.Request(url, headers={"User-Agent": "TURKI-Sweep-FVG/1.0"})
    with urllib.request.urlopen(req, timeout=8) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    c = data.get("c")
    if isinstance(c, (int, float)) and c > 0:
        return {
            "price": round(float(c), 2),
            "change_pct": round(float(data.get("dp") or 0.0), 2),
        }
    return None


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


def find_pivots(df: pd.DataFrame, left: int = 2, right: int = 2):
    lows = df["low"].values
    highs = df["high"].values
    pivot_lows, pivot_highs = [], []
    for i in range(left, len(df) - right):
        win_l = lows[i - left : i + right + 1]
        win_h = highs[i - left : i + right + 1]
        if lows[i] == np.min(win_l):
            pivot_lows.append((i, float(lows[i])))
        if highs[i] == np.max(win_h):
            pivot_highs.append((i, float(highs[i])))
    return pivot_lows, pivot_highs


def detect_fvg_bull(df: pd.DataFrame, max_age_bars: int = 32):
    n = len(df)
    if n < 5:
        return None
    start_idx = max(3, n - max_age_bars)
    for i in range(n - 1, start_idx - 1, -1):
        low_curr = float(df["low"].iloc[i])
        high_prev2 = float(df["high"].iloc[i - 2])
        if low_curr > high_prev2:
            gap_pct = (low_curr - high_prev2) / high_prev2 * 100.0 if high_prev2 > 0 else 0.0
            if gap_pct >= 0.06:
                sub_closes = df["close"].iloc[i + 1 :] if i + 1 < n else pd.Series(dtype=float)
                if len(sub_closes) > 0 and float(sub_closes.min()) < high_prev2 * 0.993:
                    continue
                return {
                    "bottom": round(high_prev2, 4),
                    "top": round(low_curr, 4),
                    "bars_ago": int(n - 1 - i),
                }
    return None


def compute_vwap(df: pd.DataFrame) -> float:
    vol = df["volume"].fillna(0.0)
    total_vol = float(vol.sum())
    if total_vol <= 0:
        return float(df["close"].iloc[-1])
    typical = (df["high"] + df["low"] + df["close"]) / 3.0
    return float((typical * vol).sum() / total_vol)


def evaluate_mtf_signal(
    df_1h: pd.DataFrame,
    df_5m: pd.DataFrame,
    lookback_4h: int = MTF_LOOKBACK_4H,
    zone_ttl_hours: int = MTF_ZONE_TTL_HOURS,
    sl_atr_mult: float = MTF_SL_ATR_MULT,
    rr: float = MTF_RR,
    exit_mode: str = EXIT_MODE,
) -> dict | None:
    if df_1h is None or df_1h.empty or df_5m is None or df_5m.empty:
        return None

    h1 = _normalize_ohlc(df_1h)
    m5 = _normalize_ohlc(df_5m)
    if len(h1) < 55 or len(m5) < 20:
        return None

    ema50_1h = h1["close"].ewm(span=50, adjust=False).mean()
    last_1h_close = float(h1["close"].iloc[-1])
    last_1h_ema50 = float(ema50_1h.iloc[-1])
    trend_1h_ok = last_1h_close > last_1h_ema50

    df_4h = (
        h1.resample("4h")
        .agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
        .dropna()
    )
    if len(df_4h) < lookback_4h + 3:
        return None

    prev_low = df_4h["low"].shift(1).rolling(lookback_4h).min()
    sweep_4h = (
        (df_4h["low"] < prev_low)
        & (df_4h["close"] > prev_low)
        & (df_4h["close"] > df_4h["open"])
    )
    fvg_4h = df_4h["low"] > df_4h["high"].shift(2)

    ttl = pd.Timedelta(hours=zone_ttl_hours)
    last_ts = m5.index[-1]
    zones = []
    for i in range(lookback_4h + 2, len(df_4h)):
        if bool(sweep_4h.iloc[i]) or bool(fvg_4h.iloc[i]):
            ready_time = df_4h.index[i] + pd.Timedelta(hours=4)
            if ready_time <= last_ts <= (ready_time + ttl):
                zones.append({
                    "ready_time": ready_time,
                    "low": float(df_4h["low"].iloc[i]),
                    "high": float(max(df_4h["open"].iloc[i], df_4h["close"].iloc[i])),
                })

    atr14 = compute_atr(m5, 14)
    fvg_5m_series = m5["low"] > m5["high"].shift(2)
    last_bar = m5.iloc[-1]
    entry = float(last_bar["close"])
    atr = float(atr14.iloc[-1]) if pd.notna(atr14.iloc[-1]) else 0.0

    matched_zone = next((z for z in reversed(zones) if z["low"] <= entry <= z["high"]), None)
    fvg_5m_ok = bool(fvg_5m_series.iloc[-1])

    sl = round(entry - (sl_atr_mult * atr), 4) if atr > 0 else None
    risk = (entry - sl) if (sl is not None and entry > sl) else 0.0
    tp1 = round(entry + risk * 1.0, 4) if (exit_mode == "partial_1r" and risk > 0) else None
    tp2 = round(entry + risk * rr, 4) if risk > 0 else None

    is_entry = bool(trend_1h_ok and matched_zone is not None and fvg_5m_ok and risk > 0)
    is_prep = bool(trend_1h_ok and len(zones) > 0)

    return {
        "is_entry": is_entry,
        "is_prep": is_prep,
        "active_zones_count": len(zones),
        "trend_1h_ok": trend_1h_ok,
        "exit_mode": exit_mode,
        "timestamp": str(last_ts),
        "entry": round(entry, 4),
        "stop": sl,
        "tp1": tp1,
        "target": tp2,
        "zone_low": round(matched_zone["low"], 4) if matched_zone else None,
        "zone_high": round(matched_zone["high"], 4) if matched_zone else None,
        "ema50_1h": round(last_1h_ema50, 4),
        "atr14_5m": round(atr, 4),
    }


def analyze_symbol(ticker: str, market: str, finnhub_key: str = ""):
    clean_sym = ticker.replace(".SR", "")
    name_ar = SA_NAMES.get(clean_sym, clean_sym)

    try:
        df_1h = yf.download(ticker, period="60d", interval="1h", progress=False, auto_adjust=False, threads=False)
        df_5m = yf.download(ticker, period="5d", interval="5m", progress=False, auto_adjust=False, threads=False)
    except Exception:
        return None

    if df_1h is None or df_1h.empty or len(df_1h) < 55:
        return None
    if df_5m is None or df_5m.empty or len(df_5m) < 30:
        return None

    h1 = _normalize_ohlc(df_1h)
    m5 = _normalize_ohlc(df_5m)
    if len(h1) < 55 or len(m5) < 30:
        return None

    df_4h = (
        h1.resample("4h")
        .agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
        .dropna()
    )
    if len(df_4h) < 12:
        return None

    price = float(m5["close"].iloc[-1])
    prev_close = float(m5["close"].iloc[-2]) if len(m5) >= 2 else price
    chg_pct = ((price - prev_close) / prev_close * 100.0) if prev_close > 0 else 0.0
    price_source = "yfinance"

    if market == "US" and finnhub_key:
        try:
            q = fetch_finnhub_quote(clean_sym, finnhub_key)
            if q:
                price = q["price"]
                chg_pct = q["change_pct"]
                price_source = "finnhub_live"
