import csv
import json
import os
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd
import yfinance as yf

HTF = "4h"
STAGE_COLORS = {
    "ENTRY": "green",
    "PREP": "blue",
    "SWEEP": "yellow",
    "WAIT": "gray",
}

EXIT_MODE = os.environ.get("MTF_EXIT_MODE", "full_tp").strip().lower()
if EXIT_MODE not in ("full_tp", "partial_1r"):
    EXIT_MODE = "full_tp"

MTF_RR = 2.0
MTF_SL_ATR_MULT = 1.0
MTF_ZONE_TTL_HOURS = 48
MTF_LOOKBACK_HTF = 20

MAX_RVOL_CAP = float(os.environ.get("MAX_RVOL_CAP", "10.0"))
MIN_ENTRY_RVOL = float(os.environ.get("MIN_ENTRY_RVOL", "1.2"))
MIN_PREP_RVOL = float(os.environ.get("MIN_PREP_RVOL", "0.8"))
EXCLUDE_RVOL_ANOMALY_FROM_ACTIVE = os.environ.get(
    "EXCLUDE_RVOL_ANOMALY_FROM_ACTIVE", "true"
).strip().lower() in ("1", "true", "yes")
STRICT_TRIPLE_ONLY = os.environ.get(
    "STRICT_TRIPLE_ONLY", "false"
).strip().lower() in ("1", "true", "yes")
MIN_US_PRICE = float(os.environ.get("MIN_US_PRICE", "5.0"))
MIN_SA_PRICE = float(os.environ.get("MIN_SA_PRICE", "10.0"))
LOW_PRICE_OVERRIDE_RVOL = float(os.environ.get("LOW_PRICE_OVERRIDE_RVOL", "0.0"))
MAX_FVG_BARS_AGO = int(os.environ.get("MAX_FVG_BARS_AGO", "20"))
MAX_PREP_FVG_BARS = int(os.environ.get("MAX_PREP_FVG_BARS", "5"))
DEDUP_WINDOW_HOURS = float(os.environ.get("HISTORY_DEDUP_HOURS", "4.0"))
USE_DISCOVERY_ROUTING = os.environ.get(
    "USE_DISCOVERY_ROUTING", "true"
).strip().lower() in ("1", "true", "yes")

HISTORY_FIELDS = [
    "ts_utc", "market", "symbol", "name_ar", "price",
    "stop", "tp1", "target", "exit_mode", "rvol", "rvol_anomaly", "score"
]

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
    search_paths = [path, os.path.join("src", path)] if not os.path.isabs(path) else [path]
    target = next((p for p in search_paths if os.path.exists(p)), None)
    sa_syms, us_syms = [], []
    if not target:
        return DEFAULT_SA, DEFAULT_US
    with open(target, "r", encoding="utf-8") as f:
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


def load_discovery_routing() -> dict:
    default_routing = {
        "US": {
            "favored_strategies": {"sweep_reversal", "trend_breakout", "squeeze_breakout"},
            "blocked_strategies": {"momentum_cont", "ema20_pullback"},
            "preferred_regimes": {"RANGE_OR_DOWN", "SQUEEZE"},
            "source": "defaults",
        },
        "SA": {
            "favored_strategies": set(),
            "blocked_strategies": set(),
            "preferred_regimes": set(),
            "source": "conservative_sample",
        },
    }
    if not USE_DISCOVERY_ROUTING:
        return default_routing

    candidates = ["discovered_strategies.json", os.path.join("src", "discovered_strategies.json")]
    path = next((p for p in candidates if os.path.exists(p)), None)
    if not path:
        return default_routing

    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        rankings = data.get("rankings") or {}
        us_list = rankings.get("US") or []
        favored, blocked = set(), set()
        for item in us_list:
            name = str(item.get("strategy") or "").strip()
            oos = item.get("oos") or {}
            pf = float(oos.get("pf") or 0.0)
            trades = int(oos.get("trades") or 0)
            if not name or trades < 20:
                continue
            if pf >= 1.10:
                favored.add(name)
            elif pf < 1.0:
                blocked.add(name)

        if favored:
            default_routing["US"]["favored_strategies"] = favored
        if blocked:
            default_routing["US"]["blocked_strategies"] = blocked
        default_routing["US"]["source"] = path
    except Exception:
        pass
    return default_routing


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


def detect_regime_1h(h1: pd.DataFrame) -> str:
    ema20 = h1["close"].ewm(span=20, adjust=False).mean()
    ema50 = h1["close"].ewm(span=50, adjust=False).mean()
    bb_mid = h1["close"].rolling(20).mean()
    bb_std = h1["close"].rolling(20).std()
    bb_width = ((bb_mid + 2.0 * bb_std) - (bb_mid - 2.0 * bb_std)) / bb_mid.replace(0, np.nan)
    q25 = bb_width.rolling(40).quantile(0.25)
    is_squeeze = bool(pd.notna(bb_width.iloc[-1]) and pd.notna(q25.iloc[-1]) and bb_width.iloc[-1] < q25.iloc[-1])

    close_last = float(h1["close"].iloc[-1])
    if close_last > float(ema50.iloc[-1]) and float(ema20.iloc[-1]) > float(ema50.iloc[-1]):
        return "TREND_UP"
    if is_squeeze:
        return "SQUEEZE"
    return "RANGE_OR_DOWN"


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


def detect_fvg_bull(df: pd.DataFrame, max_age_bars: int = MAX_FVG_BARS_AGO):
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
                bars_ago = int(n - 1 - i)
                if bars_ago > max_age_bars:
                    continue
                return {
                    "bottom": round(high_prev2, 4),
                    "top": round(low_curr, 4),
                    "bars_ago": bars_ago,
                }
    return None


def evaluate_mtf_signal(
    df_1h: pd.DataFrame,
    df_4h: pd.DataFrame,
    df_5m: pd.DataFrame,
    lookback_htf: int = MTF_LOOKBACK_HTF,
    zone_ttl_hours: int = MTF_ZONE_TTL_HOURS,
    sl_atr_mult: float = MTF_SL_ATR_MULT,
    rr: float = MTF_RR,
    exit_mode: str = EXIT_MODE,
) -> dict | None:
    if df_1h is None or df_1h.empty or df_4h is None or df_4h.empty or df_5m is None or df_5m.empty:
        return None

    h1 = _normalize_ohlc(df_1h)
    h4 = _normalize_ohlc(df_4h)
    m5 = _normalize_ohlc(df_5m)
    if len(h1) < 55 or len(h4) < lookback_htf + 3 or len(m5) < 20:
        return None

    ema50_1h = h1["close"].ewm(span=50, adjust=False).mean()
    last_1h_close = float(h1["close"].iloc[-1])
    last_1h_ema50 = float(ema50_1h.iloc[-1])
    trend_1h_ok = last_1h_close > last_1h_ema50

    prev_low = h4["low"].shift(1).rolling(lookback_htf).min()
    sweep_4h = (
        (h4["low"] < prev_low)
        & (h4["close"] > prev_low)
        & (h4["close"] > h4["open"])
    )
    fvg_4h = h4["low"] > h4["high"].shift(2)

    ttl = pd.Timedelta(hours=zone_ttl_hours)
    last_ts = m5.index[-1]
    zones = []
    for i in range(lookback_htf + 2, len(h4)):
        if bool(sweep_4h.iloc[i]) or bool(fvg_4h.iloc[i]):
            ready_time = h4.index[i] + pd.Timedelta(hours=4)
            if ready_time <= last_ts <= (ready_time + ttl):
                zones.append({
                    "ready_time": ready_time,
                    "low": float(h4["low"].iloc[i]),
                    "high": float(max(h4["open"].iloc[i], h4["close"].iloc[i])),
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
    rr_ratio = round((tp2 - entry) / risk, 2) if (tp2 is not None and risk > 0) else 0.0

    is_entry_raw = bool(trend_1h_ok and matched_zone is not None and fvg_5m_ok and risk > 0 and rr_ratio >= rr)
    is_prep_raw = bool(trend_1h_ok and len(zones) > 0)

    return {
        "is_entry_raw": is_entry_raw,
        "is_prep_raw": is_prep_raw,
        "active_zones_count": len(zones),
        "trend_1h_ok": trend_1h_ok,
        "exit_mode": exit_mode,
        "timestamp": str(last_ts),
        "entry": round(entry, 4),
        "stop": sl,
        "tp1": tp1,
        "target": tp2,
        "rr_ratio": rr_ratio,
        "zone_low": round(matched_zone["low"], 4) if matched_zone else None,
        "zone_high": round(matched_zone["high"], 4) if matched_zone else None,
        "ema50_1h": round(last_1h_ema50, 4),
        "atr14_5m": round(atr, 4),
    }


def compute_rvol_safe(m5: pd.DataFrame, cap: float = MAX_RVOL_CAP):
    vol_series = m5["volume"].tail(21)
    if len(vol_series) < 2:
        return 0.0, 0.0, False
    curr_vol = float(vol_series.iloc[-1] or 0.0)
    hist_vol = vol_series.iloc[:-1]
    avg_vol = float(hist_vol[hist_vol > 0].tail(20).mean() or 0.0)
    if avg_vol <= 0 or curr_vol <= 0:
        return 0.0, 0.0, False
    raw_rvol = round(curr_vol / avg_vol, 2)
    if not np.isfinite(raw_rvol):
        return 0.0, 0.0, False
    anomaly = raw_rvol > cap
    capped_rvol = round(min(raw_rvol, cap), 2)
    return capped_rvol, raw_rvol, anomaly


def analyze_symbol(ticker: str, market: str, routing: dict, finnhub_key: str = ""):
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

    h4 = build_4h_from_1h(h1)
    if len(h4) < 12:
        return None

    regime_1h = detect_regime_1h(h1)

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
        except Exception:
            pass

    rvol, rvol_raw, rvol_anomaly = compute_rvol_safe(m5, MAX_RVOL_CAP)
    min_price = MIN_SA_PRICE if market == "SA" else MIN_US_PRICE
    low_price_flag = bool(price < min_price)
    low_price_override = bool(
        low_price_flag
        and LOW_PRICE_OVERRIDE_RVOL > 0
        and rvol >= LOW_PRICE_OVERRIDE_RVOL
        and not rvol_anomaly
    )
    price_ok = bool((not low_price_flag) or low_price_override)

    p_lows, _ = find_pivots(h4.iloc[:-1], left=2, right=2)
    ref_low = p_lows[-1][1] if p_lows else float(h4["low"].iloc[-12:-1].min())
    recent_4h = h4.iloc[-8:]
    sweep_confirmed = bool((float(recent_4h["low"].min()) < ref_low) and (float(h4["close"].iloc[-1]) > ref_low))

    _, p5_highs = find_pivots(m5.iloc[:-2], left=2, right=2)
    last_minor_high = p5_highs[-1][1] if p5_highs else float(m5["high"].iloc[-12:-2].max())
    bos_5m = bool(price > last_minor_high)

    fvg = detect_fvg_bull(m5.tail(45), max_age_bars=MAX_FVG_BARS_AGO)
    fvg_fresh = bool(fvg is not None and int(fvg.get("bars_ago", 999)) <= MAX_PREP_FVG_BARS)

    mtf = evaluate_mtf_signal(h1, h4, m5, exit_mode=EXIT_MODE)
    if mtf is None:
        return None

    trend_ok = bool(mtf["trend_1h_ok"])
    rvol_entry_ok = bool(rvol >= MIN_ENTRY_RVOL)
    rvol_prep_ok = bool(rvol >= MIN_PREP_RVOL)
    triple_ok = bool(sweep_confirmed and bos_5m and fvg_fresh)
    anomaly_blocks_active = bool(rvol_anomaly and EXCLUDE_RVOL_ANOMALY_FROM_ACTIVE)

    mkt_cfg = routing.get(market, {})
    preferred_regimes = mkt_cfg.get("preferred_regimes") or set()
    regime_favored = bool(market == "US" and regime_1h in preferred_regimes)

    # تحديد الاستراتيجية المتوافقة مع السلوك الحالي
    if sweep_confirmed and regime_1h == "RANGE_OR_DOWN":
        matched_strategy = "sweep_reversal"
    elif bos_5m and regime_1h == "RANGE_OR_DOWN":
        matched_strategy = "trend_breakout"
    elif regime_1h == "SQUEEZE":
        matched_strategy = "squeeze_breakout"
    elif trend_ok:
        matched_strategy = "ema20_pullback"
    else:
        matched_strategy = "momentum_cont"

    blocked_by_discovery = bool(
        market == "US"
        and matched_strategy in (mkt_cfg.get("blocked_strategies") or set())
        and not triple_ok
    )

    if mtf["is_entry_raw"] and triple_ok and rvol_entry_ok and price_ok and not anomaly_blocks_active and not blocked_by_discovery:
        stage = "ENTRY"
        stage_ar = "إشارة دخول"
        score = 98
    elif mtf["is_prep_raw"] and triple_ok and rvol_prep_ok and price_ok and not anomaly_blocks_active and not blocked_by_discovery:
        stage = "PREP"
        stage_ar = "تجهيز"
        score = 78
    elif sweep_confirmed and trend_ok and rvol_prep_ok and not anomaly_blocks_active:
        stage = "SWEEP"
        stage_ar = "سحب H"
        score = 60
    else:
        if STRICT_TRIPLE_ONLY:
            return None
        stage = "WAIT"
        stage_ar = "مراقبة"
        score = 20

    if regime_favored and stage in ("ENTRY", "PREP", "SWEEP"):
        score = min(100, score + 4)
    if market == "US" and regime_1h == "TREND_UP" and stage != "ENTRY":
        score = max(10, score - 8)
    if rvol_anomaly:
        score = max(10, score - 8)
    if low_price_flag and not low_price_override:
        score = max(10, score - 12)

    return {
        "symbol": clean_sym,
        "name_ar": name_ar,
        "market": market,
        "price": round(price, 2),
        "change_pct": round(chg_pct, 2),
        "price_source": price_source,
        "rvol": rvol,
        "rvol_raw": rvol_raw,
        "rvol_anomaly": rvol_anomaly,
        "low_price_flag": low_price_flag,
        "low_price_override": low_price_override,
        "trend_1h_ok": trend_ok,
        "regime_1h": regime_1h,
        "matched_strategy": matched_strategy,
        "regime_favored": regime_favored,
        "sweep_4h": sweep_confirmed,
        "bos_5m": bos_5m,
        "fvg": fvg,
        "fvg_fresh": fvg_fresh,
        "stage": stage,
        "stage_ar": stage_ar,
        "score": int(score),
        "exit_mode": EXIT_MODE,
        "row_color": STAGE_COLORS.get(stage, "gray"),
        "stop": mtf["stop"],
        "tp1": mtf["tp1"],
        "target": mtf["target"],
        "rr_ratio": mtf["rr_ratio"],
        "zone_low": mtf["zone_low"],
        "zone_high": mtf["zone_high"],
        "ema50_1h": mtf["ema50_1h"],
    }


def _parse_ts_utc(raw: str):
    if not raw:
        return None
    s = str(raw).replace(" UTC", "").strip()
    for fmt in ("%Y-%m-%d %H:%M", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(s, fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def _is_row_clean(row: dict) -> bool:
    try:
        rvol_val = float(row.get("rvol") or 0.0)
        price_val = float(row.get("price") or 0.0)
    except (TypeError, ValueError):
        return False
    if not (np.isfinite(rvol_val) and np.isfinite(price_val)):
        return False
    if rvol_val > MAX_RVOL_CAP * 2.0:
        return False
    if price_val > 0 and abs(rvol_val - price_val) < 1e-6 and rvol_val > 20:
        return False
    return True


def sanitize_history_file(path: str = "signals_history.csv") -> int:
    if not os.path.exists(path):
        return 0
    cleaned_rows = []
    try:
        with open(path, "r", newline="", encoding="utf-8", errors="ignore") as f:
            for row in csv.DictReader(f):
                if not _is_row_clean(row):
                    continue
                cleaned_rows.append({k: row.get(k, "") for k in HISTORY_FIELDS})
    except Exception:
        return 0

    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=HISTORY_FIELDS)
        w.writeheader()
        w.writerows(cleaned_rows)
    return len(cleaned_rows)


def append_entry_history(rows, ts_utc: str, path: str = "signals_history.csv"):
    kept_count = sanitize_history_file(path)
    entries = [r for r in rows if r.get("stage") == "ENTRY"]
    if not entries:
        return

    now_dt = _parse_ts_utc(ts_utc) or datetime.now(timezone.utc)
    dedup_delta = timedelta(hours=DEDUP_WINDOW_HOURS)
    last_seen = {}

    if os.path.exists(path):
        try:
            with open(path, "r", newline="", encoding="utf-8", errors="ignore") as f:
                for row in csv.DictReader(f):
                    key = (
                        str(row.get("market", "")).strip(),
                        str(row.get("symbol", "")).strip(),
                        "ENTRY",
                    )
                    dt = _parse_ts_utc(row.get("ts_utc", ""))
                    if dt and (key not in last_seen or dt > last_seen[key]):
                        last_seen[key] = dt
        except Exception:
            pass

    new_rows = []
    for r in entries:
        key = (r["market"], r["symbol"], "ENTRY")
        prev_dt = last_seen.get(key)
        if prev_dt and (now_dt - prev_dt) < dedup_delta:
            continue
        new_rows.append({
            "ts_utc": ts_utc,
            "market": r["market"],
            "symbol": r["symbol"],
            "name_ar": r["name_ar"],
            "price": r["price"],
            "stop": r.get("stop"),
            "tp1": r.get("tp1"),
            "target": r.get("target"),
            "exit_mode": r.get("exit_mode", EXIT_MODE),
            "rvol": r["rvol"],
            "rvol_anomaly": bool(r.get("rvol_anomaly", False)),
            "score": int(r.get("score", 0) or 0),
        })
        last_seen[key] = now_dt

    if not new_rows:
        return

    write_header = not os.path.exists(path) or kept_count == 0
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=HISTORY_FIELDS)
        if write_header:
            w.writeheader()
        w.writerows(new_rows)
    print(f"Appended {len(new_rows)} deduplicated ENTRY rows to {path}")


def send_telegram_entries(rows, ts_utc: str):
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        return
    entries = [r for r in rows if r.get("stage") == "ENTRY"][:8]
    if not entries:
        return
    lines = [f"🚨 <b>TURKI MTF ENTRY</b> ({EXIT_MODE} | {ts_utc})"]
    for r in entries:
        tp_txt = f"TP1 {r['tp1']} / TP2 {r['target']}" if r.get("tp1") else f"TP {r['target']}"
        flags = []
        if r.get("rvol_anomaly"):
            flags.append("⚠️RVOL")
        if r.get("low_price_flag") and not r.get("low_price_override"):
            flags.append("💲LOW")
        flag_txt = f" [{' '.join(flags)}]" if flags else ""
        lines.append(
            f"• <b>{r['symbol']}</b> [{r['market']}] — دخول {r['price']} | وقف {r['stop']} | {tp_txt}{flag_txt}"
        )
    msg = "\n".join(lines)
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    data = urllib.parse.urlencode({
        "chat_id": chat_id,
        "text": msg,
        "parse_mode": "HTML",
        "disable_web_page_preview": "true",
    }).encode("utf-8")
    try:
        req = urllib.request.Request(url, data=data, method="POST")
        with urllib.request.urlopen(req, timeout=10) as resp:
            resp.read()
    except Exception:
        pass


def main():
    sa_syms, us_syms = load_watchlist("watchlist.txt")
    routing = load_discovery_routing()
    finnhub_key = os.environ.get("FINNHUB_API_KEY", "").strip()
    sa_rows, us_rows = [], []

    tasks = [(s, "SA") for s in sa_syms] + [(s, "US") for s in us_syms]
    with ThreadPoolExecutor(max_workers=8) as ex:
        futures = {
            ex.submit(analyze_symbol, sym, mkt, routing, finnhub_key): (sym, mkt)
            for sym, mkt in tasks
        }
        for fut in as_completed(futures):
            try:
                res = fut.result()
                if res:
                    if res["market"] == "SA":
                        sa_rows.append(res)
                    else:
                        us_rows.append(res)
            except Exception:
                continue

    sa_rows.sort(key=lambda x: (x["score"], not x.get("rvol_anomaly", False), x["rvol"]), reverse=True)
    us_rows.sort(key=lambda x: (x["score"], not x.get("rvol_anomaly", False), x["rvol"]), reverse=True)

    all_rows = sa_rows + us_rows
    summary = {
        "total": len(all_rows),
        "sa_count": len(sa_rows),
        "us_count": len(us_rows),
        "entry_count": sum(1 for r in all_rows if r.get("stage") == "ENTRY"),
        "prep_count": sum(1 for r in all_rows if r.get("stage") == "PREP"),
        "sweep_count": sum(1 for r in all_rows if r.get("stage") == "SWEEP"),
        "low_price_count": sum(1 for r in all_rows if r.get("low_price_flag")),
        "rvol_anomaly_count": sum(1 for r in all_rows if r.get("rvol_anomaly")),
        "discovery_source": routing.get("US", {}).get("source", "defaults"),
    }

    ts_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    payload = {
        "updated_at": ts_utc,
        "strategy": f"MTF {HTF} Zone (48h) + 1H EMA50 + 5M FVG ({EXIT_MODE}) + Discovery Routing",
        "summary": summary,
        "SA": sa_rows,
        "US": us_rows,
    }

    out_path = "signals.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    sanitize_history_file("signals_history.csv")
    append_entry_history(all_rows, ts_utc, "signals_history.csv")
    send_telegram_entries(all_rows, ts_utc)
    print(
        f"Saved {out_path} ({HTF} | {EXIT_MODE}) -> SA: {len(sa_rows)}, "
        f"US: {len(us_rows)}, ENTRY: {summary['entry_count']}, "
        f"RVOL_ANOMALIES: {summary['rvol_anomaly_count']}"
    )


if __name__ == "__main__":
    main()
