import csv
import json
import os
import urllib.request
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import yfinance as yf

STATE_FILE = "scan_state.json"
COLD_REFRESH_EVERY = 3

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


def load_previous_state():
    prev_rows = {}
    cycle = 0
    if os.path.exists("signals.json"):
        try:
            with open("signals.json", "r", encoding="utf-8") as f:
                data = json.load(f)
            for mkt in ("SA", "US"):
                for r in data.get(mkt, []):
                    key = f"{mkt}:{r['symbol']}"
                    prev_rows[key] = r
        except Exception:
            pass
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE, "r", encoding="utf-8") as f:
                st = json.load(f)
                cycle = int(st.get("cycle", 0))
        except Exception:
            cycle = 0
    return prev_rows, cycle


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


def find_pivots(df: pd.DataFrame, left: int = 3, right: int = 3):
    lows = df["Low"].values
    highs = df["High"].values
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
        low_curr = float(df["Low"].iloc[i])
        high_prev2 = float(df["High"].iloc[i - 2])
        if low_curr > high_prev2:
            gap_pct = (low_curr - high_prev2) / high_prev2 * 100.0 if high_prev2 > 0 else 0.0
            if gap_pct >= 0.06:
                sub_closes = df["Close"].iloc[i + 1 :] if i + 1 < n else pd.Series(dtype=float)
                if len(sub_closes) > 0 and float(sub_closes.min()) < high_prev2 * 0.993:
                    continue
                return {
                    "bottom": round(high_prev2, 4),
                    "top": round(low_curr, 4),
                    "mid": round((high_prev2 + low_curr) / 2.0, 4),
                    "bar_idx": int(i),
                    "bars_ago": int(n - 1 - i),
                }
    return None


def compute_vwap(df: pd.DataFrame) -> float:
    vol = df["Volume"].fillna(0.0)
    total_vol = float(vol.sum())
    if total_vol <= 0:
        return float(df["Close"].iloc[-1])
    typical = (df["High"] + df["Low"] + df["Close"]) / 3.0
    return float((typical * vol).sum() / total_vol)


def analyze_symbol(ticker: str, market: str, finnhub_key: str = "", priority_hot: bool = False):
    clean_sym = ticker.replace(".SR", "")
    name_ar = SA_NAMES.get(clean_sym, clean_sym)

    try:
        df_1h = yf.download(ticker, period="30d", interval="1h", progress=False, auto_adjust=False)
        df_5m = yf.download(ticker, period="3d", interval="5m", progress=False, auto_adjust=False)
    except Exception:
        return None

    if df_1h is None or df_1h.empty or len(df_1h) < 35:
        return None
    if df_5m is None or df_5m.empty or len(df_5m) < 30:
        return None

    if isinstance(df_1h.columns, pd.MultiIndex):
        df_1h.columns = [c[0] for c in df_1h.columns]
    if isinstance(df_5m.columns, pd.MultiIndex):
        df_5m.columns = [c[0] for c in df_5m.columns]

    df_1h = df_1h.dropna(subset=["Open", "High", "Low", "Close"]).copy()
    df_5m = df_5m.dropna(subset=["Open", "High", "Low", "Close"]).copy()

    df_4h = (
        df_1h.resample("4h")
        .agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"})
        .dropna()
    )
    if len(df_4h) < 12:
        return None

    price = float(df_5m["Close"].iloc[-1])
    prev_close = float(df_5m["Close"].iloc[-2]) if len(df_5m) >= 2 else price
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

    day_open = float(df_5m["Open"].iloc[0])
    gap_pct = abs((price - day_open) / day_open * 100.0) if day_open > 0 else 0.0
    gap_guard_ok = gap_pct <= 8.0

    ema50_4h = float(df_4h["Close"].ewm(span=min(50, len(df_4h)), adjust=False).mean().iloc[-1])
    trend_4h_ok = price >= ema50_4h * 0.94

    vwap_5m = compute_vwap(df_5m.tail(78))
    above_vwap = price >= vwap_5m * 0.995

    avg_vol = float(df_5m["Volume"].tail(20).mean() or 0.0)
    curr_vol = float(df_5m["Volume"].iloc[-1] or 0.0)
    rvol = round(curr_vol / avg_vol, 2) if avg_vol > 0 else 0.0
    rvol_ok = rvol >= 1.2

    p_lows, p_highs = find_pivots(df_4h.iloc[:-1], left=2, right=2)
    ref_low = p_lows[-1][1] if p_lows else float(df_4h["Low"].iloc[-12:-1].min())
    ref_high = p_highs[-1][1] if p_highs else float(df_4h["High"].iloc[-12:-1].max())

    recent_4h = df_4h.iloc[-8:]
    swept_low = float(recent_4h["Low"].min()) < ref_low
    closed_above_low = float(df_4h["Close"].iloc[-1]) > ref_low
    sweep_confirmed = bool(swept_low and closed_above_low)

    _, p5_highs = find_pivots(df_5m.iloc[:-2], left=2, right=2)
    last_minor_high = p5_highs[-1][1] if p5_highs else float(df_5m["High"].iloc[-12:-2].max())
    bos_5m = bool(price > last_minor_high)

    fvg = detect_fvg_bull(df_5m.tail(45), max_age_bars=32)
    in_fvg = False
    retest_ok = False
    if fvg:
        in_fvg = (fvg["bottom"] * 0.997) <= price <= (fvg["top"] * 1.008)
        recent_low_5m = float(df_5m["Low"].tail(6).min())
        retest_ok = recent_low_5m <= fvg["top"] and price >= fvg["bottom"]

    stop = round(min(ref_low, fvg["bottom"] if fvg else ref_low) * 0.995, 2)
    target = round(ref_high * 0.998, 2) if ref_high > price else round(price * 1.03, 2)
    risk = max(price - stop, 0.0001)
    reward = max(target - price, 0.0)
    rr = round(reward / risk, 2) if risk > 0 else 0.0

    invalidated = price < stop
    quality_pass = bool(gap_guard_ok and trend_4h_ok and above_vwap and rvol_ok)

    if invalidated:
        stage = "EXIT"
        stage_ar = "خروج / كسر الوقف"
        score = 0
    elif sweep_confirmed and bos_5m and fvg and (in_fvg or retest_ok) and quality_pass and rr >= 1.1:
        stage = "ENTRY"
        stage_ar = "إشارة دخول (FVG + RVOL/VWAP)"
        score = 98
    elif sweep_confirmed and bos_5m and fvg and trend_4h_ok:
        stage = "PREP"
        stage_ar = "تجهيز (انتظار عودة لـ FVG)"
        score = 82 if quality_pass else 72
    elif sweep_confirmed:
        stage = "SWEEP"
        stage_ar = "سحب سيولة 4H مؤكد"
        score = 60
    else:
        stage = "WAIT"
        stage_ar = "مراقبة"
        score = 20

    is_hot = stage in ("ENTRY", "PREP", "EXIT")
    return {
        "symbol": clean_sym,
        "name_ar": name_ar,
        "market": market,
        "price": round(price, 2),
        "change_pct": round(chg_pct, 2),
        "price_source": price_source,
        "priority_hot": is_hot or priority_hot,
        "rvol": rvol,
        "vwap_5m": round(vwap_5m, 2),
        "above_vwap": above_vwap,
        "trend_4h_ok": trend_4h_ok,
        "gap_guard_ok": gap_guard_ok,
        "stage": stage,
        "stage_ar": stage_ar,
        "score": score,
        "sweep_4h": sweep_confirmed,
        "ref_low_4h": round(ref_low, 2),
        "ref_high_4h": round(ref_high, 2),
        "bos_5m": bos_5m,
        "fvg": fvg,
        "stop": stop,
        "target": target,
        "rr": rr,
    }


def append_entry_history(rows, ts_utc: str, path: str = "signals_history.csv"):
    entries = [r for r in rows if r.get("stage") == "ENTRY"]
    if not entries:
        return
    file_exists = os.path.exists(path)
    fields = [
        "ts_utc", "market", "symbol", "name_ar", "price",
        "rvol", "vwap_5m", "stop", "target", "rr", "score"
    ]
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if not file_exists:
            w.writeheader()
        for r in entries:
            w.writerow({
                "ts_utc": ts_utc,
                "market": r["market"],
                "symbol": r["symbol"],
                "name_ar": r["name_ar"],
                "price": r["price"],
                "rvol": r["rvol"],
                "vwap_5m": r["vwap_5m"],
                "stop": r["stop"],
                "target": r["target"],
                "rr": r["rr"],
                "score": r["score"],
            })


def send_telegram_entries(rows, ts_utc: str):
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        return
    entries = [r for r in rows if r.get("stage") == "ENTRY"][:8]
    if not entries:
        return
    lines = [f"🚨 <b>TURKI Sweep-FVG ENTRY</b> ({ts_utc})"]
    for r in entries:
        lines.append(
            f"• <b>{r['symbol']}</b> [{r['market']}] — سعر {r['price']} | وقف {r['stop']} | هدف {r['target']} | RVOL {r['rvol']}x | R:R 1:{r['rr']}"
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
    finnhub_key = os.environ.get("FINNHUB_API_KEY", "").strip()
    prev_rows, prev_cycle = load_previous_state()
    cycle = prev_cycle + 1
    refresh_cold = (cycle % COLD_REFRESH_EVERY == 1) or (not prev_rows)

    tasks = []
    cached_results = {}

    for mkt, syms in (("SA", sa_syms), ("US", us_syms)):
        for sym in syms:
            clean = sym.replace(".SR", "")
            key = f"{mkt}:{clean}"
            prev = prev_rows.get(key)
            is_hot = bool(prev and prev.get("stage") in ("ENTRY", "PREP", "EXIT"))
            if is_hot or refresh_cold or not prev:
                tasks.append((sym, mkt, is_hot))
            else:
                prev_copy = dict(prev)
                prev_copy["priority_hot"] = False
                cached_results[key] = prev_copy

    sa_rows, us_rows = [], []
    for key, row in cached_results.items():
        if row.get("market") == "SA":
            sa_rows.append(row)
        else:
            us_rows.append(row)

    with ThreadPoolExecutor(max_workers=6) as ex:
        futures = {
            ex.submit(analyze_symbol, sym, mkt, finnhub_key, is_hot): (sym, mkt, is_hot)
            for sym, mkt, is_hot in tasks
        }
        for fut in as_completed(futures):
            sym, mkt, is_hot = futures[fut]
            clean = sym.replace(".SR", "")
            key = f"{mkt}:{clean}"
            try:
                res = fut.result()
                if res:
                    if res["market"] == "SA":
                        sa_rows.append(res)
                    else:
                        us_rows.append(res)
                elif key in prev_rows:
                    row = dict(prev_rows[key])
                    if row.get("market") == "SA":
                        sa_rows.append(row)
                    else:
                        us_rows.append(row)
            except Exception:
                if key in prev_rows:
                    row = dict(prev_rows[key])
                    if row.get("market") == "SA":
                        sa_rows.append(row)
                    else:
                        us_rows.append(row)

    sa_rows.sort(key=lambda x: (x["score"], x["rr"]), reverse=True)
    us_rows.sort(key=lambda x: (x["score"], x["rr"]), reverse=True)

    ts_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    payload = {
        "updated_at": ts_utc,
        "cycle": cycle,
        "cold_refresh": refresh_cold,
        "strategy": "4H Sweep + 5m BOS + FVG Retest (Tiered Hot/Cold Refresh)",
        "SA": sa_rows,
        "US": us_rows,
    }

    with open("signals.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump({"cycle": cycle, "updated_at": ts_utc}, f, ensure_ascii=False, indent=2)

    all_rows = sa_rows + us_rows
    append_entry_history(all_rows, ts_utc, "signals_history.csv")
    send_telegram_entries(all_rows, ts_utc)
    print(f"Cycle {cycle} (cold={refresh_cold}) -> scanned={len(tasks)}, SA={len(sa_rows)}, US={len(us_rows)}")


if __name__ == "__main__":
    main()
