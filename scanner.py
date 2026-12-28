import csv
import json
import os
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd

import double_bottom
import strategy as st

STAGE_COLORS = {"ENTRY": "green", "PREP": "blue", "SWEEP": "yellow", "WAIT": "gray"}
EXIT_MODE = "full_tp"
MAX_RVOL_CAP = st.MAX_RVOL
DEDUP_WINDOW_HOURS = float(os.environ.get("HISTORY_DEDUP_HOURS", "4.0"))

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


def analyze_symbol(ticker: str, market: str):
    clean_sym = ticker.replace(".SR", "")
    m5 = st.fetch(ticker, "60d", "5m", 5)
    h1 = st.fetch(ticker, "6mo", "1h", 60)
    if len(m5) < 100 or len(h1) < 100:
        return None
    d = st.build_signals(m5, h1, market)
    last = d.iloc[-1]
    price = float(last["close"])

    prev_days = m5[m5.index.date < m5.index[-1].date()]
    prev_close = float(prev_days["close"].iloc[-1]) if len(prev_days) else price
    fresh = pd.Timestamp.now(tz=m5.index.tz) - m5.index[-1] <= pd.Timedelta(minutes=30)
    recent_sweep = any(
        k == "sweep" and pd.Timedelta(0) <= m5.index[-1] - ready <= st.ZONE_TTL
        for ready, _, _, k in st.zones_4h(h1)
    )

    if last["entry"] and fresh:
        stage, stage_ar, score = "ENTRY", "إشارة دخول", 98
    elif last["prep"]:
        stage, stage_ar, score = "PREP", "تجهيز", 78
    elif recent_sweep and last["trend"] == 1:
        stage, stage_ar, score = "SWEEP", "سحب H", 60
    else:
        stage, stage_ar, score = "WAIT", "مراقبة", 20

    def num(v):
        return round(float(v), 4) if pd.notna(v) else None

    rvol_raw = round(float(last["rvol"]), 2)
    return {
        "symbol": clean_sym,
        # الاختبار كان على الأمريكي فقط
        "double_bottom": double_bottom.latest(ticker, market) if market == "US" else None,
        "name_ar": SA_NAMES.get(clean_sym, clean_sym),
        "market": market,
        "price": round(price, 4),
        "change_pct": round((price / prev_close - 1) * 100, 2),
        "price_source": "yfinance",
        "bar_time": str(m5.index[-1]),
        "rvol": min(rvol_raw, st.MAX_RVOL),
        "rvol_raw": rvol_raw,
        "rvol_anomaly": rvol_raw > st.MAX_RVOL,
        "low_price_flag": price < st.MIN_PRICE[market],
        "trend_1h_ok": bool(last["trend"] == 1),
        "regime_1h": detect_regime_1h(h1),
        "matched_strategy": "mtf_zone_fvg",
        "regime_favored": False,
        "sweep_4h": recent_sweep,
        "bos_5m": bool(last["bos_5m"]),
        "fvg": {"bottom": num(d["high"].iloc[-3]), "top": num(last["low"])} if last["fvg_5m"] else None,
        "stage": stage,
        "stage_ar": stage_ar,
        "score": score,
        "exit_mode": "full_tp",
        "row_color": STAGE_COLORS[stage],
        "stop": num(last["stop"]),
        "tp1": None,
        "target": num(last["target"]),
        "cost_r": num(last["cost_r"]),
        "zone_low": num(last["zone_low"]),
        "zone_high": num(last["zone_high"]),
        "ema50_1h": num(last["ema50_1h"]),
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
        with open(path, encoding="utf-8") if os.path.exists(path) else open(os.devnull) as hf:
            if any(h["market"] == r["market"] and h["symbol"] == r["symbol"] and float(h["price"] or 0) == r["price"] for h in csv.DictReader(hf)):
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
    sa_rows, us_rows = [], []

    tasks = [(s, "SA") for s in sa_syms] + [(s, "US") for s in us_syms]
    with ThreadPoolExecutor(max_workers=8) as ex:
        futures = {
            ex.submit(analyze_symbol, sym, mkt): (sym, mkt)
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
            except Exception as e:
                print(f"{futures[fut][0]}: {e}")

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
        "discovery_source": "off",
    }

    ts_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    payload = {
        "updated_at": ts_utc,
        "strategy": "4H Zone + 1H EMA50 + 5M FVG/BOS (full_tp)",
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
        f"Saved {out_path} ({EXIT_MODE}) -> SA: {len(sa_rows)}, "
        f"US: {len(us_rows)}, ENTRY: {summary['entry_count']}, "
        f"RVOL_ANOMALIES: {summary['rvol_anomaly_count']}"
    )


if __name__ == "__main__":
    main()
