import json
import os
import urllib.request
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import yfinance as yf

DEFAULT_WATCHLIST = [
    ("1120.SR", "SA"), ("2222.SR", "SA"), ("2381.SR", "SA"), ("2010.SR", "SA"),
    ("AAPL", "US"), ("NVDA", "US"), ("MSFT", "US"), ("AMZN", "US"),
    ("PLTR", "US"), ("PANW", "US"), ("MU", "US"), ("TSLA", "US"),
]

SLIPPAGE_BPS = float(os.environ.get("BT_SLIPPAGE_BPS", "5.0"))
MAX_HOLD_BARS = int(os.environ.get("DISC_MAX_HOLD_BARS", "32"))
TRAIN_RATIO = 0.65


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


def load_watchlist(path: str = "watchlist.txt"):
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
            items.append((s, "SA" if s.endswith(".SR") else "US"))
    return items or DEFAULT_WATCHLIST


def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["ema20"] = d["close"].ewm(span=20, adjust=False).mean()
    d["ema50"] = d["close"].ewm(span=50, adjust=False).mean()

    delta = d["close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    d["rsi14"] = (100 - (100 / (1 + rs))).fillna(50.0)

    tr = pd.concat(
        [
            d["high"] - d["low"],
            (d["high"] - d["close"].shift(1)).abs(),
            (d["low"] - d["close"].shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)
    d["atr14"] = tr.rolling(14).mean()
    d["atr_pct"] = (d["atr14"] / d["close"].replace(0, np.nan)) * 100.0

    vol_avg = d["volume"].replace(0, np.nan).rolling(20).mean().shift(1)
    d["rvol"] = (d["volume"] / vol_avg).replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(0.0, 10.0)

    bb_mid = d["close"].rolling(20).mean()
    bb_std = d["close"].rolling(20).std()
    bb_up = bb_mid + 2.0 * bb_std
    bb_lo = bb_mid - 2.0 * bb_std
    d["bb_width"] = ((bb_up - bb_lo) / bb_mid.replace(0, np.nan)) * 100.0
    d["bb_squeeze"] = d["bb_width"] < d["bb_width"].rolling(40).quantile(0.25)

    d["prev_low20"] = d["low"].shift(1).rolling(20).min()
    d["prev_high20"] = d["high"].shift(1).rolling(20).max()
    d["prev_high8"] = d["high"].shift(1).rolling(8).max()

    # تصنيف سلوك السوق (Market Regime)
    d["regime"] = np.where(
        (d["close"] > d["ema50"]) & (d["ema20"] > d["ema50"]),
        "TREND_UP",
        np.where(d["bb_squeeze"], "SQUEEZE", "RANGE_OR_DOWN"),
    )
    return d


def strategy_signals(d: pd.DataFrame) -> dict[str, pd.Series]:
    # 1) سحب سيولة + انعكاس (Sweep Reversal)
    s_sweep = (d["low"] < d["prev_low20"]) & (d["close"] > d["prev_low20"]) & (d["close"] > d["open"]) & (d["rvol"] >= 1.2)
    # 2) كسر هيكل + اتجاه (Trend Breakout)
    s_breakout = (d["close"] > d["ema50"]) & (d["close"] > d["prev_high20"]) & (d["rvol"] >= 1.5)
    # 3) ارتداد من متوسط 20 في اتجاه صاعد (EMA20 Pullback)
    s_pullback = (d["close"] > d["ema50"]) & (d["low"] <= d["ema20"]) & (d["close"] > d["ema20"]) & (d["rsi14"].between(45, 65))
    # 4) انفجار بعد انكماش تذبذب (Volatility Squeeze Breakout)
    s_squeeze = d["bb_squeeze"].shift(1).fillna(False) & (d["close"] > d["prev_high8"]) & (d["rvol"] >= 1.3)
    # 5) زخم RSI مع سيولة (Momentum Continuation)
    s_momentum = (d["ema20"] > d["ema50"]) & (d["rsi14"] > 55) & (d["rsi14"] < 72) & (d["close"] > d["open"]) & (d["rvol"] >= 1.5)

    return {
        "sweep_reversal": s_sweep,
        "trend_breakout": s_breakout,
        "ema20_pullback": s_pullback,
        "squeeze_breakout": s_squeeze,
        "momentum_cont": s_momentum,
    }


def simulate_signal_series(d: pd.DataFrame, sig: pd.Series, sl_mult: float = 1.5, rr: float = 2.0) -> list[tuple[int, float, str]]:
    results = []
    cooldown = -1
    for i in range(55, len(d) - 2):
        if i <= cooldown or not bool(sig.iloc[i]):
            continue
        atr = float(d["atr14"].iloc[i]) if pd.notna(d["atr14"].iloc[i]) else 0.0
        entry_raw = float(d["close"].iloc[i])
        if atr <= 0 or entry_raw <= 0:
            continue

        slip = entry_raw * (SLIPPAGE_BPS / 10000.0)
        entry = entry_raw + slip
        risk = sl_mult * atr
        stop = entry - risk
        target = entry + risk * rr

        r_val = 0.0
        end_i = min(len(d) - 1, i + MAX_HOLD_BARS)
        for j in range(i + 1, end_i + 1):
            lo = float(d["low"].iloc[j])
            hi = float(d["high"].iloc[j])
            if lo <= stop:
                r_val = ((stop - slip) - entry) / risk
                break
            if hi >= target:
                r_val = ((target - slip) - entry) / risk
                break
        else:
            r_val = ((float(d["close"].iloc[end_i]) - slip) - entry) / risk

        results.append((i, float(r_val), str(d["regime"].iloc[i])))
        cooldown = i + 6
    return results


def calc_metrics(r_list: list[float]) -> dict:
    if not r_list:
        return {"trades": 0, "win_rate": 0.0, "avg_r": 0.0, "total_r": 0.0, "pf": 0.0}
    arr = np.array(r_list, dtype=float)
    wins = arr[arr > 0]
    losses = arr[arr < 0]
    gw = float(wins.sum()) if len(wins) else 0.0
    gl = abs(float(losses.sum())) if len(losses) else 0.0
    pf = round(gw / gl, 2) if gl > 0 else (99.0 if gw > 0 else 0.0)
    return {
        "trades": int(len(arr)),
        "win_rate": round(float((arr > 0).mean() * 100.0), 2),
        "avg_r": round(float(arr.mean()), 3),
        "total_r": round(float(arr.sum()), 3),
        "pf": pf,
    }


def call_gemini_summary(summary_payload: dict) -> str:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        return "لم يتم العثور على GEMINI_API_KEY؛ تم الاكتفاء بالنتائج الرقمية."

    prompt = (
        "أنت محلل كمي. بناءً على نتائج اكتشاف الاستراتيجيات التالية (بيانات تدريب مقابل اختبار خارج العينة OOS)، "
        "لخص بالعربية في 4 نقاط مختصرة:\n"
        "1) أفضل استراتيجية متماسكة في OOS لكل سوق.\n"
        "2) الاستراتيجيات التي فشلت (Overfitting أو PF < 1).\n"
        "3) أفضل سلوك سوق (Regime) للتداول.\n"
        "4) توصية عملية واحدة للخطوة التالية.\n\n"
        f"{json.dumps(summary_payload, ensure_ascii=False)}"
    )
    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={api_key}"
    body = json.dumps({"contents": [{"parts": [{"text": prompt}]}]}).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data["candidates"][0]["content"]["parts"][0]["text"].strip()
    except Exception as e:
        return f"تعذر توليد ملخص Gemini: {e}"


def main():
    watchlist = load_watchlist("watchlist.txt")
    # نخزن النتائج لكل (سوق، استراتيجية) مع فصل التدريب و OOS
    buckets = {}

    for sym, mkt in watchlist:
        try:
            raw = yf.download(sym, period="60d", interval="1h", progress=False, auto_adjust=False, threads=False)
        except Exception:
            continue
        if raw is None or raw.empty or len(raw) < 100:
            continue
        d = compute_indicators(_normalize_ohlc(raw))
        split_idx = int(len(d) * TRAIN_RATIO)
        sigs = strategy_signals(d)

        for name, sig in sigs.items():
            res = simulate_signal_series(d, sig, sl_mult=1.5, rr=2.0)
            key = (mkt, name)
            b = buckets.setdefault(key, {"train": [], "oos": [], "by_regime": {}})
            for idx, r_val, reg in res:
                if idx < split_idx:
                    b["train"].append(r_val)
                else:
                    b["oos"].append(r_val)
                    b["by_regime"].setdefault(reg, []).append(r_val)

    rankings = {"US": [], "SA": []}
    for (mkt, name), b in buckets.items():
        m_train = calc_metrics(b["train"])
        m_oos = calc_metrics(b["oos"])
        reg_stats = {k: calc_metrics(v) for k, v in b["by_regime"].items()}
        rankings[mkt].append({
            "strategy": name,
            "train": m_train,
            "oos": m_oos,
            "oos_by_regime": reg_stats,
        })

    for mkt in rankings:
        rankings[mkt].sort(key=lambda x: (x["oos"]["pf"], x["oos"]["avg_r"]), reverse=True)

    output = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "timeframe": "1h (60d walk-forward 65/35)",
        "rankings": rankings,
    }
    output["ai_verdict"] = call_gemini_summary(rankings)

    out_path = "src/discovered_strategies.json" if os.path.isdir("src") else "discovered_strategies.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print(json.dumps(output["rankings"], ensure_ascii=False, indent=2))
    print("\n--- AI VERDICT ---\n" + output["ai_verdict"])


if __name__ == "__main__":
    main()
