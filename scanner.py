import json
import os
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import yfinance as yf

# قوائم الأسهم الافتراضية (يمكنك تعديلها أو إضافة رموزك مباشرة)
SA_SYMBOLS = [
    "1120.SR", "2222.SR", "2010.SR", "1180.SR", "2381.SR", "3008.SR",
    "4200.SR", "7030.SR", "1211.SR", "4002.SR", "4190.SR", "1150.SR"
]

US_SYMBOLS = [
    "AAPL", "NVDA", "TSLA", "MSFT", "META", "AMZN", "GOOGL",
    "PLTR", "AMD", "AVGO", "SMCI", "CRWD", "MSTR", "INUV", "WFF", "YMAT"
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


def find_pivots(df: pd.DataFrame, left: int = 3, right: int = 3):
    lows = df["Low"].values
    highs = df["High"].values
    pivot_lows = []
    pivot_highs = []
    for i in range(left, len(df) - right):
        win_l = lows[i - left : i + right + 1]
        win_h = highs[i - left : i + right + 1]
        if lows[i] == np.min(win_l):
            pivot_lows.append((i, float(lows[i])))
        if highs[i] == np.max(win_h):
            pivot_highs.append((i, float(highs[i])))
    return pivot_lows, pivot_highs


def detect_fvg_bull(df: pd.DataFrame):
    """اكتشاف آخر فجوة قيمة عادلة صاعدة (Bullish FVG) بين شمعة i-2 و i."""
    if len(df) < 5:
        return None
    for i in range(len(df) - 1, 2, -1):
        low_curr = float(df["Low"].iloc[i])
        high_prev2 = float(df["High"].iloc[i - 2])
        if low_curr > high_prev2:
            gap_pct = (low_curr - high_prev2) / high_prev2 * 100.0 if high_prev2 > 0 else 0
            if gap_pct >= 0.08:
                return {
                    "bottom": round(high_prev2, 4),
                    "top": round(low_curr, 4),
                    "mid": round((high_prev2 + low_curr) / 2.0, 4),
                    "bar_idx": int(i),
                    "bars_ago": int(len(df) - 1 - i),
                }
    return None


def analyze_symbol(ticker: str, market: str):
    clean_sym = ticker.replace(".SR", "")
    name_ar = SA_NAMES.get(clean_sym, clean_sym)

    try:
        # 1) الإطار الأعلى: 1h (لتجميع 4H عند عدم توفر 4h مباشرة في yfinance)
        df_1h = yf.download(ticker, period="30d", interval="1h", progress=False, auto_adjust=False)
        df_5m = yf.download(ticker, period="5d", interval="5m", progress=False, auto_adjust=False)
    except Exception:
        return None

    if df_1h is None or df_1h.empty or len(df_1h) < 40:
        return None
    if df_5m is None or df_5m.empty or len(df_5m) < 40:
        return None

    # تسطيح الأعمدة إذا كانت MultiIndex
    if isinstance(df_1h.columns, pd.MultiIndex):
        df_1h.columns = [c[0] for c in df_1h.columns]
    if isinstance(df_5m.columns, pd.MultiIndex):
        df_5m.columns = [c[0] for c in df_5m.columns]

    df_1h = df_1h.dropna(subset=["Open", "High", "Low", "Close"]).copy()
    df_5m = df_5m.dropna(subset=["Open", "High", "Low", "Close"]).copy()

    # إعادة تجميع 4H من 1H
    df_4h = (
        df_1h.resample("4h")
        .agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"})
        .dropna()
    )
    if len(df_4h) < 15:
        return None

    price = float(df_5m["Close"].iloc[-1])
    prev_close = float(df_5m["Close"].iloc[-2]) if len(df_5m) >= 2 else price
    chg_pct = ((price - prev_close) / prev_close * 100.0) if prev_close > 0 else 0.0

    # --- الخطوة 1: سحب السيولة على 4H (Liquidity Sweep) ---
    p_lows, p_highs = find_pivots(df_4h.iloc[:-1], left=2, right=2)
    ref_low = p_lows[-1][1] if p_lows else float(df_4h["Low"].iloc[-10:-1].min())
    ref_high = p_highs[-1][1] if p_highs else float(df_4h["High"].iloc[-10:-1].max())

    recent_4h = df_4h.iloc[-4:]
    swept_low = float(recent_4h["Low"].min()) < ref_low
    closed_above_low = float(df_4h["Close"].iloc[-1]) > ref_low
    sweep_confirmed = bool(swept_low and closed_above_low)

    # --- الخطوة 2: تحول الهيكل (BOS/MSS) على 5m ---
    p5_lows, p5_highs = find_pivots(df_5m.iloc[:-2], left=2, right=2)
    last_minor_high = p5_highs[-1][1] if p5_highs else float(df_5m["High"].iloc[-12:-2].max())
    recent_5m_close = float(df_5m["Close"].iloc[-1])
    bos_5m = bool(recent_5m_close > last_minor_high)

    # --- الخطوة 3: فجوة القيمة العادلة (FVG) صاعدة على 5m ---
    fvg = detect_fvg_bull(df_5m.tail(35))
    in_fvg = False
    retest_ok = False
    if fvg:
        in_fvg = (fvg["bottom"] * 0.998) <= price <= (fvg["top"] * 1.005)
        recent_low_5m = float(df_5m["Low"].tail(5).min())
        retest_ok = recent_low_5m <= fvg["top"] and price >= fvg["bottom"]

    # --- الخطوة 4: تحديد الحالة والوقف والهدف ---
    stop = round(min(ref_low, fvg["bottom"] if fvg else ref_low) * 0.995, 2)
    target = round(ref_high * 0.998, 2) if ref_high > price else round(price * 1.03, 2)
    risk = max(price - stop, 0.0001)
    reward = max(target - price, 0.0)
    rr = round(reward / risk, 2) if risk > 0 else 0.0

    # شروط الخروج / الإلغاء
    invalidated = price < stop

    if invalidated:
        stage = "EXIT"
        stage_ar = "خروج / كسر الوقف"
        score = 0
    elif sweep_confirmed and bos_5m and fvg and (in_fvg or retest_ok):
        stage = "ENTRY"
        stage_ar = "إشارة دخول (اختبار FVG)"
        score = 95
    elif sweep_confirmed and bos_5m and fvg:
        stage = "PREP"
        stage_ar = "تجهيز (انتظار عودة لـ FVG)"
        score = 80
    elif sweep_confirmed:
        stage = "SWEEP"
        stage_ar = "سحب سيولة 4H مؤكد"
        score = 60
    else:
        stage = "WAIT"
        stage_ar = "مراقبة"
        score = 20

    # حجم نسبي تقريبي على 5m
    avg_vol = float(df_5m["Volume"].tail(20).mean() or 0)
    curr_vol = float(df_5m["Volume"].iloc[-1] or 0)
    rvol = round(curr_vol / avg_vol, 2) if avg_vol > 0 else 0.0

    return {
        "symbol": clean_sym,
        "name_ar": name_ar,
        "market": market,
        "price": round(price, 2),
        "change_pct": round(chg_pct, 2),
        "rvol": rvol,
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


def main():
    sa_rows = []
    us_rows = []

    for sym in SA_SYMBOLS:
        res = analyze_symbol(sym, "SA")
        if res:
            sa_rows.append(res)

    for sym in US_SYMBOLS:
        res = analyze_symbol(sym, "US")
        if res:
            us_rows.append(res)

    sa_rows.sort(key=lambda x: (x["score"], x["rr"]), reverse=True)
    us_rows.sort(key=lambda x: (x["score"], x["rr"]), reverse=True)

    payload = {
        "updated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "strategy": "4H Sweep + 5m BOS + FVG Retest",
        "SA": sa_rows,
        "US": us_rows,
    }

    with open("signals.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print(f"Saved signals.json -> SA: {len(sa_rows)}, US: {len(us_rows)}")


if __name__ == "__main__":
    main()
