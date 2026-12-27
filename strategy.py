"""منطق الاستراتيجية الموحد: يستخدمه الماسح والباك تست والتقييم."""
import os
import numpy as np
import pandas as pd
import yfinance as yf

RR = float(os.environ.get("MTF_RR", "2.0"))
SL_ATR_1H = float(os.environ.get("MTF_SL_ATR_MULT", "1.0"))
ZONE_TTL = pd.Timedelta(hours=int(os.environ.get("MTF_ZONE_TTL_HOURS", "48")))
MIN_RVOL = float(os.environ.get("MIN_ENTRY_RVOL", "1.2"))
MAX_RVOL = float(os.environ.get("MAX_RVOL_CAP", "10"))
MIN_PRICE = {"SA": float(os.environ.get("MIN_SA_PRICE", "10")), "US": float(os.environ.get("MIN_US_PRICE", "5"))}
# تكلفة الجهة الواحدة بنقاط الأساس: عمولة + انزلاق (عدّلها حسب وسيطك)
COST_BPS = {"SA": float(os.environ.get("SA_COST_BPS", "22.8")), "US": float(os.environ.get("US_COST_BPS", "5"))}
MAX_COST_R = float(os.environ.get("MAX_COST_R", "0.25"))
MAX_HOLD = int(os.environ.get("BT_MAX_HOLD_BARS", "240"))


def fetch(ticker, period, interval, minutes):
    """شموع مغلقة فقط. Ticker.history آمن أكثر من yf.download مع الخيوط."""
    df = yf.Ticker(ticker).history(period=period, interval=interval, auto_adjust=False)
    if df is None or df.empty:
        return pd.DataFrame()
    df = df.rename(columns=str.lower)[["open", "high", "low", "close", "volume"]]
    df = df.dropna(subset=["open", "high", "low", "close"]).sort_index()
    now = pd.Timestamp.now(tz=df.index.tz)
    return df[df.index + pd.Timedelta(minutes=minutes) <= now]


def atr(df, n=14):
    pc = df["close"].shift(1)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1).max(axis=1)
    return tr.rolling(n).mean()


def zones_4h(h1):
    h4 = h1.resample("4h").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    prev_low = h4["low"].shift(1).rolling(20).min()
    sweep = (h4["low"] < prev_low) & (h4["close"] > prev_low) & (h4["close"] > h4["open"])
    gap_low = h4["high"].shift(2)
    fvg = h4["low"] > gap_low
    out = []
    for i, ts in enumerate(h4.index):
        ready = ts + pd.Timedelta(hours=4)
        if sweep.iloc[i]:
            out.append((ready, float(h4["low"].iloc[i]), float(max(h4["open"].iloc[i], h4["close"].iloc[i])), "sweep"))
        if fvg.iloc[i]:
            out.append((ready, float(gap_low.iloc[i]), float(h4["low"].iloc[i]), "fvg"))
    return out


def build_signals(m5, h1, market):
    """كل صف يعتمد فقط على ما كان معروفاً عند إغلاق شمعة الخمس دقائق."""
    d = m5.copy()
    closed_at = d.index + pd.Timedelta(minutes=5)

    hourly = pd.DataFrame({
        "trend": (h1["close"] > h1["close"].ewm(span=50, adjust=False).mean()).astype(float),
        "ema50_1h": h1["close"].ewm(span=50, adjust=False).mean(),
        "atr_1h": atr(h1),
    })
    hourly.index = h1.index + pd.Timedelta(hours=1)
    aligned = hourly.reindex(closed_at, method="ffill")
    for col in aligned:
        d[col] = aligned[col].values

    d["zone_low"], d["zone_high"], d["zone_kind"] = np.nan, np.nan, None
    for ready, lo, hi, kind in zones_4h(h1):
        hit = (closed_at >= ready) & (closed_at <= ready + ZONE_TTL) & (d["close"] >= lo) & (d["close"] <= hi)
        d.loc[hit, ["zone_low", "zone_high", "zone_kind"]] = [lo, hi, kind]

    avg_vol = d["volume"].replace(0, np.nan).rolling(20, min_periods=10).mean().shift(1)
    d["rvol"] = (d["volume"] / avg_vol).fillna(0.0)
    d["fvg_5m"] = d["low"] > d["high"].shift(2)
    d["bos_5m"] = d["close"] > d["high"].shift(1).rolling(8).max()

    d["stop"] = d["close"] - SL_ATR_1H * d["atr_1h"]
    d["target"] = d["close"] + RR * (d["close"] - d["stop"])
    d["cost_r"] = 2 * COST_BPS[market] / 10000 * d["close"] / (d["close"] - d["stop"])

    d["prep"] = (d["trend"] == 1) & d["zone_low"].notna() & (d["close"] >= MIN_PRICE[market])
    d["entry"] = (
        d["prep"] & d["fvg_5m"] & d["bos_5m"]
        & d["rvol"].between(MIN_RVOL, MAX_RVOL)
        & (d["cost_r"] <= MAX_COST_R)
    )
    return d


def simulate_exit(bars, entry, stop, target, market):
    """يرجع (R بعد التكلفة، السبب) أو None إذا الصفقة ما زالت مفتوحة."""
    risk = entry - stop
    if risk <= 0:
        return None
    c = COST_BPS[market] / 10000

    def net(px):
        return (px * (1 - c) - entry * (1 + c)) / risk

    window = bars.iloc[:MAX_HOLD]
    for o, h, l in zip(window["open"], window["high"], window["low"]):
        if l <= stop:  # لو انلمس الاثنين بنفس الشمعة نفترض الوقف أولاً
            return net(min(o, stop)), "stop"
        if h >= target:
            return net(target), "target"
    if len(window) == MAX_HOLD:
        return net(window["close"].iloc[-1]), "time"
    return None
