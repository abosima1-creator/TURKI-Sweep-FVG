"""إشارة القاع المزدوج على آخر شمعة يومية مغلقة (تجريبية: لم تجتز معيار الاختبار)."""
import numpy as np

import strategy as st


def check(d, i):
    """نفس شروط patterns.py عند الشمعة i. يرجع الوقف أو None."""
    o, h, l, c = (d[x].values for x in ("open", "high", "low", "close"))
    x = st.atr(d).values[i - 1]
    if i < 50 or not (x > 0 and c[i] > o[i]):
        return None
    p = i - 40 + int(np.argmin(l[i - 40:i - 20]))
    q = i - 15 + int(np.argmin(l[i - 15:i - 2]))
    neck = h[p + 1:q].max()
    ok = (abs(l[p] - l[q]) <= 0.5 * x and neck - max(l[p], l[q]) >= 2 * x
          and l[q + 1:i + 1].min() > l[q] and c[i] > neck >= c[q:i].max())
    return float(l[q]) if ok else None


def latest(ticker, market):
    d = st.fetch(ticker, "1y", "1d", 1440)
    if len(d) < 60:
        return None
    stop = check(d, len(d) - 1)
    if stop is None:
        return None
    # الدخول الفعلي بافتتاح اليوم التالي؛ الأرقام هنا تقديرية من الإغلاق
    close = float(d["close"].iat[-1])
    risk = close - stop
    cost = 2 * st.COST_BPS[market] / 10000 * close
    if risk <= 0 or close < st.MIN_PRICE[market] or cost > st.MAX_COST_R * risk:
        return None
    return {"date": str(d.index[-1].date()), "stop": round(stop, 2), "target": round(close + 2 * risk, 2)}
