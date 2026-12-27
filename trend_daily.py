"""تتبع الاتجاه على اليومي (أمريكي). القواعد مثبتة قبل الاختبار:
دخول: إغلاق فوق أعلى قمة لآخر 50 يوم. خروج: إغلاق تحت (أعلى إغلاق منذ الدخول - 3 ATR20).
التنفيذ في افتتاح اليوم التالي. آخر سنتين محجوبة.
python trend_daily.py          -> التطوير
python trend_daily.py --final  -> الحكم (مرة واحدة)
"""
import sys

import numpy as np
import pandas as pd

import strategy as st
from scanner import load_watchlist

ENTRY_DAYS, ATR_DAYS, ATR_MULT, HOLDOUT_YEARS = 50, 20, 3.0, 2


def run(d, cost):
    """العائد اليومي للسهم داخل الاستراتيجية (صفر وأنت خارجها) وعوائد الصفقات المغلقة."""
    o, c = d["open"].values, d["close"].values
    high = d["high"].shift(1).rolling(ENTRY_DAYS).max().values
    a = st.atr(d, ATR_DAYS).values
    ret, trades = np.zeros(len(d)), []
    held, order, top, buy = False, None, 0.0, 0.0
    for i in range(1, len(d)):
        if order == "buy":
            held, buy, top = True, o[i], c[i]
            ret[i] = c[i] / o[i] - 1 - cost
        elif order == "sell":
            held = False
            ret[i] = o[i] / c[i - 1] - 1 - cost
            trades.append(o[i] * (1 - cost) / (buy * (1 + cost)) - 1)
        elif held:
            ret[i] = c[i] / c[i - 1] - 1
        order = None
        if held:
            top = max(top, c[i])
            if c[i] < top - ATR_MULT * a[i]:
                order = "sell"
        elif c[i] > high[i] and a[i] > 0:
            order = "buy"
    return pd.Series(ret, index=d.index), trades


def stats(name, r):
    eq = (1 + r).cumprod()
    years = (r.index[-1] - r.index[0]).days / 365.25
    cagr = eq.iloc[-1] ** (1 / years) - 1
    dd = (eq / eq.cummax().clip(lower=1) - 1).min()
    sharpe = r.mean() / r.std() * np.sqrt(252) if r.std() else 0.0
    print(f"{name:<14}{cagr * 100:>9.1f}{dd * 100:>10.1f}{sharpe:>8.2f}{cagr / -dd if dd else 0:>10.2f}")


def main():
    final = "--final" in sys.argv
    _, us = load_watchlist()
    strat, hold, trades, failed = {}, {}, [], []
    split = (pd.Timestamp.now(tz="America/New_York") - pd.DateOffset(years=HOLDOUT_YEARS)).normalize()

    def part(x):
        return x[x.index >= split] if final else x[x.index < split]

    for t in us:
        try:
            d = st.fetch(t, "10y", "1d", 1440)
            d = d if final else d[d.index < split]
            if len(d) < 300:
                failed.append(t)
                continue
            r, _ = run(d, st.COST_BPS["US"] / 10000)
            _, tr = run(part(d), st.COST_BPS["US"] / 10000)
            strat[t], hold[t] = part(r), part(d["close"].pct_change())
            trades += tr
        except Exception as e:
            failed.append(f"{t}: {e}")

    s, h = pd.DataFrame(strat), pd.DataFrame(hold)
    # وزن متساوٍ على الأسهم المتوفرة في كل يوم
    s, h = s.where(h.notna()).mean(axis=1).dropna(), h.mean(axis=1).dropna()
    print(f"=== US trend daily ({'final' if final else 'development'}) {s.index[0].date()} -> {s.index[-1].date()} ===")
    print(f"{'':<14}{'yearly%':>9}{'maxDD%':>10}{'sharpe':>8}{'ret/DD':>10}")
    stats("strategy", s)
    stats("buy_and_hold", h.loc[s.index])
    if trades:
        t = np.array(trades)
        print(f"trades={len(t)} win%={(t > 0).mean() * 100:.1f} avg_trade%={t.mean() * 100:.2f}")
    print("symbols:", len(strat), "failed:", failed)


if __name__ == "__main__":
    main()
