"""باك تست بنفس دالة إشارة الماسح (فريم 5 دقائق؛ بقي اسم الملف كما هو)."""
import json
import os
from datetime import datetime, timezone

import strategy as st
from scanner import load_watchlist


def summarize(rs):
    wins = sum(r for r in rs if r > 0)
    losses = -sum(r for r in rs if r < 0)
    n = len(rs)
    return {
        "trades": n,
        "win_rate_pct": round(sum(r > 0 for r in rs) / n * 100, 2) if n else 0.0,
        "avg_r": round(sum(rs) / n, 3) if n else 0.0,
        "total_r": round(sum(rs), 3),
        "profit_factor": round(wins / losses, 2) if losses else None,
    }


def main():
    sa, us = load_watchlist()
    results, failed = {"SA": [], "US": []}, []
    for ticker, market in [(s, "SA") for s in sa] + [(s, "US") for s in us]:
        try:
            m5 = st.fetch(ticker, "60d", "5m", 5)
            h1 = st.fetch(ticker, "6mo", "1h", 60)
            if len(m5) < 100 or len(h1) < 100:
                failed.append(ticker)
                continue
            d = st.build_signals(m5, h1, market)
            busy_until = 0
            for i in range(len(d) - 1):
                if i < busy_until or not d["entry"].iloc[i]:
                    continue
                row = d.iloc[i]
                future = d.iloc[i + 1:]
                out = st.simulate_exit(future, row["close"], row["stop"], row["target"], market)
                if out is None:
                    break
                results[market].append(float(out[0]))
                # صفقة واحدة للسهم في الوقت نفسه
                hit = (future["low"] <= row["stop"]) | (future["high"] >= row["target"])
                held = int(hit.values.argmax()) + 1 if hit.iloc[:st.MAX_HOLD].any() else st.MAX_HOLD
                busy_until = i + held + 1
        except Exception as e:
            failed.append(f"{ticker}: {e}")

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "all": summarize(results["SA"] + results["US"]),
        "by_market": {m: summarize(r) for m, r in results.items()},
        "failed_tickers": failed,
    }
    path = "src/backtest_15m_report.json" if os.path.isdir("src") else "backtest_15m_report.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
