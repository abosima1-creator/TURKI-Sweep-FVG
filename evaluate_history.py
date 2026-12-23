import csv
import os
import yfinance as yf


def evaluate_history(path: str = "signals_history.csv"):
    if not os.path.exists(path):
        print("No signals_history.csv found.")
        return
    with open(path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        print("signals_history.csv is empty.")
        return

    wins = losses = open_trades = 0
    r_values = []
    for r in rows:
        sym = r["symbol"] + (".SR" if r["market"] == "SA" else "")
        entry = float(r["price"])
        stop = float(r["stop"])
        target = float(r["target"])
        risk = max(entry - stop, 1e-4)
        try:
            df = yf.download(sym, period="5d", interval="5m", progress=False, auto_adjust=False)
            if df is None or df.empty:
                open_trades += 1
                continue
            hi = float(df["High"].max())
            lo = float(df["Low"].min())
            if lo <= stop:
                losses += 1
                r_values.append(-1.0)
            elif hi >= target:
                wins += 1
                r_values.append((target - entry) / risk)
            else:
                open_trades += 1
        except Exception:
            open_trades += 1

    closed = wins + losses
    win_rate = (wins / closed * 100.0) if closed > 0 else 0.0
    avg_r = (sum(r_values) / len(r_values)) if r_values else 0.0
    print(f"Total={len(rows)} | Closed={closed} | Wins={wins} | Losses={losses} | Open={open_trades}")
    print(f"Win Rate={win_rate:.2f}% | Avg R={avg_r:.2f}R")


if __name__ == "__main__":
    evaluate_history()
