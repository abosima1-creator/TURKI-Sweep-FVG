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

    wins = losses = open_trades = skipped = 0
    r_values = []
    for r in rows:
        try:
            entry = float(r.get("price") or 0)
            stop = float(r.get("stop") or 0)
            target = float(r.get("target") or 0)
        except ValueError:
            skipped += 1
            continue
        if entry <= 0 or stop <= 0 or target <= entry or stop >= entry:
            skipped += 1
            continue

        sym = r["symbol"] + (".SR" if r["market"] == "SA" else "")
        risk = max(entry - stop, 1e-4)
        try:
            df = yf.download(sym, period="5d", interval="5m", progress=False, auto_adjust=False, threads=False)
            if df is None or df.empty:
                open_trades += 1
                continue
            if hasattr(df.columns, "nlevels") and df.columns.nlevels > 1:
                df.columns = df.columns.get_level_values(0)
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
    print(f"Total={len(rows)} | Closed={closed} | Wins={wins} | Losses={losses} | Open={open_trades} | Skipped={skipped}")
    print(f"Win Rate={win_rate:.2f}% | Avg R={avg_r:.2f}R")


if __name__ == "__main__":
    evaluate_history()
