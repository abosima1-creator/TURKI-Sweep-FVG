import csv
import os

import pandas as pd

import strategy as st


def evaluate_history(path="signals_history.csv"):
    if not os.path.exists(path):
        print("No signals_history.csv found.")
        return
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    rs, still_open, skipped = [], 0, 0
    for r in rows:
        try:
            entry, stop, target = float(r["price"]), float(r["stop"]), float(r["target"])
            ts = pd.Timestamp(r["ts_utc"].replace(" UTC", ""), tz="UTC")
            sym = r["symbol"] + (".SR" if r["market"] == "SA" else "")
            bars = st.fetch(sym, "60d", "5m", 5)
            out = st.simulate_exit(bars[bars.index >= ts], entry, stop, target, r["market"])
        except Exception:
            skipped += 1
            continue
        if out is None:
            still_open += 1
        else:
            rs.append(out[0])
    wins = sum(x > 0 for x in rs)
    print(f"Total={len(rows)} | Closed={len(rs)} | Wins={wins} | Open={still_open} | Skipped={skipped}")
    if rs:
        print(f"Win Rate={wins / len(rs) * 100:.2f}% | Avg R={sum(rs) / len(rs):.2f}R (بعد التكلفة)")


if __name__ == "__main__":
    evaluate_history()
