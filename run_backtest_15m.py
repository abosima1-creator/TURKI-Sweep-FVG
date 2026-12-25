import csv
import json
import os
from collections import Counter

EXPECTED_COLORS = {
    "ENTRY": "green",
    "PREP": "blue",
    "SWEEP": "yellow",
    "WAIT": "gray",
}


def check_market_rows(market: str, rows: list[dict]) -> list[str]:
    issues = []
    seen_symbols = set()
    for idx, r in enumerate(rows):
        sym = str(r.get("symbol", "")).strip()
        if not sym:
            issues.append(f"[{market}#{idx}] missing symbol")
            continue
        if sym in seen_symbols:
            issues.append(f"[{market}] duplicate symbol: {sym}")
        seen_symbols.add(sym)

        stage = r.get("stage")
        color = r.get("row_color")
        if stage in EXPECTED_COLORS and color != EXPECTED_COLORS[stage]:
            issues.append(f"[{market}:{sym}] row_color={color} != expected {EXPECTED_COLORS[stage]} for {stage}")

        price = r.get("price")
        stop = r.get("stop")
        target = r.get("target")
        if not isinstance(price, (int, float)) or price <= 0:
            issues.append(f"[{market}:{sym}] invalid price: {price}")
            continue

        if isinstance(stop, (int, float)) and isinstance(target, (int, float)):
            if not (stop < price < target):
                issues.append(f"[{market}:{sym}] invalid levels: stop={stop}, price={price}, target={target}")
            else:
                risk = price - stop
                rr = (target - price) / risk if risk > 0 else 0.0
                if abs(rr - 2.0) > 0.15:
                    issues.append(f"[{market}:{sym}] RR drift: {rr:.2f} (expected ~2.0)")

        if stage == "ENTRY":
            if r.get("zone_low") is None or r.get("zone_high") is None:
                issues.append(f"[{market}:{sym}] ENTRY missing zone_low/zone_high")

    return issues


def verify_signals_json(path: str = "signals.json") -> None:
    if not os.path.exists(path):
        print(f"ERROR: {path} not found.")
        return

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    print(f"Updated:  {data.get('updated_at')}")
    print(f"Strategy: {data.get('strategy')}")

    all_issues = []
    for market in ("SA", "US"):
        rows = data.get(market, [])
        counts = Counter(r.get("stage", "UNKNOWN") for r in rows)
        rvols = [float(r["rvol"]) for r in rows if isinstance(r.get("rvol"), (int, float))]
        avg_rvol = (sum(rvols) / len(rvols)) if rvols else 0.0
        zero_rvol = sum(1 for v in rvols if v == 0.0)
        print(
            f"{market}: total={len(rows)} | stages={dict(counts)} | "
            f"avg_rvol={avg_rvol:.2f}x | zero_rvol={zero_rvol}"
        )
        all_issues.extend(check_market_rows(market, rows))

    if all_issues:
        print(f"\nIssues found ({len(all_issues)}):")
        for item in all_issues[:25]:
            print(" -", item)
        if len(all_issues) > 25:
            print(f" ... and {len(all_issues) - 25} more")
    else:
        print("\nSignals JSON check: PASSED (0 issues).")


def verify_history_csv(path: str = "signals_history.csv") -> None:
    if not os.path.exists(path):
        print(f"\nHistory CSV: {path} not found.")
        return
    with open(path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    print(f"\nHistory CSV: {len(rows)} recorded ENTRY rows.")
    if rows:
        markets = Counter(r.get("market", "?") for r in rows)
        print("History by market:", dict(markets))


if __name__ == "__main__":
    verify_signals_json()
    verify_history_csv()
