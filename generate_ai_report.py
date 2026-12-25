import csv
import json
import os
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
SIGNALS_FILE = "signals.json"
HISTORY_FILE = "signals_history.csv"
OUTPUT_FILE = "ai_report.json"


def load_signals():
  if not os.path.exists(SIGNALS_FILE):
    return {}
  with open(SIGNALS_FILE, "r", encoding="utf-8") as f:
    return json.load(f)


def load_history_tail(limit=40):
  if not os.path.exists(HISTORY_FILE):
    return []
  with open(HISTORY_FILE, "r", encoding="utf-8", errors="ignore") as f:
    rows = list(csv.DictReader(f))
  return rows[-limit:]


def build_summary_payload(signals, history_rows):
  if isinstance(signals, dict):
    sa_rows = signals.get("SA") if isinstance(signals.get("SA"), list) else []
    us_rows = signals.get("US") if isinstance(signals.get("US"), list) else []
    fallback = signals.get("signals") or signals.get("rows") or []
    items = (
        (sa_rows + us_rows)
        if (sa_rows or us_rows)
        else (fallback if isinstance(fallback, list) else [])
    )
    updated_at = signals.get("updated_at")
    sa_count = len(sa_rows)
    us_count = len(us_rows)
  else:
    items = signals if isinstance(signals, list) else []
    updated_at = None
    sa_count = 0
    us_count = 0

  return {
      "updated_at": updated_at,
      "total_rows": len(items),
      "sa_count": sa_count,
      "us_count": us_count,
      "top_rows": items[:35],
      "recent_history": history_rows,
  }


def call_gemini(payload):
  system_prompt = "\n".join([
      "أنت محلل كمّي ومراجع استراتيجيات لنظام TURKI Sweep-FVG Radar.",
      (
          "القواعد: منطقة طلب 4H (صلاحية 48 ساعة)، فلتر اتجاه 1H أعلى من"
          " EMA50، فجوة 5M داخل المنطقة، وقف 1.0*ATR14، هدف RR=2.0 أو"
          " partial_1r."
      ),
      (
          "أعد الرد بالعربية بشكل مختصر ومنظم في 3 نقاط: (1) قراءة حالة"
          " الإشارات الحالية، (2) أي تعارضات أو نواقص مثل RVOL ضعيف أو أسهم"
          " منخفضة السعر ذات RR شاذ أو نقص FVG/BOS/Sweep، (3) 3 مقترحات تطوير"
          " عملية لـ scanner.py أو run_backtest_15m.py."
      ),
  ])

  url = (
      "https://generativelanguage.googleapis.com/v1beta/models/"
      f"gemini-3.5-flash-lite:generateContent?key={GEMINI_API_KEY}"
  )
  body = {
      "system_instruction": {"parts": [{"text": system_prompt}]},
      "contents": [{
          "role": "user",
          "parts": [{"text": json.dumps(payload, ensure_ascii=False)}],
      }],
      "generationConfig": {"temperature": 0.25},
  }

  req = urllib.request.Request(
      url,
      data=json.dumps(body).encode("utf-8"),
      headers={"Content-Type": "application/json"},
      method="POST",
  )
  with urllib.request.urlopen(req, timeout=45) as resp:
    data = json.loads(resp.read().decode("utf-8"))

  candidates = data.get("candidates") or []
  if not candidates:
    return ""
  parts = candidates[0].get("content", {}).get("parts") or []
  return "".join(p.get("text", "") for p in parts).strip()


def call_gemini_with_retry(payload, retries=3):
  delays = (3, 7, 15)
  for attempt in range(retries):
    try:
      return call_gemini(payload)
    except urllib.error.HTTPError as e:
      if e.code in (429, 500, 502, 503, 504) and attempt < retries - 1:
        time.sleep(delays[attempt])
        continue
      raise


def main():
  now_iso = datetime.now(timezone.utc).isoformat()
  if not GEMINI_API_KEY:
    report = {
        "generated_at": now_iso,
        "status": "no_key",
        "analysis": (
            "لم يتم العثور على GEMINI_API_KEY في GitHub Secrets. يعمل النظام"
            " حالياً على الفحص المحلي فقط."
        ),
    }
  else:
    signals = load_signals()
    history_rows = load_history_tail()
    payload = build_summary_payload(signals, history_rows)
    try:
      text = call_gemini_with_retry(payload)
      report = {
          "generated_at": now_iso,
          "status": "ok" if text else "empty",
          "analysis": text or "لم يُرجع النموذج نصاً تحليلياً.",
      }
    except urllib.error.HTTPError as e:
      err = e.read().decode("utf-8", errors="ignore")
      report = {
          "generated_at": now_iso,
          "status": "error",
          "analysis": f"خطأ HTTP من Gemini ({e.code}): {err[:300]}",
      }
    except Exception as e:
      report = {
          "generated_at": now_iso,
          "status": "error",
          "analysis": f"تعذر توليد التقرير: {e}",
      }

  with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    json.dump(report, f, ensure_ascii=False, indent=2)
  print(f"Saved {OUTPUT_FILE} with status={report['status']}")


if __name__ == "__main__":
  main()
