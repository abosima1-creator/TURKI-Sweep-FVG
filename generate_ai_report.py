import json
import os
import urllib.error
import urllib.request
from collections import Counter
from datetime import datetime, timezone


def _find_file(filename: str) -> str | None:
    for path in (filename, os.path.join("src", filename)):
        if os.path.exists(path):
            return path
    return None


def _load_json(filename: str, default: dict) -> dict:
    path = _find_file(filename)
    if not path:
        return default
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else default
    except Exception:
        return default


def _regime_breakdown(rows: list[dict]) -> dict:
    counts = Counter(str(r.get("regime_1h") or "UNKNOWN") for r in rows if isinstance(r, dict))
    favored = sum(1 for r in rows if isinstance(r, dict) and r.get("regime_favored"))
    return {
        "total": len(rows),
        "favored_count": favored,
        "regimes": dict(counts),
    }


def _top_oos_strategies(disc: dict, market: str, limit: int = 3) -> list[dict]:
    rankings = (disc.get("rankings") or {}).get(market) or []
    out = []
    for item in rankings[:limit]:
        oos = item.get("oos") or {}
        out.append({
            "strategy": item.get("strategy"),
            "oos_pf": oos.get("pf"),
            "oos_avg_r": oos.get("avg_r"),
            "oos_trades": oos.get("trades"),
        })
    return out


def _build_local_fallback(payload: dict) -> str:
    us = payload["markets"]["US"]
    sa = payload["markets"]["SA"]
    top_us = payload["discovery"]["US"]
    top_sa = payload["discovery"]["SA"]

    us_str = ", ".join(f"{x['strategy']} (PF {x['oos_pf']})" for x in top_us) or "لا يوجد"
    sa_str = ", ".join(f"{x['strategy']} (PF {x['oos_pf']})" for x in top_sa) or "عينة غير كافية"

    lines = [
        "1. **حالة الأسواق والسلوك (`regime_1h`):**",
        f"   - الأمريكي (US): {us['total']} سهم | متوافق مع OOS: {us['favored_count']} | التوزيع: {us['regimes']}",
        f"   - السعودي (SA): {sa['total']} سهم | متوافق مع OOS: {sa['favored_count']} | التوزيع: {sa['regimes']}",
        "2. **أفضل الاستراتيجيات حسب OOS:**",
        f"   - US: {us_str}",
        f"   - SA: {sa_str}",
        "3. **ملاحظات التنفيذ:**",
        f"   - شذوذ RVOL: {payload['summary'].get('rvol_anomaly_count', 0)} | أسهم منخفضة السعر: {payload['summary'].get('low_price_count', 0)}",
    ]
    return "\n".join(lines)


def _call_gemini(prompt: str, api_key: str) -> tuple[str, str]:
    models = [
        "gemini-3.5-flash-lite",
        "gemini-3.8-flash",
        "gemini-2.5-flash",
    ]
    versions = ("v1beta", "v1")
    body = json.dumps({
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.25},
    }).encode("utf-8")

    errors = []
    for version in versions:
        for model in models:
            url = f"https://generativelanguage.googleapis.com/{version}/models/{model}:generateContent?key={api_key}"
            req = urllib.request.Request(
                url,
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=25) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                text = (
                    data.get("candidates", [{}])[0]
                    .get("content", {})
                    .get("parts", [{}])[0]
                    .get("text", "")
                    .strip()
                )
                if text:
                    return text, f"{version}/{model}"
            except urllib.error.HTTPError as e:
                raw_err = ""
                try:
                    raw_err = e.read().decode("utf-8", errors="ignore")
                except Exception:
                    raw_err = str(e)
                try:
                    err_msg = json.loads(raw_err).get("error", {}).get("message", raw_err)
                except Exception:
                    err_msg = raw_err
                compact = " ".join(str(err_msg).split())[:140]
                errors.append(f"{version}/{model}: HTTP {e.code} ({compact})")
            except Exception as e:
                errors.append(f"{version}/{model}: {e}")

    return "", " | ".join(errors[:6])


def main():
    signals = _load_json("signals.json", {})
    discovered = _load_json("discovered_strategies.json", {})

    us_rows = signals.get("US") or []
    sa_rows = signals.get("SA") or []
    summary = signals.get("summary") or {}

    highlights = []
    for mkt, rows in (("US", us_rows), ("SA", sa_rows)):
        for r in rows:
            if r.get("stage") in ("ENTRY", "PREP", "SWEEP"):
                highlights.append({
                    "market": mkt,
                    "symbol": r.get("symbol"),
                    "stage": r.get("stage"),
                    "regime_1h": r.get("regime_1h"),
                    "matched_strategy": r.get("matched_strategy"),
                    "rvol": r.get("rvol"),
                    "rvol_anomaly": r.get("rvol_anomaly"),
                    "low_price_flag": r.get("low_price_flag"),
                })

    context_payload = {
        "signals_updated_at": signals.get("updated_at"),
        "summary": summary,
        "markets": {
            "US": _regime_breakdown(us_rows),
            "SA": _regime_breakdown(sa_rows),
        },
        "discovery": {
            "US": _top_oos_strategies(discovered, "US"),
            "SA": _top_oos_strategies(discovered, "SA"),
        },
        "active_highlights": highlights[:12],
    }

    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    now_iso = datetime.now(timezone.utc).isoformat()
    error_detail = ""

    if api_key:
        prompt = (
            "أنت محلل تداول كمي. اكتب تقريراً عربياً مختصراً ودقيقاً مبنياً على البيانات التالية فقط "
            "(بدون اختراع أرقام أو توصيات قديمة لا تطابق السلوك الحالي):\n"
            "1. قراءة حالة الإشارات وتوزيع regime_1h في US وSA.\n"
            "2. مدى توافق الفرص النشطة (ENTRY/PREP/SWEEP) مع أفضل استراتيجيات OOS.\n"
            "3. أبرز المخاطر (RVOL شاذ، أسهم منخفضة السعر، عينات SA الصغيرة).\n"
            "4. توصية عملية واحدة للجلسة القادمة.\n\n"
            f"{json.dumps(context_payload, ensure_ascii=False)}"
        )
        analysis, model_or_err = _call_gemini(prompt, api_key)
        if analysis:
            status = "ok"
            model_used = model_or_err
        else:
            status = "fallback"
            model_used = "local_fallback"
            error_detail = model_or_err
            analysis = _build_local_fallback(context_payload) + f"\n\n*(تنبيه Gemini: {error_detail})*"
    else:
        status = "fallback"
        model_used = "local_fallback"
        analysis = _build_local_fallback(context_payload)

    report = {
        "status": status,
        "model": model_used,
        "generated_at": now_iso,
        "discovery_source": summary.get("discovery_source", "defaults"),
        "error_detail": error_detail,
        "analysis": analysis,
    }

    out_path = "ai_report.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"Saved {out_path} (status={status}, model={model_used})")
    if error_detail:
        print(f"Gemini error detail: {error_detail}")


if __name__ == "__main__":
    main()
