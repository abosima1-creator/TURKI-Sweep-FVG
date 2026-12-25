export async function onRequestPost(context) {
  const { request, env } = context;

  if (!env.GEMINI_API_KEY) {
    return new Response(
      JSON.stringify({ error: "GEMINI_API_KEY is not configured in Cloudflare Pages." }),
      { status: 500, headers: { "Content-Type": "application/json; charset=utf-8" } }
    );
  }

  let body;
  try {
    body = await request.json();
  } catch {
    return new Response(JSON.stringify({ error: "Invalid JSON payload." }), {
      status: 400,
      headers: { "Content-Type": "application/json; charset=utf-8" },
    });
  }

  const systemPrompt = [
    "أنت محلل كمّي ومراجع استراتيجيات لنظام TURKI Sweep-FVG Radar.",
    "القواعد: منطقة طلب 4H (صلاحية 48 ساعة)، فلتر اتجاه 1H أعلى من EMA50، فجوة 5M داخل المنطقة، وقف 1.0*ATR14، هدف RR=2.0 أو partial_1r.",
    "أعد الرد بالعربية بشكل مختصر ومنظم: (1) قراءة حالة الصفحة، (2) تعارضات أو نواقص مثل RVOL ضعيف أو أسهم منخفضة السعر أو نقص سحب/BOS/FVG في صفوف ENTRY، (3) 3 مقترحات تطوير عملية لـ scanner.py أو run_backtest_15m.py."
  ].join("\n");

  const compactSummary = {
    market: body.market,
    updated_at: body.updated_at,
    strategy: body.strategy,
    counts: body.counts,
    top_rows: Array.isArray(body.rows) ? body.rows.slice(0, 30) : [],
    history_summary: body.history_summary || null,
  };

  const endpoint =
    "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key=" +
    encodeURIComponent(env.GEMINI_API_KEY);

  try {
    const resp = await fetch(endpoint, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        system_instruction: { parts: [{ text: systemPrompt }] },
        contents: [{ role: "user", parts: [{ text: JSON.stringify(compactSummary) }] }],
        generationConfig: {
          temperature: 0.25,
          responseMimeType: "text/plain",
        },
      }),
    });

    const data = await resp.json();
    if (!resp.ok) {
      return new Response(
        JSON.stringify({ error: data?.error?.message || "Gemini API request failed." }),
        { status: resp.status, headers: { "Content-Type": "application/json; charset=utf-8" } }
      );
    }

    const analysis =
      data?.candidates?.[0]?.content?.parts?.[0]?.text || "لم يرجع النموذج نصاً تحليلياً.";

    return new Response(JSON.stringify({ analysis }), {
      status: 200,
      headers: { "Content-Type": "application/json; charset=utf-8" },
    });
  } catch (err) {
    return new Response(JSON.stringify({ error: "Network error calling Gemini API." }), {
      status: 502,
      headers: { "Content-Type": "application/json; charset=utf-8" },
    });
  }
}
