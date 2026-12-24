<!DOCTYPE html>
<html lang="ar" dir="rtl">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>TURKI Sweep-FVG Radar</title>
  <style>
    :root {
      --bg: #0b1220;
      --card: #152033;
      --border: #2a3b56;
      --text: #f8fafc;
      --muted: #94a3b8;
      --accent: #38bdf8;
      --entry: #22c55e;
      --prep: #f59e0b;
      --sweep: #a78bfa;
    }
    * { box-sizing: border-box; font-family: system-ui, -apple-system, "Segoe UI", Tahoma, sans-serif; }
    body { margin: 0; background: var(--bg); color: var(--text); padding: 16px; }
    .container { max-width: 1440px; margin: 0 auto; }
    header { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px; margin-bottom: 14px; }
    h1 { margin: 0; font-size: 1.35rem; color: var(--accent); }
    .meta { font-size: 0.85rem; color: var(--muted); }
    .controls { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-bottom: 12px; }
    button, input, select {
      background: var(--card); color: var(--text); border: 1px solid var(--border);
      padding: 8px 12px; border-radius: 8px; font-size: 0.88rem; cursor: pointer;
    }
    button.active { background: var(--accent); color: #0b1220; border-color: var(--accent); font-weight: 700; }
    .stats { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 10px; margin-bottom: 14px; }
    .stat-card { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 12px; }
    .stat-label { font-size: 0.78rem; color: var(--muted); }
    .stat-value { font-size: 1.3rem; font-weight: 700; margin-top: 4px; }
    .table-wrap { overflow-x: auto; background: var(--card); border: 1px solid var(--border); border-radius: 10px; }
    table { width: 100%; border-collapse: collapse; text-align: right; font-size: 0.86rem; }
    th, td { padding: 10px 12px; border-bottom: 1px solid var(--border); white-space: nowrap; }
    th { background: #101929; color: var(--muted); }
    tbody tr:hover { filter: brightness(1.08); }
    tbody tr.row-green { background: rgba(34, 197, 94, 0.14); border-right: 3px solid var(--entry); }
    tbody tr.row-blue { background: rgba(56, 189, 248, 0.12); border-right: 3px solid var(--accent); }
    tbody tr.row-yellow { background: rgba(245, 158, 11, 0.12); border-right: 3px solid var(--prep); }
    tbody tr.row-gray { background: transparent; }
    .badge { padding: 3px 8px; border-radius: 999px; font-size: 0.76rem; font-weight: 700; display: inline-block; }
    .badge.ENTRY { background: rgba(34,197,94,0.2); color: var(--entry); }
    .badge.PREP { background: rgba(245,158,11,0.2); color: var(--prep); }
    .badge.SWEEP { background: rgba(167,139,250,0.2); color: var(--sweep); }
    .badge.WAIT { background: rgba(148,163,184,0.18); color: var(--muted); }
    .pos { color: var(--entry); }
    .neg { color: #ef4444; }
    .live-tag { color: var(--entry); font-size: 0.72rem; margin-right: 4px; font-weight: 700; }
    .tv-btn { background: #1d4ed8; border-color: #2563eb; color: #fff; padding: 4px 8px; font-size: 0.78rem; border-radius: 6px; }
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div>
        <h1>TURKI Sweep-FVG Radar</h1>
        <div class="meta" id="updatedAt">جاري تحميل البيانات...</div>
      </div>
      <div class="controls">
        <button id="btnSA" onclick="setMarket('SA')">السوق السعودي (تداول)</button>
        <button id="btnUS" onclick="setMarket('US')">السوق الأمريكي (US)</button>
        <button id="btnSound" class="active" onclick="toggleSound()">الصوت: مفعّل</button>
        <button onclick="playBeep()">اختبار صوت</button>
        <button id="btnAuto" class="active" onclick="toggleAuto()">تحديث تلقائي: 30ث</button>
        <button onclick="loadSignals()">تحديث الآن</button>
      </div>
    </header>

    <div class="controls">
      <input type="text" id="searchInput" placeholder="ابحث بالرمز أو الاسم..." oninput="render()" />
      <select id="stageFilter" onchange="render()">
        <option value="ALL">كل الحالات</option>
        <option value="ENTRY">إشارة دخول (ENTRY)</option>
        <option value="PREP">تجهيز (PREP)</option>
        <option value="SWEEP">سحب H (SWEEP)</option>
      </select>
      <input type="password" id="fhKeyInput" placeholder="Finnhub Key (اختياري لأسعار US اللحظية)" onchange="saveFhKey()" />
    </div>

    <div class="stats" id="statsBar"></div>

    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>السهم / الاسم</th>
            <th>الحالة</th>
            <th>السعر</th>
            <th>التغير %</th>
            <th>RVOL</th>
            <th>سحب H</th>
            <th>BOS M</th>
            <th>منطقة FVG</th>
            <th>الشارت</th>
          </tr>
        </thead>
        <tbody id="tbody"></tbody>
      </table>
    </div>
  </div>

  <script>
    function readInitialMarket() {
      const hashMatch = (window.location.hash || '').match(/market=(SA|US)/i);
      if (hashMatch) return hashMatch[1].toUpperCase();
      try {
        const saved = localStorage.getItem('turki_radar_market');
        if (saved === 'SA' || saved === 'US') return saved;
      } catch (e) {}
      return 'SA';
    }

    let state = {
      market: readInitialMarket(),
      data: null,
      auto: true,
      sound: true,
      timer: null,
      seenSignals: new Set(),
      initializedSignals: false
    };

    try {
      const savedKey = localStorage.getItem('turki_fh_key') || '';
      if (savedKey) document.getElementById('fhKeyInput').value = savedKey;
    } catch (e) {}

    function saveFhKey() {
      const val = (document.getElementById('fhKeyInput').value || '').trim();
      try { localStorage.setItem('turki_fh_key', val); } catch (e) {}
      if (val && state.market === 'US') loadSignals();
    }

    function syncMarketButtons() {
      document.getElementById('btnSA').classList.toggle('active', state.market === 'SA');
      document.getElementById('btnUS').classList.toggle('active', state.market === 'US');
    }

    function setMarket(m) {
      state.market = m;
      window.location.hash = `market=${m}`;
      try { localStorage.setItem('turki_radar_market', m); } catch (e) {}
      syncMarketButtons();
      render();
    }

    function toggleSound() {
      state.sound = !state.sound;
      const btn = document.getElementById('btnSound');
      btn.textContent = state.sound ? 'الصوت: مفعّل' : 'الصوت: مكتوم';
      btn.classList.toggle('active', state.sound);
    }

    function playBeep() {
      if (!state.sound) return;
      try {
        const AudioCtx = window.AudioContext || window.webkitAudioContext;
        const ctx = new AudioCtx();
        [660, 880, 1046].forEach((freq, idx) => {
          const osc = ctx.createOscillator();
          const gain = ctx.createGain();
          osc.type = 'triangle';
          osc.frequency.value = freq;
          const t0 = ctx.currentTime + idx * 0.12;
          gain.gain.setValueAtTime(0.001, t0);
          gain.gain.exponentialRampToValueAtTime(0.14, t0 + 0.02);
          gain.gain.exponentialRampToValueAtTime(0.0001, t0 + 0.22);
          osc.connect(gain);
          gain.connect(ctx.destination);
          osc.start(t0);
          osc.stop(t0 + 0.24);
        });
      } catch (e) {}
    }

    function openTV(sym, market) {
      const tvSym = market === 'SA' ? `TADAWUL:${sym}` : sym;
      window.open(`https://www.tradingview.com/chart/?symbol=${encodeURIComponent(tvSym)}`, '_blank');
    }

    function toggleAuto() {
      state.auto = !state.auto;
      const btn = document.getElementById('btnAuto');
      btn.textContent = state.auto ? 'تحديث تلقائي: 30ث' : 'تحديث تلقائي: متوقف';
      btn.classList.toggle('active', state.auto);
      if (state.auto) startAuto();
      else if (state.timer) { clearInterval(state.timer); state.timer = null; }
    }

    function startAuto() {
      if (state.timer) clearInterval(state.timer);
      state.timer = setInterval(() => { if (!document.hidden) loadSignals(); }, 30000);
    }

    async function refreshUSLiveQuotes() {
      let key = '';
      try { key = (localStorage.getItem('turki_fh_key') || '').trim(); } catch (e) {}
      if (!key || !state.data || !Array.isArray(state.data.US)) return;
      await Promise.all(state.data.US.map(async (r) => {
        try {
          const res = await fetch(`https://finnhub.io/api/v1/quote?symbol=${encodeURIComponent(r.symbol)}&token=${encodeURIComponent(key)}`);
          if (!res.ok) return;
          const q = await res.json();
          if (typeof q.c === 'number' && q.c > 0) {
            r.price = Number(q.c.toFixed(2));
            if (typeof q.dp === 'number') r.change_pct = Number(q.dp.toFixed(2));
            r.price_source = 'finnhub_live';
          }
        } catch (e) {}
      }));
    }

    function checkNewAlerts(payload) {
      const all = [
        ...(payload.SA || []).map(r => ({ ...r, m: 'SA' })),
        ...(payload.US || []).map(r => ({ ...r, m: 'US' }))
      ];
      const currentKeys = new Set();
      let newEntry = false;

      for (const r of all) {
        if (r.stage === 'ENTRY') {
          const key = `${r.m}:${r.symbol}:ENTRY`;
          currentKeys.add(key);
          if (state.initializedSignals && !state.seenSignals.has(key)) newEntry = true;
        }
      }
      state.seenSignals = currentKeys;
      state.initializedSignals = true;
      if (newEntry) playBeep();
    }

    function cleanStageLabel(stageAr, stage) {
      if (stage === 'SWEEP') return 'سحب H';
      if (stage === 'ENTRY') return 'إشارة دخول';
      if (stage === 'PREP') return 'تجهيز';
      const base = (stageAr || stage || '')
        .replace(/\s*\([^)]*\)/g, '')
        .replace(/\b4h\b/gi, 'H')
        .replace(/سحب\s*سيولة\s*H?/g, 'سحب H')
        .trim();
      return base || stage;
    }

    async function loadSignals() {
      try {
        const res = await fetch('signals.json?t=' + Date.now(), { cache: 'no-store' });
        if (!res.ok) throw new Error('HTTP ' + res.status);
        state.data = await res.json();
        await refreshUSLiveQuotes();
        checkNewAlerts(state.data);
        const localTime = new Date().toLocaleTimeString('ar-SA');
        document.getElementById('updatedAt').textContent =
          `آخر تحديث: ${state.data.updated_at} • فحص المتصفح: ${localTime}`;
        render();
      } catch (e) {
        document.getElementById('updatedAt').textContent = 'تعذر تحميل signals.json — شغّل GitHub Actions أولاً.';
      }
    }

    function render() {
      if (!state.data) return;
      const rowsAll = state.data[state.market] || [];
      const q = (document.getElementById('searchInput').value || '').trim().toLowerCase();
      const sf = document.getElementById('stageFilter').value;

      const rows = rowsAll.filter(r => {
        const hay = `${r.symbol} ${r.name_ar || ''}`.toLowerCase();
        if (q && !hay.includes(q)) return false;
        if (sf !== 'ALL' && r.stage !== sf) return false;
        return true;
      });

      const entryN = rowsAll.filter(r => r.stage === 'ENTRY').length;
      const prepN = rowsAll.filter(r => r.stage === 'PREP').length;
      const sweepN = rowsAll.filter(r => r.stage === 'SWEEP').length;

      document.getElementById('statsBar').innerHTML = `
        <div class="stat-card"><div class="stat-label">إشارة دخول (ENTRY)</div><div class="stat-value pos">${entryN}</div></div>
        <div class="stat-card"><div class="stat-label">تجهيز (PREP)</div><div class="stat-value" style="color:var(--prep)">${prepN}</div></div>
        <div class="stat-card"><div class="stat-label">سحب H</div><div class="stat-value" style="color:var(--sweep)">${sweepN}</div></div>
      `;

      document.getElementById('tbody').innerHTML = rows.map(r => {
        const fvgTxt = r.fvg ? `${r.fvg.bottom} - ${r.fvg.top}` : '-';
        const chgCls = r.change_pct >= 0 ? 'pos' : 'neg';
        const liveBadge = r.price_source === 'finnhub_live' ? '<span class="live-tag">● مباشر</span>' : '';
        const colorKey = r.row_color || (r.stage === 'ENTRY' ? 'green' : r.stage === 'PREP' ? 'blue' : r.stage === 'SWEEP' ? 'yellow' : 'gray');
        const rowCls = `row-${colorKey}`;
        const stageText = cleanStageLabel(r.stage_ar, r.stage);
        return `
          <tr class="${rowCls}">
            <td><strong>${r.symbol}</strong><div class="meta">${r.name_ar || ''}</div></td>
            <td><span class="badge ${r.stage}">${stageText}</span></td>
            <td dir="ltr">${r.price}${liveBadge}</td>
            <td class="${chgCls}" dir="ltr">${r.change_pct >= 0 ? '+' : ''}${r.change_pct}%</td>
            <td dir="ltr">${r.rvol}x</td>
            <td>${r.sweep_4h ? '✓' : '—'}</td>
            <td>${r.bos_5m ? '✓' : '—'}</td>
            <td dir="ltr">${fvgTxt}</td>
            <td><button class="tv-btn" onclick="openTV('${r.symbol}', '${state.market}')">TV</button></td>
          </tr>
        `;
      }).join('');
    }

    syncMarketButtons();
    loadSignals();
    startAuto();
  </script>
</body>
</html>
```[cite: 2, 8, 9]

---

### الملف الثاني: `STRATEGY.md`

```markdown
# TURKI Sweep-FVG — توثيق الاستراتيجية

استراتيجية متعددة الأطر الزمنية تعتمد على رصد مناطق الطلب على الإطار الأعلى (H)، ثم التحقق من الاتجاه الصاعد على الساعة، وانتظار فجوة دخول مؤكدة على الإطار الأدنى (M) مع إدارة مخاطرة ثابتة.

## القواعد المعتمدة
- **منطقة الطلب (H):** سحب سيولة أو فجوة صاعدة من شموع مغلقة بصلاحية 48 ساعة.
- **فلتر الاتجاه (1H):** إغلاق الساعة أعلى من `EMA50`.
- **إشارة التنفيذ (M):** فجوة صاعدة داخل المنطقة الفعالة.
- **الوقف والهدف:** وقف `1.0 * ATR14`، مع وضعين للخروج: `full_tp` (هدف كامل عند `RR = 2.0`) أو `partial_1r` (جني 50% عند `1R` ونقل الوقف للدخول مع استهداف `RR = 2.0`).

## ألوان الصفوف
- **أخضر (`ENTRY`):** إشارة دخول مكتملة.
- **أزرق (`PREP`):** تجهيز.
- **أصفر (`SWEEP`):** سحب H مؤكد.
- **رمادي (`WAIT`):** مراقبة.
```[cite: 2, 3, 8, 9]

هل تحب نضيف عموداً مختصراً لـ `SL / TP` في جدول `index.html` لصفوف `ENTRY` فقط؟
