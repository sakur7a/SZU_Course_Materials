(() => {
  'use strict';
  const {gateJobs} = window.APP_DATA;
  const {swap} = window.STUDY;
  const node = id => document.getElementById(id);
  const put = (id, value) => { node(id).textContent = value; };
  const pct = n => n.toFixed(2) + '%';
  const signed = n => (n > 0 ? '+' : '') + n.toFixed(2).replace('-', '−');
  const interval = ([, lo, hi]) => '[' + signed(lo) + ', ' + signed(hi) + ']';

  function controls(id, update) {
    const buttons = Array.from(node(id).querySelectorAll('button'));
    function select(i) {
      buttons.forEach((b, index) => b.setAttribute('aria-pressed', String(index === i)));
      update(i, buttons[i]);
    }
    buttons.forEach((b, i) => b.addEventListener('click', () => select(i)));
    select(buttons.findIndex(b => b.getAttribute('aria-pressed') === 'true'));
  }

  const findings = {
    balanced: '两类各半时，只换识别器就从 36.74% 提高到 41.60%。按两种顺序平均，识别端贡献 4.81 个百分点，16 对种子全部为正。',
    letter: '在含字母页上，识别端贡献 12.97 个百分点，检测端贡献 1.00 个百分点。模型主要学会了更准确地转写含字母的算式。',
    digit: '数字页的损失也主要来自转写。识别端下降 3.30 个百分点，检测端下降 0.25 个百分点。',
    pool: '将数字页权重调到含字母页的四倍后，两项贡献都接近零，合计约为 −0.04 个百分点。切换权重不会重新训练模型。'
  };
  controls('scope-options', (i, button) => {
    const scope = button.dataset.scope;
    const {cells, effects} = swap[scope];
    const {det, ocr, total} = effects;
    node('swap-cells').querySelectorAll('td').forEach((td, idx) => {
      td.textContent = pct(cells[idx]);
    });
    const image = node('swap-chart');
    const path = 'media/swap-' + scope + '.png';
    node('swap-link').href = path;
    image.src = path;
    image.alt = button.textContent + '，检测端 ' + signed(det[0]) + '，识别端 ' + signed(ocr[0]) + '，合计 ' + signed(total[0]) + ' 个百分点。';
    put('swap-finding', findings[scope]);
    const [a,b,c,d] = cells;
    document.querySelectorAll('.paths div span, .paths div strong').forEach((el, index) => {
      const value = el.querySelector('b') || el.appendChild(document.createElement('b'));
      value.textContent = pct([a, b, d, a, c, d][index]);
    });
    function marginal(label, first, second, mean) {
      return label + '  (' + signed(first) + ' 与 ' + signed(second) + ') 的平均值为 ' + signed(mean) + ' 个百分点';
    }
    put('swap-ocr', marginal('识别端', b-a, d-c, ocr[0]));
    put('swap-det', marginal('检测端', c-a, d-b, det[0]));
    put('swap-ci', '识别端的 95% 区间为 ' + interval(ocr) + '，检测端为 ' + interval(det) + '，总差值为 ' + signed(total[0]) + '，区间为 ' + interval(total) + '。单位均为百分点。');
  });

  const job = gateJobs.find(r => r.status === 'published');
  const names = {
    parent: '当前版本', 'parent-nms': '仅去重', update: '双模型更新',
    'det-only': '仅更新检测器', 'ocr-only': '仅更新识别器'
  };
  const byName = Object.fromEntries(job.rows.map(r => [r.combo, r]));
  const base = byName.parent;
  function decision(r) {
    if (r.combo === 'parent') return '基准';
    if (r.combo === 'parent-nms') return '对照';
    if (r.map50 < base.map50) return '检测下降';
    if (r.ocr < base.ocr) return '文字下降';
    if (r.f1 <= base.f1) return 'F1 未提升';
    if (r.p95 > 1.2 * base.p95) return '耗时超限';
    return '通过';
  }
  const labels = [...document.querySelectorAll('.acceptance thead th')].map(th => th.textContent);
  for (const key of Object.keys(names)) {
    const r = byName[key];
    const verdict = decision(r);
    const row = node('acceptance-rows').insertRow();
    if (verdict === '通过') row.className = 'approved';
    const title = document.createElement('th');
    title.scope = 'row';
    title.textContent = names[key];
    row.append(title);
    [pct(r.map50), pct(r.ocr), pct(r.f1), r.p95.toFixed(2) + ' ms', verdict].forEach((text, idx) => {
      const td = row.insertCell();
      td.dataset.label = labels[idx + 1];
      td.textContent = text;
      if (idx === 4 && !['通过','基准','对照'].includes(verdict)) td.className = 'bad';
    });
  }
})();
