'use strict';

(() => {
  const D = window.APP_DATA;
  if (!D) {
    console.error('APP_DATA missing: ensure data.js loaded cleanly.');
    return;
  }

  const $ = (id) => document.getElementById(id);
  const pad2 = (n) => String(n).padStart(2, '0');
  const fmtPct = (v, d = 2) => `${Number(v).toFixed(d)}%`;
  const fmtSigned = (v, d = 2) => `${v >= 0 ? '+' : '−'}${Math.abs(Number(v)).toFixed(d)}`;
  const esc = (s) =>
    String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

  /* ------------------------------------------------------------------------
     Tooltip Helper
     ------------------------------------------------------------------------ */
  const tooltip = $('tooltip');
  function showTip(evt, html) {
    tooltip.innerHTML = html;
    tooltip.hidden = false;
    positionTip(evt);
  }
  function positionTip(evt) {
    const pad = 14;
    const w = tooltip.offsetWidth || 200;
    const h = tooltip.offsetHeight || 60;
    let x = evt.clientX + pad;
    let y = evt.clientY - h - 10;
    if (x + w > window.innerWidth - 12) x = evt.clientX - w - pad;
    if (y < 12) y = evt.clientY + pad;
    tooltip.style.left = `${x}px`;
    tooltip.style.top = `${y}px`;
  }
  function hideTip() {
    tooltip.hidden = true;
  }

  /* ------------------------------------------------------------------------
     Image Cache for Sharp Canvas Handwriting Crops
     ------------------------------------------------------------------------ */
  const imgCache = {};
  function loadImage(src, cb) {
    if (imgCache[src]) {
      if (imgCache[src].complete) cb(imgCache[src]);
      else imgCache[src].addEventListener('load', () => cb(imgCache[src]), { once: true });
      return;
    }
    const img = new Image();
    img.onload = () => cb(img);
    img.src = src;
    imgCache[src] = img;
  }

  function drawCrop(canvas, src, xyxy, padPx = 12) {
    if (!canvas || !xyxy) return;
    loadImage(src, (img) => {
      const [x1, y1, x2, y2] = xyxy;
      const sx = Math.max(0, x1 - padPx);
      const sy = Math.max(0, y1 - padPx);
      const sw = Math.min(img.naturalWidth - sx, x2 - x1 + padPx * 2);
      const sh = Math.min(img.naturalHeight - sy, y2 - y1 + padPx * 2);
      const ctx = canvas.getContext('2d');
      const cw = canvas.width;
      const ch = canvas.height;
      ctx.fillStyle = '#fbfaf6';
      ctx.fillRect(0, 0, cw, ch);
      const scale = Math.min((cw - 14) / sw, (ch - 14) / sh);
      const dw = sw * scale;
      const dh = sh * scale;
      const dx = (cw - dw) / 2;
      const dy = (ch - dh) / 2;
      ctx.filter = 'grayscale(1) contrast(1.18)';
      ctx.drawImage(img, sx, sy, sw, sh, dx, dy, dw, dh);
      ctx.filter = 'none';
    });
  }

  /* ------------------------------------------------------------------------
     Shared Sheet Bounding Box Renderer
     ------------------------------------------------------------------------ */
  function buildSheetHTML(src, width, height, regions, opts = {}) {
    const {
      selectedIdx = -1,
      showErrors = false,
      showDup = true,
      highlightQ2 = false,
      pulseIdx = -1,
      prefix = 'sheet',
    } = opts;
    const boxes = regions
      .map((r, i) => {
        const [x1, y1, x2, y2] = r.xyxy;
        const left = (x1 / width) * 100;
        const top = (y1 / height) * 100;
        const w = ((x2 - x1) / width) * 100;
        const h = ((y2 - y1) / height) * 100;
        const cls = ['bbox'];
        if (showErrors && r.is_error) cls.push('is-error');
        if (showDup && r.dup_of !== null && r.dup_of !== undefined) cls.push('is-dup', 'tag-right');
        if (highlightQ2 && r.is_q2) cls.push('is-q2');
        if (i === selectedIdx) cls.push('is-selected');
        if (i === pulseIdx) cls.push('is-pulse');
        if (top < 6) cls.push('tag-bottom');
        const label = r.dup_of !== null && r.dup_of !== undefined && showDup ? `${pad2(i + 1)}·重` : pad2(i + 1);
        return `<button type="button" class="${cls.join(' ')}" data-${prefix}-idx="${i}"
          style="left:${left.toFixed(2)}%;top:${top.toFixed(2)}%;width:${w.toFixed(2)}%;height:${h.toFixed(2)}%"
          aria-label="框 ${pad2(i + 1)}：${esc(r.text)}">
          <span class="bbox-tag">${label}</span>
        </button>`;
      })
      .join('');
    return `<img src="${src}" alt="手写作业原图与检测框" loading="lazy">${boxes}`;
  }

  /* ------------------------------------------------------------------------
     Hero Teaser Worksheet
     ------------------------------------------------------------------------ */
  const heroSample = D.samples[0]; // 03_含字母_普通.jpg
  let heroIdx = heroSample.default_box; // 4 (05)
  let heroTouched = false;

  function renderHero() {
    const sheet = $('heroSheet');
    sheet.innerHTML = buildSheetHTML(heroSample.media, heroSample.width, heroSample.height, heroSample.regions, {
      selectedIdx: heroIdx,
      showErrors: true,
      pulseIdx: heroTouched ? -1 : 4,
      prefix: 'hero',
    });
    sheet.querySelectorAll('[data-hero-idx]').forEach((btn) => {
      btn.addEventListener('click', () => {
        heroTouched = true;
        heroIdx = Number(btn.dataset.heroIdx);
        renderHero();
      });
    });

    const r = heroSample.regions[heroIdx];
    $('heroCropTag').textContent = `框 ${pad2(heroIdx + 1)} · 原始笔迹`;
    drawCrop($('heroCropCanvas'), heroSample.media, r.xyxy, 14);
    $('heroPred').textContent = r.text;
    $('heroPred').className = `pair-val ${r.is_error ? 'text-vermilion' : 'text-teal'}`;
    $('heroConf').textContent = `置信度 ${(r.ocr_score * 100).toFixed(1)}%`;

    if (r.is_error) {
      $('heroRightLabel').textContent = '参考修订';
      $('heroGt').textContent = r.gt;
      $('heroGt').className = 'pair-val text-cobalt';
      $('heroStatus').textContent = r.ocr_score >= 0.9 ? '高置信错读' : '识别错读';
    } else {
      $('heroRightLabel').textContent = '核对状态';
      $('heroGt').textContent = '与参考一致';
      $('heroGt').className = 'pair-val text-teal';
      $('heroStatus').textContent = '定位与转写均命中';
    }
  }
  renderHero();

  /* ------------------------------------------------------------------------
     Section 1: 6-Stage Closed-Loop Pipeline
     ------------------------------------------------------------------------ */
  const pipeStages = [
    {
      num: '01',
      title: '整页识别',
      sub: 'YOLO26n + PP-OCRv5',
      badge: '实测推理',
      badgeCls: 'chip-live',
      heading: '定位与转写解耦：先框整页算式，再逐框转写',
      desc: '单页 768×768 作业同时包含多道算式与版式线框。系统先由 YOLO26n 预测所有公式框，再裁剪送入 PP-OCRv5 Server 逐题识别，并完整留存原图 SHA-256、模型版本号与每框置信度。',
      specs: [
        ['检测 / 识别模型', 'YOLO26n · PP-OCRv5 Server'],
        ['单页输出字段', 'xyxy · det/ocr_score · text'],
        ['冷启动体积', '209.8 MiB (R0 基准)'],
      ],
      jump: ['#workbench', '查看审校台预测 →'],
    },
    {
      num: '02',
      title: '用户纠错',
      sub: '捕获高置信误读',
      badge: '在线/离线演练',
      badgeCls: 'chip-sim',
      heading: '主动纠错弥补“只盯低置信度”的盲区',
      desc: '如示例 A 第 05 框将字母 D 误读成数字 0，模型置信度高达 94.0%。审校台允许用户直接点选错框、勾选错误类型（文字错误/漏检/误检等）并录入正确算式，原始预测与用户修订并存保存。',
      specs: [
        ['典型漏网案例', '0=2k+b (94.0%) → D=2k+b'],
        ['错误分类标签', '错字 · 漏检 · 误检 · 模糊 · 旋转'],
        ['数据关联键', '原图摘要 + 预测快照编号'],
      ],
      jump: ['#workbench', '亲手提交一条修订 →'],
    },
    {
      num: '03',
      title: '回流队列',
      sub: 'API 去重与建单',
      badge: 'Label Studio 实测',
      badgeCls: 'chip-live',
      heading: '带快照回流标注平台，同事件自动去重合并',
      desc: '提交后，系统通过公开 API 将原图、模型版本、原始预测快照与修订建议写入 Label Studio。相同事件重复提交不会重复建单，同一页面的新报错自动合并，实测回执任务 #75（待标注 0 → 1）。',
      specs: [
        ['真实平台回执', '任务 #75 · 项目 8'],
        ['原图 / 预测摘要', '7398e5f26b · 062d0dc8be'],
        ['队列安全边界', '未审校任务严禁直接训练'],
      ],
      jump: ['#workbench', '查看图 3 平台回执 →'],
    },
    {
      num: '04',
      title: '整页审校',
      sub: '生成双轨训练标签',
      badge: '公开参考模拟回放',
      badgeCls: 'chip-sim',
      heading: '人工核对整页后，一份记录拆出两类标签',
      desc: '标注员逐题复核漏框、多框和错字。审校确认并导出快照后，框位置用于训练 YOLO26n 检测器，切图+转写文字用于更新 PP-OCRv5 识别器。三轮回放共导出 18 页、144 题。',
      specs: [
        ['回放批次规模', '6 → 12 → 18 页 (144 题)'],
        ['导出双轨数据', 'YOLO 框坐标 + OCR 切图文本'],
        ['真实性说明', '回放由公开参考标注模拟'],
      ],
      jump: ['#workbench', '打开 18 页回放台账 →'],
    },
    {
      num: '05',
      title: '配额选样',
      sub: '按错误分布分额',
      badge: '16 对种子独立确认',
      badgeCls: 'chip-cobalt',
      heading: '把“哪类题该补”和“这类题挑哪页”彻底拆开',
      desc: '直接按错误总数排序容易挤进大量重复框噪点页。自主反馈配额每轮先看上一版模型出错最多的 3 页估计数字/含字母占比，分配 6 页名额（普通/方格各半），再在同层内随机抽页保留多样性。',
      specs: [
        ['每轮新增预算', '6 页 / 48 题 (30→36→42→48)'],
        ['平均含字母页数', '随机 2.56 vs 配额 11.56 (/18)'],
        ['R3 均衡集增益', '+5.22 pp (14/16 种子胜)'],
      ],
      jump: ['#quota', '探索 16 种子配额分布 →'],
    },
    {
      num: '06',
      title: '训验发布',
      sub: '四线闸门与回滚',
      badge: 'A100 准入实测',
      badgeCls: 'chip-live',
      heading: '未达标自动拦截，上线版本支持一键回滚',
      desc: '在独立 30 页验证集上并行对比双模型更新、仅更新识别器、仅更新检测器及旧权重去重。四条硬规则同时满足才准入上线；最终 live-462cfb5ebd3b 仅更新识别器并启用去重，F1 从 54.43% 升至 58.50%。',
      specs: [
        ['增量训练规模', '累计 96 页 / 768 题'],
        ['发布版验收集', 'F1 58.50% · P95 64.9 ms'],
        ['被拒案例', '双模型更新文字准确度下降'],
      ],
      jump: ['#gate', '进入准入闸门模拟器 →'],
    },
  ];

  let activePipe = 0;
  function renderPipeline() {
    const track = $('pipelineTrack');
    track.innerHTML = pipeStages
      .map(
        (s, i) => `<button type="button" class="pipe-node" role="tab" aria-selected="${i === activePipe}" data-pipe="${i}">
          <span class="pipe-num">${s.num}</span>
          <strong>${s.title}</strong>
          <span class="pipe-sub">${s.sub}</span>
        </button>`
      )
      .join('');
    track.querySelectorAll('[data-pipe]').forEach((b) => {
      b.addEventListener('click', () => {
        activePipe = Number(b.dataset.pipe);
        renderPipeline();
      });
    });

    const cur = pipeStages[activePipe];
    $('pipelineDetail').innerHTML = `
      <div>
        <div class="pd-meta">
          <span class="mono small-label">STAGE ${cur.num} / 06</span>
          <span class="chip ${cur.badgeCls}">${cur.badge}</span>
        </div>
        <h3>${cur.heading}</h3>
        <p>${cur.desc}</p>
        <p style="margin-top:12px"><a href="${cur.jump[0]}" style="font-weight:600">${cur.jump[1]}</a></p>
      </div>
      <dl class="pd-specs">
        ${cur.specs.map(([k, v]) => `<div class="pd-spec-row"><dt>${k}</dt><dd>${v}</dd></div>`).join('')}
      </dl>`;
  }
  renderPipeline();

  /* ------------------------------------------------------------------------
     Section 2: Interactive Offline Workbench
     ------------------------------------------------------------------------ */
  let wbSampleIdx = 0;
  // The project overview links to a specific detection on the first worksheet.
  const requestedBox = Number(new URLSearchParams(location.search).get('box')) - 1;
  let wbBoxIdx = Number.isInteger(requestedBox) && D.samples[0].regions[requestedBox]
    ? requestedBox : D.samples[0].default_box;
  let simQueue = [];
  let simMergedCount = 0;
  let simTaskSeq = 76;

  function renderWbSampleTabs() {
    const wrap = $('wbSampleTabs');
    wrap.innerHTML = D.samples
      .map(
        (s, i) => `<button type="button" role="tab" aria-selected="${i === wbSampleIdx}" data-wbs="${i}">${s.short}</button>`
      )
      .join('');
    wrap.querySelectorAll('[data-wbs]').forEach((btn) => {
      btn.addEventListener('click', () => {
        wbSampleIdx = Number(btn.dataset.wbs);
        wbBoxIdx = D.samples[wbSampleIdx].default_box;
        renderWorkbench();
      });
    });
  }

  function renderWorkbench() {
    renderWbSampleTabs();
    const sample = D.samples[wbSampleIdx];
    const showBoxes = $('chkShowBoxes').checked;
    const showTruth = $('chkShowTruth').checked;
    const showDup = $('chkShowDup').checked;

    const sheet = $('wbSheet');
    sheet.classList.toggle('hide-boxes', !showBoxes);
    sheet.innerHTML = buildSheetHTML(sample.media, sample.width, sample.height, sample.regions, {
      selectedIdx: wbBoxIdx,
      showErrors: showTruth,
      showDup,
      prefix: 'wb',
    });
    sheet.querySelectorAll('[data-wb-idx]').forEach((b) => {
      b.addEventListener('click', () => {
        wbBoxIdx = Number(b.dataset.wbIdx);
        renderWorkbench();
      });
    });

    $('wbSampleNote').textContent = sample.note;
    $('wbSampleMeta').textContent = `sha256:${sample.sha256.slice(0, 10)} · ${sample.stats.tp}/${sample.stats.gt} 题全对`;
    $('wbBoxCount').textContent = sample.regions.length;

    const list = $('wbRegionList');
    list.innerHTML = sample.regions
      .map((r, i) => {
        const isSel = i === wbBoxIdx;
        const pct = (r.ocr_score * 100).toFixed(1);
        const barCls = r.is_error && r.ocr_score >= 0.9 ? 'trap' : r.ocr_score < 0.85 ? 'warn' : '';
        const badges = [];
        if (showTruth && r.is_error) {
          badges.push(`<span class="mini-badge err">${r.ocr_score >= 0.9 ? '高置信错读' : '错读'} · 应为 ${esc(r.gt)}</span>`);
        }
        if (showDup && r.dup_of !== null) {
          badges.push(`<span class="mini-badge dup">与 ${pad2(r.dup_of + 1)} 重叠重复</span>`);
        }
        return `<button type="button" role="option" aria-selected="${isSel}" data-row-idx="${i}"
          class="region-row ${isSel ? 'selected' : ''} ${isSel && !r.is_error ? 'is-ok-selected' : ''}">
          <span class="r-idx">${pad2(i + 1)}</span>
          <span class="r-main">
            <span class="r-text">${esc(r.text)}</span>
            ${badges.length ? `<span class="r-badges">${badges.join('')}</span>` : ''}
          </span>
          <span class="r-conf">${pct}%<span class="conf-bar ${barCls}"><span style="width:${pct}%"></span></span></span>
        </button>`;
      })
      .join('');
    list.querySelectorAll('[data-row-idx]').forEach((row) => {
      row.addEventListener('click', () => {
        wbBoxIdx = Number(row.dataset.rowIdx);
        renderWorkbench();
      });
    });

    // Sync feedback form
    const r = sample.regions[wbBoxIdx];
    const selected = list.querySelector('[aria-selected="true"]');
    if (selected) {
      const offset = selected.getBoundingClientRect().top - list.getBoundingClientRect().top;
      if (offset < 0 || offset + selected.offsetHeight > list.clientHeight) {
        list.scrollTop += offset - (list.clientHeight - selected.offsetHeight) / 2;
      }
    }
    $('wbSelLabel').textContent = `框 ${pad2(wbBoxIdx + 1)}`;
    $('wbCorrectionInput').value = r.text;
    const fillBtn = $('btnFillGt');
    if (r.is_error && r.gt) {
      fillBtn.hidden = false;
      fillBtn.textContent = `填入 ${r.gt}`;
      fillBtn.onclick = () => {
        $('wbCorrectionInput').value = r.gt;
        const errRadio = document.querySelector('#wbForm input[name="verdict"][value="err"]');
        if (errRadio) errRadio.checked = true;
      };
    } else {
      fillBtn.hidden = true;
    }
  }

  ['chkShowBoxes', 'chkShowTruth', 'chkShowDup'].forEach((id) => {
    $(id).addEventListener('change', renderWorkbench);
  });

  function renderQueue() {
    $('qPending').textContent = simQueue.length;
    $('qMerged').textContent = simMergedCount;
    $('qSnapshot').textContent = simQueue.length ? `已绑定 ${simQueue.length} 份` : '未入队';
    const wrap = $('wbQueueList');
    if (!simQueue.length) {
      wrap.innerHTML = `<p class="queue-empty">在上方点选一个错读框并点击提交，即可生成含原图摘要、模型版本与修订 diff 的回流任务。</p>`;
      return;
    }
    wrap.innerHTML = simQueue
      .map((item) => {
        const payload = JSON.stringify(
          {
            task_id: item.taskId,
            status: 'pending_review',
            model_version: 'r3-quota (610708)',
            image_sha256: item.sha.slice(0, 16) + '…',
            revisions: item.revisions,
          },
          null,
          2
        );
        return `<div class="queue-item ${item.merges > 0 ? 'merged' : ''}">
          <div>
            <strong>任务 #${item.taskId} · 待审校</strong>
            　<code>${esc(item.file)}</code>
            　<span>${item.revisions.map((rv) => `框 ${pad2(rv.box)}: <code>${esc(rv.pred)}</code> → <code>${esc(rv.corr)}</code>`).join('；')}</span>
            ${item.merges > 0 ? `<span class="chip chip-cobalt">已合并 ${item.merges} 次重复/同页上报</span>` : ''}
          </div>
          <span class="mono small muted">原图 ${item.sha.slice(0, 10)}</span>
          <details style="width:100%">
            <summary class="small muted" style="cursor:pointer">查看上报快照 JSON（浏览器端模拟）</summary>
            <pre class="queue-payload">${esc(payload)}</pre>
          </details>
        </div>`;
      })
      .join('');
  }

  $('wbForm').addEventListener('submit', (e) => {
    e.preventDefault();
    const sample = D.samples[wbSampleIdx];
    const r = sample.regions[wbBoxIdx];
    const verdict = document.querySelector('#wbForm input[name="verdict"]:checked')?.value || 'err';
    const tags = Array.from(document.querySelectorAll('#wbTags input:checked')).map((i) => i.value);
    const corr = $('wbCorrectionInput').value.trim() || r.text;

    const existing = simQueue.find((q) => q.file === sample.file);
    if (existing) {
      const dupRev = existing.revisions.find(
        (rv) => rv.box === wbBoxIdx + 1 && rv.corr === corr && rv.verdict === verdict
      );
      if (dupRev) {
        existing.merges += 1;
        simMergedCount += 1;
        $('wbHint').innerHTML = `幂等去重命中：<code>框 ${pad2(wbBoxIdx + 1)}</code> 相同修订已合并至任务 <strong>#${existing.taskId}</strong>，未重复建单。`;
      } else {
        existing.revisions.push({ box: wbBoxIdx + 1, pred: r.text, corr, verdict, tags });
        existing.merges += 1;
        simMergedCount += 1;
        $('wbHint').innerHTML = `同页新报错已合并至待审任务 <strong>#${existing.taskId}</strong>（共 ${existing.revisions.length} 条框级修订）。`;
      }
    } else {
      const tid = simTaskSeq++;
      simQueue.unshift({
        taskId: tid,
        file: sample.file,
        sha: sample.sha256,
        merges: 0,
        revisions: [{ box: wbBoxIdx + 1, pred: r.text, corr, verdict, tags }],
      });
      $('wbHint').innerHTML = `模拟回流成功：已生成待标注任务 <strong>#${tid}</strong>（真实线上回执见下方图 3 任务 #75）。`;
    }
    renderQueue();
  });

  $('btnResetQueue').addEventListener('click', () => {
    simQueue = [];
    simMergedCount = 0;
    simTaskSeq = 76;
    $('wbHint').innerHTML = `离线演练提示：当前模型为 <code>r3-quota</code>（公开合成候选池，不计入独立测试）。`;
    renderQueue();
  });

  renderWorkbench();
  renderQueue();

  /* ------------------------------------------------------------------------
     Section 3: Feedback Quota Explorer (16 Seeds × 3 Rounds + Total)
     ------------------------------------------------------------------------ */
  let quotaRound = 'all'; // '0','1','2','all'
  let quotaSeed = 'mean'; // 'mean' or seed string

  const quotaRoundsMeta = [
    { key: '0', label: '第一轮 R1 (6页)' },
    { key: '1', label: '第二轮 R2 (6页)' },
    { key: '2', label: '第三轮 R3 (6页)' },
    { key: 'all', label: '三轮合计 (18页)' },
  ];

  function getQuotaCounts(seed, strat, rnd) {
    if (seed === 'mean') {
      const vals = D.seeds.map((s) => {
        const arr = D.quotas[s][strat];
        return rnd === 'all' ? arr[0] + arr[1] + arr[2] : arr[Number(rnd)];
      });
      return vals.reduce((a, b) => a + b, 0) / vals.length;
    }
    const arr = D.quotas[seed][strat];
    return rnd === 'all' ? arr[0] + arr[1] + arr[2] : arr[Number(rnd)];
  }

  function initQuotaControls() {
    const tabs = $('quotaRoundTabs');
    tabs.innerHTML = quotaRoundsMeta
      .map(
        (m) => `<button type="button" role="tab" aria-selected="${m.key === quotaRound}" data-qr="${m.key}">${m.label}</button>`
      )
      .join('');
    tabs.querySelectorAll('[data-qr]').forEach((b) => {
      b.addEventListener('click', () => {
        quotaRound = b.dataset.qr;
        renderQuota();
      });
    });

    const sel = $('quotaSeedSelect');
    sel.innerHTML =
      `<option value="mean">全部 16 种子均值</option>` +
      D.seeds.map((s) => `<option value="${s}">种子 ${s}</option>`).join('');
    sel.addEventListener('change', () => {
      quotaSeed = sel.value;
      renderQuota();
    });
    $('btnSeedMean').addEventListener('click', () => {
      quotaSeed = 'mean';
      sel.value = 'mean';
      renderQuota();
    });
    $('btnSeed610001').addEventListener('click', () => {
      quotaSeed = '610001';
      sel.value = '610001';
      renderQuota();
    });
  }

  function renderQuota() {
    document.querySelectorAll('#quotaRoundTabs button').forEach((b) => {
      b.setAttribute('aria-selected', b.dataset.qr === quotaRound);
    });
    $('btnSeedMean').classList.toggle('active', quotaSeed === 'mean');
    $('btnSeed610001').classList.toggle('active', quotaSeed === '610001');
    $('quotaSeedSelect').value = quotaSeed;

    const totalPages = quotaRound === 'all' ? 18 : 6;
    const strats = [
      { key: '同池随机', label: '同池随机', cls: 'is-rand', note: '按 4∶1 候选池无偏向抽取，含字母页极易偏少' },
      { key: '固定题型配额', label: '固定均分（对照）', cls: '', note: '人工先验固定对半分配，不看模型反馈' },
      { key: '自主反馈配额', label: '自主反馈配额', cls: 'is-fb', note: '按父模型错题最多的 3 页估计占比，再层内随机' },
    ];

    $('quotaBars').innerHTML = strats
      .map((st) => {
        const letCnt = getQuotaCounts(quotaSeed, st.key, quotaRound);
        const digCnt = totalPages - letCnt;
        const letPct = (letCnt / totalPages) * 100;
        const digPct = 100 - letPct;
        const letTxt = quotaSeed === 'mean' ? letCnt.toFixed(2) : letCnt;
        const digTxt = quotaSeed === 'mean' ? digCnt.toFixed(2) : digCnt;
        return `<div class="q-row">
          <div class="q-row-head">
            <strong>${st.label}</strong>
            <span class="mono small">含字母 <b>${letTxt}</b> / ${totalPages} 页 (${letPct.toFixed(1)}%)</span>
          </div>
          <div class="q-bar-track" aria-label="${st.label} 含字母 ${letTxt} 页，纯数字 ${digTxt} 页">
            <div class="q-seg-letter ${st.cls}" style="width:${Math.max(letPct, 0)}%">${letPct >= 14 ? `字母 ${letTxt}` : ''}</div>
            <div class="q-seg-digit" style="width:${Math.max(digPct, 0)}%">${digPct >= 18 ? `数字 ${digTxt}` : ''}</div>
          </div>
          <span class="muted small">${st.note}</span>
        </div>`;
      })
      .join('');

    const fbLet = getQuotaCounts(quotaSeed, '自主反馈配额', quotaRound);
    const rdLet = getQuotaCounts(quotaSeed, '同池随机', quotaRound);
    const who = quotaSeed === 'mean' ? '16 种子平均' : `种子 ${quotaSeed}`;
    const when = quotaRound === 'all' ? '三轮累计 18 页' : `第 ${Number(quotaRound) + 1} 轮 6 页`;
    $('quotaExplain').textContent = `${who}在${when}中，自主反馈配额选入 ${
      quotaSeed === 'mean' ? fbLet.toFixed(2) : fbLet
    } 页含字母题，同池随机仅选入 ${quotaSeed === 'mean' ? rdLet.toFixed(2) : rdLet} 页；三轮反馈配额的含字母均值依次为 4.19 → 3.94 → 3.44，随模型进步自动回落。`;

    // Budget parity mini table
    const picks = ['原随机', '反馈配额', '固定均分'];
    $('quotaBudgetBox').innerHTML = picks
      .map((name) => {
        const b = D.budgetParity.find((x) => x.strategy === name);
        return b
          ? `<div class="budget-row"><span>${name} · 标签均值</span><span>${b.pages}页 / ${b.chars_mean}字</span></div>`
          : '';
      })
      .join('');

    renderQuotaMatrixSvg();
  }

  function renderQuotaMatrixSvg() {
    const W = 860;
    const H = 172;
    const ml = 112;
    const mr = 20;
    const cw = (W - ml - mr) / D.seeds.length;
    const maxVal = quotaRound === 'all' ? 18 : 6;
    const rows = [
      { key: '自主反馈配额', label: '自主反馈配额', color: (v) => (v / maxVal) },
      { key: '固定题型配额', label: '固定均分', color: (v) => (v / maxVal) },
      { key: '同池随机', label: '同池随机', color: (v) => (v / maxVal) },
    ];

    const cells = [];
    rows.forEach((row, ri) => {
      const y = 26 + ri * 38;
      cells.push(`<text x="${ml - 12}" y="${y + 19}" text-anchor="end" font-size="12" font-weight="600" fill="#353d4a">${row.label}</text>`);
      D.seeds.forEach((seed, ci) => {
        const val = getQuotaCounts(seed, row.key, quotaRound);
        const x = ml + ci * cw + 2;
        const w = cw - 4;
        const t = row.color(val);
        const fill =
          row.key === '自主反馈配额'
            ? `rgba(15, 107, 92, ${0.14 + t * 0.86})`
            : row.key === '固定题型配额'
            ? `rgba(30, 86, 160, ${0.14 + t * 0.72})`
            : `rgba(100, 110, 128, ${0.09 + t * 0.76})`;
        const textFill = t > 0.52 ? '#ffffff' : '#161a20';
        const selStroke = seed === quotaSeed ? '#c24124' : 'transparent';
        cells.push(
          `<g class="matrix-cell" data-seed="${seed}" data-strat="${row.key}" data-val="${val}" style="cursor:pointer">
            <rect x="${x.toFixed(1)}" y="${y}" width="${w.toFixed(1)}" height="29" rx="6" fill="${fill}" stroke="${selStroke}" stroke-width="2"/>
            <text x="${(x + w / 2).toFixed(1)}" y="${y + 19}" text-anchor="middle" font-size="12" font-family="var(--mono)" font-weight="700" fill="${textFill}">${val}</text>
          </g>`
        );
      });
    });

    const xLabels = D.seeds
      .map((s, ci) => {
        const x = ml + ci * cw + cw / 2;
        return `<text x="${x.toFixed(1)}" y="${156}" text-anchor="middle" font-size="10.5" font-family="var(--mono)" fill="${
          s === quotaSeed ? '#c24124' : '#5f6775'
        }" font-weight="${s === quotaSeed ? '700' : '400'}">${s.slice(2)}</text>`;
      })
      .join('');

    $('matrixSubtitle').textContent = `${
      quotaRound === 'all' ? '三轮合计 18 页中的' : `第 ${Number(quotaRound) + 1} 轮 6 页中的`
    }含字母页数（点击任意格子切换种子）`;
    const wrap = $('quotaMatrixSvg');
    wrap.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="16 对种子各策略抽到含字母页数分布">${cells.join('')}${xLabels}</svg>`;

    wrap.querySelectorAll('.matrix-cell').forEach((el) => {
      el.addEventListener('mousemove', (evt) => {
        showTip(
          evt,
          `<strong>种子 ${el.dataset.seed}</strong><br>${el.dataset.strat}<br>含字母页：<b>${el.dataset.val} / ${maxVal}</b>`
        );
      });
      el.addEventListener('mouseleave', hideTip);
      el.addEventListener('click', () => {
        quotaSeed = el.dataset.seed;
        renderQuota();
      });
    });
  }

  initQuotaControls();
  renderQuota();

  /* ------------------------------------------------------------------------
     Section 4: A100 Release Gate Simulator + Post-Publish + Perturbations
     ------------------------------------------------------------------------ */
  let gateJobIdx = 2; // default to live-462cfb5ebd3b (published)
  const comboLabels = {
    parent: '本轮基准 (parent)',
    update: '双模型联合更新',
    'ocr-only': '仅更新识别器',
    'det-only': '仅更新检测器',
    'parent-nms': '旧权重仅去重 (对照)',
  };

  function evaluateGate(row, base) {
    if (row.combo === 'parent') return { pass: true, code: 'BASE', text: '基准参照' };
    if (row.combo === 'parent-nms') return { pass: true, code: 'CTRL', text: '仅作对照' };
    const reasons = [];
    if (row.map50 + 1e-6 < base.map50) reasons.push('mAP 下降');
    if (row.ocr + 1e-6 < base.ocr) reasons.push('文字下降');
    if (row.f1 <= base.f1) reasons.push('F1 未提升');
    if (row.p95 > base.p95 * 1.2) reasons.push('耗时超限');
    return reasons.length ? { pass: false, code: 'REJ', text: reasons.join(' · ') } : { pass: true, code: 'PASS', text: '通过准入 ✓' };
  }

  function renderGate() {
    const tabs = $('gateJobTabs');
    tabs.innerHTML = D.gateJobs
      .map(
        (j, i) => `<button type="button" role="tab" aria-selected="${i === gateJobIdx}" data-gj="${i}">
          <span class="mono">${j.job}</span> · ${j.status === 'published' ? '已发布' : '已拦截'}
        </button>`
      )
      .join('');
    tabs.querySelectorAll('[data-gj]').forEach((b) => {
      b.addEventListener('click', () => {
        gateJobIdx = Number(b.dataset.gj);
        renderGate();
      });
    });

    const job = D.gateJobs[gateJobIdx];
    const base = job.rows.find((r) => r.combo === 'parent');
    const isPub = job.status === 'published';
    const winner = job.rows.find((r) => r.combo === 'ocr-only');

    $('gateSummary').className = `gate-summary ${isPub ? 'is-pub' : 'is-rej'}`;
    $('gateSummary').innerHTML = isPub
      ? `<div><strong>准入通过 · ${job.job} 已上线</strong>（${job.device} · 30 页验证集）。仅更新识别器 + 重复框过滤使整页 F1 从 <b>${fmtPct(base.f1)}</b> 升至 <b>${fmtPct(winner.f1)}</b>（+${(winner.f1 - base.f1).toFixed(2)} pp）。</div>
         <span class="chip chip-ok">PUBLISHED</span>`
      : `<div><strong>准入拦截 · ${job.job} 未上线</strong>（${job.device} · 30 页验证集）。全部微调候选因 <b>文字准确率低于基准 ${fmtPct(base.ocr)}</b> 被自动闸门拒绝，保留旧版在线服务。</div>
         <span class="chip chip-bad">REJECTED</span>`;

    $('gateTableBody').innerHTML = job.rows
      .map((r) => {
        const res = evaluateGate(r, base);
        const isBase = r.combo === 'parent';
        const isWin = isPub && r.combo === 'ocr-only';
        const ocrDiff = r.ocr - base.ocr;
        const f1Diff = r.f1 - base.f1;
        const dPill = (val) =>
          isBase || Math.abs(val) < 0.005
            ? ''
            : `<span class="delta-pill ${val > 0 ? 'delta-up' : 'delta-down'}">${fmtSigned(val)}</span>`;
        const badge =
          res.code === 'BASE'
            ? `<span class="chip">基准</span>`
            : res.code === 'CTRL'
            ? `<span class="chip chip-cobalt">${res.text}</span>`
            : res.code === 'PASS'
            ? `<span class="chip chip-ok">${res.text}</span>`
            : `<span class="chip chip-bad">${res.text}</span>`;
        return `<tr class="${isWin ? 'row-highlight' : isBase ? 'row-base' : ''}">
          <td>${comboLabels[r.combo] || r.combo}</td>
          <td class="mono">${fmtPct(r.map50)}</td>
          <td class="mono">${fmtPct(r.ocr)}${dPill(ocrDiff)}</td>
          <td class="mono">${fmtPct(r.f1)}${dPill(f1Diff)}</td>
          <td class="mono">${r.p95.toFixed(1)} ms</td>
          <td>${badge}</td>
        </tr>`;
      })
      .join('');
  }

  function renderPostPublishAndPerturb() {
    $('postPubChart').innerHTML = D.postPublish
      .map((p) => {
        const tpPct = (p.tp / p.gt) * 100;
        const wrPct = (p.wrong / p.gt) * 100;
        const msPct = (p.miss / p.gt) * 100;
        return `<div>
          <div class="stack-item-head">
            <strong>${p.version}</strong>
            <span class="mono">F1 <b>${fmtPct(p.f1)}</b> · P95 ${p.p95.toFixed(1)} ms</span>
          </div>
          <div class="stack-track" aria-label="${p.version}：全对 ${p.tp}，错读 ${p.wrong}，漏检 ${p.miss}">
            <div class="stack-tp" style="width:${tpPct}%">${p.tp}</div>
            <div class="stack-wrong" style="width:${wrPct}%">${p.wrong}</div>
            <div class="stack-miss" style="width:${msPct}%">${p.miss}</div>
          </div>
          <div class="stack-meta">
            <span>全对 ${p.tp} / ${p.gt}</span>
            <span>错读 ${p.wrong}</span>
            <span>漏检 ${p.miss}</span>
            <span>误检 <b>${p.extra}</b></span>
          </div>
        </div>`;
      })
      .join('') +
      `<div class="mini-legend" style="margin-top:4px">
        <span><i class="swatch" style="background:var(--teal)"></i>定位且读对</span>
        <span><i class="swatch" style="background:#e09f5a"></i>错读</span>
        <span><i class="swatch" style="background:#c9c3b6"></i>漏检</span>
      </div>`;

    $('perturbChart').innerHTML = D.perturbations
      .map(
        (pt) => `<div class="perturb-row">
          <div class="perturb-head">
            <strong>${pt.name}</strong>
            <span class="mono text-teal"><b>+${pt.delta.toFixed(2)} pp</b></span>
          </div>
          <div class="perturb-bar-bg">
            <div class="perturb-bar-pub" style="width:${pt.pub_f1}%"></div>
            <div class="perturb-bar-prev" style="width:${pt.prev_f1}%"></div>
          </div>
          <div class="perturb-sub mono">
            <span>发布前 ${fmtPct(pt.prev_f1)} → 发布版 ${fmtPct(pt.pub_f1)}</span>
            <span>95% CI [+${pt.ci[0].toFixed(2)}, +${pt.ci[1].toFixed(2)}]</span>
          </div>
        </div>`
      )
      .join('');
  }

  renderGate();
  renderPostPublishAndPerturb();

  /* ------------------------------------------------------------------------
     Section 5: Full-Page 4-Version Model Comparison
     ------------------------------------------------------------------------ */
  let verIdx = 3; // default to live-462cfb5ebd3b
  let verSelBox = -1;

  function renderCompare() {
    const tabs = $('verTabs');
    tabs.innerHTML = D.versions
      .map(
        (v, i) => `<button type="button" role="tab" aria-selected="${i === verIdx}" data-ver="${i}">${v.label}</button>`
      )
      .join('');
    tabs.querySelectorAll('[data-ver]').forEach((b) => {
      b.addEventListener('click', () => {
        verIdx = Number(b.dataset.ver);
        verSelBox = -1;
        renderCompare();
      });
    });

    const isDiff = $('chkDiffMode').checked;
    $('compareLayout').hidden = isDiff;
    $('diffGrid').hidden = !isDiff;

    if (isDiff) {
      const r0 = D.versions[0];
      const live = D.versions[3];
      $('diffSheetR0').innerHTML = buildSheetHTML('media/numbers.png', 768, 768, r0.regions, {
        highlightQ2: true,
        showDup: true,
        prefix: 'dr0',
      });
      $('diffSheetLive').innerHTML = buildSheetHTML('media/numbers.png', 768, 768, live.regions, {
        highlightQ2: true,
        showDup: true,
        prefix: 'dlv',
      });
      return;
    }

    const v = D.versions[verIdx];
    const sheet = $('verSheet');
    sheet.innerHTML = buildSheetHTML('media/numbers.png', 768, 768, v.regions, {
      selectedIdx: verSelBox,
      highlightQ2: true,
      showDup: true,
      prefix: 'ver',
    });
    sheet.querySelectorAll('[data-ver-idx]').forEach((b) => {
      b.addEventListener('click', () => {
        verSelBox = Number(b.dataset.verIdx);
        renderCompare();
      });
    });

    $('verSummary').textContent = `${v.version} · ${v.summary}`;
    $('verBoxCount').textContent = v.regions.length;

    // Q2 focus crop & readings
    drawCrop($('q2CropCanvas'), 'media/numbers.png', [92, 260, 344, 342], 12);
    const q2 = v.regions.filter((r) => r.is_q2);
    const allRight = q2.length === 1 && q2[0].text === '10-(-25)=35';
    const badge = $('q2Badge');
    badge.className = `chip ${allRight ? 'chip-ok' : q2.some((x) => x.text === '10-(-25)=35') ? 'chip-sim' : 'chip-bad'}`;
    badge.textContent = allRight ? '1 框全对' : `${q2.length} 框 · ${q2.length > 1 ? '有重复框' : '括号误读'}`;
    $('q2Readings').innerHTML = q2
      .map((r) => {
        const ok = r.text === '10-(-25)=35';
        return `<div class="q2-row ${ok ? 'is-right' : 'is-wrong'}">
          <span>${esc(r.text)}</span>
          <span class="small muted">det ${(r.det_score * 100).toFixed(0)}% · ocr ${(r.ocr_score * 100).toFixed(1)}%</span>
        </div>`;
      })
      .join('');

    const list = $('verList');
    list.innerHTML = v.regions
      .map((r, i) => {
        const isSel = i === verSelBox;
        const badges = [];
        if (r.is_q2) badges.push('<span class="mini-badge q2">第 2 题</span>');
        if (r.dup_of !== null) badges.push(`<span class="mini-badge dup">与 ${pad2(r.dup_of + 1)} 重复</span>`);
        return `<button type="button" data-vrow="${i}" class="region-row ${isSel ? 'selected is-ok-selected' : ''}">
          <span class="r-idx">${pad2(i + 1)}</span>
          <span class="r-main">
            <span class="r-text">${esc(r.text)}</span>
            ${badges.length ? `<span class="r-badges">${badges.join('')}</span>` : ''}
          </span>
          <span class="r-conf">${(r.ocr_score * 100).toFixed(1)}%</span>
        </button>`;
      })
      .join('');
    list.querySelectorAll('[data-vrow]').forEach((row) => {
      row.addEventListener('click', () => {
        verSelBox = Number(row.dataset.vrow);
        renderCompare();
      });
    });
  }

  $('chkDiffMode').addEventListener('change', renderCompare);
  renderCompare();

  /* ------------------------------------------------------------------------
     Section 6: Experiment Evidence & Pure-SVG Charts
     ------------------------------------------------------------------------ */
  let sliceKey = 'balanced';
  let deltaRound = '3';
  const sliceOrder = ['balanced', 'ratio41', 'letter', 'digit', 'reuse160'];

  function initResultsControls() {
    $('sliceTabs').innerHTML = sliceOrder
      .map(
        (k) => `<button type="button" role="tab" aria-selected="${k === sliceKey}" data-sl="${k}">${D.slices[k].label}</button>`
      )
      .join('');
    $('sliceTabs').querySelectorAll('[data-sl]').forEach((b) => {
      b.addEventListener('click', () => {
        sliceKey = b.dataset.sl;
        renderResults();
      });
    });

    $('deltaRoundTabs').innerHTML = ['1', '2', '3']
      .map((r) => `<button type="button" aria-pressed="${r === deltaRound}" data-dr="${r}">R${r}</button>`)
      .join('');
    $('deltaRoundTabs').querySelectorAll('[data-dr]').forEach((b) => {
      b.addEventListener('click', () => {
        deltaRound = b.dataset.dr;
        renderResults();
      });
    });
  }

  function renderResults() {
    document.querySelectorAll('#sliceTabs button').forEach((b) => {
      b.setAttribute('aria-selected', b.dataset.sl === sliceKey);
    });
    document.querySelectorAll('#deltaRoundTabs button').forEach((b) => {
      b.setAttribute('aria-pressed', b.dataset.dr === deltaRound);
    });

    const s = D.slices[sliceKey];
    $('sliceDesc').textContent = s.desc;

    renderTrajectorySvg(s);
    renderSeedForestSvg(s);
    renderResultsTable(s);

    const r3 = s.rounds['3'];
    const callout = $('findingCallout');
    const conclusions = {
      balanced: {
        warn: false,
        text: `<strong>主结论（均衡 1∶1）：</strong> 自主反馈配额连续三轮稳定领先同池随机，末轮 F1 达 <b>${fmtPct(r3.feedback)}</b> 对 ${fmtPct(r3.random)}（<b>${fmtSigned(r3.diff_fb_rand)} pp</b>，16 对赢 ${r3.win_fb_rand} 对，95% CI [${fmtSigned(r3.ci_fb_rand[0])}, ${fmtSigned(r3.ci_fb_rand[1])}]）；略低于已知目标分布的固定均分（${fmtPct(r3.fixed)}）。`,
      },
      ratio41: {
        warn: true,
        text: `<strong>分布依赖（按候选原比例 4∶1 加权）：</strong> 重加权同一批测试页后，反馈配额末轮差值归零为 <b>${fmtSigned(r3.diff_fb_rand)} pp</b>（95% CI [${fmtSigned(r3.ci_fb_rand[0])}, ${fmtSigned(r3.ci_fb_rand[1])}]，仅赢 ${r3.win_fb_rand}/16 对）。优势并非无条件泛化。`,
      },
      letter: {
        warn: false,
        text: `<strong>稀缺题型增益（仅含字母页）：</strong> 反馈配额末轮 F1 达 <b>${fmtPct(r3.feedback)}</b>，较随机（${fmtPct(r3.random)}）大涨 <b>${fmtSigned(r3.diff_fb_rand)} pp</b>，且 16/16 种子全胜。`,
      },
      digit: {
        warn: true,
        text: `<strong>配额倾斜代价（仅数字页）：</strong> 向含字母页倾斜导致纯数字页训练量减少，末轮反馈配额为 ${fmtPct(r3.feedback)}，较随机（${fmtPct(r3.random)}）<b>${fmtSigned(r3.diff_fb_rand)} pp</b>。如实报告负向代价。`,
      },
      reuse160: {
        warn: false,
        text: `<strong>诊断对照（复用 160 页，非主确认集）：</strong> 趋势与独立 48 页一致，末轮 <b>${fmtSigned(r3.diff_fb_rand)} pp</b>（${r3.win_fb_rand}/16 胜，CI [${fmtSigned(r3.ci_fb_rand[0])}, ${fmtSigned(r3.ci_fb_rand[1])}]）。因该集曾用于诊断，不与独立 48 页合并。`,
      },
    };
    const c = conclusions[sliceKey];
    callout.className = `finding-callout ${c.warn ? 'is-warn' : ''}`;
    callout.innerHTML = c.text;
  }

  function renderTrajectorySvg(s) {
    const W = 460;
    const H = 252;
    const ml = 46;
    const mr = 54;
    const mt = 20;
    const mb = 36;
    const iw = W - ml - mr;
    const ih = H - mt - mb;

    const hasR0 = s.r0 !== null;
    const xs = hasR0 ? [0, 1, 2, 3] : [1, 2, 3];
    const xPos = (r) => ml + ((r - xs[0]) / (xs[xs.length - 1] - xs[0])) * iw;

    const allVals = [];
    if (hasR0) allVals.push(s.r0);
    ['1', '2', '3'].forEach((k) => {
      allVals.push(s.rounds[k].random, s.rounds[k].fixed, s.rounds[k].feedback);
    });
    const yMin = Math.max(0, Math.floor((Math.min(...allVals) - 4) / 5) * 5);
    const yMax = Math.min(100, Math.ceil((Math.max(...allVals) + 4) / 5) * 5);
    const yPos = (v) => mt + ((yMax - v) / (yMax - yMin)) * ih;

    const grid = [];
    const step = yMax - yMin > 30 ? 10 : 5;
    for (let yv = yMin; yv <= yMax; yv += step) {
      const yy = yPos(yv);
      grid.push(`<line x1="${ml}" y1="${yy}" x2="${W - mr}" y2="${yy}" stroke="#e2dcd0" stroke-width="1"/>`);
      grid.push(`<text x="${ml - 8}" y="${yy + 4}" text-anchor="end" font-size="11" font-family="var(--mono)" fill="#5f6775">${yv}%</text>`);
    }
    xs.forEach((r) => {
      grid.push(`<text x="${xPos(r)}" y="${H - 12}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#353d4a">R${r}</text>`);
    });

    const series = [
      { key: 'random', label: '同池随机', color: '#7b8494', dash: '5 4' },
      { key: 'fixed', label: '固定均分', color: '#1e56a0', dash: '' },
      { key: 'feedback', label: '自主反馈配额', color: '#0f6b5c', dash: '' },
    ];

    const lines = [];
    const dots = [];
    series.forEach((sr) => {
      const pts = xs.map((r) => {
        const val = r === 0 ? s.r0 : s.rounds[String(r)][sr.key];
        return { r, val, x: xPos(r), y: yPos(val) };
      });
      const d = pts.map((p, idx) => `${idx ? 'L' : 'M'}${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(' ');
      lines.push(`<path d="${d}" fill="none" stroke="${sr.color}" stroke-width="${sr.key === 'feedback' ? 2.8 : 2}" stroke-dasharray="${sr.dash}" stroke-linejoin="round" stroke-linecap="round"/>`);
      pts.forEach((p, idx) => {
        dots.push(`<circle class="svg-pt" cx="${p.x.toFixed(1)}" cy="${p.y.toFixed(1)}" r="${sr.key === 'feedback' ? 4.5 : 3.8}" fill="${sr.color}" stroke="#fff" stroke-width="1.5"
          data-tip="<strong>${sr.label} · R${p.r}</strong><br>整页 F1：<b>${fmtPct(p.val)}</b>" style="cursor:pointer"/>`);
        if (idx === pts.length - 1) {
          dots.push(`<text x="${p.x + 8}" y="${p.y + 4}" font-size="11" font-family="var(--mono)" font-weight="700" fill="${sr.color}">${p.val.toFixed(1)}%</text>`);
        }
      });
    });

    const wrap = $('chartTrajectory');
    wrap.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="整页 F1 演进折线图">${grid.join('')}${lines.join('')}${dots.join('')}</svg>`;
    wrap.querySelectorAll('.svg-pt').forEach((pt) => {
      pt.addEventListener('mousemove', (e) => showTip(e, pt.dataset.tip));
      pt.addEventListener('mouseleave', hideTip);
    });
    $('trajFoot').textContent = hasR0
      ? `冷启动共享 R0 = ${fmtPct(s.r0)}；每轮各策略累计 30 → 36 → 42 → 48 页。`
      : `该切片未单独记录 R0；展示 R1–R3（每轮累计 +6 页）。`;
  }

  function renderSeedForestSvg(s) {
    const rows = D.seedDeltas[sliceKey][deltaRound];
    const rStats = s.rounds[deltaRound];
    const W = 490;
    const H = 252;
    const ml = 36;
    const mr = 18;
    const mt = 20;
    const mb = 36;
    const iw = W - ml - mr;
    const ih = H - mt - mb;

    const vals = rows.map((r) => r.delta).concat(rStats.ci_fb_rand, [0]);
    const minV = Math.floor((Math.min(...vals) - 2) / 5) * 5;
    const maxV = Math.ceil((Math.max(...vals) + 2) / 5) * 5;
    const yPos = (v) => mt + ((maxV - v) / (maxV - minV)) * ih;

    const y0 = yPos(0);
    const yMean = yPos(rStats.diff_fb_rand);
    const yLo = yPos(rStats.ci_fb_rand[0]);
    const yHi = yPos(rStats.ci_fb_rand[1]);

    const grid = [];
    const step = maxV - minV > 25 ? 10 : 5;
    for (let yv = minV; yv <= maxV; yv += step) {
      const yy = yPos(yv);
      grid.push(`<line x1="${ml}" y1="${yy}" x2="${W - mr}" y2="${yy}" stroke="${yv === 0 ? '#161a20' : '#e2dcd0'}" stroke-width="${yv === 0 ? 1.4 : 1}"/>`);
      grid.push(`<text x="${ml - 6}" y="${yy + 4}" text-anchor="end" font-size="10.5" font-family="var(--mono)" fill="#5f6775">${yv > 0 ? '+' + yv : yv}</text>`);
    }

    const ciBand = `<rect x="${ml}" y="${Math.min(yHi, yLo)}" width="${iw}" height="${Math.abs(yLo - yHi)}" fill="rgba(15,107,92,0.10)"/>`;
    const meanLine = `<line x1="${ml}" y1="${yMean}" x2="${W - mr}" y2="${yMean}" stroke="#0f6b5c" stroke-width="1.6" stroke-dasharray="5 4"/>`;

    const bw = iw / rows.length;
    const bars = rows
      .map((r, i) => {
        const x = ml + i * bw + 3;
        const w = Math.max(6, bw - 6);
        const y = r.delta >= 0 ? yPos(r.delta) : y0;
        const h = Math.max(2, Math.abs(yPos(r.delta) - y0));
        const fill = r.delta >= 0 ? '#0f6b5c' : '#c24124';
        const tip = `<strong>种子 ${r.seed} · R${deltaRound}</strong><br>反馈配额：${r.fb.toFixed(2)}%<br>同池随机：${r.rand.toFixed(2)}%<br>差值：<b>${fmtSigned(r.delta)} pp</b>`;
        return `<rect class="svg-bar" x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${w.toFixed(1)}" height="${h.toFixed(1)}" rx="3" fill="${fill}" opacity="0.88" data-tip="${tip}" style="cursor:pointer"/>
          <text x="${(x + w / 2).toFixed(1)}" y="${H - 13}" text-anchor="middle" font-size="9.2" font-family="var(--mono)" fill="#5f6775">${r.seed.slice(4)}</text>`;
      })
      .join('');

    const wrap = $('chartSeedForest');
    wrap.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="16 对种子配对差值柱状分布图">${ciBand}${grid.join('')}${meanLine}${bars}</svg>`;
    wrap.querySelectorAll('.svg-bar').forEach((el) => {
      el.addEventListener('mousemove', (e) => showTip(e, el.dataset.tip));
      el.addEventListener('mouseleave', hideTip);
    });
    $('forestFoot').textContent = `R${deltaRound} 均差 ${fmtSigned(rStats.diff_fb_rand)} pp（虚线），浅绿带为 95% 配对区间 [${fmtSigned(rStats.ci_fb_rand[0])}, ${fmtSigned(rStats.ci_fb_rand[1])}]，胜场 ${rStats.win_fb_rand}/16。`;
  }

  function renderResultsTable(s) {
    const r1 = s.rounds['1'];
    const r2 = s.rounds['2'];
    const r3 = s.rounds['3'];
    const rows = [
      {
        name: '同池随机（基线）',
        cls: 'row-base',
        f1s: [r1.random, r2.random, r3.random],
        diff: '—',
        ci: '—',
        win: '—',
      },
      {
        name: '固定题型均分',
        cls: '',
        f1s: [r1.fixed, r2.fixed, r3.fixed],
        diff: `${fmtSigned(r3.diff_fix_rand)} pp`,
        ci: `[${fmtSigned(r3.ci_fix_rand[0])}, ${fmtSigned(r3.ci_fix_rand[1])}]`,
        win: `${r3.win_fix_rand}/16`,
      },
      {
        name: '自主反馈配额',
        cls: 'row-highlight',
        f1s: [r1.feedback, r2.feedback, r3.feedback],
        diff: `${fmtSigned(r3.diff_fb_rand)} pp`,
        ci: `[${fmtSigned(r3.ci_fb_rand[0])}, ${fmtSigned(r3.ci_fb_rand[1])}]`,
        win: `${r3.win_fb_rand}/16`,
      },
    ];
    $('resultsTableBody').innerHTML = rows
      .map(
        (r) => `<tr class="${r.cls}">
          <td>${r.name}</td>
          <td class="mono">${fmtPct(r.f1s[0])}</td>
          <td class="mono">${fmtPct(r.f1s[1])}</td>
          <td class="mono">${fmtPct(r.f1s[2])}</td>
          <td class="mono">${r.diff}</td>
          <td class="mono">${r.ci}</td>
          <td class="mono">${r.win}</td>
        </tr>`
      )
      .join('');
  }

  function renderAttributionAndControls() {
    // Component attribution (balanced)
    const bal = D.attribution.find((a) => a.scope === 'balanced');
    const items = [
      { label: '总差值（完整替换）', ...bal.total, color: '#161a20' },
      { label: '仅识别器贡献', ...bal.ocr, color: '#0f6b5c' },
      { label: '仅检测端贡献', ...bal.det, color: '#1e56a0' },
    ];
    const W1 = 480;
    const H1 = 156;
    const ml1 = 140;
    const mr1 = 48;
    const xPos1 = (v) => ml1 + ((v + 2) / 11) * (W1 - ml1 - mr1);
    const xZero1 = xPos1(0);

    const g1 = [];
    [-2, 0, 2, 4, 6, 8].forEach((t) => {
      const x = xPos1(t);
      g1.push(`<line x1="${x}" y1="16" x2="${x}" y2="122" stroke="${t === 0 ? '#161a20' : '#e2dcd0'}" stroke-width="${t === 0 ? 1.4 : 1}"/>`);
      g1.push(`<text x="${x}" y="142" text-anchor="middle" font-size="10.5" font-family="var(--mono)" fill="#5f6775">${t > 0 ? '+' + t : t}</text>`);
    });
    items.forEach((it, idx) => {
      const y = 28 + idx * 32;
      const x1 = Math.min(xZero1, xPos1(it.diff));
      const bw = Math.max(2, Math.abs(xPos1(it.diff) - xZero1));
      const cLo = xPos1(it.ci[0]);
      const cHi = xPos1(it.ci[1]);
      g1.push(`<text x="${ml1 - 10}" y="${y + 13}" text-anchor="end" font-size="12" font-weight="600" fill="#353d4a">${it.label}</text>`);
      g1.push(`<rect class="svg-tip" x="${x1}" y="${y}" width="${bw}" height="18" rx="4" fill="${it.color}" opacity="0.9"
        data-tip="<strong>${it.label}</strong><br>均值：<b>${fmtSigned(it.diff)} pp</b><br>95% CI：[${fmtSigned(it.ci[0])}, ${fmtSigned(it.ci[1])}]<br>正差种子：${it.wins}/16" style="cursor:pointer"/>`);
      g1.push(`<line x1="${cLo}" y1="${y + 9}" x2="${cHi}" y2="${y + 9}" stroke="#161a20" stroke-width="1.4" opacity="0.65"/>`);
      g1.push(`<text x="${Math.max(cHi, x1 + bw) + 6}" y="${y + 13}" font-size="11" font-family="var(--mono)" font-weight="700" fill="${it.color}">${fmtSigned(it.diff)}</text>`);
    });
    $('chartAttribution').innerHTML = `<svg viewBox="0 0 ${W1} ${H1}" role="img" aria-label="组件正交替换贡献图">${g1.join('')}</svg>`;
    $('chartAttribution').querySelectorAll('.svg-tip').forEach((el) => {
      el.addEventListener('mousemove', (e) => showTip(e, el.dataset.tip));
      el.addEventListener('mouseleave', hideTip);
    });

    // Review17 R3 Controls Forest Plot
    const W2 = 500;
    const H2 = 216;
    const ml2 = 178;
    const mr2 = 52;
    const xPos2 = (v) => ml2 + ((v + 4) / 13) * (W2 - ml2 - mr2);
    const xZero2 = xPos2(0);
    const g2 = [];
    [-4, -2, 0, 2, 4, 6, 8].forEach((t) => {
      const x = xPos2(t);
      g2.push(`<line x1="${x}" y1="14" x2="${x}" y2="186" stroke="${t === 0 ? '#c24124' : '#e2dcd0'}" stroke-width="${t === 0 ? 1.4 : 1}" stroke-dasharray="${t === 0 ? '4 3' : ''}"/>`);
      g2.push(`<text x="${x}" y="204" text-anchor="middle" font-size="10.5" font-family="var(--mono)" fill="#5f6775">${t > 0 ? '+' + t : t}</text>`);
    });
    D.r3Controls.forEach((c, idx) => {
      const y = 26 + idx * 27;
      const cx = xPos2(c.diff);
      const lo = xPos2(c.ci[0]);
      const hi = xPos2(c.ci[1]);
      const col = c.ci[0] > 0 ? '#0f6b5c' : c.diff < 0 ? '#b2690e' : '#5f6775';
      g2.push(`<text x="${ml2 - 10}" y="${y + 4}" text-anchor="end" font-size="11.2" font-weight="600" fill="#353d4a">${c.label}</text>`);
      g2.push(`<g class="svg-tip" data-tip="<strong>${c.label}</strong><br>${c.left_f1.toFixed(2)}% vs ${c.right_f1.toFixed(2)}%<br>差值：<b>${fmtSigned(c.diff)} pp</b><br>CI：[${fmtSigned(c.ci[0])}, ${fmtSigned(c.ci[1])}] · 胜 ${c.wins}/${c.n}" style="cursor:pointer">
        <line x1="${lo}" y1="${y}" x2="${hi}" y2="${y}" stroke="${col}" stroke-width="2.4" stroke-linecap="round"/>
        <circle cx="${cx}" cy="${y}" r="4.5" fill="${col}" stroke="#fff" stroke-width="1.4"/>
        <text x="${W2 - mr2 + 8}" y="${y + 4}" font-size="10.8" font-family="var(--mono)" font-weight="700" fill="${col}">${fmtSigned(c.diff)}</text>
      </g>`);
    });
    $('chartControls').innerHTML = `<svg viewBox="0 0 ${W2} ${H2}" role="img" aria-label="答辩补做多基线森林图">${g2.join('')}</svg>`;
    $('chartControls').querySelectorAll('.svg-tip').forEach((el) => {
      el.addEventListener('mousemove', (e) => showTip(e, el.dataset.tip));
      el.addEventListener('mouseleave', hideTip);
    });
  }

  initResultsControls();
  renderResults();
  renderAttributionAndControls();

  /* ------------------------------------------------------------------------
     Modal Lightbox, Replay Ledger, Protocol & Shortcuts
     ------------------------------------------------------------------------ */
  const modal = $('modal');
  const shotTitles = {
    recognition: '图 2 · 真实审校台标记与纠错截图',
    return: '图 3 · Label Studio 真实回执任务 #75',
    studio: '图 4 · Label Studio 整页审校记录',
    training: '图 5 · A100 增量训练导出截图',
    published: '图 6 · A100 五组验证与准入发布截图',
  };

  function openModal(title, html, zoomable = false) {
    stopAutoplay();
    $('modalTitle').textContent = title;
    $('modalBody').innerHTML = html;
    $('modalZoom').hidden = !zoomable;
    $('modalZoom').textContent = '放大原图';
    modal.showModal();
  }

  $('modalZoom').addEventListener('click', () => {
    const img = $('modalBody').querySelector('img');
    if (!img) return;
    const big = img.classList.toggle('large');
    $('modalZoom').textContent = big ? '还原适配' : '放大原图';
  });
  $('modalClose').addEventListener('click', () => modal.close());
  modal.addEventListener('click', (e) => {
    if (e.target === modal) modal.close();
  });

  document.querySelectorAll('[data-shot]').forEach((el) => {
    el.addEventListener('click', () => {
      const k = el.dataset.shot;
      openModal(shotTitles[k] || '截图原件', `<img class="modal-img" src="media/${k}.png" alt="${esc(shotTitles[k] || '')}">`, true);
    });
  });

  $('btnReplayLedger').addEventListener('click', () => {
    const rows = D.replay
      .map(
        (r) => `<tr>
          <td class="mono">R${r.round}</td>
          <td class="mono">#${r.task}</td>
          <td class="mono">${r.page}</td>
          <td class="mono">${r.boxes}</td>
          <td class="mono">${r.miss}/${r.extra}/${r.wrong}</td>
          <td class="mono">${r.img_hash}</td>
          <td class="mono">${r.export_hash}</td>
        </tr>`
      )
      .join('');
    openModal(
      'Label Studio 项目 5 · 18 页审校回放台账',
      `<p class="muted small" style="margin-bottom:12px">以下 18 页（144 题）均经真实预测与公开参考模拟修订后通过公开 API 写入并导出快照。</p>
      <div class="table-scroll"><table class="data-table">
        <thead><tr><th>轮次</th><th>任务号</th><th>页面 ID</th><th>框数</th><th>漏/误/错</th><th>原图摘要</th><th>导出快照</th></tr></thead>
        <tbody>${rows}</tbody>
      </table></div>`
    );
  });

  function openProtocol() {
    openModal(
      '实验协议与统计口径说明',
      `<div class="modal-prose">
        <p><strong>主实验设计：</strong> 从共享 30 页、240 题冷启动（R0）出发，各策略在相同候选池与标注预算下每轮新增 6 页、48 题，共三轮累计 48 页、384 题。冻结 16 对独立随机种子（610001–611516），共 144 个续训检查点。</p>
        <p><strong>评分指标：</strong> 位置一对一匹配且转写严格一致才计命中。整页 F1 = 2 × 命中数 ÷ (预测框数 + 参考题数)。稳定性预设为：至少 80% 种子胜出且联合重采样 95% 区间下限 &gt; 0。</p>
        <p><strong>独立性与隔离：</strong> 独立测试集含 24 页数字算式与 24 页含字母算式，严禁参与训练、选样、调参或部署准入。4∶1 比例视图系对同一批 48 页按候选池先验重新加权。</p>
        <p><strong>真实性边界：</strong> 所有样页均由 HME100K 公开手写图像合成。线上审校回放、增量训练与主实验反馈事件均采用公开参考标注模拟；演示版模型（610708 / live-462cfb5ebd3b）源自独立验证门槛。</p>
      </div>`
    );
  }
  $('btnProtocol').addEventListener('click', openProtocol);

  function openGuide() {
    openModal(
      '演示说明与快捷键',
      `<div class="modal-prose">
        <p>本页面为<strong>完全离线可运行</strong>的交互演示版本：全部数据来自冻结的项目 CSV/JSON，无需连接 GPU 或后台服务即可完整体验。</p>
        <p><span class="kbd">←</span> / <span class="kbd">→</span> 切换章节　·　<span class="kbd">A</span> 开启/停止自动导览　·　<span class="kbd">F</span> 切换全屏　·　<span class="kbd">?</span> 打开帮助　·　<span class="kbd">Esc</span> 关闭弹窗或停止自动播放</p>
        <p style="display:flex;gap:12px;margin-top:16px">
          <button type="button" class="btn-primary" id="modalPlayBtn">从头自动演示</button>
          <button type="button" class="btn-secondary" id="modalFullBtn">切换全屏</button>
        </p>
      </div>`
    );
    $('modalPlayBtn').addEventListener('click', () => {
      modal.close();
      goSection(0);
      startAutoplay();
    });
    $('modalFullBtn').addEventListener('click', () => {
      modal.close();
      toggleFullscreen();
    });
  }
  $('btnGuide').addEventListener('click', openGuide);
  $('btnFooterGuide').addEventListener('click', openGuide);

  /* ------------------------------------------------------------------------
     Scroll Progress, Active Nav, Reveal Observer & Presentation Autoplay
     ------------------------------------------------------------------------ */
  const sections = Array.from(document.querySelectorAll('main > section'));
  const navLinks = Array.from(document.querySelectorAll('.topnav a[data-nav]'));
  let curSecIdx = 0;

  function updateScrollUI() {
    const docH = document.documentElement.scrollHeight - window.innerHeight;
    const pct = docH > 0 ? Math.min(100, Math.max(0, (window.scrollY / docH) * 100)) : 0;
    $('progressFill').style.width = `${pct}%`;

    const mid = window.scrollY + window.innerHeight * 0.35;
    let found = 0;
    sections.forEach((sec, i) => {
      if (sec.offsetTop <= mid) found = i;
    });
    curSecIdx = found;
    const activeId = sections[found]?.id;
    navLinks.forEach((a) => a.classList.toggle('active', a.dataset.nav === activeId));
  }
  window.addEventListener('scroll', updateScrollUI, { passive: true });
  updateScrollUI();

  // Scroll Reveal
  const revealEls = document.querySelectorAll('.reveal');
  if ('IntersectionObserver' in window) {
    const io = new IntersectionObserver(
      (entries) => {
        entries.forEach((en) => {
          if (en.isIntersecting) {
            en.target.classList.add('in');
            io.unobserve(en.target);
          }
        });
      },
      { threshold: 0.08 }
    );
    revealEls.forEach((el) => io.observe(el));
  } else {
    revealEls.forEach((el) => el.classList.add('in'));
  }

  function goSection(idx) {
    if (idx < 0 || idx >= sections.length) return;
    curSecIdx = idx;
    const top = sections[idx].offsetTop - 56;
    window.scrollTo({ top: Math.max(0, top), behavior: 'smooth' });
  }

  async function toggleFullscreen() {
    if (!document.fullscreenEnabled) return;
    try {
      if (document.fullscreenElement) await document.exitFullscreen();
      else await document.documentElement.requestFullscreen();
    } catch {
      /* Ignore fullscreen denial in sandboxed contexts */
    }
  }

  // Autoplay Presentation Tour
  let playRaf = 0;
  let playing = false;

  function stopAutoplay() {
    playing = false;
    cancelAnimationFrame(playRaf);
    $('autoplayBanner').hidden = true;
    document.title = '整页手写作业识别与数据闭环';
  }

  function startAutoplay() {
    playing = true;
    $('autoplayBanner').hidden = false;
    const sec = sections[curSecIdx];
    const dur = (Number(sec.dataset.seconds) || 18) * 1000;
    const t0 = performance.now();
    let lastStep = -1;
    $('autoplayText').textContent = `演示中 · ${sec.dataset.title || ''}`;
    document.title = `▶ ${sec.dataset.title || '整页手写作业识别与数据闭环'}`;

    const tick = (now) => {
      if (!playing) return;
      const elapsed = Math.min(1, (now - t0) / dur);
      $('autoplayBar').style.width = `${elapsed * 100}%`;

      const steps = sec.id === 'compare' ? 4 : 3;
      const st = Math.min(steps - 1, Math.floor(elapsed * steps));
      if (st !== lastStep) {
        lastStep = st;
        if (sec.id === 'quota') {
          quotaRound = ['0', '1', '2'][st] || 'all';
          renderQuota();
        } else if (sec.id === 'compare') {
          verIdx = st;
          $('chkDiffMode').checked = false;
          renderCompare();
        } else if (sec.id === 'results') {
          sliceKey = ['balanced', 'ratio41', 'letter'][st] || 'balanced';
          renderResults();
        }
      }

      if (elapsed >= 1) {
        if (curSecIdx >= sections.length - 1) stopAutoplay();
        else {
          goSection(curSecIdx + 1);
          startAutoplay();
        }
      } else {
        playRaf = requestAnimationFrame(tick);
      }
    };
    playRaf = requestAnimationFrame(tick);
  }

  $('btnStopPlay').addEventListener('click', stopAutoplay);
  $('btnStartTour').addEventListener('click', () => {
    goSection(1);
    toggleFullscreen();
    startAutoplay();
  });

  document.addEventListener('keydown', (e) => {
    if (e.target.tagName === 'INPUT' || e.target.tagName === 'SELECT' || e.target.tagName === 'TEXTAREA') return;
    if (e.altKey || e.metaKey || e.ctrlKey || modal.open) return;
    const k = e.key.toLowerCase();
    if (k === 'a') {
      playing ? stopAutoplay() : startAutoplay();
    } else if (k === 'f') {
      toggleFullscreen();
    } else if (k === '?') {
      openGuide();
    } else if (k === 'escape') {
      stopAutoplay();
    } else if (k === 'arrowright' || k === 'pagedown') {
      e.preventDefault();
      stopAutoplay();
      goSection(curSecIdx + 1);
    } else if (k === 'arrowleft' || k === 'pageup') {
      e.preventDefault();
      stopAutoplay();
      goSection(curSecIdx - 1);
    } else if (k === 'home') {
      e.preventDefault();
      stopAutoplay();
      goSection(0);
    } else if (k === 'end') {
      e.preventDefault();
      stopAutoplay();
      goSection(sections.length - 1);
    }
  });
})();
