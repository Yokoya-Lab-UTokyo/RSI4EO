// Language: the Chinese page (zh/index.html) sets <html lang="zh-CN" data-root="../">; T() gives the Chinese text of a UI string
const ZH = document.documentElement.lang.startsWith('zh');
const ROOT = document.documentElement.dataset.root || '';
const ZH_T = {
  'aerial navigation from language': '语言引导的空中导航',
  'language-guided segmentation': '语言引导分割',
  'SAR ship instances': 'SAR 船只实例分割',
  'large-image VQA, training-free': '大幅影像视觉问答，免训练',
  'land-cover mapping': '土地覆盖制图',
  'building damage, optical + SAR': '建筑损毁评估，光学 + SAR',
  'crop types, Sentinel-2 time series': '作物类型制图，Sentinel-2 时间序列',
  'precipitation nowcasting': '降水临近预报',
  'stereo matching': '立体匹配',
  'canopy height': '冠层高度估计',
  'Ours': 'RSI4EO',
  'accuracy': '准确率',
  'GPT-6-Astra (flagship)': 'GPT-6-Astra（旗舰）',
  'two sizes': '两种规模',
  'older → newer': '旧 → 新',
  'starter 34.0': '起始流程 34.0',
  'Lake shore': '湖岸',
  'Factory roofs': '厂房屋顶',
  'Industrial site': '工业场地',
  'Open lot': '空地',
  'Bareland': '裸地',
  'Rangeland': '草地',
  'Developed': '建成区',
  'Road': '道路',
  'Tree': '树木',
  'Water': '水体',
  'Agriculture': '农田',
  'Building': '建筑',
  'Below threshold': '低于阈值',
  '▶ Play': '▶ 播放',
  '❚❚ Pause': '❚❚ 暂停',
  'Spatial prior': '空间先验',
  '+ Visual refiner': '+ 视觉精修器',
  '+ VLM localizer': '+ VLM 定位器',
  'Final model': '最终模型',
  'Hotel wing': '酒店侧翼',
  'Car park, row 20': '停车场第 20 排',
  'Car by a lawn': '草地边的车',
  'Car behind houses': '房后的车',
  'Reached': '到达',
  'Missed': '未到达',
  'Episode ': '样例 ',
  'RSI4EO, 6 tiles': 'RSI4EO，6 张图块',
  'RSI4EO, all 2,700 tiles': 'RSI4EO，全部 2,700 张',
  'PyramidMamba, previous SOTA': 'PyramidMamba，此前 SOTA',
  'RSI4EO, 114 answers': 'RSI4EO，114 个答案',
  'RSI4EO, all 2,656 answers': 'RSI4EO，全部 2,656 个答案',
  'GazeEarth, previous SOTA': 'GazeEarth，此前 SOTA',
  'Domain adaptation, FDA': '域适应，FDA',
  'Semi-supervised, CCT': '半监督，CCT',
  'Zero-shot, ChangeMamba': '零样本，ChangeMamba',
  'One-shot, ChangeMamba': '单样本，ChangeMamba',
  'RSI4EO, no target label': 'RSI4EO，无目标标注',
  '<i class="kv"></i>verifier <i class="kt"></i>hidden test': '<i class="kv"></i>verifier <i class="kt"></i>隐藏测试集',
  'Copy': '复制',
  'Copied': '已复制',
  'Select and copy': '请手动选中复制',
};
const T = (s) => (ZH && s in ZH_T ? ZH_T[s] : s);

// Data from the paper (Table 2, Figure 6) and the README of the code repository.
const TASKS = [
  { name: 'CityNav', what: 'aerial navigation from language', metric: 'SR (%)', ours: 62.38, sota: 37.77, lead: '+24.61' },
  { name: 'LaSeRS', what: 'language-guided segmentation', metric: 'gIoU', ours: 78.7, sota: 70.5, lead: '+8.2' },
  { name: 'HRSID', what: 'SAR ship instances', metric: 'mask AP', ours: 68.7, sota: 63.9, lead: '+4.8' },
  { name: 'LRS-GRO', what: 'large-image VQA, training-free', metric: 'accuracy', ours: 65.7, sota: 61.0, lead: '+4.7' },
  { name: 'OpenEarthMap', what: 'land-cover mapping', metric: 'mIoU', ours: 71.6, sota: 67.5, lead: '+4.1' },
  { name: 'BRIGHT', what: 'building damage, optical + SAR', metric: 'mIoU', ours: 71.6, sota: 68.9, lead: '+2.7' },
  { name: 'PASTIS', what: 'crop types, Sentinel-2 time series', metric: 'mIoU', ours: 69.7, sota: 67.1, lead: '+2.6' },
  { name: 'SEVIR', what: 'precipitation nowcasting', metric: 'CSI-M', ours: 47.61, sota: 45.21, lead: '+2.40' },
  { name: 'WHU-Stereo', what: 'stereo matching', metric: 'D1 (%) ↓', ours: 8.95, sota: 10.00, lead: '−1.05', lower: true },
  { name: 'Open-Canopy', what: 'canopy height', metric: 'MAE (m) ↓', ours: 2.44, sota: 2.52, lead: '−0.08', lower: true },
];

const AGENTS = [
  { family: 'GPT', color: '#2563eb', items: [['GPT-5.5', 51.7], ['GPT-5.6-Sol', 52.2], ['GPT-6.1-Sol', 59.6], [T('GPT-6-Astra (flagship)'), 60.0, true]] },
  { family: 'Kimi', color: '#7c3aed', items: [['Kimi-K2.6', 48.7], ['Kimi-K3', 57.0], ['Kimi-K3.1-Pro', 57.2]] },
  { family: 'Qwen3.8', color: '#0891b2', items: [['Qwen3.8-27B', 39.5], ['Qwen3.8-Max', 51.9]] },
];

// verifier mIoU of generations 0..7 (paper Figure 6b); generation 8 reaches 61.9
const LINEAGE = [53.0, 56.7, 58.1, 59.4, 60.5, 61.1, 61.6, 61.8];
const TILES = [['slaskie_37', T('Lake shore')], ['shanghai_6', T('Factory roofs')], ['rio_24', T('Industrial site')], ['khartoum_47', T('Open lot')]];
const CLASSES = [[T('Bareland'), '#c8a97d'], [T('Rangeland'), '#c4e59e'], [T('Developed'), '#cc79a7'], [T('Road'), '#9e9e9e'],
  [T('Tree'), '#009f73'], [T('Water'), '#56b4e8'], [T('Agriculture'), '#f0e442'], [T('Building'), '#d55e00'], [T('Below threshold'), '#343434']];
const QUAL = [['OpenEarthMap', 'oem.jpg'], ['BRIGHT', 'bright.jpg'], ['HRSID', 'hrsid.jpg'], ['PASTIS', 'pastis.png'],
  ['Open-Canopy', 'open-canopy.jpg'], ['WHU-Stereo', 'whu-stereo.jpg'], ['SEVIR', 'sevir.jpg'], ['LRS-GRO', 'lrs-gro.jpg'], ['LaSeRS', 'lasers.jpg']];

const $ = (s) => document.querySelector(s);
const el = (tag, cls, html) => { const e = document.createElement(tag); if (cls) e.className = cls; if (html != null) e.innerHTML = html; return e; };

// task cards
(function () {
  const grid = $('#task-grid');
  for (const t of TASKS) {
    const max = Math.max(t.ours, t.sota) * 1.04;
    const c = el('div', 'task');
    c.append(el('div', 'name', t.name), el('div', 'what', T(t.what)),
      el('div', 'lead-by', `${t.lead}<small>${T(t.metric)}</small>`));
    for (const [lab, v, cls] of [['SOTA', t.sota, ''], [T('Ours'), t.ours, 'o']]) {
      const r = el('div', 'bar-row ' + cls);
      const b = el('div', 'bar' + (cls ? ' ours' : ''));
      b.style.width = (100 * v / max) + '%';
      const track = el('div'); track.append(b);
      r.append(el('span', 'lab', lab), track, el('span', 'val', v.toFixed(t.name === 'Open-Canopy' || t.name === 'WHU-Stereo' || t.name === 'CityNav' || t.name === 'SEVIR' ? 2 : 1)));
      c.append(r);
    }
    grid.append(c);
  }
})();

// agents
(function () {
  const box = $('#agent-chart');
  const lo = 0, hi = 62;
  for (const f of AGENTS) {
    const fam = el('div', 'family');
    fam.append(el('h3', '', f.family === 'Qwen3.8' ? `Qwen3.8 <span class="small">${T('two sizes')}</span>` : `${f.family} <span class="small">${T('older → newer')}</span>`));
    for (const [n, v, flag] of f.items) {
      const r = el('div', 'arow' + (flag ? ' flag' : ''));
      const tr = el('div', 'track');
      const fill = el('div', 'fill'); fill.style.width = (100 * (v - lo) / (hi - lo)) + '%'; fill.style.background = f.color;
      const st = el('div', 'starter'); st.style.left = (100 * (34.0 - lo) / (hi - lo)) + '%'; st.title = T('starter 34.0');
      tr.append(fill, st);
      r.append(el('span', 'n', n), tr, el('span', 'v', v.toFixed(1)));
      fam.append(r);
    }
    box.append(fam);
  }
})();

// generation viewer
(function () {
  let tile = TILES[0][0], gen = 0, timer = null;
  const img = $('#v-img'), lab = $('#v-lab'), slider = $('#v-slider'), play = $('#v-play');
  // preload
  for (const [t] of TILES) { new Image().src = `${ROOT}static/img/gen/${t}_img.jpg`; for (let g = 0; g < 8; g++) new Image().src = `${ROOT}static/img/gen/${t}_g${g}.png`; }
  function show() {
    img.src = `${ROOT}static/img/gen/${tile}_img.jpg`;
    lab.src = `${ROOT}static/img/gen/${tile}_g${gen}.png`;
    $('#v-gen').textContent = gen;
    $('#v-score').textContent = LINEAGE[gen].toFixed(1);
    $('#v-cap').textContent = ZH ? `第 ${gen} 代的标注` : `Labels of generation ${gen}`;
    slider.value = gen;
  }
  const tabs = $('#tile-tabs');
  TILES.forEach(([t, name], i) => {
    const b = el('button', 'tab' + (i === 0 ? ' active' : ''), T(name)); b.type = 'button';
    b.onclick = () => { tabs.querySelectorAll('.tab').forEach((x) => x.classList.remove('active')); b.classList.add('active'); tile = t; show(); };
    tabs.append(b);
  });
  slider.oninput = () => { stop(); gen = +slider.value; show(); };
  function stop() { if (timer) { clearInterval(timer); timer = null; play.textContent = T('▶ Play'); } }
  play.onclick = () => {
    if (timer) return stop();
    play.textContent = T('❚❚ Pause');
    if (gen === 7) { gen = 0; show(); }
    timer = setInterval(() => { if (gen >= 7) return stop(); gen++; show(); }, 900);
  };
  const lg = $('#legend');
  for (const [n, c] of CLASSES) lg.append(el('li', '', `<i style="background:${c}"></i>${T(n)}`));
  show();
})();

// CityNav navigation viewer; data and images are made by docs/.../演化_citynav/scripts/select_and_render.py
function citynavViewer() {
  const IMG = ROOT + 'static/img/citynav/', NS = 'http://www.w3.org/2000/svg';
  let D = null, sample = null, st = 0, timer = null;
  const svgEl = (tag, attrs) => { const e = document.createElementNS(NS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); return e; };
  function ring(svg, s) {
    svg.setAttribute('viewBox', '0 0 512 512');
    svg.replaceChildren(svgEl('circle', { cx: s.goal[0], cy: s.goal[1], r: s.radius, class: 'cn-ring' }));
    return svg;
  }
  function drawLeft() {
    const s = sample;
    $('#cn-img1').src = IMG + s.id + '.jpg';
    $('#cn-img2').src = IMG + s.id + '.jpg';
    $('#cn-desc span').textContent = s.description;
    ring($('#cn-svg1'), s).append(svgEl('circle', { cx: s.start[0], cy: s.start[1], r: 8, class: 'cn-start' }));
    const m = s.metres > 250 ? 100 : 50, w = $('#cn-img1').parentNode.clientWidth;
    $('#cn-scale').innerHTML = `<span style="width:${Math.round(w * m / s.metres)}px"></span>${m}${ZH ? ' 米' : ' m'}`;
  }
  function drawStage(animate) {
    const s = sample, g = D.stages[st], r = s.stages[st];
    $('#cn-heat').src = IMG + s.id + '_' + g.key + '.png';
    $('#cn-stage').textContent = String(st + 1);
    $('#cn-stagename').textContent = T(g.name);
    $('#cn-score').textContent = (100 * g.score).toFixed(1) + '%';
    $('#cn-cap').textContent = T(g.name);
    $('#cn-slider').value = st;
    const svg = ring($('#cn-svg2'), s);
    const path = svgEl('path', { d: r.path.map((p, i) => (i ? 'L' : 'M') + p[0] + ' ' + p[1]).join(' '), class: 'cn-path' });
    const end = r.path[r.path.length - 1];
    const stop = svgEl('circle', { cx: end[0], cy: end[1], r: 9, class: 'cn-stop ' + (r.success ? 'ok' : 'miss') });
    svg.append(path, svgEl('circle', { cx: s.start[0], cy: s.start[1], r: 8, class: 'cn-start' }), stop);
    $('#cn-outcome').innerHTML = `<b class="${r.success ? 'ok' : 'miss'}">${r.success ? T('Reached') : T('Missed')}</b><br>${ZH ? `停在距目标 ${Math.round(r.ne)} 米处` : `stopped ${Math.round(r.ne)} m from the target`}`;
    if (animate) {
      const L = path.getTotalLength();
      path.style.strokeDasharray = L; path.style.strokeDashoffset = L; stop.style.opacity = 0;
      path.getBoundingClientRect();
      path.style.transition = 'stroke-dashoffset 1.1s ease-out';
      path.style.strokeDashoffset = 0;
      setTimeout(() => { stop.style.transition = 'opacity .25s'; stop.style.opacity = 1; }, 1050);
    }
  }
  function halt() { if (timer) { clearInterval(timer); timer = null; $('#cn-play').textContent = T('▶ Play'); } }
  fetch(IMG + 'data.json').then((r) => r.json()).then((data) => {
    D = data; sample = D.samples[0];
    $('#cn-slider').max = D.stages.length - 1;
    for (const s of D.samples) { new Image().src = IMG + s.id + '.jpg'; for (const g of D.stages) new Image().src = IMG + s.id + '_' + g.key + '.png'; }
    const tabs = $('#cn-tabs');
    D.samples.forEach((s, i) => {
      const b = el('button', 'tab' + (i ? '' : ' active'), T(s.label) || (T('Episode ') + (i + 1))); b.type = 'button';
      b.onclick = () => { halt(); sample = s; tabs.querySelectorAll('.tab').forEach((x) => x.classList.toggle('active', x === b)); drawLeft(); drawStage(true); };
      tabs.append(b);
    });
    $('#cn-slider').oninput = (e) => { halt(); st = +e.target.value; drawStage(true); };
    $('#cn-play').onclick = () => {
      if (timer) return halt();
      $('#cn-play').textContent = T('❚❚ Pause');
      if (st === D.stages.length - 1) { st = 0; drawStage(true); }
      timer = setInterval(() => { if (st >= D.stages.length - 1) return halt(); st++; drawStage(true); }, 1900);
    };
    window.addEventListener('resize', () => { if (!$('#gen-citynav').hidden) drawLeft(); });
    drawLeft(); drawStage(false);
  });
  return { shown() { if (D) drawLeft(); }, hidden: halt };
}

// task switch of the generation viewers: CityNav loads on first use
(function () {
  const made = {}, make = { 'gen-citynav': citynavViewer };
  const buttons = document.querySelectorAll('#gen-switch button');
  buttons.forEach((b) => {
    b.onclick = () => {
      buttons.forEach((x) => {
        const on = x === b, pane = $('#' + x.dataset.pane);
        x.classList.toggle('active', on); x.setAttribute('aria-selected', on);
        pane.hidden = !on;
        if (on) { if (!made[x.dataset.pane] && make[x.dataset.pane]) made[x.dataset.pane] = make[x.dataset.pane](); else if (made[x.dataset.pane]) made[x.dataset.pane].shown(); }
        else if (made[x.dataset.pane]) made[x.dataset.pane].hidden();
      });
    };
  });
})();

// qualitative
(function () {
  const tabs = $('#qual-tabs'), im = $('#qual-img');
  QUAL.forEach(([n, f], i) => {
    const b = el('button', 'tab' + (i === 0 ? ' active' : ''), n); b.type = 'button';
    b.onclick = () => { tabs.querySelectorAll('.tab').forEach((x) => x.classList.remove('active')); b.classList.add('active'); im.src = `${ROOT}static/img/qual/${f}`; im.alt = ZH ? `${n} 样例` : `${n} examples`; };
    tabs.append(b);
  });
  im.src = `${ROOT}static/img/qual/${QUAL[0][1]}`;
})();

// findings: few labels, new disaster, no overfitting, single GPU (numbers from build-17/main.tex: tab:main, tab:disaster, tab:verifier and the text)
function hbars(box, rows, lo, hi, dec = 1) {
  for (const [n, v, kind] of rows) {
    const r = el('div', 'hrow ' + kind);
    const tr = el('div', 'track'), fill = el('div', 'fill');
    fill.style.width = (100 * (v - lo) / (hi - lo)) + '%';
    tr.append(fill);
    r.append(el('span', 'n', n), tr, el('span', 'v', v.toFixed(dec)));
    box.append(r);
  }
}
(function () {
  hbars($('#fl-oem'), [[T('RSI4EO, 6 tiles'), 60.0, 'ours'], [T('RSI4EO, all 2,700 tiles'), 71.6, 'full'], [T('PyramidMamba, previous SOTA'), 67.5, 'sota'],
    ['UNetFormer', 64.3, 'pub'], ['UNet', 57.8, 'pub']], 0, 74);
  hbars($('#fl-lrs'), [[T('RSI4EO, 114 answers'), 65.8, 'ours'], [T('RSI4EO, all 2,656 answers'), 65.7, 'full'], [T('GazeEarth, previous SOTA'), 61.0, 'sota'],
    ['GeoLens', 60.7, 'pub'], ['WeaveEarth', 58.9, 'pub'], ['Qwen3-VL-8B', 56.9, 'pub']], 0, 74);
  hbars($('#dz-bars'), [[T('Domain adaptation, FDA'), 36.82, 'pub'], [T('Semi-supervised, CCT'), 39.72, 'pub'], [T('Zero-shot, ChangeMamba'), 41.28, 'pub'],
    [T('One-shot, ChangeMamba'), 42.80, 'sota'], [T('RSI4EO, no target label'), 44.48, 'ours']], 30, 46);
})();
(function () {
  const VER = [['CityNav', 'SR (%)', 60.0, 62.4, '+2.3'], ['LaSeRS', 'gIoU', 76.6, 78.7, '+2.1'], ['HRSID', 'mask AP', 65.3, 68.7, '+3.4'],
    ['LRS-GRO', T('accuracy'), 64.6, 65.7, '+1.2'], ['OpenEarthMap', 'mIoU', 72.6, 71.6, '−1.0'], ['BRIGHT', 'mIoU', 75.1, 71.6, '−3.5'],
    ['PASTIS', 'mIoU', 69.9, 69.7, '−0.2'], ['SEVIR', 'CSI-M', 47.2, 47.6, '+0.4'], ['WHU-Stereo', '100 − D1', 93.0, 91.1, '−2.0'],
    ['Open-Canopy', 'MAE (m) ↓', 2.36, 2.44, '+0.07 m']];
  const box = $('#vf-chart');
  const head = el('div', 'vrow head');
  head.append(el('span', '', ''), el('span', 'keys', T('<i class="kv"></i>verifier <i class="kt"></i>hidden test')), el('span', 'd', 'Δ'));
  box.append(head);
  for (const [n, m, a, b, dlt] of VER) {
    const hi = n === 'Open-Canopy' ? 3.2 : 100, dec = n === 'Open-Canopy' ? 2 : 1;
    const r = el('div', 'vrow');
    const bars = el('div', 'vbars');
    for (const [v, cls] of [[a, 'ver'], [b, 'test']]) {
      const line = el('div', 'vline ' + cls), tr = el('div', 'track'), f = el('div', 'fill');
      f.style.width = (100 * v / hi) + '%'; tr.append(f); line.append(tr, el('span', 'v', v.toFixed(dec))); bars.append(line);
    }
    r.append(el('span', 'n', `${n}<small>${m}</small>`), bars, el('span', 'd', dlt));
    box.append(r);
  }
})();
(function () {
  const SG = [['CityNav', 'SR (%)', 37.77, 62.91, 50.52, 2], ['LaSeRS', 'gIoU', 70.5, 71.7, 71.6, 1], ['HRSID', 'mask AP', 63.9, 67.8, 59.5, 1],
    ['LRS-GRO', T('accuracy'), 61.0, 64.8, 63.0, 1], ['OpenEarthMap', 'mIoU', 67.5, 68.8, 69.7, 1], ['BRIGHT', 'mIoU', 68.86, 66.60, 69.02, 2],
    ['PASTIS', 'mIoU', 67.1, 68.3, 63.1, 1], ['SEVIR', 'CSI-M', 45.21, 47.85, 45.52, 2], ['WHU-Stereo', 'D1 (%) ↓', 10.00, 8.88, 17.31, 2, true],
    ['Open-Canopy', 'MAE (m) ↓', 2.52, 2.70, 2.72, 2, true]];
  const box = $('#sg-grid');
  for (const [n, m, sota, sol, kimi, dec, lower] of SG) {
    const c = el('div', 'sgp');
    c.append(el('div', 'name', `${n}<small>${m}</small>`));
    const cols = el('div', 'cols'), top = Math.max(sota, sol, kimi) * 1.2;
    for (const [v, cls, lab] of [[sota, 'sota', 'SOTA'], [sol, 'sol', 'Sol'], [kimi, 'kimi', 'Kimi']]) {
      const win = cls !== 'sota' && (lower ? v < sota : v > sota);
      const col = el('div', 'col ' + cls + (win ? ' win' : ''));
      const bar = el('div', 'bar'), bbox = el('div', 'bbox'); bar.style.height = (100 * v / top) + '%';
      bar.append(el('span', 'v', v.toFixed(dec))); bbox.append(bar);
      col.append(bbox, el('span', 'lab', lab));
      cols.append(col);
    }
    c.append(cols); box.append(c);
  }
})();

// animate bars when visible
(function () {
  const io = new IntersectionObserver((es) => es.forEach((e) => { if (e.isIntersecting) { e.target.classList.add('in'); io.unobserve(e.target); } }), { threshold: 0.2 });
  for (const s of ['#results', '#agents', '#labels', '#disaster', '#verifier', '#single-gpu']) io.observe($(s));
})();

// copy BibTeX
$('#copy-bib').onclick = async () => {
  try { await navigator.clipboard.writeText($('#bib-text').textContent); $('#copy-bib').textContent = T('Copied'); }
  catch (e) { $('#copy-bib').textContent = T('Select and copy'); }
  setTimeout(() => { $('#copy-bib').textContent = T('Copy'); }, 1600);
};

// table of contents: highlight the section in view and keep its link visible in the scrolling bar
(function () {
  const bar = document.querySelector('.toc-in');
  if (!bar || !('IntersectionObserver' in window)) return;
  const links = [...bar.querySelectorAll('a')];
  const ids = links.map((a) => a.getAttribute('href').slice(1));
  const vis = new Set();
  const fit = () => bar.classList.toggle('ovf', bar.scrollWidth > bar.clientWidth + 1);
  fit(); addEventListener('resize', fit); if (document.fonts) document.fonts.ready.then(fit);
  // the last sections are too short to reach the upper part of the screen, so at the page bottom the last link is current
  let shown = null;
  const update = () => {
    const bottom = innerHeight + scrollY >= document.documentElement.scrollHeight - 2;
    const cur = bottom ? ids[ids.length - 1] : ids.find((id) => vis.has(id));
    if (cur === shown) return;
    shown = cur;
    links.forEach((a, i) => a.classList.toggle('active', ids[i] === cur));
    const a = links[ids.indexOf(cur)];
    if (a && bar.scrollWidth > bar.clientWidth) bar.scrollLeft = a.offsetLeft - (bar.clientWidth - a.offsetWidth) / 2;
  };
  const io = new IntersectionObserver((es) => {
    es.forEach((e) => (e.isIntersecting ? vis.add(e.target.id) : vis.delete(e.target.id)));
    update();
  }, { rootMargin: '-56px 0px -55% 0px' });
  ids.forEach((id) => { const s = document.getElementById(id); if (s) io.observe(s); });
  addEventListener('scroll', update, { passive: true });
})();
