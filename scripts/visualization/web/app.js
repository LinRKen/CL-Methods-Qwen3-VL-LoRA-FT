'use strict';
const $ = (id) => document.getElementById(id);
let catalog, filtered = [], currentImage = -1, searchTimer;
const query = new URLSearchParams(window.location.search);
const state = {task: query.get('task') || 'motion', layer: query.get('layer') || 'all', module: query.get('module') || 'all', factor: query.get('factor') || 'all', q: query.get('q') || '', norm: query.get('norm') || '', view: query.get('view') || 'comparison', page: Math.max(1, Number(query.get('page')) || 1), size: [6,12,24].includes(Number(query.get('size'))) ? Number(query.get('size')) : 6, layout: query.get('layout') === 'grid' ? 'grid' : 'wide'};
const number = (n) => new Intl.NumberFormat('en-US').format(n);
const value = (n) => typeof n === 'number' && Number.isFinite(n) ? (n === 0 ? '0' : n.toExponential(3)) : '—';
function element(tag, className, text) { const e = document.createElement(tag); if (className) e.className = className; if (text !== undefined) e.textContent = text; return e; }
function layerText(p) { return p.layer === null ? '其他层' : 'Layer ' + String(p.layer).padStart(2, '0'); }
function title(p) { return layerText(p) + ' · ' + p.module; }
function selectedVariant(p) { if (state.view === 'parameter-difference') return p.parameter_differences[state.norm]; return p.variants ? p.variants[state.norm] : {url:p.url, file:p.filename, vmin:p.vmin, vmax:p.vmax, shared:true}; }
function selectedMode() { return catalog.normalizations.find((m) => m.id === state.norm); }
function viewDescription() { return state.view === 'parameter-difference' ? 'final − step1 LoRA 参数差值' : 'before / after 梯度对照'; }
function modeDescription() { const mode = selectedMode(); return state.view === 'parameter-difference' ? mode.parameter_difference_description : mode.description; }
function scaleText(v) {
  const range = '色标 ' + value(v.vmin) + ' … ' + value(v.vmax);
  if (state.norm === 'independent-linear') return state.view === 'parameter-difference' ? 'ΔW / max|ΔW| · 颜色仅比较差值结构' : '各自 g / max|g| · 颜色仅比较结构';
  return range + (state.norm === 'shared-symlog' ? ' · 对数阈值 ' + value(v.linthresh) : (state.view === 'parameter-difference' ? ' · 原始参数差值' : ' · 前后共用'));
}
function updateQuery() {
  const params = new URLSearchParams();
  ['task','layer','module','factor','q','norm','view','page','size','layout'].forEach((k) => {
    if (state[k] !== '' && (state[k] !== 'all' || k === 'task')) params.set(k, String(state[k]));
  });
  window.history.replaceState(null, '', '?' + params.toString());
}
function addOptions(select, values, label) { values.forEach((v) => { const o = document.createElement('option'); o.value = String(v); o.textContent = label(v); select.append(o); }); }
function reset() { state.layer = state.module = state.factor = 'all'; state.q = ''; state.page = 1; syncInputs(); render(); }
function syncInputs() { $('layer').value = state.layer; $('module').value = state.module; $('factor').value = state.factor; $('search').value = state.q; $('page-size').value = String(state.size); $('normalization').value = state.norm; $('viewer-normalization').value = state.norm; $('view').value = state.view; $('viewer-view').value = state.view; }
function buildTasks() {
  const list = [{id:'all', label:'全部任务', count:catalog.plot_count}].concat(catalog.tasks);
  list.forEach((task) => {
    const button = element('button', 'task-button'); button.type = 'button'; button.dataset.task = task.id;
    button.append(element('span', '', task.label), element('span', 'count', number(task.count)));
    button.addEventListener('click', () => { state.task = task.id; state.page = 1; render(); });
    $('tasks').append(button);
  });
}
function statisticsPanel(p) {
  const container = element('div', 'raw-statistics');
  const parameterView = state.view === 'parameter-difference';
  const stats = parameterView ? (p.parameter_statistics || {}) : (p.statistics || {});
  if (!stats.before && !stats.after && !stats.step1 && !stats.final) { container.append(element('p', 'stats-note', '这份旧绘图未记录统计值。')); return container; }
  const table = element('table', 'stats-table');
  const symbol = parameterView ? 'W' : 'g';
  table.append(element('caption', '', parameterView ? '原始 LoRA 参数统计 · 不随显示模式改变' : '原始梯度统计 · 不随显示模式改变'));
  const head = element('thead'), row = element('tr');
  ['阶段', 'max |' + symbol + '|', 'RMS', 'P99 |' + symbol + '|'].forEach((label) => { const cell = element('th', '', label); cell.scope = 'col'; row.append(cell); });
  head.append(row); table.append(head);
  const body = element('tbody');
  const keys = parameterView ? ['step1', 'final', 'difference'] : ['before', 'after'];
  keys.forEach((stage) => {
    const item = stats[stage], line = element('tr');
    const labels = {step1:'step 1 后', final:'训练结束', difference:'final − step1'};
    const heading = element('th', '', labels[stage] || stage); heading.scope = 'row'; line.append(heading);
    ['max_abs','rms','abs_p99'].forEach((key) => line.append(element('td', '', value(item && item[key]))));
    body.append(line);
  });
  table.append(body); container.append(table);
  if (!parameterView && stats.before && stats.after) {
    const ratio = stats.before.rms > 0 ? 'after / before RMS = ' + (stats.after.rms / stats.before.rms * 100).toPrecision(4) + '%' : (stats.after.rms === 0 ? 'before / after RMS 均为 0' : 'before RMS 为 0，比例不定义');
    container.append(element('p', 'stats-note', ratio + ' · P99：99% 元素的绝对值不超过该值'));
  }
  return container;
}
function makeCard(p, index) {
  const v = selectedVariant(p), card = element('article', 'card');
  const head = element('div', 'card-head'), left = element('div', 'card-title-row');
  left.append(element('span', 'factor-tag' + (p.factor === 'B' ? ' b' : ''), 'LoRA-' + p.factor), element('h3', '', title(p)));
  head.append(left, element('span', 'task-tag', p.task.toUpperCase()));
  const parameter = element('p', 'parameter-name', p.parameter);
  const button = element('button', 'image-button'); button.type = 'button'; button.setAttribute('aria-label', '放大 ' + p.task + ' ' + title(p) + ' LoRA-' + p.factor);
  const img = document.createElement('img'); img.src = v.url; img.alt = p.task + ' ' + p.parameter + ' 的 ' + viewDescription() + '，' + selectedMode().label; img.loading = 'lazy'; img.decoding = 'async'; img.width = 1920; img.height = p.variants ? 768 : 688;
  button.append(img); button.addEventListener('click', () => openViewer(index));
  const footer = element('div', 'card-footer'), meta = element('div', 'metadata');
  meta.append(element('span', '', p.shape.join(' × ')), element('span', '', scaleText(v)));
  const original = element('a', '', '原图 ↗'); original.href = v.url; original.target = '_blank'; original.rel = 'noopener';
  footer.append(meta, original); card.append(head, parameter, button, statisticsPanel(p), footer); return card;
}
function render() {
  filtered = catalog.plots.filter((p) => (state.task === 'all' || p.task === state.task) && (state.layer === 'all' || String(p.layer) === state.layer) && (state.module === 'all' || p.module === state.module) && (state.factor === 'all' || p.factor === state.factor) && p.parameter.toLowerCase().includes(state.q.trim().toLowerCase()));
  const pages = Math.max(1, Math.ceil(filtered.length / state.size));
  state.page = Math.min(pages, Math.max(1, Math.floor(state.page)));
  const start = (state.page - 1) * state.size;
  $('cards').replaceChildren(...filtered.slice(start, start + state.size).map((p, i) => makeCard(p, start + i)));
  $('cards').classList.toggle('grid', state.layout === 'grid');
  $('wide-layout').setAttribute('aria-pressed', String(state.layout === 'wide'));
  $('grid-layout').setAttribute('aria-pressed', String(state.layout === 'grid'));
  document.querySelectorAll('.task-button').forEach((e) => { const active = e.dataset.task === state.task; e.classList.toggle('active', active); if (active) e.setAttribute('aria-current', 'true'); else e.removeAttribute('aria-current'); });
  const task = catalog.tasks.find((t) => t.id === state.task);
  $('task-title').textContent = task ? task.label : '全部任务';
  $('page-title').textContent = state.view === 'parameter-difference' ? 'LoRA 参数变化' : 'LoRA 梯度对照';
  $('page-description').textContent = state.view === 'parameter-difference' ? '同一次 tune：比较第一次 optimizer 更新后的 A / B 权重与训练结束权重。' : '同一 effective batch，观察训练前后的 A / B 梯度变化。';
  $('manifest-link').href = task ? task.manifest_url : '/api/catalog';
  $('result-count').textContent = '共 ' + number(filtered.length) + (state.view === 'parameter-difference' ? ' 个参数差值' : ' 个梯度对照') + (filtered.length ? ' · 显示 ' + (start + 1) + '–' + Math.min(start + state.size, filtered.length) : '');
  $('page-label').textContent = state.page + ' / ' + pages;
  $('previous').disabled = state.page <= 1; $('next').disabled = state.page >= pages;
  $('empty').hidden = filtered.length !== 0;
  $('mode-description').textContent = modeDescription();
  $('mode-description').classList.toggle('structure-warning', state.norm === 'independent-linear');
  $('scale-note').textContent = modeDescription() + ' 跨参数或任务时，请同时查看各图色标范围及原始统计值。';
  const parameterView = state.view === 'parameter-difference';
  $('legend-negative').textContent = parameterView ? '参数减小' : '负梯度';
  $('legend-positive').textContent = parameterView ? '参数增大' : '正梯度';
  $('legend-description').textContent = parameterView ? '差值 = 训练结束权重 − 首次成功更新后权重。比较大小请查看原始 ΔW 的 RMS 和 max |ΔW|。' : '可切换对称对数、独立归一化或线性色标。比较绝对大小时，请查看原始 RMS 和 max |g|。';
  $('normalization').value = state.norm; $('viewer-normalization').value = state.norm;
  $('view').value = state.view; $('viewer-view').value = state.view;
  $('manifest-link').href = task ? (state.view === 'parameter-difference' ? '/api/manifests/parameter-difference/' : '/api/manifests/') + task.id : '/api/catalog';
  updateQuery();
}
function changePage(delta) { state.page += delta; render(); document.querySelector('.browser-panel').scrollIntoView({behavior:'smooth', block:'start'}); }
function openViewer(index) {
  currentImage = index;
  const p = filtered[index]; if (!p) return;
  const v = selectedVariant(p);
  $('viewer-position').textContent = p.task.toUpperCase() + ' / ' + (index + 1) + ' OF ' + number(filtered.length);
  $('viewer-title').textContent = title(p) + ' · LoRA-' + p.factor + ' · ' + viewDescription();
  $('viewer-parameter').textContent = p.parameter;
  $('viewer-image').src = v.url; $('viewer-image').alt = p.parameter + ' ' + viewDescription() + '，' + selectedMode().label;
  $('original').href = v.url; $('download').href = v.url; $('download').download = p.task + '-' + v.file;
  $('viewer-meta').textContent = modeDescription() + ' ' + scaleText(v) + ' · ' + (state.view === 'parameter-difference' ? 'step 1: ' + p.parameter_statuses.step1 + ' / final: ' + p.parameter_statuses.final : 'before: ' + p.statuses.before + ' / after: ' + p.statuses.after);
  $('viewer-statistics').replaceChildren(statisticsPanel(p));
  $('viewer-previous').disabled = index === 0; $('viewer-next').disabled = index >= filtered.length - 1;
  $('zoom').value = '100'; setZoom();
  if (!$('viewer').open) $('viewer').showModal();
  document.querySelector('.viewer-image-wrap').scrollTo(0, 0);
}
function setView(view) { state.view = view; const wasOpen = $('viewer').open; render(); if (wasOpen) openViewer(currentImage); }
function setNormalization(mode) { state.norm = mode; const wasOpen = $('viewer').open; render(); if (wasOpen) openViewer(currentImage); }
function setZoom() { $('viewer-image').style.width = $('zoom').value + '%'; $('zoom-value').textContent = $('zoom').value + '%'; }
function stepImage(delta) { const n = currentImage + delta; if (n >= 0 && n < filtered.length) openViewer(n); }
async function boot() {
  try {
    const response = await fetch('/api/catalog'); if (!response.ok) throw new Error('索引请求失败：' + response.status);
    catalog = await response.json();
    catalog.normalizations = catalog.normalizations || [{id:'shared-linear',label:'共用线性色标 · 看量级',description:'前后共用原始梯度线性色标；小梯度可能接近白色。'}];
    catalog.views = catalog.views || [{id:'comparison', label:'before / after 梯度对照'}];
    if (!catalog.views.some((v) => v.id === state.view)) state.view = 'comparison';
    if (!catalog.normalizations.some((m) => m.id === state.norm)) state.norm = catalog.default_normalization || catalog.normalizations[0].id;
    if (state.task !== 'all' && !catalog.tasks.some((t) => t.id === state.task)) state.task = catalog.tasks[0].id;
    if (state.layer !== 'all' && !catalog.layers.map(String).includes(state.layer)) state.layer = 'all';
    if (state.module !== 'all' && !catalog.modules.includes(state.module)) state.module = 'all';
    if (!['all','A','B'].includes(state.factor)) state.factor = 'all';
    $('task-count').textContent = catalog.tasks.length; $('plot-count').textContent = number(catalog.plot_count); $('matrix-count').textContent = number(catalog.matrix_count); $('layer-count').textContent = catalog.layers.length;
    $('experiment').textContent = catalog.experiment; $('run').textContent = catalog.run; $('root').textContent = catalog.root;
    $('parameter-root').textContent = catalog.parameter_root || '未接入：该实验仅提供梯度对照';
    addOptions($('layer'), catalog.layers, (v) => 'Layer ' + String(v).padStart(2, '0'));
    addOptions($('module'), catalog.modules, (v) => v);
    ['normalization','viewer-normalization'].forEach((id) => { addOptions($(id), catalog.normalizations.map((m) => m.id), (v) => catalog.normalizations.find((m) => m.id === v).label); $(id).addEventListener('change', () => setNormalization($(id).value)); });
    ['view','viewer-view'].forEach((id) => { addOptions($(id), catalog.views.map((v) => v.id), (v) => catalog.views.find((item) => item.id === v).label); $(id).addEventListener('change', () => setView($(id).value)); });
    buildTasks(); syncInputs(); render();
    $('filters').addEventListener('submit', (event) => event.preventDefault());
    ['layer','module','factor'].forEach((id) => $(id).addEventListener('change', () => { state[id] = $(id).value; state.page = 1; render(); }));
    $('search').addEventListener('input', () => { clearTimeout(searchTimer); searchTimer = setTimeout(() => { state.q = $('search').value; state.page = 1; render(); }, 180); });
    $('reset').addEventListener('click', reset); $('empty-reset').addEventListener('click', reset);
    $('page-size').addEventListener('change', () => { state.size = Number($('page-size').value); state.page = 1; render(); });
    $('previous').addEventListener('click', () => changePage(-1)); $('next').addEventListener('click', () => changePage(1));
    ['wide','grid'].forEach((layout) => $(layout + '-layout').addEventListener('click', () => { state.layout = layout; render(); }));
    $('close-viewer').addEventListener('click', () => $('viewer').close());
    $('viewer').addEventListener('click', (event) => { if (event.target === $('viewer')) { const rect = $('viewer').getBoundingClientRect(); if (event.clientX < rect.left || event.clientX > rect.right || event.clientY < rect.top || event.clientY > rect.bottom) $('viewer').close(); } });
    $('viewer-previous').addEventListener('click', () => stepImage(-1)); $('viewer-next').addEventListener('click', () => stepImage(1)); $('zoom').addEventListener('input', setZoom);
    document.addEventListener('keydown', (event) => { if ($('viewer').open && !['INPUT','SELECT'].includes(event.target.tagName)) { if (event.key === 'ArrowRight') { event.preventDefault(); stepImage(1); } if (event.key === 'ArrowLeft') { event.preventDefault(); stepImage(-1); } } });
  } catch (error) { $('task-title').textContent = '索引加载失败'; $('error').hidden = false; $('error').textContent = error.message; $('result-count').textContent = '无法读取图片，请检查服务日志。'; }
}
boot();
