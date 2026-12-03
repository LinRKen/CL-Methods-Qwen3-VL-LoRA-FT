'use strict';
const $ = (id) => document.getElementById(id);
let catalog, filtered = [], currentImage = -1, searchTimer;
const query = new URLSearchParams(window.location.search);
const state = {task: query.get('task') || 'motion', layer: query.get('layer') || 'all', module: query.get('module') || 'all', factor: query.get('factor') || 'all', q: query.get('q') || '', page: Math.max(1, Number(query.get('page')) || 1), size: [6,12,24].includes(Number(query.get('size'))) ? Number(query.get('size')) : 6, layout: query.get('layout') === 'grid' ? 'grid' : 'wide'};
const number = (n) => new Intl.NumberFormat('en-US').format(n);
const value = (n) => typeof n === 'number' ? (n === 0 ? '0' : Number(n.toPrecision(4)).toString()) : '—';
function element(tag, className, text) { const e = document.createElement(tag); if (className) e.className = className; if (text !== undefined) e.textContent = text; return e; }
function layerText(p) { return p.layer === null ? '其他层' : 'Layer ' + String(p.layer).padStart(2, '0'); }
function title(p) { return layerText(p) + ' · ' + p.module; }
function updateQuery() {
  const params = new URLSearchParams();
  ['task','layer','module','factor','q','page','size','layout'].forEach((k) => {
    if (state[k] !== '' && (state[k] !== 'all' || k === 'task')) params.set(k, String(state[k]));
  });
  window.history.replaceState(null, '', '?' + params.toString());
}
function addOptions(select, values, label) { values.forEach((v) => { const o = document.createElement('option'); o.value = String(v); o.textContent = label(v); select.append(o); }); }
function reset() { state.layer = state.module = state.factor = 'all'; state.q = ''; state.page = 1; syncInputs(); render(); }
function syncInputs() { $('layer').value = state.layer; $('module').value = state.module; $('factor').value = state.factor; $('search').value = state.q; $('page-size').value = String(state.size); }
function buildTasks() {
  const list = [{id:'all', label:'全部任务', count:catalog.plot_count}].concat(catalog.tasks);
  list.forEach((task) => {
    const button = element('button', 'task-button'); button.type = 'button'; button.dataset.task = task.id;
    button.append(element('span', '', task.label), element('span', 'count', number(task.count)));
    button.addEventListener('click', () => { state.task = task.id; state.page = 1; render(); });
    $('tasks').append(button);
  });
}
function makeCard(p, index) {
  const card = element('article', 'card');
  const head = element('div', 'card-head'), left = element('div', 'card-title-row');
  left.append(element('span', 'factor-tag' + (p.factor === 'B' ? ' b' : ''), 'LoRA-' + p.factor), element('h3', '', title(p)));
  head.append(left, element('span', 'task-tag', p.task.toUpperCase()));
  const parameter = element('p', 'parameter-name', p.parameter);
  const button = element('button', 'image-button'); button.type = 'button'; button.setAttribute('aria-label', '放大 ' + p.task + ' ' + title(p) + ' LoRA-' + p.factor);
  const img = document.createElement('img'); img.src = p.url; img.alt = p.task + ' ' + p.parameter + ' 的 before 与 after 梯度对照'; img.loading = 'lazy'; img.decoding = 'async'; img.width = 1920; img.height = 688;
  button.append(img); button.addEventListener('click', () => openViewer(index));
  const footer = element('div', 'card-footer'), meta = element('div', 'metadata');
  meta.append(element('span', '', p.shape.join(' × ')), element('span', '', '色标 ' + value(p.vmin) + ' … ' + value(p.vmax)), element('span', '', 'before / after'));
  const original = element('a', '', '原图 ↗'); original.href = p.url; original.target = '_blank'; original.rel = 'noopener';
  footer.append(meta, original); card.append(head, parameter, button, footer); return card;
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
  $('manifest-link').href = task ? task.manifest_url : '/api/catalog';
  $('result-count').textContent = '共 ' + number(filtered.length) + ' 个参数对照' + (filtered.length ? ' · 显示 ' + (start + 1) + '–' + Math.min(start + state.size, filtered.length) : '');
  $('page-label').textContent = state.page + ' / ' + pages;
  $('previous').disabled = state.page <= 1; $('next').disabled = state.page >= pages;
  $('empty').hidden = filtered.length !== 0;
  updateQuery();
}
function changePage(delta) { state.page += delta; render(); document.querySelector('.browser-panel').scrollIntoView({behavior:'smooth', block:'start'}); }
function openViewer(index) {
  currentImage = index;
  const p = filtered[index]; if (!p) return;
  $('viewer-position').textContent = p.task.toUpperCase() + ' / ' + (index + 1) + ' OF ' + number(filtered.length);
  $('viewer-title').textContent = title(p) + ' · LoRA-' + p.factor;
  $('viewer-parameter').textContent = p.parameter;
  $('viewer-image').src = p.url; $('viewer-image').alt = p.parameter + ' before 与 after 对照';
  $('original').href = p.url; $('download').href = p.url; $('download').download = p.task + '-' + p.filename;
  $('viewer-meta').textContent = '矩阵 ' + p.shape.join(' × ') + ' · 共用色标 ' + value(p.vmin) + ' … ' + value(p.vmax) + ' · before: ' + p.statuses.before + ' / after: ' + p.statuses.after;
  $('viewer-previous').disabled = index === 0; $('viewer-next').disabled = index >= filtered.length - 1;
  $('zoom').value = '100'; setZoom();
  if (!$('viewer').open) $('viewer').showModal();
  document.querySelector('.viewer-image-wrap').scrollTo(0, 0);
}
function setZoom() { $('viewer-image').style.width = $('zoom').value + '%'; $('zoom-value').textContent = $('zoom').value + '%'; }
function stepImage(delta) { const n = currentImage + delta; if (n >= 0 && n < filtered.length) openViewer(n); }
async function boot() {
  try {
    const response = await fetch('/api/catalog'); if (!response.ok) throw new Error('索引请求失败：' + response.status);
    catalog = await response.json();
    if (state.task !== 'all' && !catalog.tasks.some((t) => t.id === state.task)) state.task = catalog.tasks[0].id;
    if (state.layer !== 'all' && !catalog.layers.map(String).includes(state.layer)) state.layer = 'all';
    if (state.module !== 'all' && !catalog.modules.includes(state.module)) state.module = 'all';
    if (!['all','A','B'].includes(state.factor)) state.factor = 'all';
    $('task-count').textContent = catalog.tasks.length; $('plot-count').textContent = number(catalog.plot_count); $('matrix-count').textContent = number(catalog.matrix_count); $('layer-count').textContent = catalog.layers.length;
    $('experiment').textContent = catalog.experiment; $('run').textContent = catalog.run; $('root').textContent = catalog.root;
    addOptions($('layer'), catalog.layers, (v) => 'Layer ' + String(v).padStart(2, '0'));
    addOptions($('module'), catalog.modules, (v) => v);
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
    document.addEventListener('keydown', (event) => { if ($('viewer').open && event.target.tagName !== 'INPUT') { if (event.key === 'ArrowRight') { event.preventDefault(); stepImage(1); } if (event.key === 'ArrowLeft') { event.preventDefault(); stepImage(-1); } } });
  } catch (error) { $('task-title').textContent = '索引加载失败'; $('error').hidden = false; $('error').textContent = error.message; $('result-count').textContent = '无法读取图片，请检查服务日志。'; }
}
boot();
