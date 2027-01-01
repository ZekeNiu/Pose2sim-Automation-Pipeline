'use strict';
const $ = selector => document.querySelector(selector);
const {phases, tasks, questions, title, intro, steps, related, hint, releases} = JSON.parse($('#data').textContent);
const byId = new Map(tasks.map(t => [t.id, t]));
const query = $('#query'), filter = $('#filter'), chooser = $('#phase'), list = $('#list');
const legacyKey = 'MotionLab.checklist.092.personal.v1';
const key = 'MotionLab.checklist.personal.v2';
let phase = '', view = 'goals', expanded = new Set(), previous = null;
let toastTimer;
function notice(text) {
  $('#notice').textContent = text;
  $('#notice').hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => $('#notice').hidden = true, 3500);
}
function add(parent, tag, value, css) {
  const node = document.createElement(tag);
  if (value != null) node.textContent = value;
  if (css) node.className = css;
  parent.append(node);
  return node;
}

// Keep explicit personal choices separate from the evidence in the document.
// Version 1 saved a full table. Only its original numeric IDs are eligible.
const saved = Object.create(null);
let writable = true, badLegacy = false;
function read(storageKey, old) {
  try {
    const raw = localStorage.getItem(storageKey);
    if (!raw) return;
    const values = JSON.parse(raw);
    if (!values || typeof values !== 'object' || Array.isArray(values)) throw new Error();
    for (const [id, value] of Object.entries(values)) {
      if (typeof value === 'boolean' && (!old || byId.get(id)?.kind === 'items')) saved[id] = value;
    }
  } catch {
    if (old) badLegacy = true;
    else writable = false; // do not replace unreadable records
  }
}
read(legacyKey, true);
read(key, false);
const checked = t => saved[t.id] ?? t.initial;
const storageWarning = '无法保存到本机，请导出备份';
$('#saveNote').textContent = writable ? '勾选保存在当前浏览器' : storageWarning;
if (!writable || badLegacy) notice(!writable ? storageWarning : '旧记录无法读取，原记录已保留');
function persist() {
  if (writable) {
    try {
      localStorage.setItem(key, JSON.stringify(saved));
      $('#saveNote').textContent = '已保存到当前浏览器';
      return true;
    } catch {
      writable = false;
    }
  }
  $('#saveNote').textContent = storageWarning;
  notice(storageWarning);
  return false;
}

function refs(parent, ids, label) {
  const links = add(parent, 'div', label, 'refs');
  ids.forEach(id => {
    const link = add(links, 'button', id);
    link.title = byId.get(id).text;
    link.onclick = () => {
      previous = {view, phase, filter: filter.value, query: query.value, y: scrollY};
      view = byId.get(id).kind;
      phase = '';
      query.value = id;
      filter.value = 'all';
      expanded.add(id);
      render();
      $('#list').scrollIntoView({block: 'start'});
      list.querySelector('.expand, .check')?.focus({preventScroll: true});
    };
  });
}
const ol = add($('#steps'), 'ol');
steps.forEach(step => add(ol, 'li', step));
add($('#steps'), 'p', hint);
refs($('#steps'), related, '关联目标');
$('#plan').onclick = () => {
  const open = $('#steps').hidden;
  $('#steps').hidden = !open;
  $('#plan').setAttribute('aria-expanded', open);
  $('#plan').firstChild.nodeValue = open ? '收起验证步骤' : '查看验证步骤';
};
$('#title').textContent = title;
$('#intro').textContent = intro;
$('#latest').textContent = releases[0].name.split('　').at(-1) + '　' + releases[0].lines[0].split('　')[0];
for (const {name, lines} of releases) {
  add($('#entries'), 'h3', name);
  for (const line of lines) add($('#entries'), 'p', line);
}

function choosePhase(id) {
  phase = id;
  if (view === 'quality') view = 'goals';
  previous = null;
  filter.value = 'all';
  query.value = '';
  render();
  window.scrollTo(0, 0);
}
const nav = new Map([['', $('#all')]]);
$('#all').onclick = () => choosePhase('');
for (const [id, name] of Object.entries(phases)) {
  const button = add($('#stages'), 'button');
  add(button, 'b', id.padStart(2, '0'));
  button.append(name);
  button.onclick = () => choosePhase(id);
  nav.set(id, button);
  add(chooser, 'option', '阶段 ' + id + '　' + name).value = id;
}
chooser.onchange = () => choosePhase(chooser.value);
const tabs = document.querySelectorAll('[data-view]');
tabs.forEach(button => {
  button.onclick = () => {
    previous = null;
    view = button.dataset.view;
    if (view === 'quality') phase = '';
    filter.value = 'all';
    query.value = '';
    render();
  };
});

function matches(t) {
  const f = filter.value;
  if (f === 'all') return true;
  if (f === 'todo') return !checked(t);
  if (f === 'checked') return checked(t);
  if (f === 'proof') return t.proof;
  return t.state === f;
}
function includesQuery(text) {
  return text.toLowerCase().includes(query.value.trim().toLowerCase());
}
function relevant(t) {
  const term = query.value.trim().toUpperCase();
  if (byId.has(term)) return term === t.id;
  return includesQuery([t.id, t.text, t.now, t.test, phases[t.phase], t.state].join(' '));
}
function taskText(parent, t) {
  const span = add(parent, 'span', null, 'words');
  if (!t.linked) {
    span.textContent = t.text;
    return;
  }
  let offset = 0;
  for (const match of t.linked.matchAll(/\[([^\]]+)\]\(([^)]+)\)/g)) {
    span.append(t.linked.slice(offset, match.index));
    const link = add(span, 'a', match[1]);
    link.href = '../docs/' + match[2];
    link.target = '_blank';
    link.rel = 'noopener';
    offset = match.index + match[0].length;
  }
  span.append(t.linked.slice(offset));
}

function entry(parent, t) {
  const wrapper = add(parent, 'div', null, 'entry');
  const row = add(wrapper, 'div', null, 'line');
  const box = add(row, 'input', null, 'check');
  box.type = 'checkbox';
  box.checked = checked(t);
  box.id = 'task-' + t.id;
  box.setAttribute('aria-label', t.id + ' ' + t.text);
  box.onchange = () => {
    saved[t.id] = box.checked;
    persist();
    const y = scrollY;
    render();
    const active = document.getElementById(box.id) || filter;
    active.focus({preventScroll: true});
    window.scrollTo(0, y);
  };
  const isGoal = t.kind === 'goals';
  const text = add(row, isGoal ? 'button' : 'label', null, isGoal ? 'expand' : 'text');
  add(text, 'span', t.id, 'code');
  taskText(text, t);
  const meta = add(text, 'span', null, 'meta');
  add(meta, 'span', t.state + (t.proof ? ' · 验收' : ''), 'state').dataset.s = t.state;
  if (!isGoal) {
    text.htmlFor = box.id;
    return;
  }
  meta.append($('#plan svg').cloneNode(true));
  const detail = add(wrapper, 'div', null, 'detail');
  detail.id = 'detail-' + t.id;
  text.setAttribute('aria-controls', detail.id);
  for (const [name, line] of [['现状', t.now], ['验收', t.test]]) {
    const p = add(detail, 'p');
    add(p, 'strong', name);
    p.append(line);
  }
  refs(detail, t.refs, '核对细项');
  function open(value) {
    detail.hidden = !value;
    text.setAttribute('aria-expanded', value);
    if (value) expanded.add(t.id);
    else expanded.delete(t.id);
  }
  open(expanded.has(t.id));
  text.onclick = () => open(detail.hidden);
}

function render() {
  chooser.value = phase;
  nav.forEach((button, id) => button.setAttribute('aria-pressed', id === phase));
  tabs.forEach(button => button.setAttribute('aria-pressed', button.dataset.view === view));
  const quality = view === 'quality';
  const searching = !!query.value.trim();
  const focus = !phase && !quality && !searching && filter.value === 'all' && view === 'goals';
  $('.hero').hidden = !focus;
  $('#releases').hidden = !focus;
  $('#steps').hidden = !focus || $('#plan').getAttribute('aria-expanded') !== 'true';
  $('.toolbar').classList.toggle('first', !focus);
  $('#filters').hidden = quality;
  $('#clear').hidden = !previous && !searching && !phase && filter.value === 'all';
  $('#clear').textContent = previous ? '返回上次浏览' : '清除筛选';
  list.replaceChildren();
  if (quality) {
    const found = questions.filter(pair => includesQuery(pair.join(' ')));
    $('#hits').textContent = '每次按影响复核 · ' + found.length + ' 项';
    for (const [name, prompt] of found) {
      const item = add(list, 'div', null, 'question');
      add(item, 'h3', name);
      add(item, 'p', prompt);
    }
  } else {
    // Search the entire checklist, including technical details, independently of the last tab.
    const scope = tasks.filter(t => (!phase || phase === t.phase) &&
      (searching || view === t.kind) && relevant(t));
    const visible = scope.filter(matches);
    const selected = scope.filter(checked).length;
    $('#hits').textContent = (searching ? '全部视图 · ' : '') + '显示 ' + visible.length +
      ' 项　·　个人勾选 ' + selected + ' / ' + scope.length;
    for (const [id, name] of Object.entries(phases)) {
      const group = visible.filter(t => t.phase === id);
      if (!group.length) continue;
      const section = add(list, 'section');
      const heading = add(section, 'div', null, 'groupHeading');
      add(heading, 'b', id.padStart(2, '0'));
      add(heading, 'h2', name);
      group.forEach(t => entry(section, t));
    }
  }
  $('#empty').hidden = !!list.children.length;
}
query.oninput = () => {
  previous = null;
  filter.value = 'all';
  render();
  window.scrollTo(0, 0);
};
filter.onchange = () => {
  previous = null;
  if (filter.value === 'proof' || filter.value === '待确认') view = 'items';
  render();
  window.scrollTo(0, 0);
};
$('#clear').onclick = () => {
  if (!previous) return choosePhase('');
  phase = previous.phase;
  view = previous.view;
  query.value = previous.query;
  filter.value = previous.filter;
  const y = previous.y;
  previous = null;
  render();
  window.scrollTo(0, y);
};
$('#help').onclick = $('#mobileHelp').onclick = () => $('#guide').showModal();

$('#export').onclick = () => {
  const lines = ['# MotionLab 个人清单', '', '勾选仅供个人记录。项目状态以正式清单为准。'];
  for (const [id, name] of Object.entries(phases)) {
    lines.push('', '## 阶段 ' + id + ' ' + name);
    for (const [kind, group] of [['goals', '场景目标'], ['items', '核对细项']]) {
      lines.push('', '### ' + group, '');
      for (const t of tasks.filter(t => t.phase === id && t.kind === kind)) {
        lines.push('- [' + (checked(t) ? 'x' : ' ') + '] ' + t.id + ' ' + t.text + '　（' + t.state + (t.proof ? ' · 验收' : '') + '）');
        if (t.test) lines.push('  - 现状　' + t.now, '  - 验收　' + t.test, '  - 核对　' + t.refs.join('、'));
      }
    }
  }
  lines.push('', '## 交付与验收记录');
  for (const release of releases) lines.push('', '### ' + release.name, '', ...release.lines);
  lines.push('', '## 共同检查', '', ...questions.map(([k,v]) => '- **' + k + '**　' + v));
  const url = URL.createObjectURL(new Blob([lines.join('\n') + '\n'], {type:'text/markdown;charset=utf-8'}));
  const a = document.createElement('a');
  a.href = url;
  a.download = 'MotionLab-个人清单.md';
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 5000);
};
$('#import').onclick = $('#mobileImport').onclick = () => $('#file').click();
$('#file').onchange = async event => {
  const file = event.target.files[0];
  event.target.value = '';
  if (!file) return;
  try {
    if (file.size > 1024 * 1024) throw new Error();
    const md = await file.text();
    if (!/^# MotionLab 个人清单\s*$/m.test(md)) throw new Error();
    const changes = new Map();
    for (const [, flag, id] of md.matchAll(/^- \[([ xX])\] (\d+(?:\.\d+|[A-Z]))[ \t　]/gm)) {
      if (changes.has(id)) throw new Error();
      if (byId.has(id)) changes.set(id, flag !== ' ');
    }
    if (!changes.size) throw new Error();
    if (!confirm('将按编号更新 ' + changes.size + ' 项个人勾选。其他记录保持原样，是否继续？')) return;
    for (const [id, value] of changes) saved[id] = value;
    if (persist()) notice('已导入 ' + changes.size + ' 项个人勾选');
    render();
  } catch {
    notice('未导入。请使用本页或旧版导出的 Markdown 个人清单。');
  }
};

render();
