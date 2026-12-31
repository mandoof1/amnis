/* Facts: filters on the left, the list, and the open fact on the right, edited in place. */

import { $, $$, ago, api, blank, button, capital, colour, date, day, dayKey, debounce, dialog, doing, el, endless, fail, fill, highlight, icon, kind, kinds, link, loadKinds, plural, said, toast } from './lib.js';
import { changed, source } from './home.js';

const PAGE = 50;
const STATES = { active: 'Current', superseded: 'Replaced', archived: 'Archived', all: 'All' };
const ORDERS = { recent: 'Newest', importance: 'Most important', used: 'Most recalled' };
const path = id => '/api/memories/' + encodeURIComponent(id);

/* ── One fact in a list ───────────────────────────────────────────── */

export function factRow(m, { query = '', then = false, onpick } = {}) {
  const row = el('li', { class: 'fact-row', data: { id: m.id } },
    onpick && el('input', { type: 'checkbox', 'aria-label': 'Select this fact', onclick: e => { e.stopPropagation(); onpick(m, row); } }),
    el('span', { class: 'depth' + (m.importance >= 8 ? ' deep' : ''), title: `Importance ${m.importance} of 10` }, m.importance),
    el('div', {},
      el('a', { href: '#/facts?open=' + m.id, dir: 'auto', class: 'fact' }, highlight(m.fact, query)),
      el('div', { class: 'meta' }, kind(m.category),
        !then && m.status !== 'active' && el('span', { class: 'state' }, m.status === 'superseded' ? 'replaced' : 'archived'),
        m.upcoming && el('span', { class: 'state' }, `true from ${date(m.valid_from, false)}`),
        m.expiry && m.status === 'active' && el('span', { class: 'state' }, `until ${date(m.expiry, false)}`),
        m.relevant === false && el('span', { class: 'state' }, 'weak match'),
        (m.tags || []).map(t => el('span', { class: 'tag' }, '#' + t)))),
    el('time', { datetime: m.timestamp, title: new Date(m.timestamp).toLocaleString() }, ago(m.timestamp)));
  return row;
}

/* ── The view ─────────────────────────────────────────────────────── */

export async function open(root, first) {
  let params = first, stopList = null, picked = new Map(), editor = null, asked = 0, closed = false;
  const side = el('aside', { class: 'filters' }), list = el('ul', { class: 'facts' }), head = el('div', { class: 'list-head' });
  const middle = el('section', { class: 'middle' }, head, list), sheet = el('aside', { class: 'sheet', 'aria-label': 'Open fact' });
  const bulk = el('div', { class: 'bulk', hidden: true });
  fill(root, side, middle, sheet, bulk);

  const search = el('input', { type: 'search', id: 'fact-search', placeholder: 'Find a fact', 'aria-label': 'Find facts', value: params.q || '' });
  search.addEventListener('input', debounce(() => set({ q: search.value.trim() }, true)));

  function set(changes, replace) {
    const next = { ...params, ...changes };
    for (const key of Object.keys(next)) if (!next[key]) delete next[key];
    const hash = '#/facts' + (Object.keys(next).length ? '?' + new URLSearchParams(next) : '');
    if (replace) { history.replaceState(null, '', hash); update(next); } else location.hash = hash;
  }
  const filterOf = p => JSON.stringify([p.q, p.category, p.tag, p.state, p.order, p.min, p.as_of]);

  async function filters() {
    const [used, { tags }] = await Promise.all([loadKinds(), api('/api/tags')]);
    const total = Object.values(used).reduce((a, b) => a + b, 0);
    const choice = (key, value, label, n) => el('button', { type: 'button', 'aria-pressed': String((params[key] || '') === value), onclick: () => set({ [key]: (params[key] || '') === value ? '' : value, open: '' }) }, label, n !== undefined && el('span', { class: 'num' }, n.toLocaleString()));
    const names = Object.entries(tags), shown = names.slice(0, 24);
    if (params.tag && !shown.some(([t]) => t === params.tag)) shown.unshift([params.tag, tags[params.tag] || 0]);
    fill(side, search,
      el('section', {}, el('h2', {}, 'Kind'), choice('category', '', 'Every kind', total), Object.entries(used).map(([name, n]) => choice('category', name, kind(name), n))),
      el('section', {}, el('h2', {}, 'State'), Object.entries(STATES).map(([value, label]) => choice('state', value === 'active' ? '' : value, label))),
      el('section', {}, el('h2', {}, 'True on'), el('input', { type: 'date', id: 'as-of', value: params.as_of || '', max: dayKey(new Date()), 'aria-label': 'Show what was true on this day', onchange: e => set({ as_of: e.target.value }) })),
      shown.length > 0 && el('section', {}, el('h2', {}, 'Tags'), el('div', { class: 'cloud' }, shown.map(([tag, n]) => choice('tag', tag, '#' + tag, n)))));
  }

  function load() {
    const mine = ++asked;
    stopList?.();
    $$('.more', middle).forEach(n => n.remove());
    list.classList.add('waiting');
    unpick();
    const query = params.q || '', order = params.order || 'recent';
    const name = params.category ? capital(params.category) : params.tag ? '#' + params.tag : params.state ? STATES[params.state] : 'Facts';
    const total = el('span', { class: 'num' });
    fill(head, el('h1', {}, name, ' ', total),
      params.as_of && el('p', {}, `True on ${day(params.as_of + 'T12:00')}. `, button('Back to today', () => set({ as_of: '' }), 'plain')),
      query ? el('p', {}, 'Best match first') : el('select', { id: 'order', 'aria-label': 'Order', onchange: e => set({ order: e.target.value === 'recent' ? '' : e.target.value }) },
        Object.entries(ORDERS).map(([value, label]) => el('option', { value, selected: value === order }, label))));
    let month = '', weak = false;
    stopList = endless(list, async offset => {
      const data = await api('/api/memories', { params: { query, category: params.category, tags: params.tag, state: params.state || 'active', order, as_of: params.as_of, limit: PAGE, offset } });
      if (mine !== asked) return null;
      if (!offset) { fill(list); list.classList.remove('waiting'); }
      if (!query) fill(total, data.total.toLocaleString());
      /* Where there is room for it, something is always open. */
      if (!offset && data.memories.length && !params.open && !closed && innerWidth > 1240) setTimeout(() => { if (mine === asked && !params.open) set({ open: data.memories[0].id }, true); });
      if (!offset && !data.memories.length) { fill(list, el('li', {}, none(query))); return []; }
      /* What is merely nearest comes on request. */
      const sure = data.memories.filter(m => m.relevant !== false), rest = data.memories.filter(m => m.relevant === false);
      if (!query || weak || !rest.length) return draw(data.memories);
      const more = el('li', { class: 'weaker' }, sure.length ? null : el('p', {}, 'Nothing certain.'),
        button(`Show ${plural(rest.length, 'weaker match', 'weaker matches')}`, () => { weak = true; more.replaceWith(...draw(rest)); }));
      list.append(...draw(sure), more);
      return [];
    });
    const draw = rows => rows.map(m => {
      const row = factRow(m, { query, then: params.as_of, onpick: pick });
      const here = new Date(m.timestamp).toLocaleDateString(undefined, { month: 'long', year: 'numeric' });
      if (!query && order === 'recent' && here !== month) { row.dataset.month = here; month = here; }
      row.classList.toggle('open', m.id === params.open);
      row.addEventListener('click', e => { if (!e.target.closest('a, input') && !String(getSelection())) set({ open: m.id }); });
      $('a', row).addEventListener('click', e => { if (!e.ctrlKey && !e.metaKey) { e.preventDefault(); set({ open: m.id }); } });
      return row;
    });
  }
  const none = query => query || params.category || params.tag || params.state || params.as_of
    ? blank('No facts match', button('Clear the filters', () => { search.value = ''; location.hash = '#/facts'; }))
    : blank('No facts yet', el('p', {}, 'Your agents add them, and so can you.'), button('Add a fact', () => addFact(), 'solid'));

  /* Several at once. */
  function pick(m, row) {
    picked.has(m.id) ? picked.delete(m.id) : picked.set(m.id, m);
    row.classList.toggle('picked', picked.has(m.id));
    $('input', row).checked = picked.has(m.id);
    drawBulk();
  }
  function unpick() {
    picked.clear();
    $$('.picked', list).forEach(row => { row.classList.remove('picked'); $('input', row).checked = false; });
    drawBulk();
  }
  function drawBulk() {
    bulk.hidden = !picked.size;
    if (!picked.size) return;
    const each = async (work, tell, undo) => {
      const ids = [...picked.keys()];
      let done = 0;
      try { for (const id of ids) { await work(id, picked.get(id)); done++; } } finally {
        if (done) { toast(`${plural(done, 'fact')} ${tell}`, undo && 'Undo', async () => { for (const id of ids.slice(0, done)) await undo(id); changed(); }); unpick(); changed(); }
      }
    };
    const kindField = el('select', { id: 'bulk-kind', 'aria-label': 'Change the kind', onchange: e => each(id => api(path(id), { method: 'PATCH', body: { category: e.target.value } }), `moved to ${e.target.value}`).catch(fail) },
      el('option', { value: '' }, 'Change kind'), kinds.map(k => el('option', { value: k }, capital(k))));
    fill(bulk, el('b', {}, plural(picked.size, 'fact')), kindField,
      doing('Add a tag', async () => {
        const field = el('input', { id: 'bulk-tag', 'aria-label': 'Tag' });
        const tag = await dialog(`Tag ${plural(picked.size, 'fact')}`, field, [['Cancel', null], ['Add the tag', () => field.value.trim(), 'solid']]);
        if (tag) await each((id, m) => api(path(id), { method: 'PATCH', body: { tags: [...m.tags, tag] } }), `tagged #${tag}`);
      }),
      doing('Archive', () => each(id => api(path(id) + '/archive', { method: 'POST' }), 'archived', id => api(path(id) + '/restore', { method: 'POST' }))),
      doing('Erase', async () => {
        if (await confirmErase(picked.size)) await each(id => api(path(id), { method: 'DELETE' }), 'erased');
      }, 'danger'),
      button('Cancel', unpick, 'plain'));
  }

  async function showOpen() {
    $$('.fact-row', list).forEach(row => row.classList.toggle('open', row.dataset.id === params.open));
    root.classList.toggle('has-open', Boolean(params.open));
    editor = null;
    if (!params.open) { fill(sheet, el('div', { class: 'blank quiet' }, el('p', {}, 'Open a fact to see where it came from, change it, or bring back an earlier version.'))); return; }
    const id = params.open;
    try {
      const data = await api(path(id) + '/history');
      if (params.open === id) editor = sheetFor(sheet, data, { close: () => { closed = true; set({ open: '' }); }, go: other => set({ open: other }), again: () => showOpen(), after: gone => { if (gone) set({ open: '' }); changed(); } });
    } catch (error) { if (params.open === id) fill(sheet, blank(error.status === 404 ? 'This fact is gone' : 'This did not load', el('p', {}, error.status === 404 ? 'It was erased.' : error.message), button('Close', () => set({ open: '' })))); }
  }

  async function update(next) {
    if (editor?.dirty() && next.open !== params.open && !await dialog('Leave without saving?', el('p', {}, 'The change to this fact is not saved.'), [['Leave', true], ['Stay', null, 'solid']])) {
      history.replaceState(null, '', '#/facts?' + new URLSearchParams(params));
      return;
    }
    const before = params;
    params = next;
    if (document.activeElement !== search) search.value = params.q || '';
    if (filterOf(before) !== filterOf(next)) { filters().catch(fail); load(); }
    if (before.open !== next.open) await showOpen();
  }

  await filters();
  load();
  showOpen();
  return {
    update,
    refresh() { filters().catch(() => {}); if (!picked.size && scrollY < 400) load(); if (!editor?.dirty()) showOpen(); },
    stop: () => stopList?.(),
    key(e) {
      const rows = $$('.fact-row', list), at = rows.findIndex(r => r.dataset.id === params.open);
      if (e.key === 'j' || e.key === 'k') {
        const row = rows[Math.max(0, Math.min(rows.length - 1, at + (e.key === 'j' ? 1 : -1)))];
        if (row) { set({ open: row.dataset.id }, true); row.scrollIntoView({ block: 'nearest' }); }
      } else if (e.key === 'x' && at >= 0) $('input', rows[at])?.click();
      else if (e.key === 'e') { e.preventDefault(); $('textarea', sheet)?.focus(); }
      else if (e.key === 'Escape' && params.open) { closed = true; set({ open: '' }); }
    },
  };
}

/* ── The form, shared by a new fact and an open one ───────────────── */

function form(m = {}) {
  const grow = area => { area.style.setProperty('height', 'auto'); area.style.setProperty('height', area.scrollHeight + 2 + 'px'); };
  const fact = el('textarea', { id: 'f-fact', class: 'fact-text', rows: 2, dir: 'auto', 'aria-label': 'Fact', placeholder: 'One thing worth remembering', value: m.fact || '' });
  const category = el('input', { id: 'f-kind', list: 'kinds', maxlength: 50, value: m.category || 'fact' });
  const level = el('input', { id: 'f-importance', type: 'range', min: 1, max: 10, value: m.importance || 5 });
  const levelOut = el('output', { for: 'f-importance', class: 'depth' }, level.value);
  const tags = el('input', { id: 'f-tags', value: (m.tags || []).join(', '), placeholder: 'work, travel' });
  const context = el('input', { id: 'f-context', dir: 'auto', value: m.context || '', placeholder: 'Where it comes from' });
  const from = el('input', { id: 'f-from', type: 'date', value: m.valid_from ? m.valid_from.slice(0, 10) : '' });
  const expiry = el('input', { id: 'f-expiry', type: 'date', value: m.expiry ? m.expiry.slice(0, 10) : '' });
  level.addEventListener('input', () => fill(levelOut, level.value));
  fact.addEventListener('input', () => grow(fact));
  setTimeout(() => grow(fact));
  const field = (label, control, extra) => el('div', { class: 'field' }, el('label', { for: control.id }, label), control, extra);
  const node = el('div', { class: 'fact-form' }, fact, el('datalist', { id: 'kinds' }, kinds.map(k => el('option', { value: k }))),
    el('div', { class: 'fields' }, field('Kind', category), field('Importance', level, levelOut), field('Tags', tags), field('Context', context), field('True from', from), field('Holds until', expiry)));
  const values = () => ({
    fact: fact.value.trim(), category: category.value.trim() || 'general', importance: Number(level.value),
    tags: tags.value.split(',').map(t => t.trim()).filter(Boolean), context: context.value.trim() || null, valid_from: from.value || null, expiry: expiry.value || null,
  });
  const opened = JSON.stringify(values()), before = JSON.parse(opened);
  return {
    node, fact, values,
    dirty: () => JSON.stringify(values()) !== opened,
    /* Only what was touched: the form cannot show a time of day, and an agent may have
       changed another field since it was opened. */
    changes: () => Object.fromEntries(Object.entries(values()).filter(([key, v]) => JSON.stringify(v) !== JSON.stringify(before[key]))),
  };
}

export async function addFact(text = '') {
  if ($('dialog[open]')) return;
  const f = form({ fact: text });
  const given = await dialog('Add a fact', f.node, [['Cancel', null], ['Remember this', () => f.values(), 'solid']]);
  if (!given) return;
  if (!given.fact) { toast('A fact needs some words'); return; }
  try {
    const { valid_from: start, ...body } = given;
    const saved = await api('/api/memories', { method: 'POST', body: start ? { ...body, valid_from: start } : body });
    toast(saved.result === 'reinforced' ? 'Amnis knew that already' : 'Remembered', 'Open', () => { location.hash = '#/facts?open=' + saved.id; });
    changed();
    const close = (saved.similar || [])[0];
    if (close) settle({ id: saved.id, fact: given.fact }, close);
  } catch (error) { fail(error); }
}

/* A new fact that resembles a known one is often its successor. Ask, do not guess. */
async function settle(fresh, known) {
  const choice = await dialog('Does this replace what Amnis knew?', el('div', { class: 'pair' },
    el('div', {}, el('h3', {}, 'Known'), said('p', known.fact)), el('div', {}, el('h3', {}, 'New'), said('p', fresh.fact))),
  [['Both are true', 'both'], ['It says the same', 'same'], ['The new one replaces it', 'replace', 'solid']]);
  try {
    if (choice === 'both') await api('/api/duplicates/keep-both', { method: 'POST', body: { ids: [fresh.id, known.id] } });
    if (choice === 'same') await api(path(fresh.id) + '/archive', { method: 'POST', body: { same_as: known.id } });
    if (choice === 'replace') await api(path(known.id) + '/replaced-by', { method: 'POST', body: { id: fresh.id } });
    if (choice) changed();
  } catch (error) { fail(error); }
}

export const confirmErase = (n = 1) => dialog(n === 1 ? 'Erase this fact?' : `Erase ${n} facts?`,
  el('p', {}, 'Earlier versions, the search index, and wiki pages built from it go too. This cannot be undone. Archiving hides a fact and can be undone.'),
  [['Keep', null], ['Erase for good', true, 'danger']]);

/* What `forget` found elsewhere, so that the person can decide about it. */
export function showLeftovers(report) {
  const still = report.still_in || {};
  const open = (text, href) => el('li', {}, href ? el('a', { href, dir: 'auto' }, text) : said('span', text));
  const parts = [
    ['Facts it had replaced', (report.earlier_versions || []).map(m => open(m.fact, '#/facts?open=' + m.id))],
    ['Other facts', (still.memories || []).map(m => open(m.text, '#/facts?open=' + m.id))],
    ['Conversations', (still.conversations || []).map(t => open(t.text, '#/talks?turn=' + t.id))],
    ['Notes', (still.documents || []).map(d => open(d.path + ': ' + d.text, '#/library?doc=' + encodeURIComponent(d.path)))],
    ['Files', (still.files || []).map(f => open(f))],
    ['Not listed', Object.entries(still.not_listed || {}).map(([name, n]) => open(`${n} more ${name}`))],
  ].filter(([, items]) => items.length);
  if (parts.length) dialog('Erased. This may say the same', el('div', { class: 'leftovers' }, parts.map(([name, items]) => [el('h3', {}, name), el('ul', {}, items)])), [['Done', null, 'solid']]);
}

function sheetFor(sheet, { memory: m, revisions, replaced, replaced_by: successor }, { close, go, again, after }) {
  const f = form(m), active = m.status === 'active';
  const save = doing('Save', async () => {
    const changes = f.changes();
    if (!f.values().fact) { toast('A fact needs some words'); return; }
    await api(path(m.id), { method: 'PATCH', body: changes });
    toast('Saved');
    await again();
    after();
  }, 'solid');
  const undo = button('Discard', again, 'plain');
  const saving = el('div', { class: 'row saving', hidden: true }, save, undo);
  const check = () => { saving.hidden = !f.dirty(); };
  f.node.addEventListener('input', check);
  f.node.addEventListener('keydown', e => { if (e.key === 'Enter' && (e.ctrlKey || e.metaKey || e.target.tagName === 'INPUT')) { e.preventDefault(); if (f.dirty()) save.click(); } });

  const restore = async revision => { await api(path(m.id) + '/restore', { method: 'POST', body: { revision } }); toast('Brought back'); await again(); after(); };
  const other = (label, facts) => facts.length ? el('section', {}, el('h3', {}, label), el('ul', { class: 'short' }, facts.map(o => el('li', {}, el('a', { href: '#/facts?open=' + o.id, dir: 'auto', onclick: e => { e.preventDefault(); go(o.id); } }, o.fact), el('small', {}, day(o.timestamp)))))) : null;
  const near = el('div');
  fill(sheet,
    el('div', { class: 'sheet-head sheet-id', data: { id: m.id } }, el('span', {}, active ? (m.upcoming ? `Not true yet: from ${date(m.valid_from)}` : 'True now') : m.status === 'superseded' ? `Replaced ${ago(m.valid_to || m.updated_at)}` : `Archived ${ago(m.updated_at || m.timestamp)}`),
      el('button', { type: 'button', class: 'btn plain', 'aria-label': 'Close', onclick: close }, icon('close'))),
    successor && other('Replaced by', [successor]),
    f.node, saving,
    other('It replaced', replaced),
    revisions.length ? el('section', {}, el('h3', {}, 'Earlier versions'), el('ol', { class: 'versions' }, [...revisions].reverse().map(r => el('li', {},
      el('div', {}, said('span', r.before?.fact || ''), el('small', {}, `until ${day(r.at)}${r.note ? ', ' + r.note : ''}`)),
      doing('Restore', () => restore(r.revision), 'plain'))))) : null,
    el('section', {}, el('h3', {}, 'Record'), el('dl', {},
      el('dt', {}, 'Learned'), el('dd', {}, `${day(m.timestamp)}, from ${source(m.source)}`),
      el('dt', {}, 'Recalled'), el('dd', {}, m.access_count ? `${plural(m.access_count, 'time')}, last ${ago(m.last_accessed)}` : 'not yet'),
      m.confidence < 1 && [el('dt', {}, 'Confidence'), el('dd', {}, Math.round(m.confidence * 100) + '%')],
      m.source === 'consolidation' && m.context?.startsWith('From session ') && [el('dt', {}, 'Said in'), el('dd', {}, link(m.context.slice(13), '#/talks?session=' + encodeURIComponent(m.context.slice(13))))],
      el('dt', {}, 'Id'), el('dd', {}, el('code', {}, m.id)))),
    near,
    el('div', { class: 'row foot' },
      active ? doing('Archive', async () => {
        await api(path(m.id) + '/archive', { method: 'POST' });
        toast('Archived', 'Undo', async () => { await api(path(m.id) + '/restore', { method: 'POST' }); changed(); });
        after(true);
      }) : doing('Make it current again', () => restore(null)),
      doing('Erase', async () => {
        if (!await confirmErase()) return;
        const report = await api(path(m.id), { method: 'DELETE' });
        toast('Erased');
        after(true);
        showLeftovers(report);
      }, 'danger')));
  api('/api/memories', { params: { query: m.fact.slice(0, 300), limit: 6 } }).then(({ memories }) => {
    const close_ = memories.filter(o => o.id !== m.id && o.relevant).slice(0, 4);
    if (close_.length) fill(near, other('Close to it', close_));
  }).catch(() => {});
  return { dirty: f.dirty };
}
