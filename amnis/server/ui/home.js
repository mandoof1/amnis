/* The front page: the river, what happened lately, and what waits for a decision. */

import { ago, api, blank, button, clock, colour, date as calendar, day, dayKey, dayName, debounce, doing, el, fill, icon, link, plural, said, toast, trouble, capital, dialog } from './lib.js';
import { river, loadRiver } from './river.js';
import { addFact, factRow } from './facts.js';

export const changed = () => dispatchEvent(new Event('amnis:changed'));
const count = n => n.toLocaleString();

export async function open(root) {
  const title = el('h1'), line = el('p');
  const stage = el('div', { class: 'stage' });
  const below = el('div', { class: 'below' });
  const hero = el('section', { class: 'hero' }, stage, el('div', { class: 'hero-title' }, title, line));
  fill(root, hero, below);

  let drawn = null, data = null, status = null, past = null, asked = 0;

  function headline(date, total) {
    if (date) {
      fill(title, plural(total, 'fact'), ` on ${day(date, false)}`);
      fill(line, 'This is what was true then. ', button('Back to today', () => drawn.today(), 'plain'));
    } else {
      const replaced = status?.memory?.superseded || 0, later = (status?.memory?.total_memories || 0) - data.total;
      fill(title, plural(data.total, 'fact'));
      fill(line, `Since ${day(data.times[0])}. `, replaced ? `${plural(replaced, 'was', 'were')} replaced along the way. ` : '', later > 0 ? `${later} more ${later === 1 ? 'starts' : 'start'} later. ` : '', el('span', { class: 'hint' }, 'Drag the marker to look back.'));
    }
  }

  const listThen = debounce(async date => {
    const mine = ++asked;
    const { memories, total } = await api('/api/memories', { params: { as_of: date.toISOString(), limit: 40, state: 'all' } });
    if (mine !== asked || !past) return;
    headline(date, total);
    fill(below, el('section', { class: 'then' }, el('h2', {}, `Known on ${day(date)}`),
      el('ul', { class: 'facts' }, memories.map(m => factRow(m, { then: true }))),
      total > memories.length && link(`All ${count(total)} facts of that day`, '#/facts?' + new URLSearchParams({ as_of: dayKey(date) }), 'btn')));
  }, 140);

  async function load() {
    const [river_, status_] = await Promise.all([loadRiver(), api('/api/status')]);
    data = river_;
    status = status_;
    if (!data.categories.length) { welcome(root, status); return; }
    if (!hero.isConnected) fill(root, hero, below);   // the first fact has just arrived
    drawn?.stop();
    headline(null);
    drawn = river(stage, data, {
      onMove(date, total) {
        const was = past;
        past = date;
        headline(date, total);
        if (date) listThen(date); else if (was) { asked++; news(); }
      },
      onOpen: id => { location.hash = '#/facts?open=' + id; },
      onKind: name => { location.hash = '#/facts' + (name ? '?category=' + encodeURIComponent(name) : ''); },
    });
    news();
  }
  const news = () => { const mine = asked; lately(below, status, () => mine === asked); };
  await load();
  return {
    refresh: () => { if (!past) load().catch(() => {}); },
    stop: () => drawn?.stop(),
  };
}

/* ── Lately ───────────────────────────────────────────────────────── */

const SOURCES = { agent: 'an agent', cli: 'the command line', 'web-ui': 'you, here', manual: 'you', consolidation: 'a conversation', reflection: 'a pattern in other facts', import: 'an import' };
export const source = name => SOURCES[name] || name || 'unknown';

function entry(event) {
  const open = '#/facts?open=' + event.ref;
  const fact = el('a', { href: open, dir: 'auto', class: 'fact' }, event.text);
  const old = event.before && said('del', event.before);
  const [what, body] = {
    learned: () => [event.before ? 'Replaced' : 'Learned', [old, fact, event.source !== 'agent' && el('small', {}, 'from ' + source(event.source))]],
    update: () => [event.before ? 'Reworded' : 'Edited', [old, fact]],
    archive: () => ['Archived', [fact, event.note && el('small', {}, event.note)]],
    restore: () => ['Brought back', [fact]],
    talked: () => ['Talked', [el('a', { href: '#/talks?session=' + encodeURIComponent(event.ref), class: 'fact' }, event.ref), el('small', {}, plural(event.count, 'turn'))]],
    indexed: () => ['Indexed', [el('a', { href: '#/library' }, event.count === 1 ? event.text : plural(event.count, 'note'))]],
    compiled: () => ['Wiki', [el('a', { href: '#/library?page=' + encodeURIComponent(event.ref) }, event.count === 1 ? event.text : plural(event.count, 'page') + ' built')]],
  }[event.kind]?.() || [capital(event.kind), [fact]];
  return el('li', {}, el('span', { class: 'what' }, event.category && el('i', { style: { background: colour(event.category) } }), what),
    el('div', {}, body), el('time', { datetime: event.at }, clock(event.at)));
}

function lately(below, status, current) {
  const list = el('div', { class: 'days' }), more = el('div', { class: 'row' });
  let last = '', before = '', group = null;
  async function load() {
    const { events } = await api('/api/activity', { params: { limit: 30, before } });
    for (const event of events) {
      if (dayName(event.at) !== last) {
        last = dayName(event.at);
        group = el('ul', {});
        list.append(el('section', {}, el('h3', {}, last), group));
      }
      group.append(entry(event));
      before = event.at;
    }
    fill(more, events.length === 30 && doing('Earlier', load));
  }
  const waiting = el('aside', {});
  const show = () => current() && fill(below, el('section', { class: 'lately' }, el('h2', {}, 'Lately'), list, more), waiting);
  load().catch(error => fill(list, trouble(error))).then(show);
  needs(waiting, status);
}

/* ── What waits for a decision ────────────────────────────────────── */

async function needs(aside, status) {
  const items = [];
  const list = el('ul', { class: 'needs' });
  const draw = () => fill(list, items.length ? items : el('li', { class: 'calm' }, 'Nothing is waiting for you.'));
  const item = (title, detail, ...actions) => el('li', {}, el('b', {}, title), detail && el('p', { dir: 'auto' }, detail), actions.length ? el('div', { class: 'row' }, actions) : null);
  fill(aside, el('h2', {}, 'Needs you'), list);

  for (const [layer, message] of Object.entries(status.errors || {})) items.push(item(`Trouble with ${layer}`, message, link('Look', '#/upkeep', 'btn')));
  for (const note of status.notes || []) items.push(item('Good to know', note));
  const unread = status.episodic?.unconsolidated || 0, pending = status.rag?.embedding?.pending || 0;
  if (unread) {
    items.push(item(`${plural(unread, 'turn')} not read yet`, 'Amnis can look for facts in what was said.', doing('Distil into facts', async () => {
      const r = await api('/api/consolidate', { method: 'POST' });
      toast(`${plural(r.facts_created, 'new fact')} from ${plural(r.episodes_read, 'turn')}`);
      changed();
    })));
  }
  if (pending) items.push(item(`${plural(pending, 'text')} found by keyword only`, 'Their meaning is being worked out in the background.'));
  if (status.memory?.expired) items.push(item(`${plural(status.memory.expired, 'fact')} past the last day`, 'Cleaning up archives them.', link('Clean up', '#/upkeep', 'btn')));
  draw();

  const [pairs, lint, ahead] = await Promise.all([
    api('/api/duplicates', { params: { limit: 20 } }).catch(() => ({ pairs: [] })),
    api('/api/wiki-lint').catch(() => ({ issues: [] })),
    api('/api/ahead').catch(() => ({ memories: [] })),
  ]);
  if (pairs.pairs.length) {
    const [a, b] = pairs.pairs[0].facts;
    items.push(item(`${plural(pairs.pairs.length, 'pair')} of facts look alike`, `“${a}” and “${b}”`, link('Compare', '#/upkeep?at=alike', 'btn')));
  }
  if (lint.issues.length) items.push(item(`${plural(new Set(lint.issues.map(i => i.page)).size, 'wiki page')} out of date`, null, doing('Rebuild', async () => { await api('/api/compile-wiki', { method: 'POST', body: {} }); toast('The wiki is up to date'); changed(); }), link('See which', '#/upkeep?at=wiki', 'btn')));
  draw();
  if (ahead.memories.length) {
    aside.append(el('h2', {}, 'Ahead'), el('ul', { class: 'ahead' }, ahead.memories.map(m => el('li', {},
      el('a', { href: '#/facts?open=' + m.id, dir: 'auto', class: 'fact' }, m.fact),
      el('small', {}, m.upcoming ? `true from ${calendar(m.valid_from)}` : `holds until ${calendar(m.expiry)}, ${ago(m.expiry)}`)))));
  }
}

/* ── First run ────────────────────────────────────────────────────── */

export const clientConfig = status => JSON.stringify({ mcpServers: { amnis: { command: status.config.command, args: ['server'] } } }, null, 2);
export function copyBlock(text) {
  return el('div', { class: 'copy' }, el('pre', {}, text), button([icon('copy'), 'Copy'], async () => {
    try { await navigator.clipboard.writeText(text); toast('Copied'); } catch { toast('The browser did not allow copying; select the text instead'); }
  }));
}

function welcome(root, status) {
  fill(root, el('section', { class: 'welcome' },
    el('h1', {}, 'Nothing here yet'),
    el('p', {}, 'Amnis keeps what your agents should not forget. It fills in three ways.'),
    el('div', { class: 'ways' },
      el('section', {}, el('h2', {}, 'Connect an agent'), el('p', {}, 'Add this to the settings of your MCP client. The agent then stores and recalls facts by itself.'), copyBlock(clientConfig(status))),
      el('section', {}, el('h2', {}, 'Tell it something'), el('p', {}, 'A preference, a date, how something is done.'), button('Add the first fact', () => addFact(), 'solid')),
      el('section', {}, el('h2', {}, 'Give it your notes'), el('p', {}, 'Put Markdown or text files into this folder, then index them.'), el('code', { class: 'path' }, status.config.notes_dirs[0]),
        doing('Index the notes', async () => { const r = await api('/api/index-notes', { method: 'POST' }); toast(plural(r.files_indexed, 'file') + ' indexed'); location.hash = '#/library'; })))));
}
