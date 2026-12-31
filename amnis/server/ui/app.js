/* Router, search field, keyboard, command palette, and the check for news. */

import { $, $$, api, askForToken, capital, dialog, el, fail, fill, icon, kind, loadKinds, remember, remembered, said, toast, trouble, debounce } from './lib.js';
import { addFact } from './facts.js';
import * as river from './home.js';
import * as facts from './facts.js';
import * as library from './library.js';
import * as talks from './talks.js';
import * as map from './map.js';
import * as upkeep from './upkeep.js';
import * as search from './search.js';

const VIEWS = { river, facts, library, talks, map, upkeep, search };
const TITLES = { river: 'River', facts: 'Facts', library: 'Library', talks: 'Conversations', map: 'Map', upkeep: 'Upkeep', search: 'Search' };
const main = $('#main'), find = $('#find-input');

let current = null, shown = null;

function parse() {
  const [path, query] = location.hash.replace(/^#\/?/, '').split('?');
  return [VIEWS[path] ? path : 'river', Object.fromEntries(new URLSearchParams(query))];
}

async function route() {
  const [name, params] = parse();
  document.title = name === 'river' ? 'Amnis' : `${TITLES[name]} · Amnis`;
  for (const a of $$('#nav a')) a.toggleAttribute('aria-current', a.dataset.view === name);
  if (document.activeElement !== find) find.value = name === 'search' ? params.q || '' : '';
  $('dialog[open]')?.dispatchEvent(new Event('cancel', { cancelable: true }));
  if (name === shown && current?.update) return current.update(params);
  current?.stop?.();
  current = null;
  shown = name;
  document.body.dataset.view = name;
  scrollTo(0, 0);
  const root = el('div', { class: 'view ' + name });
  fill(main, root);
  try {
    const view = await VIEWS[name].open(root, params);
    if (root.isConnected) current = view; else view?.stop?.();
  } catch (error) { if (root.isConnected) fill(root, trouble(error, reopen)); }
}
const reopen = () => { shown = null; route(); };
addEventListener('hashchange', route);

/* ── Search field ─────────────────────────────────────────────────── */

const search_ = debounce(() => {
  const q = find.value.trim();
  if (!q) return;
  const target = '#/search?' + new URLSearchParams({ ...(shown === 'search' ? parse()[1] : {}), q });
  shown === 'search' ? (history.replaceState(null, '', target), route()) : (location.hash = target);
}, 260);
find.addEventListener('input', search_);
$('#find').addEventListener('submit', e => { e.preventDefault(); search_(); });
$('#add').addEventListener('click', () => addFact());

/* ── Commands ─────────────────────────────────────────────────────── */

const COMMANDS = [
  ...Object.keys(TITLES).filter(v => v !== 'search').map(v => ['Go to ' + TITLES[v], () => { location.hash = v === 'river' ? '#/' : '#/' + v; }]),
  ['Add a fact', () => addFact()],
  ['Distil new conversations into facts', () => run('/api/consolidate', r => `${r.facts_created} new facts from ${r.episodes_read} turns`)],
  ['Index the notes', () => run('/api/index-notes', r => `${r.files_indexed} files read again`)],
  ['Rebuild the wiki', () => run('/api/compile-wiki', () => 'The wiki is up to date', {})],
  ['Light theme', () => theme('light')], ['Dark theme', () => theme('dark')], ['Theme of the system', () => theme('')],
  ['Set the API token', () => askForToken()],
];

async function run(path, tell, body) {
  toast('Working…');
  try { const result = await api(path, { method: 'POST', body }); toast(tell(result)); refresh(); } catch (error) { fail(error); }
}

export function theme(name) {
  remember('amnis.theme', name);
  name ? document.documentElement.dataset.theme = name : delete document.documentElement.dataset.theme;
  current?.repaint?.();
}
matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => current?.repaint?.());

function palette() {
  if ($('dialog[open]')) return;
  const input = el('input', { id: 'command', type: 'text', placeholder: 'A command, or words from a fact', autocomplete: 'off', role: 'combobox', 'aria-expanded': 'true', 'aria-controls': 'commands', 'aria-label': 'Command or fact' });
  const list = el('ul', { id: 'commands', role: 'listbox' });
  const node = el('dialog', { class: 'palette', 'aria-label': 'Commands' }, input, list);
  let rows = [], at = 0, asked = 0;
  const close = () => { node.close(); node.remove(); };
  const mark = n => { at = (n + rows.length) % (rows.length || 1); $$('li', list).forEach((li, i) => { li.setAttribute('aria-selected', i === at); if (i === at) li.scrollIntoView({ block: 'nearest' }); }); };
  const draw = found => {
    const q = input.value.trim().toLowerCase();
    rows = COMMANDS.filter(([label]) => q.split(/\s+/).every(w => label.toLowerCase().includes(w)))
      .map(([label, act]) => [label, act]);
    rows.push(...found.map(m => [said('span', m.fact), () => { location.hash = '#/facts?open=' + m.id; }, kind(m.category)]));
    if (q) rows.push([`Search everything for “${input.value.trim()}”`, () => { location.hash = '#/search?' + new URLSearchParams({ q: input.value.trim() }); }]);
    fill(list, rows.map(([label, act, side], i) => el('li', { role: 'option', onclick: () => { close(); act(); }, onpointermove: () => { if (at !== i) mark(i); } }, label, side)));
    mark(0);
  };
  const ask = debounce(async () => {
    const q = input.value.trim(), mine = ++asked;
    if (q.length < 2) return;
    try {
      const { memories } = await api('/api/memories', { params: { query: q, limit: 6 } });
      if (mine === asked) draw(memories.filter(m => m.relevant !== false));
    } catch { /* the commands still work */ }
  }, 160);
  input.addEventListener('input', () => { draw([]); ask(); });
  input.addEventListener('keydown', e => {
    if (e.key === 'ArrowDown' || e.key === 'ArrowUp') { e.preventDefault(); mark(at + (e.key === 'ArrowDown' ? 1 : -1)); }
    if (e.key === 'Enter' && rows[at]) { e.preventDefault(); const act = rows[at][1]; close(); act(); }
  });
  node.addEventListener('cancel', e => { e.preventDefault(); close(); });
  node.addEventListener('pointerdown', e => { if (e.target === node) close(); });
  document.body.append(node);
  draw([]);
  node.showModal();
}

/* ── Keyboard ─────────────────────────────────────────────────────── */

const typing = target => target.closest?.('input, textarea, select, [contenteditable]');
addEventListener('keydown', e => {
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') { e.preventDefault(); palette(); return; }
  if (e.key === 'Escape' && e.target === find) { find.blur(); return; }
  if (e.ctrlKey || e.metaKey || e.altKey || typing(e.target) || $('dialog[open]')) return;
  if (e.key === '/') { e.preventDefault(); find.focus(); find.select(); }
  else if (e.key === 'n') { e.preventDefault(); addFact(); }
  else if (e.key === '?') help();
  else if (/^[1-6]$/.test(e.key)) location.hash = $$('#nav a')[e.key - 1].getAttribute('href');
  else current?.key?.(e);
});

const help = () => dialog('Keys', el('dl', { class: 'keys' }, [
  ['/', 'Search everything'], ['Ctrl K', 'Commands'], ['n', 'Add a fact'], ['1 to 6', 'Switch section'],
  ['j, k', 'Next or previous fact'], ['x', 'Select a fact'], ['e', 'Edit the open fact'], ['Esc', 'Close what is open'],
].map(([key, what]) => [el('dt', {}, el('kbd', {}, key)), el('dd', {}, what)])), [['Close', null, 'solid']]);

/* ── News ─────────────────────────────────────────────────────────── */

/* Agents write while the page is open. A view is told when something changed and decides
   itself whether now is a good moment; it is never pulled away from someone typing. */
let pulse = null;
async function listen() {
  if (document.hidden) return;
  try {
    const now = (await api('/api/pulse')).pulse;
    document.body.classList.remove('offline');
    if (pulse !== null && now !== pulse) refresh();
    pulse = now;
  } catch (error) { document.body.classList.toggle('offline', Boolean(error.offline)); }
}
export async function refresh() {
  await loadKinds().catch(() => {});
  current?.refresh?.();
}
setInterval(listen, 6000);
document.addEventListener('visibilitychange', listen);
addEventListener('amnis:changed', async () => { await refresh(); pulse = null; listen(); });

await loadKinds().catch(() => {});
await route();
listen();
