/* Shared pieces: DOM building, requests, dates, colours, dialogs.

   Everything the server sends reaches the page as text nodes. Facts, notes, and
   conversations can come from anywhere, so none of it is ever parsed as markup. */

const SVG_NS = 'http://www.w3.org/2000/svg';
const SVG_TAGS = new Set('svg g path circle line text tspan rect defs linearGradient stop'.split(' '));

export function el(tag, props, ...children) {
  const node = SVG_TAGS.has(tag) ? document.createElementNS(SVG_NS, tag) : document.createElement(tag);
  for (const [key, value] of Object.entries(props || {})) {
    if (value === null || value === undefined || value === false) continue;
    if (key === 'style') for (const [name, v] of Object.entries(value)) node.style.setProperty(name, v);
    else if (key === 'data') Object.assign(node.dataset, value);
    else if (key.startsWith('on')) node.addEventListener(key.slice(2), value);
    else if (key === 'value') node.value = value;
    else node.setAttribute(key, value === true ? '' : value);
  }
  node.append(...clean(children));
  return node;
}

const clean = children => children.flat(5).filter(c => c !== null && c !== undefined && c !== false && c !== '');

export const fill = (node, ...children) => { node.replaceChildren(...clean(children)); return node; };
export const $ = (selector, root = document) => root.querySelector(selector);
export const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];

/* Icons are drawn here, one stroke weight, so nothing depends on which symbols a font has. */
const ICONS = {
  close: 'M5 5l10 10M15 5L5 15',
  check: 'M4 10.500l4 4L16 6',
  back: 'M12 4l-6 6 6 6',
  copy: 'M7 7h9v9H7zM4 13V4h9',
  tag: 'M3 10V4h6l8 8-6 6z',
  warn: 'M10 3l8 14H2zM10 8v4M10 14.300v.2',
};
export const icon = name => el('svg', { viewBox: '0 0 20 20', class: 'icon', 'aria-hidden': 'true' },
  el('path', { d: ICONS[name] }));

export const button = (label, onclick, kind = '') =>
  el('button', { type: 'button', class: 'btn ' + kind, onclick }, label);
export const link = (label, href, kind = '') => el('a', { href, class: kind }, label);

/* A button that shows it is working and cannot be pressed twice. */
export function doing(label, work, kind = '') {
  const node = button(label, async () => {
    if (node.disabled) return;
    node.disabled = true;
    node.classList.add('busy');
    try { await work(node); } catch (error) { fail(error); } finally {
      node.disabled = false;
      node.classList.remove('busy');
    }
  }, kind);
  return node;
}

/* ── Requests ─────────────────────────────────────────────────────── */

const TOKEN = 'amnis.token';
export const remembered = key => { try { return localStorage.getItem(key); } catch { return null; } };
export const remember = (key, value) => {
  try { value ? localStorage.setItem(key, value) : localStorage.removeItem(key); } catch { /* storage is off */ }
};

export async function api(path, { method = 'GET', body, params, raw } = {}) {
  const query = params && new URLSearchParams(Object.entries(params).filter(([, v]) => v !== '' && v !== null && v !== undefined && v !== false));
  const headers = {};
  const token = remembered(TOKEN);
  if (token) headers['X-Amnis-Token'] = encodeURI(token) === token ? token : '';
  if (body !== undefined) headers['Content-Type'] = 'application/json';
  let response;
  try {
    response = await fetch(path + (query && String(query) ? '?' + query : ''), {
      method, headers, body: body === undefined ? undefined : JSON.stringify(body),
    });
  } catch {
    throw Object.assign(new Error('Amnis does not answer. Is it still running?'), { offline: true });
  }
  if (response.ok) return raw ? response : response.json();
  let detail = (await response.json().catch(() => null))?.detail ?? response.statusText;
  if (Array.isArray(detail)) detail = detail.map(d => (d.loc ? d.loc.at(-1) + ': ' : '') + d.msg).join('; ');
  if (response.status === 401) askForToken();
  throw Object.assign(new Error(response.status === 401 ? 'This server needs its token.' : String(detail)), { status: response.status });
}

let asking = false;
export async function askForToken() {
  if (asking) return;
  asking = true;
  const field = el('input', { id: 'token', type: 'password', autocomplete: 'off', 'aria-label': 'Token' });
  const given = await dialog('This server needs its token', [
    el('p', {}, 'It is the value of AMNIS_API_TOKEN where the server runs. This browser remembers it.'), field,
  ], [['Cancel', null], ['Use this token', () => field.value.trim(), 'solid']]);
  asking = false;
  if (given !== null) { remember(TOKEN, given); location.reload(); }
}

export async function download(path, name) {
  // Through fetch, because a plain link could not carry the token.
  const url = URL.createObjectURL(await (await api(path, { raw: true })).blob());
  el('a', { href: url, download: name }).click();
  setTimeout(() => URL.revokeObjectURL(url), 10000);
}

/* ── Messages ─────────────────────────────────────────────────────── */

export function toast(message, action, run) {
  const node = el('div', { class: 'toast' }, el('span', {}, message));
  const close = () => node.remove();
  if (action) node.append(button(action, () => { close(); run(); }, 'plain'));
  $('#toasts').append(node);
  setTimeout(close, action ? 9000 : 4000);
}

export function fail(error) {
  const node = el('div', { class: 'toast bad' }, icon('warn'), el('span', {}, error.message || String(error)));
  $('#toasts').append(node);
  setTimeout(() => node.remove(), 9000);
}

/* Resolves to what the pressed button returns, or null when dismissed. */
export function dialog(title, content, actions) {
  return new Promise(resolve => {
    const node = el('dialog', { 'aria-label': title });
    const done = value => { node.close(); node.remove(); resolve(value); };
    const press = value => done(typeof value === 'function' ? value() : value);
    const form = el('form', { onsubmit: e => { e.preventDefault(); press(actions.at(-1)[1]); } },
      el('h2', {}, title), el('div', { class: 'dialog-body' }, content),
      el('div', { class: 'row end' }, actions.map(([label, value, kind], i) => i === actions.length - 1
        ? el('button', { class: 'btn ' + (kind || '') }, label)
        : button(label, () => press(value), kind || ''))));
    node.addEventListener('cancel', e => { e.preventDefault(); done(null); });
    node.addEventListener('pointerdown', e => { if (e.target === node) done(null); });
    node.append(form);
    document.body.append(node);
    node.showModal();
  });
}

export const blank = (title, ...detail) => el('div', { class: 'blank' }, el('h2', {}, title), el('div', {}, detail));
export const trouble = (error, retry) => blank('This did not load', el('p', {}, error.message), retry && button('Try again', retry));

/* ── Words ────────────────────────────────────────────────────────── */

export const plural = (n, one, many = one + 's') => n.toLocaleString() + ' ' + (n === 1 ? one : many);
export const capital = text => text.charAt(0).toUpperCase() + text.slice(1);
/* Someone else's text: its own direction, whatever the page is in. */
export const said = (tag, text, cls) => el(tag, { dir: 'auto', class: cls }, text);

const thisYear = date => date.getFullYear() === new Date().getFullYear();
export const day = (value, long = true, timeZone = undefined) => {
  const date = new Date(value);
  return date.toLocaleDateString(undefined, { timeZone, day: 'numeric', month: long ? 'long' : 'short', year: thisYear(date) && !long ? undefined : 'numeric' });
};
/* The first or last day of a fact is a day in the calendar, kept in UTC. East of Greenwich the
   end of the 9th is already the 10th. */
export const date = (value, long = true) => day(value, long, 'UTC');
export const clock = value => new Date(value).toLocaleTimeString(undefined, { hour: '2-digit', minute: '2-digit' });
export const dayKey = value => { const d = new Date(value); return [d.getFullYear(), d.getMonth() + 1, d.getDate()].map(n => String(n).padStart(2, '0')).join('-'); };

export function dayName(value) {
  const then = new Date(value), today = new Date();
  const days = Math.round((new Date(today.toDateString()) - new Date(then.toDateString())) / 864e5);
  if (days === 0) return 'Today';
  if (days === 1) return 'Yesterday';
  if (days > 1 && days < 7) return then.toLocaleDateString(undefined, { weekday: 'long' });
  return day(value);
}

export function ago(value) {
  const seconds = (Date.now() - new Date(value)) / 1000;
  const format = new Intl.RelativeTimeFormat(undefined, { numeric: 'auto' });
  for (const [unit, size] of [['year', 31556952], ['month', 2629746], ['week', 604800], ['day', 86400], ['hour', 3600], ['minute', 60]]) {
    if (Math.abs(seconds) >= size) return format.format(-Math.round(seconds / size), unit);
  }
  return 'just now';
}

/* ── Categories ───────────────────────────────────────────────────── */

/* Six colours that stay apart for colour-blind eyes. The built-in kinds own one each. Kinds
   people invent take what is free, in the order in which they first appeared, so that a
   colour never moves because a count changed. The rest are grey, and always named. */
const OWN = { fact: 1, preference: 2, procedure: 3, event: 4, concept: 5, theme: 6 };
let slots = { ...OWN };
export let kinds = [];

export async function loadKinds() {
  const { used, suggested, by_age: byAge } = await api('/api/categories');
  const free = [6, 5, 3, 4, 2, 1].filter(n => !byAge.some(name => OWN[name] === n));
  slots = { ...OWN };
  for (const name of byAge) if (!slots[name] && free.length) slots[name] = free.shift();
  kinds = [...Object.keys(used), ...suggested];
  return used;
}
export const slot = name => slots[name] || 0;
export const colour = name => `var(--c${slot(name)})`;
export const kind = name => el('span', { class: 'kind' }, el('i', { style: { background: colour(name) } }), capital(name || 'general'));

/* Markdown without its marks, for a line or two of preview. */
export const plain = text => text
  .replace(/^\s*(#{1,6}|>|[-*+]|\d+[.)])\s+/gm, '')
  .replace(/\[\[([^\]|]+)(\|[^\]]*)?\]\]/g, '$1')
  .replace(/[*`]+/g, '')
  .replace(/\n{2,}/g, '\n').trim();

/* Search words inside a text, as <mark> elements. */
export function highlight(text, query) {
  const words = [...new Set(query.toLowerCase().match(/[\p{L}\p{N}_]{3,}/gu) || [])];
  if (!words.length) return [text];
  const pattern = new RegExp('(' + words.map(w => w.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')).join('|') + ')', 'ig');
  return text.split(pattern).map((part, i) => i % 2 ? el('mark', {}, part) : part);
}

export function debounce(work, wait = 220) {
  let timer;
  return (...args) => { clearTimeout(timer); timer = setTimeout(() => work(...args), wait); };
}

/* Loads page after page into a list as its end comes into view. */
export function endless(list, load) {
  let from = 0, busy = false, over = false;
  const end = el('div', { class: 'more' });
  const watch = new IntersectionObserver(entries => { if (entries.some(e => e.isIntersecting)) next(); }, { rootMargin: '600px' });
  async function next() {
    if (busy || over) return;
    busy = true;
    try {
      const nodes = await load(from);
      if (!nodes) { over = true; watch.disconnect(); return; }
      from += nodes.length;
      list.append(...nodes);
      busy = false;
      if (!nodes.length) { over = true; watch.disconnect(); end.remove(); }
      else { watch.unobserve(end); watch.observe(end); }
    } catch (error) { over = true; watch.disconnect(); fill(end, trouble(error)); }
  }
  list.after(end);
  next();   // the first page never waits for the end to come into view
  return () => { over = true; watch.disconnect(); };
}
