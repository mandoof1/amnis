/* Library: the wiki Amnis compiles and the notes it was given, in one reader. */

import { $, $$, ago, api, blank, button, day, debounce, dialog, doing, el, fail, fill, link, plural, toast, trouble } from './lib.js';
import { changed } from './home.js';
import { markdown } from './markdown.js';

const pageHref = id => '#/library?page=' + encodeURIComponent(id);
const docHref = (path, at) => '#/library?' + new URLSearchParams({ doc: path, ...(at !== undefined && { at }) });
const fileName = path => path.split('/').at(-1).replace(/\.\w+$/, '');

export async function open(root, first) {
  let params = first, pages = [], sources = [], stale = new Map(), roots = [], asked = 0;
  const side = el('nav', { class: 'shelf', 'aria-label': 'Pages and notes' }), reader = el('article', { class: 'reader' }), aside = el('aside', { class: 'about' });
  fill(root, side, reader, aside);
  const filter = el('input', { type: 'search', id: 'shelf-filter', placeholder: 'Find a page or note', 'aria-label': 'Find a page or note' });
  filter.addEventListener('input', () => shelf());
  const tree = el('div', { class: 'tree' });

  async function load() {
    const [wiki, docs, lint, status] = await Promise.all([api('/api/wiki'), api('/api/sources', { params: { limit: 1000 } }), api('/api/wiki-lint'), api('/api/status')]);
    pages = wiki.pages;
    sources = docs.sources;
    roots = [...status.config.notes_dirs, status.config.wiki_dir];
    stale = new Map();
    for (const issue of lint.issues) stale.set(issue.page, [...(stale.get(issue.page) || []), issue.detail]);
    fill(side, filter, tree, el('div', { class: 'shelf-foot' },
      doing('Rebuild the wiki', async () => { const r = await api('/api/compile-wiki', { method: 'POST', body: {} }); toast(r.changed ? `${plural(r.changed, 'page')} rebuilt` : 'Every page was up to date'); changed(); }),
      doing('Index the notes', async () => { const r = await api('/api/index-notes', { method: 'POST' }); toast(`${plural(r.files_indexed, 'file')} read again${r.removed ? `, ${r.removed} gone` : ''}`); changed(); }),
      button('Index one file', oneFile)));
    shelf();
  }

  async function oneFile() {
    const field = el('input', { id: 'file-path', placeholder: roots[0] + '/…', 'aria-label': 'Path of the file' });
    const path = await dialog('Index one file', [el('p', {}, 'The path of a file on the machine Amnis runs on, inside a notes folder.'), field], [['Cancel', null], ['Index it', () => field.value.trim(), 'solid']]);
    if (!path) return;
    try { const r = await api('/api/index-file', { method: 'POST', body: { path } }); toast(r.reason ? `Not indexed: ${r.reason}` : 'Indexed'); location.hash = docHref(r.file); changed(); } catch (error) { fail(error); }
  }

  function shelf() {
    const q = filter.value.trim().toLowerCase(), hit = text => text.toLowerCase().includes(q);
    const item = (href, name, here, note) => el('li', {}, el('a', { href, dir: 'auto', 'aria-current': here && 'page' }, name, note && el('span', { class: 'dot', title: note })));
    const found = pages.filter(p => hit(p.title)), folders = new Map();
    for (const doc of sources.filter(d => hit(d.path))) {
      const base = roots.find(r => doc.path.startsWith(r + '/')), inside = base ? doc.path.slice(base.length + 1) : doc.path;
      const folder = inside.includes('/') ? inside.slice(0, inside.lastIndexOf('/')) : '';
      folders.set(folder, [...(folders.get(folder) || []), doc]);
    }
    fill(tree, el('section', {}, el('h2', {}, 'Wiki', el('span', { class: 'num' }, found.length)), el('ul', {}, found.map(p => item(pageHref(p.id), p.title, p.id === params.page, stale.get(p.title)?.join('; '))))),
      el('section', {}, el('h2', {}, 'Notes', el('span', { class: 'num' }, [...folders.values()].flat().length)),
        [...folders].sort(([a], [b]) => a.localeCompare(b)).map(([folder, docs]) => [folder && el('h3', {}, folder), el('ul', {}, docs.map(d => item(docHref(d.path), fileName(d.path), d.path === params.doc)))])));
  }

  const resolve = (title, isPath) => {
    if (isPath) return sources.some(d => d.path === title) ? docHref(title) : null;
    const wanted = title.split('/').at(-1).toLowerCase();
    const doc = params.doc && sources.find(d => fileName(d.path).toLowerCase() === wanted), page = pages.find(p => p.title.toLowerCase() === wanted);
    const other = sources.find(d => fileName(d.path).toLowerCase() === wanted);
    return doc ? docHref(doc.path) : page ? pageHref(page.id) : other ? docHref(other.path) : '#/search?q=' + encodeURIComponent(title);
  };
  const facts = (title, ...rows) => rows.flat(3).filter(Boolean).length ? el('section', {}, el('h2', {}, title), el('ul', {}, rows)) : null;
  const outline = () => {
    const heads = $$('.prose > h3, .prose > h4, .passage > h3, .passage > h4', reader);
    return heads.length < 2 ? null : facts('On this page', heads.map(h => el('li', { class: h.tagName === 'H4' && 'deeper' }, button(h.textContent, () => h.scrollIntoView({ behavior: 'smooth', block: 'start' }), 'plain'))));
  };

  async function show() {
    const mine = ++asked;
    if (!params.page && !params.doc) {
      const start = pages[0] ? pageHref(pages[0].id) : sources[0] && docHref(sources[0].path);
      if (start) { location.replace(start); return; }
      fill(reader, blank('Nothing to read yet', el('p', {}, 'Put Markdown or text files into this folder and index them. The wiki grows out of notes and facts.'), el('code', { class: 'path' }, roots[0])));
      fill(aside);
      return;
    }
    try { await (params.page ? showPage(mine) : showDoc(mine)); } catch (error) {
      if (mine === asked) { fill(reader, error.status === 404 ? blank('This is no longer here', link('To the library', '#/library', 'btn')) : trouble(error, show)); fill(aside); }
    }
  }

  async function showPage(mine) {
    const page = await api('/api/wiki/' + encodeURIComponent(params.page));
    if (mine !== asked) return;
    const problems = stale.get(page.title);
    const text = page.content.replace(/^\s*#\s+.*\n+(>.*\n)?/, '');
    fill(reader, el('header', {}, el('h1', { dir: 'auto' }, page.title), el('p', {}, `Compiled ${ago(page.last_compiled)}, version ${page.version}`)),
      problems && el('p', { class: 'note' }, problems.join('. ') + '. ', doing('Rebuild this page', async () => { await api('/api/compile-wiki', { method: 'POST', body: { topics: [page.title], force: true } }); changed(); })),
      el('div', { class: 'prose' }, markdown(text, resolve)));
    const related = page.related.map(t => pages.find(p => p.title.toLowerCase() === t.toLowerCase())).filter(Boolean);
    fill(aside, outline(),
      facts('Built from', page.sources.map(s => el('li', {}, link(fileName(s), docHref(s))))),
      facts('Related', related.map(p => el('li', {}, link(p.title, pageHref(p.id))))),
      doing('Delete this page', async () => {
        if (!await dialog(`Delete the page “${page.title}”?`, el('p', {}, 'The notes and facts it was built from stay. Rebuilding the wiki can create it again.'), [['Keep', null], ['Delete the page', true, 'danger']])) return;
        await api('/api/wiki/' + encodeURIComponent(page.id), { method: 'DELETE' });
        toast('Page deleted');
        location.hash = '#/library';
        changed();
      }, 'plain danger'));
  }

  async function showDoc(mine) {
    const doc = await api('/api/document/text', { params: { source: params.doc } });
    if (mine !== asked) return;
    const title = doc.title || fileName(doc.source);
    const body = doc.passages.map((p, i) => el('div', { class: 'passage', data: { chunk: p.chunk } },
      markdown(i ? p.content : p.content.replace(/^\s*#\s+(.*)\n?/, (all, name) => name.trim() === title ? '' : all), resolve)));
    fill(reader, el('header', {}, el('h1', { dir: 'auto' }, title), el('p', {}, `Indexed ${ago(doc.last_indexed)}, ${plural(doc.passages.length, 'passage')}`)), el('div', { class: 'prose' }, body));
    const used = pages.filter(p => p.sources.includes(doc.source));
    fill(aside, outline(), facts('Used in the wiki', used.map(p => el('li', {}, link(p.title, pageHref(p.id))))), el('section', {}, el('h2', {}, 'File'), el('code', { class: 'path' }, doc.source)));
    const here = params.at !== undefined && $(`[data-chunk="${CSS.escape(params.at)}"]`, reader);
    if (here) { here.classList.add('here'); here.scrollIntoView({ block: 'center' }); }
  }

  await load();
  await show();
  return {
    update(next) { params = next; shelf(); if (params.at === undefined) scrollTo(0, 0); root.classList.add('reading'); show(); },
    async refresh() { await load().catch(() => {}); },
  };
}
