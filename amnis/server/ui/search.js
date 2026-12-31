/* One search over everything, and the same question the way an agent gets it answered. */

import { api, ago, blank, colour, debounce, el, fill, highlight, link, plain, plural, said, trouble } from './lib.js';
import { factRow } from './facts.js';

export async function open(root, first) {
  let params = first, asked = 0;
  const head = el('div', { class: 'search-head' }), body = el('div', { class: 'search-body' });
  fill(root, head, body);
  const set = changes => { location.replace('#/search?' + new URLSearchParams({ ...params, ...changes })); };

  async function run() {
    const mine = ++asked, q = (params.q || '').trim(), agent = params.as === 'agent';
    const tab = (label, as) => el('button', { type: 'button', role: 'tab', 'aria-selected': String(agent === (as === 'agent')), onclick: () => set({ as }) }, label);
    fill(head, el('h1', { dir: 'auto' }, q || 'What an agent is told first'), el('div', { class: 'tabs', role: 'tablist' }, tab('Everything', ''), tab('What an agent gets', 'agent')));
    if (agent || !q) return asAgent(q, mine);
    body.classList.add('waiting');
    const how = params.how || 'hybrid';
    try {
      const [facts, docs, wiki, talks] = await Promise.all([
        api('/api/memories', { params: { query: q, limit: 12, state: 'all' } }),
        api('/api/search', { params: { query: q, limit: 10, mode: how } }),
        api('/api/wiki-search', { params: { query: q, limit: 5 } }),
        api('/api/episodes', { params: { query: q, limit: 8 } }),
      ]);
      if (mine !== asked) return;
      body.classList.remove('waiting');
      const sorted = (items, row) => {
        const good = items.filter(i => i.relevant !== false), weak = items.filter(i => i.relevant === false);
        return [good.map(row), weak.length ? el('details', { open: !good.length && weak.length < 4 }, el('summary', {}, good.length ? `${weak.length} weaker` : `Nothing certain, ${weak.length} remote`), weak.map(row)) : null];
      };
      const part = (title, items, row, extra) => el('section', { class: 'hits' }, el('h2', {}, title, extra), items.length ? el('ul', {}, sorted(items, row)) : el('p', { class: 'calm' }, 'Nothing'));
      const modes = el('select', { id: 'how', 'aria-label': 'How notes are searched', onchange: e => set({ how: e.target.value }) },
        [['hybrid', 'by meaning and words'], ['semantic', 'by meaning'], ['keyword', 'by words']].map(([value, label]) => el('option', { value, selected: value === how }, label)));
      const passage = (href, place, text) => el('li', {}, el('a', { href, class: 'place', dir: 'auto' }, place), el('p', { dir: 'auto' }, highlight(plain(text), q)));
      fill(body, el('div', { class: 'two' },
        el('div', {}, el('section', { class: 'hits' }, el('h2', {}, 'Facts'), facts.memories.length ? el('ul', { class: 'facts' }, sorted(facts.memories, m => factRow(m, { query: q }))) : el('p', { class: 'calm' }, 'Nothing')),
          part('Conversations', talks.episodes, t => passage('#/talks?turn=' + t.id, `${{ user: 'You', assistant: 'Agent' }[t.role] || t.role}, ${ago(t.timestamp)}`, t.content))),
        el('div', {}, part('Notes', docs.results, r => passage('#/library?' + new URLSearchParams({ doc: r.source, at: r.chunk }), r.source.split('/').at(-1).replace(/\.\w+$/, '') + (r.heading ? ', ' + r.heading.split(' > ').at(-1) : ''), r.content.slice(0, 420)), modes),
          part('Wiki', wiki.pages, p => passage('#/library?page=' + encodeURIComponent(p.id), p.title, p.content.replace(/^#.*\n+>.*\n/, '').slice(0, 400))))));
    } catch (error) { if (mine === asked) { body.classList.remove('waiting'); fill(body, trouble(error, run)); } }
  }

  async function asAgent(q, mine) {
    const budget = Number(params.budget) || 1500, out = el('output', { for: 'budget' });
    const show = debounce(async tokens => {
      const got = await api('/api/context', { params: { query: q, max_tokens: tokens } });
      if (mine !== asked) return;
      fill(out, `${got.tokens.toLocaleString()} of ${tokens.toLocaleString()} tokens used`, got.omitted ? `, ${got.omitted} left out` : '');
      const href = s => s.memory ? '#/facts?open=' + s.memory : s.document ? '#/library?' + new URLSearchParams({ doc: s.document, at: s.chunk }) : '#/talks?turn=' + s.episode;
      fill(block, got.context ? said('pre', got.context) : blank('An empty answer', el('p', {}, 'Nothing Amnis knows is about this, and it says so rather than guess.')));
      fill(sources, got.sources.length ? [el('h2', {}, 'Taken from'), el('ol', {}, got.sources.map((s, i) => el('li', {}, link(s.memory ? 'Fact ' + s.memory.slice(0, 8) : s.document ? s.document.split('/').at(-1) + ', passage ' + (s.chunk + 1) : 'Conversation ' + s.episode.slice(0, 8), href(s)))))] : null);
    }, 120);
    const block = el('div', { class: 'context' }), sources = el('aside', {});
    const range = el('input', { type: 'range', id: 'budget', min: 200, max: 8000, step: 100, value: budget });
    range.addEventListener('input', () => { params.budget = range.value; show(Number(range.value)); });
    fill(body, el('p', { class: 'lead' }, q ? ['This is the exact text ', el('code', {}, 'amnis_context'), ' returns for these words. Looking does not count as use.'] : 'Without a topic, an agent gets this profile at the start of a session.'),
      el('div', { class: 'field budget' }, el('label', { for: 'budget' }, 'Budget'), range, out), el('div', { class: 'two wide' }, block, sources));
    show(budget);
  }
  run();
  return { update(next) { params = next; run(); }, refresh: run };
}
