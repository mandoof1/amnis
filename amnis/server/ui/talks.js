/* Conversations, as they were said. */

import { $, ago, api, blank, button, clock, day, dayName, debounce, dialog, doing, el, endless, fill, highlight, link, plural, said, toast, trouble } from './lib.js';
import { changed } from './home.js';
import { showLeftovers } from './facts.js';
import { markdown } from './markdown.js';

const SPEAKERS = { user: 'You', assistant: 'Agent', tool: 'Tool', system: 'System' };
const href = id => '#/talks?session=' + encodeURIComponent(id);

export async function open(root, first) {
  let params = first, asked = 0, stop = null, session = null;
  const search = el('input', { type: 'search', id: 'talk-search', placeholder: 'Find what was said', 'aria-label': 'Find what was said' });
  const list = el('ul', { class: 'sessions' }), side = el('nav', { class: 'shelf', 'aria-label': 'Conversations' }, search, list), body = el('section', { class: 'talk' });
  fill(root, side, body);

  function sessions() {
    const mine = ++asked, q = search.value.trim();
    stop?.();
    side.querySelectorAll('.more').forEach(n => n.remove());
    if (q) {
      api('/api/episodes', { params: { query: q, limit: 30, max_chars: 200 } }).then(({ episodes }) => {
        if (mine !== asked) return;
        const good = episodes.filter(e => e.relevant !== false), show = good.length ? good : episodes.slice(0, 5);
        fill(list, !good.length && episodes.length ? el('li', { class: 'calm' }, 'Nothing certain. The nearest:') : null,
          show.map(e => el('li', {}, el('a', { href: '#/talks?turn=' + e.id }, el('b', { dir: 'auto' }, highlight(e.content, q)), el('small', {}, `${SPEAKERS[e.role] || e.role}, ${ago(e.timestamp)}`)))));
      }).catch(error => fill(list, trouble(error)));
      return;
    }
    stop = endless(list, async offset => {
      const { sessions: rows } = await api('/api/sessions', { params: { limit: 40, offset } });
      if (mine !== asked) return null;
      if (!offset) fill(list);
      if (!offset && !rows.length) { fill(body, blank('No conversations yet', el('p', {}, 'They appear once an agent logs what is said, with ', el('code', {}, 'amnis_episodic_log'), '.'))); return []; }
      if (!offset && !session && !params.turn) { params.session ||= rows[0].session_id; show(); }
      return rows.map(s => el('li', {}, el('a', { href: href(s.session_id), 'aria-current': s.session_id === session && 'page', data: { id: s.session_id } },
        el('b', { dir: 'auto' }, s.opening || s.session_id), el('small', {}, `${ago(s.last_seen)}, ${plural(s.episodes, 'turn')}`, s.unread ? el('span', { class: 'dot', title: `${plural(s.unread, 'turn')} not read for facts yet` }) : null))));
    });
  }

  async function show() {
    let turn = null;
    try {
      if (params.turn) { turn = await api('/api/episodes/' + encodeURIComponent(params.turn)); session = turn.session_id; } else session = params.session;
      if (!session) return;
      const id = session;
      list.querySelectorAll('a').forEach(a => a.toggleAttribute('aria-current', a.dataset.id === id));
      const [first_, facts] = await Promise.all([api('/api/episodes', { params: { session_id: id, limit: 200, max_chars: 100000, oldest_first: true } }), api('/api/session-facts', { params: { session_id: id } })]);
      if (id !== session) return;
      const turns = first_.episodes, all = el('ol', { class: 'turns' });
      const unread = facts.unread;
      let last = '';
      const draw = rows => rows.map(t => {
        const date = dayName(t.timestamp), heading = date !== last && el('li', { class: 'date' }, date);
        last = date;
        return [heading, el('li', { class: 'turn ' + (t.role === 'user' ? 'you' : 'them') + (t.id === turn?.id ? ' here' : ''), id: 'turn-' + t.id },
          el('div', { class: 'who' }, el('b', {}, SPEAKERS[t.role] || t.role), el('time', { datetime: t.timestamp }, clock(t.timestamp))),
          el('div', { class: 'prose' }, markdown(t.content, (title, isPath) => isPath ? null : '#/search?q=' + encodeURIComponent(title))),
          button('Erase', () => erase(t), 'plain danger'))];
      });
      fill(body, el('header', {}, el('h1', { dir: 'auto' }, id), el('p', {}, turns.length ? `${day(turns[0].timestamp)}, ${plural(first_.total, 'turn')}` : 'Empty',
        unread ? [`, ${unread.toLocaleString()} not read for facts yet. `, doing('Distil into facts', async () => { const r = await api('/api/consolidate', { method: 'POST' }); toast(`${plural(r.facts_created, 'new fact')} from ${plural(r.episodes_read, 'turn')}`); changed(); show(); })] : null)),
      facts.memories.length ? el('section', { class: 'taken' }, el('h2', {}, 'Facts taken from this'), el('ul', {}, facts.memories.map(m => el('li', {}, el('a', { href: '#/facts?open=' + m.id, dir: 'auto', class: m.status !== 'active' && 'gone' }, m.fact))))) : null, all);
      all.append(...draw(turns).flat().filter(Boolean));
      let shown = turns.length;
      if (first_.total > shown) {
        const more = doing('Show later turns', async () => {
          const next = await api('/api/episodes', { params: { session_id: id, limit: 200, offset: shown, max_chars: 100000, oldest_first: true } });
          all.append(...draw(next.episodes).flat().filter(Boolean));
          shown += next.episodes.length;
          if (shown >= next.total || !next.episodes.length) more.remove();
        });
        body.append(more);
        while (turn && !$('.here', all) && more.isConnected && shown < 5000) { more.click(); await new Promise(r => setTimeout(r, 150)); while (more.disabled) await new Promise(r => setTimeout(r, 50)); }
      }
      if (turn) $('.here', all)?.scrollIntoView({ block: 'center' });
    } catch (error) { fill(body, error.status === 404 ? blank('This turn is gone', el('p', {}, 'It was erased or has expired.')) : trouble(error, show)); }
  }

  async function erase(t) {
    if (!await dialog('Erase this turn?', el('p', {}, 'What was said goes for good. Facts taken from it stay; they are listed afterwards.'), [['Keep', null], ['Erase for good', true, 'danger']])) return;
    try {
      const report = await api('/api/episodes/' + encodeURIComponent(t.id), { method: 'DELETE' });
      toast('Erased');
      params = { session };
      changed();
      show();
      showLeftovers(report);
    } catch (error) { toast(error.message); }
  }

  search.addEventListener('input', debounce(sessions));
  if (params.session || params.turn) show();
  sessions();
  return {
    update(next) { params = next; root.classList.add('reading'); scrollTo(0, 0); show(); },
    refresh() { if (!search.value.trim()) sessions(); },
    stop: () => stop?.(),
  };
}
