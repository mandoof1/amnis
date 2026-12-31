/* Upkeep: health, look-alikes, clean-up, the wiki, connecting agents, taking data out. */

import { $, api, askForToken, blank, button, capital, dialog, doing, download, el, fail, fill, icon, link, plural, remembered, said, toast, trouble } from './lib.js';
import { changed, clientConfig, copyBlock } from './home.js';
import { theme } from './app.js';

const path = id => '/api/memories/' + encodeURIComponent(id);

export async function open(root, params) {
  const parts = { health: 'Health', alike: 'Look-alikes', tidy: 'Clean-up', wiki: 'Wiki', connect: 'Connect an agent', data: 'Your data', here: 'This page' };
  const sections = Object.fromEntries(Object.entries(parts).map(([id, name]) => [id, el('section', { id: 'up-' + id }, el('h2', {}, name), el('div', { class: 'part' }))]));
  const jump = id => sections[id]?.scrollIntoView({ behavior: 'smooth', block: 'start' });
  fill(root, el('nav', { class: 'jump', 'aria-label': 'On this page' }, el('h1', {}, 'Upkeep'), Object.entries(parts).map(([id, name]) => button(name, () => jump(id), 'plain'))), el('div', { class: 'parts' }, Object.values(sections)));
  const into = (id, ...nodes) => fill($('.part', sections[id]), nodes);
  const guard = (id, work) => work().catch(error => into(id, trouble(error, () => guard(id, work))));
  let status = await api('/api/status');

  /* Health */
  const health = async () => {
    const { memory = {}, rag = {}, wiki = {}, episodic = {}, errors = {}, config } = status, e = rag.embedding || {};
    const row = (name, state, detail, layer) => el('tr', {}, el('th', { scope: 'row' }, name), el('td', { class: errors[layer] ? 'bad' : 'good' }, icon(errors[layer] ? 'warn' : 'check'), errors[layer] ? 'Trouble' : state), el('td', {}, errors[layer] || detail));
    const report = el('div');
    const check = fix => async () => {
      const r = await api('/api/doctor' + (fix ? '?fix=true' : ''), { method: 'POST' });
      fill(report, r.fixed.length ? [el('h3', {}, 'Repaired'), el('ul', {}, r.fixed.map(f => el('li', {}, f)))] : null,
        r.problems.length ? [el('h3', {}, 'Found'), el('ul', {}, r.problems.map(p => el('li', {}, el('b', {}, capital(p.check) + ': '), p.detail, p.hint && el('small', {}, p.hint))))] : el('p', { class: 'calm' }, 'Every index agrees with the data.'),
        (r.notes || []).map(n => el('p', {}, n)), r.problems.length > 0 && !fix ? doing('Repair what can be rebuilt', check(true)) : null);
      if (fix) changed();
    };
    into('health', el('div', { class: 'scroll' }, el('table', {}, el('tbody', {},
      row('Facts', 'Fine', `${plural(memory.total_memories ?? 0, 'current fact')}, ${memory.superseded ?? 0} replaced, ${memory.archived ?? 0} archived`, 'memory'),
      row('Conversations', 'Fine', `${plural(episodic.total_episodes ?? 0, 'turn')} in ${plural(episodic.unique_sessions ?? 0, 'conversation')}, ${episodic.unconsolidated ?? 0} not read yet`, 'episodic'),
      row('Notes', 'Fine', `${plural(rag.unique_sources ?? 0, 'file')} in ${plural(rag.total_chunks ?? 0, 'passage')}`, 'rag'),
      row('Wiki', 'Fine', `${plural(wiki.total_pages ?? 0, 'page')} from ${plural(wiki.total_sources ?? 0, 'note')}`, 'wiki'),
      row('Search by meaning', e.model ? 'On' : 'Off', e.model ? `${e.model}${e.pending ? `, ${e.pending} texts to go` : ''}` : 'Only words are matched', 'embedding'),
      row('Language model', config.llm ? 'On' : 'Not used', config.llm || 'Facts are distilled with built-in rules', 'llm')))),
    (status.notes || []).map(n => el('p', { class: 'note' }, n)), (config.ignored_env_vars || []).map(n => el('p', { class: 'note' }, `${n} is set, but there is no such setting.`)),
    el('div', { class: 'row' }, doing('Check every index', check(false))), report);
  };

  /* Pairs */
  const alike = async () => {
    const { pairs } = await api('/api/duplicates', { params: { limit: 30 } });
    if (!pairs.length) return into('alike', el('p', { class: 'calm' }, 'No two facts look alike.'));
    const settle = (card, tell, work) => doing(tell, async () => { await work(); card.remove(); toast('Settled'); changed(); if (!$('.pair', sections.alike)) alike(); });
    into('alike', el('p', {}, 'Close in meaning, though not always the same. Amnis never merges these by itself.'), pairs.map(({ ids: [a, b], facts: [x, y] }) => {
      const card = el('div', { class: 'pair' });
      const half = (id, text, other) => el('div', {}, el('p', {}, el('a', { href: '#/facts?open=' + id, dir: 'auto' }, text)), settle(card, 'Keep only this', () => api(path(other) + '/archive', { method: 'POST', body: { same_as: id } })));
      fill(card, half(a, x, b), half(b, y, a), settle(card, 'Both are worth keeping', () => api('/api/duplicates/keep-both', { method: 'POST', body: { ids: [a, b] } })));
      return card;
    }));
  };

  /* Clean-up */
  const tidy = async () => {
    const r = await api('/api/prune', { method: 'POST', body: { dry_run: true } });
    const n = r.expired + r.stale + r.duplicates;
    const facts = (title, items) => items?.length ? el('details', { open: items.length < 6 }, el('summary', {}, title), el('ul', {}, items)) : null;
    into('tidy', el('p', {}, 'Archives facts that have expired, that repeat another word for word, or that are unimportant and were never used. Nothing is erased; archived facts can be brought back.'),
      n ? el('p', {}, el('b', {}, `${plural(n, 'fact')} would be archived now.`)) : el('p', { class: 'calm' }, 'Nothing to clean up.'),
      facts(plural(r.expired, 'expired fact'), r.expired ? [el('li', {}, 'Past their last day')] : []),
      facts(plural(r.duplicates, 'repeated fact'), (r.duplicate_details || []).map(d => said('li', d.kept))),
      facts(plural(r.stale, 'unused fact'), (r.stale_details || []).map(d => said('li', d.fact))),
      n ? el('div', { class: 'row' }, doing(`Archive ${plural(n, 'fact')}`, async () => { const done = await api('/api/prune', { method: 'POST', body: { dry_run: false } }); toast(`${plural(done.total_archived, 'fact')} archived`); changed(); await tidy(); })) : null);
  };

  /* Wiki */
  const wiki = async () => {
    const r = await api('/api/wiki-lint');
    into('wiki', r.issues.length ? el('ul', { class: 'issues' }, r.issues.map(i => el('li', {}, link(i.page, '#/library?page=' + encodeURIComponent(i.page)), el('small', {}, i.detail)))) : el('p', { class: 'calm' }, r.pages_checked ? `${plural(r.pages_checked, 'page')}, all up to date.` : 'No pages yet.'),
      el('div', { class: 'row' }, doing('Rebuild what is out of date', async () => { await api('/api/compile-wiki', { method: 'POST', body: {} }); toast('The wiki is up to date'); changed(); await wiki(); }),
        doing('Index pages written by hand', async () => { const d = await api('/api/index-wiki', { method: 'POST' }); toast(`${plural(d.files_indexed, 'file')} read`); })));
  };

  const connect = () => into('connect', el('p', {}, 'Add this to the settings of an MCP client, such as Claude, Hermes, or an editor.'), copyBlock(clientConfig(status)),
    el('p', {}, 'For clients that connect over HTTP, run this and use the address it prints.'), copyBlock(`${status.config.command} server --http`));

  const data = () => into('data', el('dl', {}, el('dt', {}, 'Everything'), el('dd', {}, el('code', {}, status.config.database)), el('dt', {}, 'Notes'), el('dd', {}, status.config.notes_dirs.map(d => el('code', {}, d))), el('dt', {}, 'Wiki'), el('dd', {}, el('code', {}, status.config.wiki_dir))),
    el('div', { class: 'row' }, doing('Export facts and conversations', () => download('/api/export', 'amnis-export.jsonl')), doing('Export the map', () => download('/api/graph.graphml', 'amnis.graphml'))),
    el('p', {}, 'For a full copy with the edit history, run ', el('code', {}, 'amnis backup'), '.'));

  const here = () => {
    const now = remembered('amnis.theme') || '';
    into('here', el('div', { class: 'choices', role: 'group', 'aria-label': 'Theme' }, [['', 'Like the system'], ['light', 'Light'], ['dark', 'Dark']].map(([value, label]) => el('button', { type: 'button', 'aria-pressed': String(now === value), onclick: () => { theme(value); here(); } }, label))),
      status.config.auth_required ? el('div', { class: 'row' }, button('Change the token', () => askForToken())) : null, el('p', {}, `Amnis ${status.version}. Nothing on this page comes from or goes to the internet.`));
  };

  const all = () => Promise.all([guard('health', health), guard('alike', alike), guard('tidy', tidy), guard('wiki', wiki)]);
  connect(); data(); here();
  all().then(() => { if (params.at) sections[params.at]?.scrollIntoView({ block: 'start' }); });
  return {
    update: next => { if (next.at) jump(next.at); },
    async refresh() { try { status = await api('/api/status'); guard('health', health); } catch { /* the next check tells */ } },
  };
}
