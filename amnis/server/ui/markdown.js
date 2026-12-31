/* Markdown to DOM nodes. Notes and wiki pages can hold anything, so nothing here can become
   markup: text stays text, and only http(s) addresses become links. */

import { el } from './lib.js';

const INLINE = /(\[\[([^\]|#\n]+)(?:[#|]([^\]\n]*))?\]\])|(\*\*([^*]+)\*\*)|(`([^`]+)`)|(!?\[([^\]]*)\]\(([^)\s]+)[^)]*\))|(\*([^*\s][^*]*)\*)|(~~([^~]+)~~)|(\bhttps?:\/\/[^\s<>)\]]+)/g;

function inline(text, onLink) {
  const out = [];
  let last = 0;
  for (const m of text.matchAll(INLINE)) {
    out.push(text.slice(last, m.index));
    last = m.index + m[0].length;
    const outside = (href, label) => el('a', { href, target: '_blank', rel: 'noopener noreferrer' }, label);
    if (m[1]) out.push(el('a', { href: onLink(m[2].trim()), class: 'wikilink' }, m[1].includes('|') ? m[3] : m[2]));
    else if (m[4]) out.push(el('strong', {}, inline(m[5], onLink)));
    else if (m[6]) {
      const href = m[7].startsWith('/') && onLink(m[7], true);   // the path of a note
      out.push(href ? el('a', { href, class: 'wikilink' }, m[7].split('/').at(-1)) : el('code', {}, m[7]));
    }
    else if (m[8]) out.push(/^https?:\/\//i.test(m[10]) ? outside(m[10], m[9] || m[10]) : m[9]);
    else if (m[11]) out.push(el('em', {}, inline(m[12], onLink)));
    else if (m[13]) out.push(el('del', {}, m[14]));
    else out.push(outside(m[15], m[15]));
  }
  out.push(text.slice(last));
  return out;
}

export function markdown(source, onLink) {
  const lines = String(source).split('\n'), out = [];
  const list = /^(\s*)(?:([-*+])|(\d+)[.)])\s+(.*)$/;
  const cells = row => row.trim().replace(/^\||\|$/g, '').split(/(?<!\\)\|/).map(c => c.trim());
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i].trimEnd();
    if (!line.trim()) continue;
    const fence = /^\s*(```+|~~~+)/.exec(line), heading = /^(#{1,6})\s+(.*?)\s*#*$/.exec(line);
    if (i === 0 && line === '---') {
      const end = lines.indexOf('---', 1);
      if (end > 0) { i = end; continue; }
    }
    if (fence) {
      const code = [];
      while (++i < lines.length && !lines[i].trim().startsWith(fence[1])) code.push(lines[i]);
      out.push(el('pre', {}, el('code', {}, code.join('\n'))));
    } else if (heading) {
      const level = Math.min(heading[1].length + 1, 5);
      out.push(el('h' + level, { dir: 'auto' }, inline(heading[2], onLink)));
    } else if (/^\s*([-*_])(\s*\1){2,}$/.test(line)) out.push(el('hr'));
    else if (line.includes('|') && /^\s*\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)*\|?\s*$/.test(lines[i + 1] || '')) {
      const head = cells(line), rows = [];
      for (i += 2; i < lines.length && lines[i].includes('|'); i++) rows.push(cells(lines[i]));
      i--;
      out.push(el('div', { class: 'scroll' }, el('table', {}, el('thead', {}, el('tr', {}, head.map(c => el('th', {}, inline(c, onLink))))),
        el('tbody', {}, rows.map(r => el('tr', {}, r.map(c => el('td', {}, inline(c, onLink)))))))));
    } else if (list.test(line)) {
      const root = el(list.exec(line)[3] ? 'ol' : 'ul'), stack = [[list.exec(line)[1].length, root]];
      for (; i < lines.length; i++) {
        const m = list.exec(lines[i]);
        if (!m) {
          if (/^\s+\S/.test(lines[i]) && stack.at(-1)[1].lastChild) { stack.at(-1)[1].lastChild.append(' ', ...inline(lines[i].trim(), onLink)); continue; }
          break;
        }
        const depth = m[1].length;
        while (stack.length > 1 && depth < stack.at(-1)[0]) stack.pop();
        if (depth > stack.at(-1)[0] + 1 && stack.at(-1)[1].lastChild) {
          const inner = el(m[3] ? 'ol' : 'ul');
          stack.at(-1)[1].lastChild.append(inner);
          stack.push([depth, inner]);
        }
        const task = /^\[([ xX])\]\s+(.*)$/.exec(m[4]);
        stack.at(-1)[1].append(el('li', { dir: 'auto' }, task && el('input', { type: 'checkbox', disabled: true, checked: task[1] !== ' ' }), inline(task ? task[2] : m[4], onLink)));
      }
      i--;
      out.push(root);
    } else if (/^\s*>/.test(line)) {
      const quote = [];
      for (; i < lines.length && /^\s*>/.test(lines[i]); i++) quote.push(lines[i].replace(/^\s*>\s?/, ''));
      i--;
      out.push(el('blockquote', {}, markdown(quote.join('\n'), onLink)));
    } else {
      const text = [line];
      while (lines[i + 1]?.trim() && !/^\s*(#{1,6}\s|```|~~~|>|\|)/.test(lines[i + 1]) && !list.test(lines[i + 1])) text.push(lines[++i].trim());
      out.push(el('p', { dir: 'auto' }, inline(text.join('\n'), onLink)));
    }
  }
  return out;
}
