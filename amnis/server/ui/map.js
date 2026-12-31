/* The map: what hangs together lies together. Facts, pages, and notes that are linked pull
   each other into land; land that touches forms an island, ringed by depth lines.

   The layout is a force simulation with a Barnes-Hut tree. It runs until it settles and then
   stops: a map nobody touches costs nothing. */

import { $, api, blank, button, capital, el, fill, kind, link, loadKinds, plural, remember, remembered, said, slot, trouble, debounce } from './lib.js';

const RELATIONS = { tag: 'same tag', topic: 'on this page', similar: 'close in meaning', source: 'built from it', related: 'related page', link: 'linked' };
const REST = { tag: 46, topic: 58, similar: 40, source: 80, related: 170, link: 90 };
const PULL = { tag: 1, topic: 1, similar: 1.2, source: 0.5, related: 0.12, link: 0.4 };
const GROUPS = { memory: 'Facts', wiki: 'Wiki pages', document: 'Notes' };

/* ── Layout ───────────────────────────────────────────────────────── */

function tree(nodes) {
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (const n of nodes) { x0 = Math.min(x0, n.x); y0 = Math.min(y0, n.y); x1 = Math.max(x1, n.x); y1 = Math.max(y1, n.y); }
  const cell = (x, y, size) => ({ x, y, size, mass: 0, cx: 0, cy: 0, kids: null, node: null });
  const root = cell(x0, y0, Math.max(x1 - x0, y1 - y0, 1) + 1);
  const put = (c, n, depth) => {
    c.cx = (c.cx * c.mass + n.x * n.mass) / (c.mass + n.mass);
    c.cy = (c.cy * c.mass + n.y * n.mass) / (c.mass + n.mass);
    c.mass += n.mass;
    if (!c.kids && !c.node) { c.node = n; return; }
    if (depth > 22) return;
    if (!c.kids) { const old = c.node; c.node = null; c.kids = [null, null, null, null]; into(c, old, depth); }
    into(c, n, depth);
  };
  const into = (c, n, depth) => {
    const half = c.size / 2, right = n.x >= c.x + half, low = n.y >= c.y + half, i = (right ? 1 : 0) + (low ? 2 : 0);
    c.kids[i] ||= cell(c.x + (right ? half : 0), c.y + (low ? half : 0), half);
    put(c.kids[i], n, depth + 1);
  };
  for (const n of nodes) put(root, n, 0);
  return root;
}

function simulate(nodes, edges, heat) {
  const root = tree(nodes);
  for (const n of nodes) {
    const stack = [root];
    while (stack.length) {
      const c = stack.pop();
      if (!c || c.node === n) continue;
      const dx = n.x - c.cx, dy = n.y - c.cy, d2 = dx * dx + dy * dy + 40;
      if (c.kids && c.size * c.size > d2 * 0.8) { stack.push(...c.kids); continue; }
      if (d2 > 640000) continue;
      const push = 900 * c.mass * heat / d2;
      n.vx += dx / Math.sqrt(d2) * push * 1.6;
      n.vy += dy / Math.sqrt(d2) * push * 1.6;
    }
    n.vx -= n.x * 0.010 * heat;
    n.vy -= n.y * 0.019 * heat;       // wider than high, as screens are
  }
  for (const e of edges) {
    const { a, b } = e, dx = b.x - a.x, dy = b.y - a.y, d = Math.hypot(dx, dy) || 1;
    const pull = (d - REST[e.kind] - a.r - b.r) / d * heat * 0.42 * PULL[e.kind] / Math.min(a.links, b.links) ** 0.6, share = b.links / (a.links + b.links);
    a.vx += dx * pull * share; a.vy += dy * pull * share;
    b.vx -= dx * pull * (1 - share); b.vy -= dy * pull * (1 - share);
  }
  for (const n of nodes) {
    if (n.held) { n.vx = n.vy = 0; continue; }
    n.vx *= 0.58; n.vy *= 0.58;
    n.x += Math.max(-40, Math.min(40, n.vx)); n.y += Math.max(-40, Math.min(40, n.vy));
  }
}

/* ── The view ─────────────────────────────────────────────────────── */

export async function open(root, first) {
  let params = first, nodes = [], edges = [], byId = new Map(), near = new Map();
  let heat = 0, frame = 0, view = { x: 0, y: 0, k: 1 }, over = null, chosen = null, ink = {}, words = '', user = false;
  const hidden = new Set((remembered('amnis.map.hidden') || '').split(',').filter(Boolean));
  const canvas = el('canvas', { 'aria-label': 'Map of facts, wiki pages and notes. The list next to it names what is linked to the open item.', role: 'img', tabindex: 0 }), ctx = canvas.getContext('2d');
  const card = el('aside', { class: 'map-card', hidden: true }), tools = el('div', { class: 'map-tools' });
  fill(root, canvas, tools, card, el('div', { class: 'map-zoom' }, button('Closer', () => zoom(1.4)), button('Further', () => zoom(1 / 1.4)), button('All of it', () => { user = false; fit(true); })));
  const wake = (h = 0) => { heat = Math.max(heat, h); if (!frame) frame = requestAnimationFrame(step); };

  function palette() {
    const probe = el('i', { hidden: false });
    root.append(probe);
    const get = name => { probe.style.color = `var(--${name})`; return getComputedStyle(probe).color; };
    const mix = (name, part) => { probe.style.color = `color-mix(in oklab, var(--${name}) ${part}%, var(--land))`; return getComputedStyle(probe).color; };
    ink = { land: get('land'), page: get('page'), ink: get('ink'), ink2: get('ink-2'), ink3: get('ink-3'), line: get('line'), mark: get('mark'),
      depth: [26, 48, 80].map(p => mix('shore', p)), shallow: [6, 12, 20].map(p => mix('shore', p)), ground: get('map-land'), link: mix('ink-3', 55), c: [0, 1, 2, 3, 4, 5, 6].map(n => get('c' + n)) };
    probe.remove();
  }

  async function load() {
    const [data, used] = await Promise.all([api('/api/graph', { params: { limit: 400 } }), loadKinds()]);
    const known = Object.values(used).reduce((a, b) => a + b, 0);
    const old = byId;
    const shown = data.nodes.filter(n => !hidden.has(n.group)), ids = new Set(shown.map(n => n.id));
    /* Two facts with the same tag need no line of their own when the page of that tag is there. */
    const paged = new Set(shown.some(n => n.group === 'wiki') ? data.edges.filter(e => e.kind === 'topic' && ids.has(e.to)).map(e => e.label.toLowerCase()) : []);
    const links = data.edges.filter(e => ids.has(e.from) && ids.has(e.to) && !(e.kind === 'tag' && paged.has(e.label.toLowerCase()))), degree = new Map();
    for (const e of links) for (const id of [e.from, e.to]) degree.set(id, (degree.get(id) || 0) + 1);
    const loose = shown.filter(n => !degree.has(n.id)).length;
    nodes = shown.filter(n => degree.has(n.id)).map((n, i) => {
      const was = old.get(n.id), turn = i * 2.39996, far = 26 * Math.sqrt(i + 1), many = degree.get(n.id);
      const r = n.group === 'wiki' ? 4.5 + Math.sqrt(many) * 1.1 : n.group === 'document' ? 5 : 3 + n.weight * 0.42;
      return Object.assign(n, { x: was?.x ?? Math.cos(turn) * far * 1.4, y: was?.y ?? Math.sin(turn) * far, vx: 0, vy: 0, r, links: many, mass: 1 + r / 9 });
    });
    byId = new Map(nodes.map(n => [n.id, n]));
    edges = links.map(e => ({ kind: e.kind, label: e.label, a: byId.get(e.from), b: byId.get(e.to) }));
    near = new Map(nodes.map(n => [n, []]));
    for (const e of edges) { near.get(e.a).push([e.b, e]); near.get(e.b).push([e.a, e]); }
    chosen = chosen && byId.get(chosen.id) || null;
    const count = { memory: 0, wiki: 0, document: 0 };
    for (const n of data.nodes) count[n.group]++;
    const shape = { memory: 'M8 3a5 5 0 1 0 .01 0', wiki: 'M3 3h10v10H3z', document: 'M8 2l6 6-6 6-6-6z' };
    const find = $('#map-find', tools) || el('input', { type: 'search', id: 'map-find', placeholder: 'Find on the map', 'aria-label': 'Find on the map', oninput: debounce(e => { words = e.target.value.trim().toLowerCase(); wake(); }, 80), onkeydown: e => { if (e.key === 'Enter') { const hit = nodes.find(matches); if (hit) { choose(hit); centre(hit); } } } });
    fill(tools, find, el('div', { class: 'legend' }, Object.entries(GROUPS).map(([group, name]) => el('button', { type: 'button', 'aria-pressed': String(!hidden.has(group)), onclick: () => {
      hidden.has(group) ? hidden.delete(group) : hidden.add(group);
      remember('amnis.map.hidden', [...hidden].join(','));
      load().catch(() => {});
    } }, el('svg', { viewBox: '0 0 16 16' }, el('path', { d: shape[group], fill: group === 'memory' ? 'var(--c1)' : 'var(--ink)' })), name, el('span', { class: 'num' }, count[group])))),
    known > count.memory ? el('small', {}, `The ${count.memory.toLocaleString()} most important of ${known.toLocaleString()} facts`) : null,
    loose ? el('small', {}, `${plural(loose, 'item')} without a link ${loose === 1 ? 'is' : 'are'} not shown`) : null);
    $('.welcome', root)?.remove();
    if (!nodes.length) root.append(el('div', { class: 'welcome' }, blank('Nothing is linked yet', el('p', {}, 'Links come from shared tags, wiki pages, [[links]] between notes, and facts that are close in meaning.'))));
    // Mostly settled before the first picture, so that nothing explodes into view.
    if (!old.size) { for (let i = 0, h = 1; i < Math.min(170, 26000 / (nodes.length + 1)); i++, h *= 0.978) simulate(nodes, edges, h); fit(); wake(0.12); } else wake(0.35);
  }

  /* ── Drawing ── */

  const matches = n => words && (n.tooltip + ' ' + (n.category || '') + ' ' + (n.meta.tags || []).join(' ')).toLowerCase().includes(words);
  const size = () => [canvas.clientWidth, canvas.clientHeight];
  const screen = n => [n.x * view.k + view.x, n.y * view.k + view.y];

  function draw() {
    const [w, h] = size(), dpr = devicePixelRatio || 1;
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) { canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr); }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = ink.land;
    ctx.fillRect(0, 0, w, h);
    ctx.setTransform(dpr * view.k, 0, 0, dpr * view.k, dpr * view.x, dpr * view.y);
    const focus = over || chosen, around = focus && new Set([focus, ...near.get(focus).map(([n]) => n)]);
    const lit = n => (!focus || around.has(n)) && (!words || matches(n));

    /* Islands: the same discs and links drawn wide and then narrower, so that their union
       gets true parallel depth lines. */
    ctx.lineCap = ctx.lineJoin = 'round';
    const body = (grow, colour) => {
      ctx.fillStyle = ctx.strokeStyle = colour;
      ctx.beginPath();
      for (const n of nodes) { ctx.moveTo(n.x + n.r + grow, n.y); ctx.arc(n.x, n.y, n.r + grow, 0, 7); }
      ctx.fill();
      ctx.lineWidth = grow * 1.7;
      ctx.beginPath();
      for (const e of edges) if (e.kind !== 'related') { ctx.moveTo(e.a.x, e.a.y); ctx.lineTo(e.b.x, e.b.y); }
      ctx.stroke();
    };
    const thin = 1 / view.k;
    [62, 46, 32].forEach((grow, i) => { body(grow + thin, ink.depth[i]); body(grow, ink.shallow[i]); });
    body(21, ink.ground);

    /* Links. */
    for (const quiet of [true, false]) {
      ctx.strokeStyle = quiet ? ink.link : ink.ink2;
      ctx.lineWidth = (quiet ? 1.2 : 1.8) * Math.max(0.7, thin);
      ctx.beginPath();
      for (const e of edges) {
        if (Boolean(focus && (e.a === focus || e.b === focus)) === quiet) continue;
        ctx.moveTo(e.a.x, e.a.y);
        ctx.lineTo(e.b.x, e.b.y);
      }
      ctx.stroke();
    }

    /* Things. */
    for (const n of nodes) {
      ctx.globalAlpha = lit(n) ? 1 : 0.22;
      ctx.fillStyle = n.group === 'memory' ? ink.c[slot(n.category)] : ink.ink;
      ctx.beginPath();
      if (n.group === 'wiki') ctx.rect(n.x - n.r * 0.8, n.y - n.r * 0.8, n.r * 1.6, n.r * 1.6);
      else if (n.group === 'document') { ctx.moveTo(n.x, n.y - n.r); ctx.lineTo(n.x + n.r, n.y); ctx.lineTo(n.x, n.y + n.r); ctx.lineTo(n.x - n.r, n.y); ctx.closePath(); }
      else ctx.arc(n.x, n.y, n.r, 0, 7);
      ctx.fill();
      if (n === chosen || n === over) { ctx.strokeStyle = ink.mark; ctx.lineWidth = 2.5 * thin; ctx.beginPath(); ctx.arc(n.x, n.y, n.r + 5 * thin + 1, 0, 7); ctx.stroke(); }
    }
    ctx.globalAlpha = 1;

    /* Names, the most linked first, only where there is room. */
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    const taken = [[0, 0, 290, tools.offsetHeight + 34]];
    if (!card.hidden) taken.push([card.offsetLeft - 8, 0, w, card.offsetTop + card.offsetHeight + 8]);
    const rank = n => (n === over ? 4000 : n === chosen ? 3000 : focus && around.has(n) ? 2000 : matches(n) ? 1000 : 0) + (n.group === 'wiki' ? 200 : 0) + n.links * 2 + n.weight;
    for (const n of [...nodes].sort((a, b) => rank(b) - rank(a))) {
      if (!lit(n)) continue;
      const [x, y] = screen(n), page = n.group === 'wiki', forced = n === over || n === chosen;
      if (x < -60 || y < -20 || x > w + 60 || y > h + 20) continue;
      if (!forced && !page && view.k < 0.75 && !(focus && around.has(n)) && !words) continue;
      const px = page ? Math.max(14, Math.min(24, 12 + n.links * 0.7)) : 13.5;
      ctx.font = page ? `650 ${px}px Franklin, sans-serif` : `italic 450 ${px}px Literata, serif`;
      let text = n.label;
      if (!forced && !page && text.length > 34) text = text.slice(0, 32).trimEnd() + '…';
      const half = ctx.measureText(text).width / 2, gap = n.r * view.k * (page ? 0.8 : 1) + 4;
      const at = (cx, top) => ({ cx, top, box: [cx - half - 3, top - 1, cx + half + 3, top + px + 3] });
      const below = at(x, y + gap), spots = page ? [below, at(x, y - gap - px), at(x + gap + half + 2, y - px / 2), at(x - gap - half - 2, y - px / 2)] : [below];
      const free = ({ box }) => !taken.some(t => box[0] < t[2] && box[2] > t[0] && box[1] < t[3] && box[3] > t[1]);
      const bare = ({ box }) => nodes.length >= 500 || !nodes.some(o => { if (o === n) return false; const [ox, oy] = screen(o), r = o.r * view.k; return ox + r > box[0] && ox - r < box[2] && oy + r > box[1] && oy - r < box[3]; });
      /* A page is a landmark: its name may lie over a dot, but not over another name. */
      const spot = forced ? below : spots.find(s => free(s) && bare(s)) || (page && spots.find(free));
      if (!spot) continue;
      const { cx, top, box } = spot;
      taken.push(box);
      ctx.lineWidth = 4;
      ctx.strokeStyle = ink.ground;
      ctx.strokeText(text, cx, top);
      ctx.fillStyle = page || forced ? ink.ink : ink.ink2;
      ctx.fillText(text, cx, top);
    }
  }

  function step() {
    frame = 0;
    if (!root.isConnected) return;
    if (heat > 0.012) { simulate(nodes, edges, heat); heat *= 0.968; if (!user) fit(); wake(); } else heat = 0;
    draw();
  }

  /* ── Moving about ── */

  function fit(smoothly) {
    if (!nodes.length) return;
    const [w, h] = size(), xs = nodes.map(n => n.x), ys = nodes.map(n => n.y), left = w > 940 ? 60 : 0;
    const x0 = Math.min(...xs) - 70, x1 = Math.max(...xs) + 70, y0 = Math.min(...ys) - 60, y1 = Math.max(...ys) + 70;
    const k = Math.min(1.7, (w - left) / (x1 - x0), h / (y1 - y0));
    const to = { k, x: left + (w - left) / 2 - (x0 + x1) / 2 * k, y: h / 2 - (y0 + y1) / 2 * k };
    smoothly ? glide(to) : view = to;
  }
  function glide(to) {
    const from = { ...view }, start = performance.now(), quick = matchMedia('(prefers-reduced-motion: reduce)').matches;
    const go = now => {
      const t = quick ? 1 : Math.min(1, (now - start) / 320), s = 1 - (1 - t) ** 3;
      view = { k: from.k + (to.k - from.k) * s, x: from.x + (to.x - from.x) * s, y: from.y + (to.y - from.y) * s };
      draw();
      if (t < 1 && root.isConnected) requestAnimationFrame(go);
    };
    requestAnimationFrame(go);
  }
  function zoom(by, x = size()[0] / 2, y = size()[1] / 2, smoothly = true) {
    user = true;
    const k = Math.max(0.15, Math.min(6, view.k * by)), to = { k, x: x - (x - view.x) * k / view.k, y: y - (y - view.y) * k / view.k };
    if (smoothly) glide(to); else { view = to; wake(); }
  }
  const centre = n => { user = true; const [w, h] = size(), k = Math.max(view.k, 1.1); glide({ k, x: w / 2 - n.x * k, y: h / 2 - n.y * k }); };
  const under = (x, y) => {
    let best = null, far = 10;
    for (const n of nodes) { const [nx, ny] = screen(n), d = Math.hypot(nx - x, ny - y) - n.r * view.k; if (d < far) { far = d; best = n; } }
    return best;
  };

  function choose(n) {
    chosen = n;
    card.hidden = !n;
    if (n) {
      const href = n.group === 'memory' ? '#/facts?open=' + n.meta.id : n.group === 'wiki' ? '#/library?page=' + encodeURIComponent(n.meta.id) : '#/library?doc=' + encodeURIComponent(n.meta.path);
      const linked = new Map();
      for (const [other, e] of near.get(n)) linked.set(other, [...(linked.get(other) || []), e.kind === 'tag' || e.kind === 'topic' ? '#' + e.label : RELATIONS[e.kind]]);
      fill(card, n.group === 'memory' ? kind(n.category) : el('small', {}, n.group === 'wiki' ? 'Wiki page' : 'Note'), said('p', n.group === 'memory' ? n.tooltip : n.label),
        el('div', { class: 'row' }, link('Open', href, 'btn solid'), button('Close', () => choose(null))),
        el('h3', {}, plural(linked.size, 'link')), el('ul', {}, [...linked].sort(([a], [b]) => b.links - a.links).map(([other, why]) => el('li', {},
          el('button', { type: 'button', dir: 'auto', onclick: () => { choose(other); centre(other); } }, other.label), el('small', {}, [...new Set(why)].join(', '))))));
    }
    wake();
  }

  const fingers = new Map();
  let grabbed = null, from = null, moved = false, spread = 0;
  const spot = e => { const box = canvas.getBoundingClientRect(); return [e.clientX - box.left, e.clientY - box.top]; };
  canvas.addEventListener('pointerdown', e => {
    canvas.setPointerCapture(e.pointerId);
    fingers.set(e.pointerId, spot(e));
    from = spot(e);
    moved = false;
    spread = 0;
    grabbed = fingers.size === 1 ? under(...from) : null;
    canvas.classList.add('held');
  });
  canvas.addEventListener('pointermove', e => {
    const at = spot(e), was = fingers.get(e.pointerId);
    if (!was) {
      const n = under(...at);
      canvas.classList.toggle('over', Boolean(n));
      if (n !== over) { over = n; wake(); }
      return;
    }
    fingers.set(e.pointerId, at);
    if (!moved && Math.hypot(at[0] - from[0], at[1] - from[1]) < 4) return;
    moved = true;
    if (fingers.size === 2) {
      const [a, b] = [...fingers.values()], d = Math.hypot(a[0] - b[0], a[1] - b[1]);
      if (spread) zoom(d / spread, (a[0] + b[0]) / 2, (a[1] + b[1]) / 2, false);
      spread = d;
    } else if (grabbed) {
      grabbed.held = true;
      user = true;
      grabbed.x = (at[0] - view.x) / view.k;
      grabbed.y = (at[1] - view.y) / view.k;
      wake(0.25);
    } else { user = true; view.x += at[0] - was[0]; view.y += at[1] - was[1]; wake(); }
  });
  const up = e => {
    fingers.delete(e.pointerId);
    canvas.classList.remove('held');
    if (grabbed) grabbed.held = false;
    if (!moved && e.type === 'pointerup') choose(under(...spot(e)));
    grabbed = null;
  };
  canvas.addEventListener('pointerup', up);
  canvas.addEventListener('pointercancel', up);
  canvas.addEventListener('pointerleave', () => { if (over) { over = null; wake(); } });
  canvas.addEventListener('dblclick', e => { const n = under(...spot(e)); if (n) $('.solid', card)?.click(); });
  canvas.addEventListener('wheel', e => { e.preventDefault(); zoom(Math.exp(-e.deltaY * (e.deltaMode ? 0.05 : 0.0016)), ...spot(e), false); }, { passive: false });
  canvas.addEventListener('keydown', e => {
    const move = { ArrowLeft: [60, 0], ArrowRight: [-60, 0], ArrowUp: [0, 60], ArrowDown: [0, -60] }[e.key];
    if (move) { e.preventDefault(); user = true; view.x += move[0]; view.y += move[1]; wake(); }
    if (e.key === '+' || e.key === '=') zoom(1.3);
    if (e.key === '-') zoom(1 / 1.3);
  });
  const watch = new ResizeObserver(() => { if (!user) fit(); wake(); });

  palette();
  await document.fonts.load('italic 14px Literata').catch(() => {});
  await load();
  watch.observe(canvas);
  const start = () => { const n = params.at && byId.get(params.at); if (n) { choose(n); centre(n); } };
  start();
  return {
    update(next) { params = next; start(); },
    refresh: () => load().catch(() => {}),
    repaint() { palette(); wake(); },
    stop() { watch.disconnect(); cancelAnimationFrame(frame); },
    key(e) { if (e.key === 'Escape') choose(null); },
  };
}
