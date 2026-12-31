/* The river: every fact in force, over time, drawn the way old surveys drew a river.

   Its width at any point is the number of facts that were true then, split into one channel
   per kind. Stones are single facts. A fact that was replaced lies beside the river as an
   oxbow lake, the shape a real river leaves where it changed course. The marker goes back in
   time. Where the river reaches today it opens into a delta, one arm per kind. */

import { api, ago, capital, clock, colour, day, el, fill, slot } from './lib.js';

const STEPS = 260;
const TAU = Math.PI * 2;
const still = () => matchMedia('(prefers-reduced-motion: reduce)').matches;
const clamp = (v, low, high) => Math.max(low, Math.min(high, v));
const smooth = t => { t = clamp(t, 0, 1); return t * t * (3 - 2 * t); };

/* A number that is always the same for the same text, for placing things without chance. */
function hash(text) {
  let h = 2166136261;
  for (let i = 0; i < text.length; i++) h = Math.imul(h ^ text.charCodeAt(i), 16777619);
  return (h >>> 0) / 4294967296;
}

/* Rivers bend so that their direction, not their position, follows a sine (Langbein and
   Leopold, 1966). The bends are eased until they fit the room and never pinch the water. */
function course(span, room, widthAt) {
  const bends = Math.max(1.3, span / 400);
  const trace = strength => {
    const points = [];
    let x = 0, y = 0;
    for (let i = 0; i <= STEPS; i++) {
      const s = i / STEPS;
      const ease = Math.min(1, s / 0.05) * smooth((1 - s) / 0.2);
      const angle = strength * (1 - 0.25 * s) * ease
        * (Math.sin(TAU * bends * s + 0.5) + 0.3 * Math.sin(TAU * bends * 1.63 * s + 2.2));
      points.push({ x, y, angle });
      x += Math.cos(angle);
      y += Math.sin(angle);
    }
    const scale = span / points[STEPS].x, drift = points[STEPS].y;
    let low = Infinity, high = -Infinity, pinched = false;
    points.forEach((p, i) => {
      p.x *= scale;
      p.y = (p.y - drift * (i / STEPS)) * scale;
      p.width = widthAt(i / STEPS);
      low = Math.min(low, p.y - p.width / 2);
      high = Math.max(high, p.y + p.width / 2);
      if (i && Math.abs(p.angle - points[i - 1].angle) / scale * p.width / 2 > 0.72) pinched = true;
    });
    return { points, low, high, fits: high - low <= room && !pinched };
  };
  let mild = 0, strong = 1.2, best = trace(strong);
  if (!best.fits) {
    best = trace(0.02);
    for (let i = 0; i < 9; i++) {
      const tried = trace((mild + strong) / 2);
      if (tried.fits) { best = tried; mild = (mild + strong) / 2; } else strong = (mild + strong) / 2;
    }
  }
  const { points } = best;
  points.forEach((p, i) => {
    const a = points[Math.max(0, i - 1)], b = points[Math.min(STEPS, i + 1)];
    const length = Math.hypot(b.x - a.x, b.y - a.y);
    p.nx = -(b.y - a.y) / length;
    p.ny = (b.x - a.x) / length;
  });
  return best;
}

const at = (points, s) => {
  const f = clamp(s, 0, 1) * STEPS, i = Math.min(STEPS - 1, Math.floor(f)), t = f - i;
  const a = points[i], b = points[i + 1], mix = key => a[key] + (b[key] - a[key]) * t;
  return { x: mix('x'), y: mix('y'), nx: mix('nx'), ny: mix('ny'), width: mix('width') };
};

const line = points => points.map((p, i) => (i ? 'L' : 'M') + p[0].toFixed(1) + ' ' + p[1].toFixed(1)).join('');

/* Averages neighbours, so that a day on which much was learned widens the river, not breaks it. */
function soften(values, reach = 3) {
  return values.map((_, i) => {
    let sum = 0, weight = 0;
    for (let d = -reach; d <= reach; d++) {
      const v = values[i + d];
      if (v !== undefined) { sum += v * (reach + 1 - Math.abs(d)); weight += reach + 1 - Math.abs(d); }
    }
    return sum / weight;
  });
}

const sample = (values, s) => {
  const f = clamp(s, 0, 1) * (values.length - 1), i = Math.min(values.length - 2, Math.floor(f));
  return values[i] + (values[i + 1] - values[i]) * (f - i);
};

function ticks(from, to, most) {
  const hour = 36e5, length = to - from, start = new Date(from);
  const plans = [
    [hour * 6, d => d.setHours(Math.ceil((d.getHours() + 1) / 6) * 6, 0, 0, 0), { weekday: 'short', hour: 'numeric' }],
    [hour * 24, d => { d.setHours(24, 0, 0, 0); }, { day: 'numeric', month: 'short' }],
    [hour * 168, d => { d.setHours(0, 0, 0, 0); d.setDate(d.getDate() + 7); }, { day: 'numeric', month: 'short' }],
    [hour * 730, d => { d.setHours(0, 0, 0, 0); d.setMonth(d.getMonth() + 1, 1); }, { month: 'long' }],
    [hour * 2190, d => { d.setHours(0, 0, 0, 0); d.setMonth(Math.floor(d.getMonth() / 3) * 3 + 3, 1); }, { month: 'short', year: 'numeric' }],
    [hour * 8766, d => { d.setHours(0, 0, 0, 0); d.setFullYear(d.getFullYear() + 1, 0, 1); }, { year: 'numeric' }],
  ];
  const [, step, format] = plans.find(([size]) => length / size <= most) || plans.at(-1);
  const found = [];
  for (step(start); start < to && found.length < 60; step(start)) found.push([(start - from) / length, start.toLocaleString(undefined, format)]);
  return found;
}

/* Three lines at most, broken between words. */
function wrap(text, most = 25) {
  const lines = [''];
  for (const word of text.split(/\s+/)) {
    const last = lines.at(-1);
    if (!last || (last + ' ' + word).length <= most) lines[lines.length - 1] = (last + ' ' + word).trim();
    else if (lines.length < 3) lines.push(word);
    else { lines[2] = lines[2].replace(/[.,;:]?$/, '…'); break; }
  }
  return lines.map(l => l.length > most + 4 ? l.slice(0, most + 3) + '…' : l);
}

export function river(host, data, { onMove, onOpen, onKind }) {
  const from = +new Date(data.times[0]), to = +new Date(data.times.at(-1));
  const where = time => clamp((new Date(time) - from) / (to - from), 0, 1);
  const when = s => new Date(from + s * (to - from));

  /* The six colours, and one channel for whatever has none of its own. */
  const channels = data.categories.filter(c => slot(c.name)).sort((a, b) => slot(a.name) - slot(b.name));
  const rest = data.categories.filter(c => !slot(c.name));
  if (rest.length) {
    channels.push({ name: rest.length === 1 ? rest[0].name : 'other kinds', many: rest.length > 1, counts: rest[0].counts.map((_, i) => rest.reduce((n, c) => n + c.counts[i], 0)) });
  }
  const soft = channels.map(c => soften(c.counts));
  const totals = data.times.map((_, i) => channels.reduce((n, c) => n + c.counts[i], 0));
  const softTotal = data.times.map((_, i) => soft.reduce((n, c) => n + c[i], 0));
  const peak = Math.max(...softTotal, 1);

  const svg = el('svg', { class: 'river', role: 'img', 'aria-label': `${totals.at(-1)} facts, growing since ${day(from)}: ${channels.map(c => c.counts.at(-1) + ' ' + c.name).join(', ')}` });
  const tip = el('div', { class: 'river-tip', hidden: true });
  const slider = el('input', { type: 'range', id: 'river-time', class: 'river-slider', min: 0, max: 1000, value: 1000, 'aria-label': 'Look back to' });
  fill(host, svg, slider, tip);

  let marker = 1, points = [], stones = [], timed = [], size = {}, shade, gauge, wet;

  function draw() {
    const W = host.clientWidth, H = host.clientHeight;
    if (!W || !H) return;
    const small = W < 700;
    const top = small ? 104 : 118, bottom = small ? 16 : 26;
    const mouth = small ? 146 : clamp(W * 0.17, 204, 260);
    const left = -8, span = W - mouth - left;
    const thick = Math.min(H * 0.2, small ? 54 : 104);
    const widthAt = s => 2.5 + (thick - 2.5) * sample(softTotal, s) / peak;
    const shape = course(span, H - top - bottom, widthAt);
    const lift = top + (H - top - bottom - (shape.high - shape.low)) / 2 - shape.low;
    points = shape.points;
    for (const p of points) { p.x += left; p.y += lift; }
    size = { W, H, small, mouth: points[STEPS].x };

    const bank = side => points.map(p => [p.x + p.nx * side * p.width / 2, p.y + p.ny * side * p.width / 2]);
    const outline = line([...bank(-1), ...bank(1).reverse()]) + 'Z';
    const layer = name => el('g', { class: name });
    svg.setAttribute('viewBox', `0 0 ${W} ${H}`);

    /* Water lines, as on engraved charts. Each is the outline stroked wide and then covered
       from the inside, which gives a true parallel at any distance without any geometry. */
    const lines = layer('water-lines');
    for (const [i, reach] of [[4, 46], [3, 32], [2, 20], [1, 10]]) {
      lines.append(el('path', { d: outline, class: 'line' + i, 'stroke-width': reach * 2 + 2 }),
        el('path', { d: outline, class: 'land', 'stroke-width': reach * 2 }));
    }
    const fade = el('linearGradient', { id: 'mouth-fade' }, el('stop', { offset: 0, class: 'land-stop', 'stop-opacity': 0 }), el('stop', { offset: 1, class: 'land-stop' }));

    /* Channels. */
    wet = layer('water');
    const edges = points.map((p, i) => {
      const parts = soft.map(c => sample(c, i / STEPS)), sum = parts.reduce((a, b) => a + b, 0) || 1;
      let from_ = -p.width / 2;
      return parts.map(n => { const w = n / sum * p.width, edge = [from_, from_ + w]; from_ += w; return edge; });
    });
    channels.forEach((channel, c) => {
      const side = end => points.map((p, i) => {
        const [a, b] = edges[i][c], gap = b - a > 4 ? 0.8 : 0, o = end ? b - gap : a + gap;
        return [p.x + p.nx * o, p.y + p.ny * o];
      });
      wet.append(el('path', { d: line([...side(0), ...side(1).reverse()]) + 'Z', class: 'channel', style: { fill: colour(channel.name) } }));
    });

    /* The delta: one arm per kind, to its name. */
    const delta = layer('delta'), last = points[STEPS], step = clamp((H - 60) / channels.length, 24, small ? 30 : 36);
    let y = clamp(last.y - step * (channels.length - 1) / 2, small ? 96 : 30, H - 20 - step * (channels.length - 1));
    const reach = small ? 38 : 78;
    channels.forEach((channel, c) => {
      const [a, b] = edges[STEPS][c], w = Math.max(1.5, b - a - 1.6), y0 = last.y + (a + b) / 2, x0 = last.x, x1 = x0 + reach;
      const thin = clamp(w * 0.3, 1.5, 5), half = reach * 0.55;
      delta.append(el('path', {
        style: { fill: colour(channel.name) },
        d: `M${x0 - 1} ${y0 - w / 2}C${x0 + half} ${y0 - w / 2} ${x1 - half} ${y - thin / 2} ${x1} ${y - thin / 2}V${y + thin / 2}C${x1 - half} ${y + thin / 2} ${x0 + half} ${y0 + w / 2} ${x0 - 1} ${y0 + w / 2}Z`,
      }));
      const count = channel.counts.at(-1);
      const name = capital(channel.name);
      const label = el('g', { class: 'arm', role: 'link', tabindex: 0, 'aria-label': `${count} ${name}` },
        el('rect', { x: x1, y: y - step / 2, width: W - x1, height: step }),
        el('text', { x: x1 + 9, y: y + 5 }, small && name.length > 11 ? name.slice(0, 10) + '…' : name, el('tspan', { class: 'num', dx: 6 }, count.toLocaleString())));
      const open = () => onKind(channel.many ? '' : channel.name);
      label.addEventListener('click', open);
      label.addEventListener('keydown', e => { if (e.key === 'Enter') open(); });
      delta.append(label);
      y += step;
    });

    /* What must not be covered by lettering. */
    const boxes = [[0, 0, small ? W : 780, top - 22], [size.mouth - 6, 0, W, H]];
    const free = (x1, y1, x2, y2, air = 9) => x1 > 12 && y1 > 4 && x2 < W && y2 < H - 4
      && !boxes.some(b => x1 < b[2] && x2 > b[0] && y1 < b[3] && y2 > b[1])
      && !points.some(p => {
        const dx = Math.max(x1 - p.x, 0, p.x - x2), dy = Math.max(y1 - p.y, 0, p.y - y2);
        return dx * dx + dy * dy < (p.width / 2 + air) ** 2;
      });

    /* Dates along the bank. */
    const dates = layer('dates');
    for (const [s, text] of ticks(from, to, Math.max(2, span / 130))) {
      const p = at(points, s), w = text.length * 6.6;
      for (const side of [1, -1]) {
        const o = side * (p.width / 2 + 5), x = p.x + p.nx * (o + side * 14), yy = p.y + p.ny * (o + side * 14);
        const x1 = x - w / 2 + p.nx * side * w * 0.45, y1 = yy - 7 + p.ny * side * 5;
        if (!free(x1, y1, x1 + w, y1 + 14, 6)) continue;
        dates.append(el('line', { x1: p.x + p.nx * o, y1: p.y + p.ny * o, x2: p.x + p.nx * (o + side * 7), y2: p.y + p.ny * (o + side * 7) }),
          el('text', { x: x1 + w / 2, y: y1 + 11 }, text));
        boxes.push([x1 - 4, y1 - 2, x1 + w + 4, y1 + 16]);
        break;
      }
    }

    /* Replaced facts, cut off beside the river. */
    const lakes = layer('lakes');
    stones = [];
    timed = [];
    const cut = data.marks.filter(m => m.status === 'superseded' && m.until && new Date(m.until) <= to)
      .sort((a, b) => b.importance - a.importance).slice(0, small ? 8 : 26);
    for (const mark of cut) {
      const s = where(mark.until), p = at(points, s), r = 6 + mark.importance * 0.55, turn = hash(mark.id);
      spot: for (const out of [24, 38, 54, 72]) {
        for (const side of turn < 0.5 ? [1, -1] : [-1, 1]) {
          const d = side * (p.width / 2 + out), x = p.x + p.nx * d, yy = p.y + p.ny * d;
          if (!free(x - r - 4, yy - r - 4, x + r + 4, yy + r + 4, 5)) continue;
          const open = Math.atan2(p.y - yy, p.x - x) + (turn - 0.5) * 0.9, gape = 0.85;
          const a = open + gape, b = open - gape;
          const lake = el('path', {
            d: `M${x + r * Math.cos(a)} ${yy + r * Math.sin(a)}A${r} ${r} 0 1 1 ${x + r * Math.cos(b)} ${yy + r * Math.sin(b)}`,
            'stroke-width': 3 + mark.importance * 0.3, style: { stroke: colour(mark.category) },
          });
          lakes.append(lake);
          timed.push([s, lake]);
          boxes.push([x - r - 4, yy - r - 4, x + r + 4, yy + r + 4]);
          stones.push({ x, y: yy, r: r + 5, mark, lake: true });
          break spot;
        }
      }
    }

    /* Stones: single facts, at the date they were learned. */
    const bed = layer('bed');
    for (const mark of data.marks) {
      if (mark.status !== 'active' || new Date(mark.from) > to) continue;
      const s = where(mark.from), c = channels.findIndex(k => k.name === mark.category);
      const i = Math.round(s * STEPS), edge = edges[i][c < 0 ? channels.length - 1 : c], p = points[i];
      const room = edge[1] - edge[0], r = Math.min(0.9 + mark.importance * 0.22, room * 0.36);
      if (r < 0.8) { stones.push({ x: p.x, y: p.y, r: 3, mark }); continue; }
      const o = edge[0] + r + 1 + (room - 2 * r - 2) * hash(mark.id), x = p.x + p.nx * o, yy = p.y + p.ny * o;
      bed.append(el('circle', { cx: x.toFixed(1), cy: yy.toFixed(1), r: r.toFixed(1) }));
      stones.push({ x, y: yy, r, mark });
    }

    /* Names of the most telling facts, lettered as places are. */
    const names = layer('names'), wanted = small ? 2 : Math.floor(span / 165);
    const worth = m => m.importance + Math.min(2, m.recalls / 8) - Math.max(0, m.fact.length - 46) / 9;
    const named = [];
    const candidates = stones.filter(s => !s.lake && s.mark.importance >= 4).sort((a, b) => worth(b.mark) - worth(a.mark));
    for (const stone of candidates) {
      if (named.length >= wanted) break;
      if (named.some(n => Math.abs(n.x - stone.x) < span / wanted * 0.62)) continue;
      const rows = wrap(stone.mark.fact), w = Math.max(...rows.map(r => r.length)) * 6.9, h = rows.length * 17;
      const p = at(points, where(stone.mark.from));
      let place = null;
      for (const out of [26, 40, 58, 78]) {
        for (const side of [1, -1]) {
          for (const slide of [0, -0.35, 0.35]) {
            const d = side * (p.width / 2 + out), cx = p.x + p.nx * d + slide * w + p.nx * side * w * 0.4, cy = p.y + p.ny * d + p.ny * side * h * 0.3;
            if (!place && free(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, 10)) place = { cx, cy };
          }
        }
      }
      if (!place) continue;
      named.push(stone);
      boxes.push([place.cx - w / 2 - 8, place.cy - h / 2 - 5, place.cx + w / 2 + 8, place.cy + h / 2 + 5]);
      const tx = clamp(stone.x, place.cx - w / 2, place.cx + w / 2), ty = place.cy + (stone.y > place.cy ? h / 2 + 2 : -h / 2 - 1);
      const text = el('text', { x: place.cx, y: place.cy - h / 2 + 13 }, rows.map((row, i) => el('tspan', { x: place.cx, dy: i ? 17 : 0 }, row)));
      text.addEventListener('click', () => onOpen(stone.mark.id));
      const spot = el('g', {}, el('line', { x1: stone.x, y1: stone.y, x2: tx, y2: ty }), el('circle', { cx: stone.x, cy: stone.y, r: stone.r + 0.6 }), text);
      names.append(spot);
      timed.push([where(stone.mark.from), spot]);
    }

    shade = layer('shade');
    gauge = layer('gauge');
    fill(svg, el('defs', {}, fade), lines,
      el('rect', { x: size.mouth - 130, y: 0, width: 131, height: H, fill: 'url(#mouth-fade)' }),
      el('rect', { x: size.mouth, y: 0, width: W, height: H, class: 'ground' }),
      wet, delta, dates, lakes, bed, names, shade, gauge);
    place(marker);
  }

  function place(s) {
    marker = s;
    const p = at(points, s), reach = p.width / 2 + 16, i = Math.ceil(s * STEPS);
    const later = [p, ...points.slice(Math.min(i, STEPS))];
    const bank = side => later.map(q => [q.x + q.nx * side * (q.width / 2 + 1), q.y + q.ny * side * (q.width / 2 + 1)]);
    host.classList.toggle('past', s < 1);
    for (const [born, node] of timed) node.classList.toggle('later', born > s);
    fill(shade, s < 1 && el('path', { d: line([...bank(-1), ...bank(1).reverse()]) + 'Z' }));
    const x1 = p.x - p.nx * reach, y1 = p.y - p.ny * reach, x2 = p.x + p.nx * reach, y2 = p.y + p.ny * reach;
    fill(gauge, el('line', { x1, y1, x2, y2 }), el('circle', { cx: x1, cy: y1, r: 7 }),
      el('text', { x: x1, y: y1 - 14 }, s < 1 ? day(when(s), false) : 'Today'));
    slider.value = Math.round(s * 1000);
    slider.setAttribute('aria-valuetext', s < 1 ? day(when(s)) : 'today');
  }

  function move(s) {
    if (s > 0.992) s = 1;
    place(s);
    onMove(s < 1 ? when(s) : null, totals[Math.round(s * (totals.length - 1))]);
  }

  const nearest = (x, y) => {
    let best = 0, far = Infinity;
    points.forEach((p, i) => { const d = (p.x - x) ** 2 + (p.y - y) ** 2; if (d < far) { far = d; best = i; } });
    return { s: best / STEPS, far: Math.sqrt(far), width: points[best].width };
  };
  const pointer = e => { const box = svg.getBoundingClientRect(); return [e.clientX - box.left, e.clientY - box.top]; };
  const stoneAt = (x, y) => {
    let found = null, far = 13;
    for (const stone of stones) {
      const d = Math.hypot(stone.x - x, stone.y - y) - stone.r;
      if (d < far) { far = d; found = stone; }
    }
    return found;
  };

  let held = false, moved = false, start = null;
  function show(x, y) {
    const stone = stoneAt(x, y), near = nearest(x, y);
    svg.classList.toggle('on-stone', Boolean(stone) && !held);
    if (held || (!stone && (near.far > near.width / 2 + 24 || x > size.mouth))) { tip.hidden = true; return; }
    if (stone) {
      const m = stone.mark;
      fill(tip, el('b', { dir: 'auto' }, m.fact), el('span', {}, stone.lake ? `${capital(m.category)}, replaced ${ago(m.until)}` : `${capital(m.category)}, ${day(m.from)}`));
    } else {
      const i = Math.round(near.s * (data.times.length - 1));
      fill(tip, el('b', {}, `${totals[i].toLocaleString()} facts`), el('span', {}, to - from < 2 * 864e5 ? clock(when(near.s)) : day(when(near.s))));
    }
    tip.hidden = false;
    const w = tip.offsetWidth, h = tip.offsetHeight;
    tip.style.setProperty('left', clamp(x - w / 2, 8, size.W - w - 8) + 'px');
    tip.style.setProperty('top', (y - h - 18 < 4 ? y + 22 : y - h - 18) + 'px');
  }
  svg.addEventListener('pointerdown', e => {
    const [x, y] = pointer(e), near = nearest(x, y);
    start = [x, y];
    moved = false;
    const p = at(points, marker);
    const grip = Math.hypot(p.x - p.nx * (p.width / 2 + 16) - x, p.y - p.ny * (p.width / 2 + 16) - y) < 24;
    if (!grip && (near.far > near.width / 2 + 14 || x > size.mouth + 10)) return;
    held = true;
    svg.setPointerCapture(e.pointerId);
    e.preventDefault();
  });
  svg.addEventListener('pointermove', e => {
    const [x, y] = pointer(e);
    if (held && start && Math.hypot(x - start[0], y - start[1]) > 4) { moved = true; move(x >= size.mouth ? 1 : nearest(x, y).s); }
    show(x, y);
  });
  const release = e => {
    const [x, y] = pointer(e), was = held;
    held = false;
    if (moved || !start || e.type === 'pointercancel') return;
    const stone = stoneAt(x, y);
    if (stone) onOpen(stone.mark.id);
    else if (was) move(nearest(x, y).s);
  };
  svg.addEventListener('pointerup', release);
  svg.addEventListener('pointercancel', release);
  svg.addEventListener('pointerleave', () => { tip.hidden = true; });
  slider.addEventListener('input', () => move(slider.value / 1000));

  const watch = new ResizeObserver(draw);
  watch.observe(host);
  draw();
  if (!still() && !river.seen) {
    river.seen = true;
    svg.animate([{ clipPath: 'inset(0 100% 0 0)' }, { clipPath: 'inset(0 0 0 0)' }], { duration: 1300, easing: 'cubic-bezier(.3,.1,.2,1)' });
  }
  return { today: () => move(1), goTo: time => move(where(time)), stop: () => watch.disconnect() };
}

export const loadRiver = () => api('/api/river');
