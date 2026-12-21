// ================================================================
// Grading curve (粒径加積曲線) — SVG implementation
//
// - Pure analysis: computeGrading(levelMass) (no DOM; unit-testable).
// - View: one <svg> built once in initChart(); updateChart() and resize only
//   touch attributes / textContent. The curve tweens with a short rAF loop
//   that runs only while a transition is in flight.
// ================================================================

import { LEVELS } from './constants';

// ---------------------------------------------------------------
// Sieve semantics
// ---------------------------------------------------------------
// A particle of level i is retained on sieve LEVEL_LOWER_MM[i] and passes
// LEVELS[i].upperSieveMM. Percent passing at sieve D is therefore
//   P(D) = sum(mass of levels with upperSieveMM <= D) / total * 100.

/** Retaining (lower) sieve of each level in mm, parsed from LEVELS[i].sieve ("100mm+" -> 100). */
export const LEVEL_LOWER_MM: readonly number[] = LEVELS.map(l => parseFloat(l.sieve));

/** Sieve sizes (mm) at which the curve is plotted: finest retaining sieve, then every upper sieve. */
export const SIEVE_POINTS_MM: readonly number[] = [LEVEL_LOWER_MM[0], ...LEVELS.map(l => l.upperSieveMM)];

/** Particle-size boundaries (JIS A 1204 / JGS 0051). */
const SAND_MIN = 0.075;
const GRAVEL_MIN = 2;
const STONE_MIN = 75;

export interface GradingResult {
  /** total retained mass */
  total: number;
  empty: boolean;
  /** percent passing at each SIEVE_POINTS_MM entry (0..100) */
  passing: number[];
  d10: number | null;
  d30: number | null;
  d50: number | null;
  d60: number | null;
  uc: number | null;
  ucp: number | null;
  /** 礫分 / 砂分 as % of the soil fraction (< 75 mm); null when there is no soil fraction */
  gravelPct: number | null;
  sandPct: number | null;
  /** 石分 (>= 75 mm) as % of the whole sample */
  stonePct: number;
  /** JGS-style group symbol, e.g. "GW", "GSP-R", "R"; "" when empty */
  symbol: string;
  /** JGS-style name, e.g. "粒径幅の広い礫 (GW)"; "----" when empty */
  label: string;
  /** Uc >= 10 && 1 <= Uc' <= sqrt(Uc) */
  wellGraded: boolean;
}

/**
 * D_target from a passing curve, interpolated linearly in log(size).
 * Takes the first sieve whose passing reaches the target; the segment below
 * it is strictly rising there, so the interpolation is well defined.
 */
export function interpD(target: number, sizes: ArrayLike<number>, passing: ArrayLike<number>): number | null {
  const n = Math.min(sizes.length, passing.length);
  if (n === 0) return null;
  if (passing[0] >= target) return passing[0] > 0 || target <= 0 ? sizes[0] : null;
  for (let i = 1; i < n; i++) {
    const y1 = passing[i];
    if (y1 < target) continue;
    const y0 = passing[i - 1];
    const t = (target - y0) / (y1 - y0);
    const l0 = Math.log10(sizes[i - 1]);
    const l1 = Math.log10(sizes[i]);
    return Math.pow(10, l0 + t * (l1 - l0));
  }
  return null;
}

/**
 * Full analysis of a per-level retained-mass vector (LEVELS order).
 * D values, Uc and Uc' come from the plotted (whole-sample) curve.
 * Classification is a simplified JGS 0051 for coarse soil (fines = 0 here):
 *   - 石分 (>= 75 mm) is excluded from the soil fraction and reported apart;
 *     石分 >= 50 % -> 岩石質材料 {R}; 0 < 石分 < 50 % -> 石まじり ... {..-R}.
 *   - 礫分 (2-75 mm) > 砂分 (0.075-2 mm): 礫質土 — 砂分 < 15 % -> 礫 {G}, else 砂礫 {GS}
 *     otherwise 砂質土 — 礫分 < 15 % -> 砂 {S}, else 礫質砂 {SG}
 *   - grading suffix: Uc >= 10 -> W (粒径幅の広い), else P (分級された).
 * wellGraded uses the JGS "粒径幅の広い" criterion: Uc >= 10 and 1 <= Uc' <= sqrt(Uc).
 */
export function computeGrading(levelMass: ArrayLike<number>): GradingResult {
  const nLv = Math.min(levelMass.length, LEVELS.length);
  let total = 0, sand = 0, gravel = 0, stone = 0;
  for (let i = 0; i < nLv; i++) {
    const m = levelMass[i] > 0 ? levelMass[i] : 0;
    total += m;
    const lo = LEVEL_LOWER_MM[i];
    if (lo >= STONE_MIN) stone += m;
    else if (lo >= GRAVEL_MIN) gravel += m;
    else if (lo >= SAND_MIN) sand += m;
  }

  const passing: number[] = new Array(SIEVE_POINTS_MM.length).fill(0);
  const empty = !(total > 1e-9);
  if (!empty) {
    for (let k = 1; k < SIEVE_POINTS_MM.length; k++) {
      const D = SIEVE_POINTS_MM[k];
      let m = 0;
      for (let i = 0; i < nLv; i++) if (LEVELS[i].upperSieveMM <= D + 1e-9 && levelMass[i] > 0) m += levelMass[i];
      passing[k] = Math.min(100, (m / total) * 100);
    }
    // P(D) at the finest retaining sieve is 0 by construction (index 0)
  }

  const d10 = empty ? null : interpD(10, SIEVE_POINTS_MM, passing);
  const d30 = empty ? null : interpD(30, SIEVE_POINTS_MM, passing);
  const d50 = empty ? null : interpD(50, SIEVE_POINTS_MM, passing);
  const d60 = empty ? null : interpD(60, SIEVE_POINTS_MM, passing);
  const uc = d10 !== null && d60 !== null && d10 > 0 ? d60 / d10 : null;
  const ucp = d10 !== null && d30 !== null && d60 !== null && d10 > 0 && d60 > 0 ? (d30 * d30) / (d10 * d60) : null;
  const wellGraded = uc !== null && ucp !== null && uc >= 10 && ucp >= 1 && ucp <= Math.sqrt(uc);

  const soil = sand + gravel;
  const gravelPct = soil > 1e-9 ? (gravel / soil) * 100 : null;
  const sandPct = soil > 1e-9 ? (sand / soil) * 100 : null;
  const stonePct = empty ? 0 : (stone / total) * 100;

  let symbol = '';
  let label = '----';
  if (!empty) {
    if (stonePct >= 50 || gravelPct === null || sandPct === null) {
      symbol = 'R';
      label = '岩石質材料 (R)';
    } else {
      let base: string, name: string;
      if (gravelPct > sandPct) {
        if (sandPct < 15) { base = 'G'; name = '礫'; } else { base = 'GS'; name = '砂礫'; }
      } else {
        if (gravelPct < 15) { base = 'S'; name = '砂'; } else { base = 'SG'; name = '礫質砂'; }
      }
      const w = uc !== null && uc >= 10;
      const gradeName = uc === null ? '' : w ? '粒径幅の広い' : '分級された';
      const sfx = uc === null ? '' : w ? 'W' : 'P';
      const stoneMix = stonePct > 1e-6;
      symbol = base + sfx + (stoneMix ? '-R' : '');
      label = `${stoneMix ? '石まじり' : ''}${gradeName}${name} (${symbol})`;
    }
  }

  return { total, empty, passing, d10, d30, d50, d60, uc, ucp, gravelPct, sandPct, stonePct, symbol, label, wellGraded };
}

// ---------------------------------------------------------------
// Public summary
// ---------------------------------------------------------------

export interface GradingSummary {
  d10: number | null;
  d30: number | null;
  d50: number | null;
  d60: number | null;
  /** 均等係数 Uc = D60/D10 */
  uc: number | null;
  /** 曲率係数 Uc' = D30^2/(D10*D60) */
  ucp: number | null;
  /** short classification label, e.g. "粒径幅の広い礫 (GW)" or "----" */
  label: string;
  /** true when the current distribution counts as well graded */
  wellGraded: boolean;
}

let latest: GradingResult = computeGrading([]);

/** Summary of the most recent updateChart() input (for HUD / game-over screen). */
export function getGradingSummary(): GradingSummary {
  const r = latest;
  return { d10: r.d10, d30: r.d30, d50: r.d50, d60: r.d60, uc: r.uc, ucp: r.ucp, label: r.label, wellGraded: r.wellGraded };
}

// ---------------------------------------------------------------
// View
// ---------------------------------------------------------------

const SVG_NS = 'http://www.w3.org/2000/svg';
const X_MIN = 0.5;
const X_MAX = 200;
const LOG_MIN = Math.log10(X_MIN);
const LOG_SPAN = Math.log10(X_MAX) - LOG_MIN;

const C = {
  bg: '#0d1631',
  plot: '#111c3b',
  grid: 'rgba(190,205,255,0.10)',
  gridMajor: 'rgba(190,205,255,0.22)',
  axis: '#8d9bc0',
  text: '#c8d2ec',
  textDim: '#8e9aba',
  curve: '#ff9a3c',
  curveCasing: '#0d1631',
  point: '#fff4e6',
};

/** Soil particle classes (JIS A 1204 / JGS 0051) drawn as a strip + tinted columns. */
const BANDS = [
  { name: '砂', short: '砂', en: 'Sand', lo: SAND_MIN, hi: GRAVEL_MIN, fill: '#e3d3ae', ink: '#3b2c14' },
  { name: '細礫', short: '細', en: 'Fine G', lo: GRAVEL_MIN, hi: 4.75, fill: '#c9b083', ink: '#2e210e' },
  { name: '中礫', short: '中', en: 'Med. G', lo: 4.75, hi: 19, fill: '#a8875a', ink: '#fff7ea' },
  { name: '粗礫', short: '粗', en: 'Coarse G', lo: 19, hi: STONE_MIN, fill: '#7e5e38', ink: '#fff3e0' },
  { name: '石分', short: '石', en: 'Stone', lo: STONE_MIN, hi: 1e9, fill: '#5a5560', ink: '#f2eef8' },
];

const D_GUIDES = [
  { key: 'd10' as const, pct: 10, sub: '\u2081\u2080', color: '#4fc3f7' },
  { key: 'd30' as const, pct: 30, sub: '\u2083\u2080', color: '#7ce38b' },
  { key: 'd50' as const, pct: 50, sub: '\u2085\u2080', color: '#c9a0ff' },
  { key: 'd60' as const, pct: 60, sub: '\u2086\u2080', color: '#ff7a90' },
];

/** Label priority for x ticks: band boundaries first, then the rest (thinned when narrow). */
const X_TICK_PRIORITY = [2, 4.75, 19, 75, 0.75, 9.5, 37.5, 150, 26.5, 53, 100];

type SvgEl = SVGElement;

function el<K extends keyof SVGElementTagNameMap>(tag: K, attrs: Record<string, string | number>, parent?: Element): SVGElementTagNameMap[K] {
  const e = document.createElementNS(SVG_NS, tag);
  for (const k in attrs) e.setAttribute(k, String(attrs[k]));
  if (parent) parent.appendChild(e);
  return e;
}

/** Set an attribute only when its string value changed (avoids style recalcs). */
function sa(e: Element, name: string, v: string | number) {
  const s = typeof v === 'number' ? fmt(v) : v;
  if (e.getAttribute(name) !== s) e.setAttribute(name, s);
}
function show(e: SvgEl, on: boolean) {
  sa(e, 'display', on ? 'inline' : 'none');
}
function setText(e: Node, s: string) {
  if (e.textContent !== s) e.textContent = s;
}
function fmt(v: number): string {
  return (Math.round(v * 10) / 10).toString();
}
function fmtMM(d: number | null): string {
  if (d === null) return '--';
  return d >= 10 ? d.toFixed(1) : d.toFixed(2);
}
function fmtNum(v: number | null): string {
  if (v === null || !isFinite(v)) return '--';
  return v >= 100 ? v.toFixed(0) : v.toFixed(2);
}
function fmtPct(v: number | null): string {
  return v === null ? '--' : `${Math.round(v)}%`;
}
/** Rough text advance in px (digits/latin ~0.58em, CJK 1em, subscripts ~0.5em). */
function textW(s: string, fs: number): number {
  let w = 0;
  for (const ch of s) {
    const c = ch.charCodeAt(0);
    w += c > 0x2e80 ? 1 : c >= 0x2080 && c <= 0x2089 ? 0.5 : ch === '.' || ch === ' ' ? 0.32 : 0.6;
  }
  return w * fs;
}

interface View {
  svg: SVGSVGElement;
  bg: SVGRectElement;
  plotBg: SVGRectElement;
  clipRect: SVGRectElement;
  bandCols: SVGRectElement[];
  bandStrip: SVGRectElement[];
  bandText: SVGTextElement[];
  bandSep: SVGLineElement[];
  yGrid: SVGLineElement[];
  yLabels: SVGTextElement[];
  xGrid: SVGLineElement[];
  xLabels: SVGTextElement[];
  axes: SVGPathElement;
  xTitle: SVGTextElement;
  yTitle: SVGTextElement;
  area: SVGPathElement;
  casing: SVGPathElement;
  line: SVGPathElement;
  pts: SVGCircleElement[];
  dGroup: SVGGElement;
  dTop: SVGGElement;
  dH: SVGLineElement[];
  dV: SVGLineElement[];
  dDot: SVGCircleElement[];
  dText: SVGTextElement[];
  emptyText: SVGTextElement;
}

let view: View | null = null;
let paramsTarget: HTMLElement | null = null;
let ro: ResizeObserver | null = null;

// layout
let W = 0, H = 0, fs = 12;
let pl = 0, pr = 0, pt = 0, pb = 0; // plot box (left, right, top, bottom)

// curve state (displayed = tween of from -> target)
const nPts = SIEVE_POINTS_MM.length;
const shown = new Float64Array(nPts);
const from = new Float64Array(nPts);
const target = new Float64Array(nPts);
let hasCurve = false;
let tweenStart = 0;
let tweenRaf = 0;
const TWEEN_MS = 320;
const reduceMotion = typeof matchMedia === 'function' && matchMedia('(prefers-reduced-motion: reduce)').matches;

const xOf = (mm: number) => pl + ((Math.log10(mm) - LOG_MIN) / LOG_SPAN) * (pr - pl);
const yOf = (pct: number) => pb - (pct / 100) * (pb - pt);

function buildView(container: HTMLElement): View {
  const uid = 'gc' + Math.random().toString(36).slice(2, 7);
  const svg = el('svg', {
    role: 'img', 'aria-label': '粒径加積曲線 / Grading curve',
    'font-family': "system-ui,-apple-system,'Hiragino Sans','Hiragino Kaku Gothic ProN','Noto Sans JP','Segoe UI',sans-serif",
    'text-rendering': 'geometricPrecision',
  });
  const defs = el('defs', {}, svg);
  const grad = el('linearGradient', { id: uid + 'a', x1: 0, y1: 0, x2: 0, y2: 1 }, defs);
  el('stop', { offset: '0', 'stop-color': C.curve, 'stop-opacity': 0.42 }, grad);
  el('stop', { offset: '1', 'stop-color': C.curve, 'stop-opacity': 0.06 }, grad);
  const clip = el('clipPath', { id: uid + 'c' }, defs);
  const clipRect = el('rect', { x: 0, y: 0, width: 0, height: 0 }, clip);
  const style = el('style', {}, svg);
  style.textContent =
    `.t{fill:${C.text}}.td{fill:${C.textDim}}` +
    `.halo{paint-order:stroke;stroke:${C.bg};stroke-width:3.5px;stroke-linejoin:round}` +
    `.dg{stroke-dasharray:4 3;stroke-width:1.3;opacity:.85}`;

  const bg = el('rect', { x: 0, y: 0, rx: 8, fill: C.bg }, svg);
  const plotBg = el('rect', { fill: C.plot }, svg);
  const gBands = el('g', { 'clip-path': `url(#${uid}c)` }, svg);
  const bandCols = BANDS.map((b, i) => el('rect', { fill: b.fill, opacity: i % 2 ? 0.09 : 0.05 }, gBands));
  const gGrid = el('g', { 'shape-rendering': 'crispEdges' }, svg);
  const yGrid: SVGLineElement[] = [];
  for (let p = 0; p <= 100; p += 10) yGrid.push(el('line', { stroke: p % 50 === 0 ? C.gridMajor : C.grid, 'stroke-width': 1 }, gGrid));
  const xGrid = SIEVE_POINTS_MM.map(() => el('line', { stroke: C.grid, 'stroke-width': 1 }, gGrid));
  const bandSep = BANDS.slice(1).map(() => el('line', { stroke: 'rgba(230,210,170,0.35)', 'stroke-width': 1 }, gGrid));
  const bandStrip = BANDS.map(b => el('rect', { fill: b.fill }, svg));
  const bandText = BANDS.map(b => {
    const t = el('text', { 'text-anchor': 'middle', 'dominant-baseline': 'central', fill: b.ink, 'font-weight': 700 }, svg);
    t.appendChild(document.createTextNode(b.name));
    el('title', {}, t).textContent = `${b.name} / ${b.en}`;
    return t;
  });
  const axes = el('path', { fill: 'none', stroke: C.axis, 'stroke-width': 1.2, 'shape-rendering': 'crispEdges' }, svg);
  const yLabels: SVGTextElement[] = [];
  for (let p = 0; p <= 100; p += 10) {
    const t = el('text', { class: 'td', 'text-anchor': 'end', 'dominant-baseline': 'central' }, svg);
    t.textContent = String(p);
    yLabels.push(t);
  }
  const xLabels = SIEVE_POINTS_MM.map(s => {
    const t = el('text', { class: 'td', 'text-anchor': 'middle', 'dominant-baseline': 'hanging' }, svg);
    t.textContent = String(s);
    return t;
  });
  const xTitle = el('text', { class: 't', 'text-anchor': 'middle', 'font-weight': 600 }, svg);
  xTitle.textContent = '粒径 (mm)';
  const yTitle = el('text', { class: 't', 'text-anchor': 'middle', 'font-weight': 600, 'dominant-baseline': 'central' }, svg);

  const gCurve = el('g', { 'clip-path': `url(#${uid}c)` }, svg);
  const area = el('path', { fill: `url(#${uid}a)`, stroke: 'none' }, gCurve);
  const dGroup = el('g', {}, svg);
  const dH = D_GUIDES.map(g => el('line', { class: 'dg', stroke: g.color }, dGroup));
  const dV = D_GUIDES.map(g => el('line', { class: 'dg', stroke: g.color }, dGroup));
  const casing = el('path', { fill: 'none', stroke: C.curveCasing, 'stroke-linejoin': 'round', 'stroke-linecap': 'round', opacity: 0.85 }, svg);
  const line = el('path', { fill: 'none', stroke: C.curve, 'stroke-linejoin': 'round', 'stroke-linecap': 'round' }, svg);
  const gPts = el('g', { fill: C.point, stroke: C.curve }, svg);
  const pts = SIEVE_POINTS_MM.map(() => el('circle', { r: 3 }, gPts));
  const dTop = el('g', {}, svg);
  const dDot = D_GUIDES.map(g => el('circle', { fill: g.color, stroke: C.bg, 'stroke-width': 1.6 }, dTop));
  const dText = D_GUIDES.map(g => el('text', { class: 'halo', fill: g.color, 'font-weight': 700 }, dTop));
  const emptyText = el('text', { class: 'td halo', 'font-weight': 600, 'text-anchor': 'middle', 'dominant-baseline': 'central' }, svg);
  emptyText.textContent = '粒子を落としてください';
  el('title', {}, emptyText).textContent = 'Drop particles to build the curve';

  container.appendChild(svg);
  return { svg, bg, plotBg, clipRect, bandCols, bandStrip, bandText, bandSep, yGrid, yLabels, xGrid, xLabels, axes, xTitle, yTitle, area, casing, line, pts, dGroup, dTop, dH, dV, dDot, dText, emptyText };
}

/** Static geometry (frame, grid, bands, tick labels) for the current W x H. */
function layout() {
  const v = view;
  if (!v || W < 40 || H < 40) return;
  fs = Math.max(11, Math.min(17, Math.round(Math.min(W / 23, H / 16))));
  // compact: short strips (phone portrait) — x title shares the tick row
  const compact = H < 210;
  const stripH = compact ? fs + 4 : fs + 8;
  const tickRow = fs + 5;
  const titleRow = compact ? 0 : fs + 6;
  const yLabW = textW('100', fs) + 6;
  pl = Math.round(4 + fs + 6 + yLabW);
  pr = Math.round(W - Math.max(8, fs * 0.6));
  pt = Math.round((compact ? 2 : 4) + stripH + 4);
  pb = Math.round(H - 4 - tickRow - titleRow);
  if (pr - pl < 30 || pb - pt < 30) return;

  sa(v.svg, 'viewBox', `0 0 ${W} ${H}`);
  sa(v.svg, 'font-size', fs);
  sa(v.bg, 'width', W); sa(v.bg, 'height', H);
  sa(v.plotBg, 'x', pl); sa(v.plotBg, 'y', pt); sa(v.plotBg, 'width', pr - pl); sa(v.plotBg, 'height', pb - pt);
  const clip = v.clipRect;
  // a little headroom so the curve stroke/points at 100% are not cut
  sa(clip, 'x', pl); sa(clip, 'y', pt - 6); sa(clip, 'width', pr - pl + 6); sa(clip, 'height', pb - pt + 6);
  sa(v.axes, 'd', `M${pl + 0.5} ${pt}V${pb + 0.5}H${pr}`);

  // bands
  BANDS.forEach((b, i) => {
    const x0 = xOf(Math.max(b.lo, X_MIN));
    const x1 = xOf(Math.min(b.hi, X_MAX));
    const vis = x1 - x0 > 1;
    show(v.bandCols[i], vis); show(v.bandStrip[i], vis);
    sa(v.bandCols[i], 'x', x0); sa(v.bandCols[i], 'y', pt); sa(v.bandCols[i], 'width', Math.max(0, x1 - x0)); sa(v.bandCols[i], 'height', pb - pt);
    sa(v.bandStrip[i], 'x', x0 + (i ? 0.5 : 0)); sa(v.bandStrip[i], 'y', pt - stripH - 3);
    sa(v.bandStrip[i], 'width', Math.max(0, x1 - x0 - (i ? 0.5 : 0))); sa(v.bandStrip[i], 'height', stripH);
    const bw = x1 - x0;
    const txt = textW(b.name, fs) + 4 <= bw ? b.name : b.short;
    setText(v.bandText[i].firstChild!, txt);
    show(v.bandText[i], vis && textW(txt, fs) + 2 <= bw);
    sa(v.bandText[i], 'x', (x0 + x1) / 2); sa(v.bandText[i], 'y', pt - 3 - stripH / 2);
    if (i > 0) {
      const sx = Math.round(x0) + 0.5;
      const s = v.bandSep[i - 1];
      sa(s, 'x1', sx); sa(s, 'x2', sx); sa(s, 'y1', pt); sa(s, 'y2', pb);
    }
  });

  // y grid + labels (thin labels when short)
  const ph = pb - pt;
  const step = ph / 5 >= fs * 1.3 ? 20 : ph / 2 >= fs * 1.3 ? 50 : 100;
  for (let k = 0; k <= 10; k++) {
    const p = k * 10;
    const y = Math.round(yOf(p)) + 0.5;
    const g = v.yGrid[k];
    sa(g, 'x1', pl); sa(g, 'x2', pr); sa(g, 'y1', y); sa(g, 'y2', y);
    show(g, p % (step >= 50 ? 25 : 10) === 0 || p % 50 === 0);
    const t = v.yLabels[k];
    sa(t, 'x', pl - 5); sa(t, 'y', y);
    show(t, p % step === 0);
  }

  // x grid + labels (greedy thinning by priority)
  const placed: [number, number][] = [];
  const gap = fs * 0.45;
  const labelOn = new Map<number, boolean>();
  const xTitleW = textW('粒径 (mm)', fs) + 2;
  if (compact) placed.push([W - 3 - xTitleW - gap, W]);
  for (const s of X_TICK_PRIORITY) {
    const x = xOf(s);
    const w = textW(String(s), fs);
    let a = x - w / 2, b = x + w / 2;
    if (a < pl - yLabW * 0.5 || b > W - 2) { labelOn.set(s, false); continue; }
    a -= gap; b += gap;
    const hit = placed.some(([c, d]) => a < d && b > c);
    labelOn.set(s, !hit);
    if (!hit) placed.push([a, b]);
  }
  SIEVE_POINTS_MM.forEach((s, i) => {
    const x = Math.round(xOf(s)) + 0.5;
    const g = v.xGrid[i];
    sa(g, 'x1', x); sa(g, 'x2', x); sa(g, 'y1', pt); sa(g, 'y2', pb);
    const t = v.xLabels[i];
    sa(t, 'x', x); sa(t, 'y', pb + 4);
    show(t, labelOn.get(s) === true);
  });

  if (compact) {
    sa(v.xTitle, 'text-anchor', 'end'); sa(v.xTitle, 'dominant-baseline', 'hanging');
    sa(v.xTitle, 'x', W - 3); sa(v.xTitle, 'y', pb + 4);
  } else {
    sa(v.xTitle, 'text-anchor', 'middle'); sa(v.xTitle, 'dominant-baseline', 'auto');
    sa(v.xTitle, 'x', (pl + pr) / 2); sa(v.xTitle, 'y', H - 6);
  }
  const yt = textW('通過質量百分率 (%)', fs) <= ph - 6 ? '通過質量百分率 (%)' : '通過率 (%)';
  setText(v.yTitle, yt);
  const ytx = 4 + fs / 2 + 1, yty = (pt + pb) / 2;
  sa(v.yTitle, 'x', ytx); sa(v.yTitle, 'y', yty);
  sa(v.yTitle, 'transform', `rotate(-90 ${fmt(ytx)} ${fmt(yty)})`);
  sa(v.emptyText, 'x', (pl + pr) / 2); sa(v.emptyText, 'y', (pt + pb) / 2);
  const ew = textW('粒子を落としてください', fs);
  sa(v.emptyText, 'font-size', ew > pr - pl - 8 ? Math.max(9, Math.floor(fs * (pr - pl - 8) / ew)) : fs);

  const lw = fs >= 15 ? 3.4 : fs >= 13 ? 3 : 2.5;
  sa(v.line, 'stroke-width', lw);
  sa(v.casing, 'stroke-width', lw + 3);
  v.pts.forEach(c => { sa(c, 'r', lw + 0.6); sa(c, 'stroke-width', 1.6); });
  v.dDot.forEach(c => sa(c, 'r', lw + 1.8));

  drawCurve();
}

/** Curve, area, points and D guides from `shown`. Called per tween frame. */
function drawCurve() {
  const v = view;
  if (!v || pr - pl < 30 || pb - pt < 30) return;
  show(v.emptyText, !hasCurve);
  for (const e of [v.area, v.casing, v.line, v.dGroup, v.dTop] as SvgEl[]) show(e, hasCurve);
  v.pts.forEach(c => show(c, hasCurve));
  if (!hasCurve) return;

  let d = '';
  for (let i = 0; i < nPts; i++) {
    const x = xOf(SIEVE_POINTS_MM[i]);
    const y = yOf(shown[i]);
    d += (i ? 'L' : 'M') + fmt(x) + ' ' + fmt(y);
    const c = v.pts[i];
    sa(c, 'cx', x); sa(c, 'cy', y);
  }
  sa(v.line, 'd', d);
  sa(v.casing, 'd', d);
  sa(v.area, 'd', `${d}L${fmt(xOf(SIEVE_POINTS_MM[nPts - 1]))} ${pb}L${fmt(xOf(SIEVE_POINTS_MM[0]))} ${pb}Z`);

  // D guides from the displayed curve (stays glued to it during the tween)
  const withValues = pr - pl >= 230;
  // fewer on-chart labels when short (params text repeats them, colour-keyed)
  const ph = pb - pt;
  const labelPcts = ph >= 140 ? [10, 30, 50, 60] : ph >= 95 ? [10, 30, 60] : ph >= 60 ? [10, 60] : [];
  const labels: { i: number; x: number; y: number; w: number; anchor: 'start' | 'end'; mx: number; my: number }[] = [];
  D_GUIDES.forEach((g, i) => {
    const dv = interpD(g.pct, SIEVE_POINTS_MM, shown);
    const on = dv !== null;
    show(v.dH[i], on); show(v.dV[i], on); show(v.dDot[i], on);
    if (!on) { show(v.dText[i], false); return; }
    const mx = xOf(dv), my = yOf(g.pct);
    sa(v.dH[i], 'x1', pl); sa(v.dH[i], 'x2', mx); sa(v.dH[i], 'y1', my); sa(v.dH[i], 'y2', my);
    sa(v.dV[i], 'x1', mx); sa(v.dV[i], 'x2', mx); sa(v.dV[i], 'y1', my); sa(v.dV[i], 'y2', pb);
    sa(v.dDot[i], 'cx', mx); sa(v.dDot[i], 'cy', my);
    const s = withValues ? `D${g.sub} ${fmtMM(dv)}` : `D${g.sub}`;
    setText(v.dText[i], s);
    const showLbl = labelPcts.includes(g.pct);
    show(v.dText[i], showLbl);
    if (showLbl) labels.push({ i, x: 0, y: 0, w: textW(s, fs), anchor: 'end', mx, my });
  });

  // Labels sit to the upper-left of their marker (the empty side of a rising
  // curve); flip to the right when they would leave the plot. Then relax
  // vertically so overlapping boxes keep >= one line of separation.
  const lh = fs + 1;
  for (const L of labels) {
    if (L.mx - 7 - L.w >= pl + 2) {
      L.anchor = 'end'; L.x = L.mx - 7; L.y = L.my - 4;
    } else {
      // no room on the left: below-right of the marker (under the curve)
      L.anchor = 'start'; L.x = Math.min(L.mx + 6, pr - L.w); L.y = Math.min(L.my + fs + 2, pb - 3);
    }
  }
  const box = (L: typeof labels[0]) => (L.anchor === 'end' ? [L.x - L.w, L.x] : [L.x, L.x + L.w]);
  // labels are in pct-ascending order -> y descending on screen
  for (let k = 1; k < labels.length; k++) {
    for (let j = 0; j < k; j++) {
      const [a0, a1] = box(labels[k]);
      const [b0, b1] = box(labels[j]);
      if (a0 < b1 + 2 && a1 > b0 - 2 && labels[k].y > labels[j].y - lh) labels[k].y = labels[j].y - lh;
    }
  }
  // keep inside the plot; if pushed past the top, shift the stack down
  const minY = pt + fs - 1;
  let shift = 0;
  for (const L of labels) shift = Math.max(shift, minY - L.y);
  if (shift > 0) for (const L of labels) L.y += shift;
  for (const L of labels) {
    const t = v.dText[L.i];
    sa(t, 'text-anchor', L.anchor);
    sa(t, 'x', L.x); sa(t, 'y', Math.min(L.y, pb - 3));
  }
}

function tweenFrame(now: number) {
  tweenRaf = 0;
  // Start the clock on the first frame: the rAF timestamp is the frame start
  // and can precede a performance.now() taken in updateChart(), which would
  // give t < 0 and an eased value < 0 (curve jumping backwards).
  if (tweenStart < 0) tweenStart = now;
  const t = Math.max(0, Math.min(1, (now - tweenStart) / TWEEN_MS));
  const e = 1 - Math.pow(1 - t, 3);
  for (let i = 0; i < nPts; i++) shown[i] = from[i] + (target[i] - from[i]) * e;
  drawCurve();
  if (t < 1) tweenRaf = requestAnimationFrame(tweenFrame);
}

// ---------------------------------------------------------------
// Params text (built once; only textContent changes)
// ---------------------------------------------------------------

interface ParamsView {
  d: HTMLElement[];
  uc: HTMLElement;
  ucp: HTMLElement;
  label: HTMLElement;
  gravel: HTMLElement;
  sand: HTMLElement;
  stone: HTMLElement;
}
let pv: ParamsView | null = null;

function buildParams(host: HTMLElement): ParamsView {
  host.textContent = '';
  const item = (parent: HTMLElement, key: string, color: string | null, title: string) => {
    const s = document.createElement('span');
    s.style.cssText = 'display:inline-block;white-space:nowrap;margin-right:.9em';
    s.title = title;
    const k = document.createElement('span');
    k.textContent = key + ' ';
    if (color) { k.style.color = color; k.style.fontWeight = '700'; }
    const val = document.createElement('b');
    val.style.color = '#eef2ff';
    val.style.fontWeight = '600';
    val.textContent = '--';
    s.append(k, val);
    parent.appendChild(s);
    return val;
  };
  const row1 = document.createElement('div');
  const d = D_GUIDES.filter(g => g.pct !== 50).map(g => item(row1, `D${g.sub}`, g.color, `D${g.pct} (mm): ${g.pct}% 通過粒径 / ${g.pct}% passing size`));
  const uc = item(row1, 'Uc', null, '均等係数 Uc = D60/D10 / coefficient of uniformity');
  const ucp = item(row1, 'Uc\u2032', null, "曲率係数 Uc' = D30²/(D10·D60) / coefficient of curvature");
  const label = document.createElement('div');
  label.style.cssText = 'font-weight:700;color:#ffcf99;margin:.15em 0';
  label.title = '簡易判定 (JGS 0051 簡略) / simplified classification';
  const row3 = document.createElement('div');
  const gravel = item(row3, '礫G', null, '礫分 2–75mm (土質分に対する%) / gravel fraction of soil < 75mm');
  const sand = item(row3, '砂S', null, '砂分 0.075–2mm (土質分に対する%) / sand fraction of soil < 75mm');
  const stone = item(row3, '石R', null, '石分 ≥75mm (全体に対する%) / stone fraction of whole sample');
  const note = document.createElement('span');
  note.style.cssText = 'display:inline-block;white-space:nowrap;opacity:.65;font-size:.9em';
  note.textContent = '簡易判定 / simplified';
  row3.appendChild(note);
  host.append(row1, label, row3);
  return { d, uc, ucp, label, gravel, sand, stone };
}

function renderParams(r: GradingResult) {
  if (!pv) return;
  const ds = [r.d10, r.d30, r.d60];
  pv.d.forEach((e, i) => setText(e, ds[i] === null ? '--' : `${fmtMM(ds[i])}mm`));
  setText(pv.uc, fmtNum(r.uc));
  setText(pv.ucp, fmtNum(r.ucp));
  // non-breaking hyphen keeps symbols like (GW-R) on one line
  setText(pv.label, r.empty ? '土の種類 / Soil: ----' : `${r.label.replace(/-/g, '\u2011')}${r.wellGraded ? ' ★良配合' : ''}`);
  const col = r.empty ? '#8e9aba' : r.wellGraded ? '#8ef0a0' : '#ffcf99';
  if (pv.label.dataset.c !== col) {
    // write style/title only when the state flips (updateChart runs ~2-3 Hz)
    pv.label.dataset.c = col;
    pv.label.style.color = col;
    pv.label.title = r.wellGraded
      ? '粒度配合が良い: Uc≥10 かつ 1≤Uc′≤√Uc / well graded (simplified JGS)'
      : '簡易判定 (JGS 0051 簡略) / simplified classification';
  }
  setText(pv.gravel, fmtPct(r.gravelPct));
  // complement of the rounded gravel share so 礫 + 砂 always reads 100 %
  setText(pv.sand, r.sandPct === null || r.gravelPct === null ? '--' : `${100 - Math.round(r.gravelPct)}%`);
  setText(pv.stone, r.empty ? '--' : fmtPct(r.stonePct));
}

// ---------------------------------------------------------------
// Public API
// ---------------------------------------------------------------

/** Mount the chart into `container`; grading parameters text goes to `paramsEl`. */
export function initChart(container: HTMLElement, paramsEl: HTMLElement) {
  if (ro) ro.disconnect();
  if (tweenRaf) cancelAnimationFrame(tweenRaf);
  tweenRaf = 0;
  container.textContent = '';
  paramsTarget = paramsEl;
  view = buildView(container);
  pv = buildParams(paramsTarget);
  renderParams(latest);
  const r0 = container.getBoundingClientRect();
  W = Math.round(r0.width); H = Math.round(r0.height);
  layout();
  if (typeof ResizeObserver === 'function') {
    ro = new ResizeObserver(entries => {
      const cr = entries[entries.length - 1].contentRect;
      const w = Math.round(cr.width), h = Math.round(cr.height);
      if (w === W && h === H) return;
      W = w; H = h;
      layout();
    });
    ro.observe(container);
  }
}

/**
 * Redraw from per-level retained mass (index = level, LEVELS order).
 * Cheap to call; callers may still throttle.
 */
export function updateChart(levelMass: ArrayLike<number>) {
  const r = computeGrading(levelMass);
  latest = r;
  renderParams(r);
  if (!view) return;

  if (r.empty) {
    hasCurve = false;
    if (tweenRaf) { cancelAnimationFrame(tweenRaf); tweenRaf = 0; }
    drawCurve();
    return;
  }
  let changed = false;
  for (let i = 0; i < nPts; i++) if (Math.abs(target[i] - r.passing[i]) > 1e-6) { changed = true; break; }
  if (hasCurve && !changed) return;
  for (let i = 0; i < nPts; i++) target[i] = r.passing[i];
  if (!hasCurve || reduceMotion) {
    // first appearance: snap (nothing meaningful to animate from)
    hasCurve = true;
    shown.set(target);
    if (tweenRaf) { cancelAnimationFrame(tweenRaf); tweenRaf = 0; }
    drawCurve();
    return;
  }
  from.set(shown);
  tweenStart = -1;
  if (!tweenRaf) tweenRaf = requestAnimationFrame(tweenFrame);
}
