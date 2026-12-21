// ================================================================
// Procedural material textures — ONE deterministic texture set shared by
// every backend (WebGPU / WebGL / Canvas2D) and the DOM "next" preview, so
// particles look the same everywhere.
//
// - Everything is seeded (integer hashes / mulberry32); no Math.random.
// - Albedo cells are opaque squares (the disc is masked at draw time) and
//   rotate with the particle. Lighting cells (soft key light from the
//   top-left, rim darkening, small specular) are premultiplied RGBA layers
//   that are composited UNROTATED on top (world-space light).
// - Cells are power-of-two squares packed buddy-style into a 2048² atlas, so
//   every mip level of a cell is an aligned sub-rect. The full mip chain is
//   built on the CPU (WebGPU has no generateMipmap; WebGL gets the very same
//   data). Canvas2D builds sprites from the same mips.
// - Small levels are generated synchronously at start-up; large ones are
//   generated incrementally (pump()) long before they can appear in play.
// ================================================================

import { LEVELS, GAME_W, GAME_H, WALL_T, CL, CR, CB } from './constants';

export const ATLAS_SIZE = 2048;
export const ATLAS_MIPS = 12; // 2048 .. 1

// ---------------------------------------------------------------
// Seeded randomness / noise
// ---------------------------------------------------------------

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** 32-bit integer hash of two ints -> [0, 1). */
export function hash01(a: number, b: number): number {
  let h = Math.imul(a ^ 0x9E3779B9, 0x85EBCA6B) ^ Math.imul((b + 0x632BE5AB) | 0, 0xC2B2AE35);
  h ^= h >>> 15; h = Math.imul(h, 0x2C1B3C6D);
  h ^= h >>> 12; h = Math.imul(h, 0x297A2D39);
  h ^= h >>> 15;
  return (h >>> 0) / 4294967296;
}

const LAT = new Float32Array(256 * 256);
{
  const rnd = mulberry32(0x5EED1234);
  for (let i = 0; i < LAT.length; i++) LAT[i] = rnd();
}

function vnoise(x: number, y: number): number {
  const xf = Math.floor(x), yf = Math.floor(y);
  let tx = x - xf, ty = y - yf;
  tx = tx * tx * (3 - 2 * tx);
  ty = ty * ty * (3 - 2 * ty);
  const xi = xf & 255, yi = yf & 255;
  const xj = (xi + 1) & 255, yj = (yi + 1) & 255;
  const a = LAT[(yi << 8) | xi], b = LAT[(yi << 8) | xj];
  const c = LAT[(yj << 8) | xi], d = LAT[(yj << 8) | xj];
  return a + (b - a) * tx + (c - a) * ty + (a - b - c + d) * tx * ty;
}

function fbm(x: number, y: number, oct: number): number {
  let s = 0, amp = 0.5, norm = 0;
  for (let o = 0; o < oct; o++) {
    s += amp * vnoise(x, y);
    norm += amp;
    x = x * 2.03 + 17.13; y = y * 2.03 + 9.71;
    amp *= 0.5;
  }
  return s / norm;
}

function smoothstep(e0: number, e1: number, x: number): number {
  let t = (x - e0) / (e1 - e0);
  t = t < 0 ? 0 : t > 1 ? 1 : t;
  return t * t * (3 - 2 * t);
}

export function hexToRgb01(hex: string): [number, number, number] {
  const n = parseInt(hex.slice(1), 16);
  return [((n >> 16) & 255) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255];
}

// ---------------------------------------------------------------
// Materials
// ---------------------------------------------------------------

const enum Kind { Sand = 0, Pebble = 1, Rock = 2 }

interface Material {
  kind: Kind;
  /** low-frequency brightness variation */
  mottle: number;
  /** secondary tint (mixed by a second noise field) */
  tint: [number, number, number];
  tintAmt: number;
  /** mineral speckles per 100 world-unit² */
  speckle: number;
  /** speckle radius in world units */
  speckleR: number;
  /** quartz / feldspar / mafic / oxide weights */
  minerals: [number, number, number, number];
  /** sedimentary banding strength */
  bands: number;
  /** vein strength (0 = none) */
  veins: number;
  /** number of cracks */
  cracks: number;
  /** pits per 100 world-unit² */
  pits: number;
  /** fine grain noise amplitude */
  grain: number;
  /** chipped / weathered rim darkening */
  rim: number;
}

const MATERIALS: Material[] = [
  // 0 砂 — sand aggregate (handled by genSand)
  { kind: Kind.Sand, mottle: 0.10, tint: [0.80, 0.62, 0.40], tintAmt: 0.2, speckle: 0, speckleR: 0, minerals: [0.6, 0.2, 0.08, 0.12], bands: 0, veins: 0, cracks: 0, pits: 0, grain: 0.06, rim: 0 },
  // 1 細礫 — ochre quartz-rich fine gravel
  { kind: Kind.Pebble, mottle: 0.16, tint: [0.86, 0.72, 0.52], tintAmt: 0.35, speckle: 5.5, speckleR: 0.9, minerals: [0.55, 0.15, 0.2, 0.1], bands: 0, veins: 0.0, cracks: 0, pits: 0.6, grain: 0.07, rim: 0.10 },
  // 2 中礫 — iron-stained rust pebble
  { kind: Kind.Pebble, mottle: 0.22, tint: [0.45, 0.22, 0.12], tintAmt: 0.45, speckle: 2.5, speckleR: 1.0, minerals: [0.5, 0.1, 0.25, 0.15], bands: 0, veins: 0.45, cracks: 0, pits: 0.8, grain: 0.07, rim: 0.12 },
  // 3 中礫 — granite pebble (salt & pepper with pink feldspar)
  { kind: Kind.Pebble, mottle: 0.10, tint: [0.78, 0.68, 0.62], tintAmt: 0.25, speckle: 9.0, speckleR: 1.35, minerals: [0.38, 0.32, 0.28, 0.02], bands: 0, veins: 0, cracks: 0, pits: 0.3, grain: 0.06, rim: 0.10 },
  // 4 粗礫 — khaki sandstone, bedded
  { kind: Kind.Pebble, mottle: 0.14, tint: [0.70, 0.62, 0.40], tintAmt: 0.30, speckle: 2.0, speckleR: 0.9, minerals: [0.6, 0.1, 0.2, 0.1], bands: 0.55, veins: 0, cracks: 0, pits: 0.8, grain: 0.10, rim: 0.12 },
  // 5 粗礫 — red jasper with quartz veins
  { kind: Kind.Pebble, mottle: 0.20, tint: [0.42, 0.18, 0.12], tintAmt: 0.40, speckle: 1.2, speckleR: 1.0, minerals: [0.7, 0.0, 0.3, 0.0], bands: 0, veins: 0.85, cracks: 0, pits: 0.3, grain: 0.05, rim: 0.12 },
  // 6 粗礫 — slate / greywacke, fine banding
  { kind: Kind.Pebble, mottle: 0.12, tint: [0.32, 0.36, 0.42], tintAmt: 0.35, speckle: 1.5, speckleR: 0.8, minerals: [0.7, 0.0, 0.2, 0.1], bands: 0.35, veins: 0.3, cracks: 0, pits: 0.2, grain: 0.05, rim: 0.12 },
  // 7 粗礫 — umber pebble, mottled, pitted
  { kind: Kind.Pebble, mottle: 0.26, tint: [0.30, 0.20, 0.13], tintAmt: 0.45, speckle: 2.0, speckleR: 1.0, minerals: [0.2, 0.15, 0.45, 0.2], bands: 0, veins: 0.25, cracks: 1, pits: 1.2, grain: 0.07, rim: 0.16 },
  // 8 石分 — weathered basalt: vesicles, cracks
  { kind: Kind.Rock, mottle: 0.24, tint: [0.42, 0.36, 0.30], tintAmt: 0.30, speckle: 2.0, speckleR: 1.0, minerals: [0.5, 0.1, 0.3, 0.1], bands: 0, veins: 0.35, cracks: 4, pits: 3.0, grain: 0.10, rim: 0.30 },
  // 9 石分 — diorite boulder: salt & pepper, veins, cracks, rusty patches
  { kind: Kind.Rock, mottle: 0.22, tint: [0.52, 0.42, 0.30], tintAmt: 0.30, speckle: 3.6, speckleR: 1.6, minerals: [0.42, 0.18, 0.36, 0.04], bands: 0, veins: 0.55, cracks: 5, pits: 1.6, grain: 0.10, rim: 0.30 },
];

const MINERAL_RGB: [number, number, number][] = [
  [0.93, 0.91, 0.86], // quartz
  [0.90, 0.72, 0.60], // feldspar
  [0.13, 0.12, 0.11], // mafic (biotite / hornblende)
  [0.62, 0.33, 0.16], // iron oxide
];

/** Albedo cell size (texels, POT) and variant count per level. */
const CELL_SIZE = [64, 128, 128, 128, 256, 256, 256, 512, 512, 512];
const VARIANTS = [6, 5, 5, 4, 4, 4, 4, 3, 3, 3];
const LIGHT_SIZE = 128;
const SHADOW_SIZE = 128;

/** Choose a texture variant for a particle id (stable, scrambled). */
export function variantFor(level: number, id: number): number {
  return Math.floor(hash01(id, 0x7A11) * VARIANTS[level]);
}
export const VARIANT_COUNT: readonly number[] = VARIANTS;

/** Lighting class for a level (0 sand, 1 pebble, 2 rock). */
export function lightClassFor(level: number): number {
  return MATERIALS[level].kind;
}

// ---------------------------------------------------------------
// Atlas / cells
// ---------------------------------------------------------------

export interface Cell {
  /** top-left in atlas texels (mip 0) */
  x: number;
  y: number;
  /** cell size (POT) */
  s: number;
  /** disc radius in texels (centre is the cell centre) */
  rt: number;
  ready: boolean;
  /** resumable generator (yields every few ms of work) */
  start: () => Iterator<void>;
}

export interface TextureSet {
  readonly size: number;
  readonly mipCount: number;
  /** premultiplied RGBA8 mip chain */
  readonly mips: Uint8Array[];
  readonly cells: Cell[];
  /** [level][variant] -> cell index */
  readonly particleCell: number[][];
  /** [lightClass] -> cell index */
  readonly lightCell: number[];
  readonly shadowCell: number;
  /** indices of cells in the order they became ready (consumers upload incrementally) */
  readonly readyOrder: number[];
  /** bumps when the coarse (cross-cell) mips were rebuilt */
  coarseVersion: number;
  /** generate pending cells for up to budgetMs; returns true when something was generated */
  pump(budgetMs: number): boolean;
  /** make sure all variants of a level are ready (synchronous) */
  ensureLevel(level: number): void;
  /** make sure one cell is ready (synchronous) */
  ensureCell(ci: number): void;
  readonly complete: boolean;
}

/** cell index whose disc radius maps to `pad` texels of margin */
function discRadius(s: number): number {
  return s / 2 - Math.max(2, s / 32);
}

let theSet: TextureSet | null = null;

export function getTextureSet(): TextureSet {
  if (!theSet) theSet = buildTextureSet();
  return theSet;
}

function buildTextureSet(): TextureSet {
  const mips: Uint8Array[] = [];
  for (let m = 0; m < ATLAS_MIPS; m++) {
    const s = ATLAS_SIZE >> m;
    mips.push(new Uint8Array(s * s * 4));
  }

  // --- cell list ---
  interface Req { s: number; gen: (c: Cell) => Generator<void>; key: string; }
  const reqs: Req[] = [];
  const particleKeys: string[][] = [];
  for (let l = 0; l < LEVELS.length; l++) {
    particleKeys.push([]);
    for (let v = 0; v < VARIANTS[l]; v++) {
      const key = `p${l}_${v}`;
      particleKeys[l].push(key);
      reqs.push({ s: CELL_SIZE[l], key, gen: (c) => genParticle(c, l, v, mips[0]) });
    }
  }
  for (let k = 0; k < 3; k++) reqs.push({ s: LIGHT_SIZE, key: `l${k}`, gen: (c) => genLight(c, k, mips[0]) });
  reqs.push({ s: SHADOW_SIZE, key: 'sh', gen: (c) => genShadow(c, mips[0]) });

  // --- buddy packing (largest first) ---
  const order = reqs.map((_, i) => i).sort((a, b) => reqs[b].s - reqs[a].s || a - b);
  const free: { x: number; y: number; s: number }[] = [{ x: 0, y: 0, s: ATLAS_SIZE }];
  const pos: { x: number; y: number }[] = new Array(reqs.length);
  for (const i of order) {
    const s = reqs[i].s;
    let best = -1;
    for (let f = 0; f < free.length; f++) {
      if (free[f].s >= s && (best < 0 || free[f].s < free[best].s)) best = f;
    }
    if (best < 0) throw new Error('texture atlas overflow');
    let blk = free.splice(best, 1)[0];
    while (blk.s > s) {
      const h = blk.s / 2;
      free.push({ x: blk.x + h, y: blk.y, s: h }, { x: blk.x, y: blk.y + h, s: h }, { x: blk.x + h, y: blk.y + h, s: h });
      blk = { x: blk.x, y: blk.y, s: h };
    }
    pos[i] = { x: blk.x, y: blk.y };
  }

  const cells: Cell[] = [];
  const keyToCell = new Map<string, number>();
  for (let i = 0; i < reqs.length; i++) {
    const r = reqs[i];
    const cell: Cell = { x: pos[i].x, y: pos[i].y, s: r.s, rt: discRadius(r.s), ready: false, start: null! };
    cell.start = function* () { yield* r.gen(cell); yield; buildCellMips(mips, cell); cell.ready = true; };
    keyToCell.set(r.key, cells.length);
    cells.push(cell);
  }
  const particleCell = particleKeys.map(ks => ks.map(k => keyToCell.get(k)!));
  const lightCell = [0, 1, 2].map(k => keyToCell.get(`l${k}`)!);
  const shadowCell = keyToCell.get('sh')!;

  // Generation queue: shadow + lights + levels in order of appearance.
  // Start-up set first (shadow, lights, all of level 0, variant 0 of the
  // droppable levels 1..3), then the remaining droppable variants, then the
  // larger levels one complete level at a time — long before merges can
  // produce them. Renderers fall back to variant 0 for a variant not yet
  // generated (and generate a missing variant 0 on demand).
  const queue: number[] = [shadowCell, ...lightCell, ...particleCell[0]];
  for (let l = 1; l <= 3; l++) queue.push(particleCell[l][0]);
  for (let l = 1; l <= 3; l++) queue.push(...particleCell[l].slice(1));
  for (let l = 4; l < LEVELS.length; l++) queue.push(...particleCell[l]);
  let qi = 0;
  let current: Iterator<void> | null = null;
  let currentCell = -1;
  const readyOrder: number[] = [];

  /** Finish cell ci synchronously (resuming it if it is the one in flight). */
  function runCell(ci: number) {
    if (cells[ci].ready) return;
    let it: Iterator<void>;
    if (ci === currentCell && current) { it = current; current = null; currentCell = -1; }
    else it = cells[ci].start();
    while (!it.next().done) { /* run */ }
    readyOrder.push(ci);
  }

  const set: TextureSet = {
    size: ATLAS_SIZE,
    mipCount: ATLAS_MIPS,
    mips,
    cells,
    particleCell,
    lightCell,
    shadowCell,
    readyOrder,
    coarseVersion: 0,
    complete: false,
    pump(budgetMs: number) {
      if (set.complete) return false;
      const t0 = performance.now();
      let did = false;
      while (qi < queue.length) {
        const ci = queue[qi];
        if (cells[ci].ready) { qi++; continue; }
        if (currentCell !== ci) { current = cells[ci].start(); currentCell = ci; }
        if (current!.next().done) {
          current = null; currentCell = -1;
          readyOrder.push(ci);
          did = true;
          qi++;
        }
        if (performance.now() - t0 >= budgetMs) break;
      }
      if (qi >= queue.length) finish();
      return did;
    },
    ensureCell(ci: number) {
      runCell(ci);
      if (cells.every(c => c.ready)) finish();
    },
    ensureLevel(level: number) {
      for (const ci of particleCell[level]) runCell(ci);
      if (cells.every(c => c.ready)) finish();
    },
  };
  function finish() {
    if (set.complete) return;
    (set as { complete: boolean }).complete = true;
    buildCoarseMips(mips);
    set.coarseVersion++;
  }
  // Start-up: shadow, lights, level 0 and variant 0 of the droppable levels
  // (1..3) synchronously; everything else is time-sliced via pump().
  for (let i = 0; i < queue.length; i++) {
    const ci = queue[i];
    if (ci === particleCell[1][1]) break;
    runCell(ci);
    qi = i + 1;
  }
  return set;
}

// ---------------------------------------------------------------
// Mips (premultiplied box filter)
// ---------------------------------------------------------------

function downsampleRect(src: Uint8Array, srcW: number, dst: Uint8Array, dstW: number, x0: number, y0: number, w: number, h: number) {
  for (let y = 0; y < h; y++) {
    const sy = (y0 + y) * 2;
    let si0 = (sy * srcW + x0 * 2) * 4;
    let si1 = si0 + srcW * 4;
    let di = ((y0 + y) * dstW + x0) * 4;
    for (let x = 0; x < w; x++) {
      dst[di] = (src[si0] + src[si0 + 4] + src[si1] + src[si1 + 4] + 2) >> 2;
      dst[di + 1] = (src[si0 + 1] + src[si0 + 5] + src[si1 + 1] + src[si1 + 5] + 2) >> 2;
      dst[di + 2] = (src[si0 + 2] + src[si0 + 6] + src[si1 + 2] + src[si1 + 6] + 2) >> 2;
      dst[di + 3] = (src[si0 + 3] + src[si0 + 7] + src[si1 + 3] + src[si1 + 7] + 2) >> 2;
      si0 += 8; si1 += 8; di += 4;
    }
  }
}

function buildCellMips(mips: Uint8Array[], c: Cell) {
  for (let m = 1; m < mips.length; m++) {
    const s = c.s >> m;
    if (s < 1) break;
    downsampleRect(mips[m - 1], ATLAS_SIZE >> (m - 1), mips[m], ATLAS_SIZE >> m, c.x >> m, c.y >> m, s, s);
  }
}

/** Mips below the smallest cell size mix several cells: rebuild them once at the end. */
function buildCoarseMips(mips: Uint8Array[]) {
  for (let m = 7; m < mips.length; m++) {
    const s = ATLAS_SIZE >> m;
    downsampleRect(mips[m - 1], s * 2, mips[m], s, 0, 0, s, s);
  }
}

/** First mip level that is affected by buildCoarseMips (cells < this size are complete below it). */
export const COARSE_MIP_START = 7;

// ---------------------------------------------------------------
// Cell generators
// ---------------------------------------------------------------


/** Low-resolution field evaluated every `step` texels, bilinear-sampled at full res. */
class Field {
  g: number;
  data: Float32Array;
  constructor(public s: number, public step: number, fn: (x: number, y: number) => number) {
    this.g = Math.floor(s / step) + 2;
    this.data = new Float32Array(this.g * this.g);
    for (let j = 0; j < this.g; j++) for (let i = 0; i < this.g; i++) this.data[j * this.g + i] = fn(i * step, j * step);
  }
  at(x: number, y: number): number {
    const fx = x / this.step, fy = y / this.step;
    const ix = fx | 0, iy = fy | 0;
    const tx = fx - ix, ty = fy - iy;
    const g = this.g, d = this.data, o = iy * g + ix;
    const a = d[o], b = d[o + 1], c = d[o + g], e = d[o + g + 1];
    return a + (b - a) * tx + (c - a) * ty + (a - b - c + e) * tx * ty;
  }
}

/** Paint a soft disc into an RGB float buffer. */
function splat(col: Float32Array, s: number, cx: number, cy: number, r: number, cr: number, cg: number, cb: number, a: number, shade = 0) {
  const x0 = Math.max(0, Math.floor(cx - r - 1)), x1 = Math.min(s - 1, Math.ceil(cx + r + 1));
  const y0 = Math.max(0, Math.floor(cy - r - 1)), y1 = Math.min(s - 1, Math.ceil(cy + r + 1));
  const inv = 1 / Math.max(r, 0.35);
  for (let y = y0; y <= y1; y++) {
    for (let x = x0; x <= x1; x++) {
      const dx = (x + 0.5 - cx), dy = (y + 0.5 - cy);
      const d = Math.sqrt(dx * dx + dy * dy);
      let cov = r + 0.5 - d;
      if (cov <= 0) continue;
      if (cov > 1) cov = 1;
      let k = 1;
      if (shade !== 0) {
        // tiny baked relief: lighter on one side, darker on the other
        const nd = d * inv;
        k = 1 + shade * (-(dx + dy) * inv * 0.6 - nd * nd * 0.5);
      }
      const t = cov * a;
      const o = (y * s + x) * 3;
      col[o] += (cr * k - col[o]) * t;
      col[o + 1] += (cg * k - col[o + 1]) * t;
      col[o + 2] += (cb * k - col[o + 2]) * t;
    }
  }
}

function writeOpaque(dst: Uint8Array, c: Cell, col: Float32Array) {
  const s = c.s;
  for (let y = 0; y < s; y++) {
    let di = ((c.y + y) * ATLAS_SIZE + c.x) * 4;
    let si = y * s * 3;
    for (let x = 0; x < s; x++) {
      const r = col[si] * 255, g = col[si + 1] * 255, b = col[si + 2] * 255;
      dst[di] = r < 0 ? 0 : r > 255 ? 255 : r + 0.5;
      dst[di + 1] = g < 0 ? 0 : g > 255 ? 255 : g + 0.5;
      dst[di + 2] = b < 0 ? 0 : b > 255 ? 255 : b + 0.5;
      dst[di + 3] = 255;
      di += 4; si += 3;
    }
  }
}

function pickMineral(w: [number, number, number, number], t: number): number {
  const sum = w[0] + w[1] + w[2] + w[3];
  let acc = 0;
  for (let i = 0; i < 4; i++) { acc += w[i] / sum; if (t < acc) return i; }
  return 3;
}

function* genParticle(c: Cell, level: number, variant: number, dst: Uint8Array): Generator<void> {
  const s = c.s;
  // per-cell buffer: a resumable job may be interleaved with a synchronous one
  const col = new Float32Array(s * s * 3);
  if (MATERIALS[level].kind === Kind.Sand) genSand(c, level, variant, col);
  else yield* genStone(c, level, variant, col);
  yield;
  writeOpaque(dst, c, col);
}

/** 砂: an aggregate of fine, individually coloured sand grains. */
function genSand(c: Cell, level: number, variant: number, col: Float32Array) {
  const s = c.s, rt = c.rt;
  const R = LEVELS[level].radius;
  const k = rt / R; // texels per world unit
  const base = hexToRgb01(LEVELS[level].color);
  const mat = MATERIALS[level];
  const seed = level * 7919 + variant * 104729 + 11;
  const rnd = mulberry32(seed);
  // dark pores between grains
  for (let i = 0; i < s * s; i++) {
    const n = hash01(seed, i) * 0.08;
    col[i * 3] = base[0] * (0.42 + n); col[i * 3 + 1] = base[1] * (0.40 + n); col[i * 3 + 2] = base[2] * (0.38 + n);
  }
  const area = s * s;
  const meanR = 2.3 * k;
  const n = Math.floor(area / (Math.PI * meanR * meanR) * 1.9);
  for (let i = 0; i < n; i++) {
    const gx = rnd() * s, gy = rnd() * s;
    const gr = meanR * (0.65 + rnd() * 0.7);
    const t = rnd();
    let cr: number, cg: number, cb: number;
    const m = pickMineral(mat.minerals, t);
    const mix = m === 2 ? 0.75 : 0.45;
    const mc = MINERAL_RGB[m];
    const tone = 0.88 + rnd() * 0.26;
    cr = (base[0] * (1 - mix) + mc[0] * mix) * tone;
    cg = (base[1] * (1 - mix) + mc[1] * mix) * tone;
    cb = (base[2] * (1 - mix) + mc[2] * mix) * tone;
    splat(col, s, gx, gy, gr, cr, cg, cb, 0.95, 0.22);
    // tiny glint on translucent quartz grains
    if (m === 0 && rnd() < 0.5) splat(col, s, gx - gr * 0.3, gy - gr * 0.3, Math.max(0.5, gr * 0.28), Math.min(1, cr * 1.25), Math.min(1, cg * 1.25), Math.min(1, cb * 1.22), 0.55);
  }
  // subtle clumping / moisture variation
  const ox = variant * 37.1 + 3, oy = level * 11.3 + 7;
  const freq = 3.2 / s;
  for (let y = 0; y < s; y++) for (let x = 0; x < s; x++) {
    const v = 1 + mat.mottle * (fbm(x * freq + ox, y * freq + oy, 2) - 0.5) * 2;
    const o = (y * s + x) * 3;
    col[o] *= v; col[o + 1] *= v; col[o + 2] *= v;
  }
}

/** Pebbles (rounded, speckled) and rock (rough, veined, cracked). */
function* genStone(c: Cell, level: number, variant: number, col: Float32Array): Generator<void> {
  const s = c.s, rt = c.rt, half = s / 2;
  const R = LEVELS[level].radius;
  const k = rt / R; // texels per world unit
  const mat = MATERIALS[level];
  const rock = mat.kind === Kind.Rock;
  const seed = level * 7919 + variant * 104729 + 977;
  const rnd = mulberry32(seed);
  const base0 = hexToRgb01(LEVELS[level].color);
  // per-variant tone/hue shift
  const vt = 0.92 + rnd() * 0.16;
  const vh = (rnd() - 0.5) * 0.06;
  const base: [number, number, number] = [base0[0] * vt * (1 + vh), base0[1] * vt, base0[2] * vt * (1 - vh)];
  const tint = mat.tint;
  const ox = rnd() * 200, oy = rnd() * 200;

  // Frequencies in "disc units" (u in [-1, 1]) grow slowly with size so large
  // stones carry more detail than pebbles.
  const sizeF = Math.sqrt(R / 60);
  const fM = (rock ? 2.4 : 1.6) * sizeF / rt;
  const fT = 1.1 * sizeF / rt;
  const step = Math.max(2, s >> 6);
  const mottle = new Field(s, step, (x, y) => fbm(x * fM + ox, y * fM + oy, rock ? 4 : 3));
  const tintF = new Field(s, step, (x, y) => fbm(x * fT + oy + 50, y * fT + ox + 50, 2));
  const bandAng = rnd() * Math.PI;
  const bdx = Math.cos(bandAng), bdy = Math.sin(bandAng);
  const bandFreq = (2 + rnd() * 1.5) * sizeF / rt;
  const warp = mat.bands > 0 || mat.veins > 0
    ? new Field(s, step, (x, y) => fbm(x * fT * 1.7 + ox + 90, y * fT * 1.7 + oy + 30, 3))
    : null;
  // quartz veins: a few gently warped straight bands crossing the stone
  const nVein = Math.round(mat.veins * 3);
  const veins = new Float32Array(nVein * 5); // p0x, p0y, nx, ny, halfWidth
  for (let i = 0; i < nVein; i++) {
    const a = rnd() * Math.PI;
    veins[i * 5] = half + (rnd() - 0.5) * rt * 1.2;
    veins[i * 5 + 1] = half + (rnd() - 0.5) * rt * 1.2;
    veins[i * 5 + 2] = -Math.sin(a);
    veins[i * 5 + 3] = Math.cos(a);
    veins[i * 5 + 4] = k * (0.35 + rnd() * 0.8);
  }
  const veinCol: [number, number, number] = [0.90, 0.88, 0.82];
  const veinAmp = rt * 0.22;
  // rock relief: crevice network (rotation-invariant cavity darkening)
  const fC = 4.5 * sizeF / rt;
  const crev = rock ? new Field(s, Math.max(2, s >> 7), (x, y) => fbm(x * fC + ox + 700, y * fC + oy + 300, 3)) : null;
  const grainF = 0.75 / k; // ~0.75 world units
  const weatherF = 1.6 * sizeF / rt;
  const yieldMask = s >= 512 ? 7 : s >= 256 ? 15 : 31; // ~1 ms slices
  yield;

  for (let y = 0; y < s; y++) {
    if ((y & yieldMask) === yieldMask) yield;
    for (let x = 0; x < s; x++) {
      const o = (y * s + x) * 3;
      const m = mottle.at(x, y);
      const tt = smoothstep(0.35, 0.75, tintF.at(x, y)) * mat.tintAmt;
      let r = base[0] + (tint[0] - base[0]) * tt;
      let g = base[1] + (tint[1] - base[1]) * tt;
      let b = base[2] + (tint[2] - base[2]) * tt;
      let br = 1 + mat.mottle * (m - 0.5) * 2.2;
      if (mat.bands > 0) {
        const w = warp!.at(x, y);
        const p = ((x - half) * bdx + (y - half) * bdy) * bandFreq + w * 3.5;
        const f = p - Math.floor(p);
        const tri = Math.abs(f - 0.5) * 2; // 0..1 triangle wave
        br *= 1 - mat.bands * 0.16 * smoothstep(0.55, 0.95, tri) + mat.bands * 0.06 * smoothstep(0.3, 0.0, tri);
      }
      if (nVein > 0) {
        const wv = (warp!.at(x, y) - 0.5) * veinAmp;
        for (let i = 0; i < nVein; i++) {
          const o5 = i * 5;
          const d = Math.abs((x - veins[o5]) * veins[o5 + 2] + (y - veins[o5 + 1]) * veins[o5 + 3] + wv);
          const hw = veins[o5 + 4];
          if (d < hw + 1) {
            const vm = (d < hw - 0.5 ? 1 : (hw + 1 - d) / 1.5) * 0.7;
            r += (veinCol[0] * 0.85 + r * 0.15 - r) * vm;
            g += (veinCol[1] * 0.85 + g * 0.15 - g) * vm;
            b += (veinCol[2] * 0.85 + b * 0.15 - b) * vm;
          }
        }
      }
      if (crev) {
        const cv = crev.at(x, y);
        br *= 1 - 0.5 * smoothstep(0.42, 0.24, cv) + 0.10 * smoothstep(0.6, 0.8, cv);
        // weathering: oxidised / pale patches
        const wv = m * 0.6 + vnoise(x * weatherF + ox + 500, y * weatherF + oy + 500) * 0.4;
        const ox1 = smoothstep(0.6, 0.78, wv) * 0.25;
        r += (0.55 - r) * ox1; g += (0.42 - g) * ox1; b += (0.30 - b) * ox1;
      }
      // fine grain (world-scale value noise + per-texel noise)
      const gn = (vnoise(x * grainF + ox + 900, y * grainF + oy + 900) - 0.5) * mat.grain * 1.6
        + (hash01(seed + y, x) - 0.5) * mat.grain;
      br += gn;
      // chipped / weathered rim (rotates with the stone)
      if (mat.rim > 0) {
        const u = (x + 0.5 - half) / rt, v = (y + 0.5 - half) / rt;
        const rr = Math.sqrt(u * u + v * v);
        const jag = (m - 0.5) * 0.18;
        br *= 1 - mat.rim * smoothstep(0.80 + jag, 1.0, rr);
      }
      col[o] = r * br; col[o + 1] = g * br; col[o + 2] = b * br;
    }
  }

  // mineral speckles (world-scale size, count ∝ area)
  const areaW = (s / k) * (s / k);
  const nSp = Math.floor(areaW * mat.speckle / 100);
  for (let i = 0; i < nSp; i++) {
    if ((i & 511) === 511) yield;
    const cx = rnd() * s, cy = rnd() * s;
    const mi = pickMineral(mat.minerals, rnd());
    const mc = MINERAL_RGB[mi];
    const rr = mat.speckleR * k * (0.45 + rnd() * rnd() * 1.4);
    const a = 0.55 + rnd() * 0.4;
    const mix = 0.25;
    const pr = mc[0] * (1 - mix) + base[0] * mix, pg = mc[1] * (1 - mix) + base[1] * mix, pb = mc[2] * (1 - mix) + base[2] * mix;
    splat(col, s, cx, cy, rr, pr, pg, pb, a);
    // crystals are irregular: a second offset blob
    if (rr > 1.2) splat(col, s, cx + (rnd() - 0.5) * rr * 1.4, cy + (rnd() - 0.5) * rr * 1.4, rr * 0.7, pr, pg, pb, a * 0.9);
  }

  // pits / vesicles: dark centre with a lighter lip
  yield;
  const nPit = Math.floor(areaW * mat.pits / 100);
  for (let i = 0; i < nPit; i++) {
    if ((i & 127) === 127) yield;
    const cx = rnd() * s, cy = rnd() * s;
    const rr = k * (0.5 + rnd() * (rock ? 1.6 : 0.9));
    splat(col, s, cx + rr * 0.25, cy + rr * 0.25, rr * 1.15, base[0] * 1.12, base[1] * 1.1, base[2] * 1.08, 0.35);
    splat(col, s, cx, cy, rr, base[0] * 0.38, base[1] * 0.36, base[2] * 0.35, 0.75);
  }

  // cracks: wandering dark lines with a faint pale edge
  for (let ci = 0; ci < mat.cracks; ci++) {
    yield;
    let cx = half + (rnd() - 0.5) * rt * 1.6;
    let cy = half + (rnd() - 0.5) * rt * 1.6;
    let ang = rnd() * Math.PI * 2;
    const len = rt * (0.5 + rnd() * 0.9);
    const w0 = k * (0.35 + rnd() * 0.45);
    const stepL = Math.max(0.6, w0 * 0.6);
    for (let d = 0; d < len; d += stepL) {
      ang += (rnd() - 0.5) * 0.35;
      cx += Math.cos(ang) * stepL; cy += Math.sin(ang) * stepL;
      const taper = 1 - d / len;
      const w = Math.max(0.45, w0 * (0.35 + 0.65 * taper));
      splat(col, s, cx + 0.8, cy + 0.8, w * 1.3, base[0] * 1.15, base[1] * 1.13, base[2] * 1.1, 0.25);
      splat(col, s, cx, cy, w, base[0] * 0.25, base[1] * 0.23, base[2] * 0.22, 0.85);
      // occasional branch
      if (rnd() < 0.015 && d > len * 0.2) ang += (rnd() < 0.5 ? -1 : 1) * 0.9;
    }
  }
}

/**
 * World-space lighting layer (premultiplied RGBA) for a flattened sphere:
 * ambient + soft key light from the top-left, ambient occlusion towards the
 * rim, and a material-dependent specular. Composited as
 *   out = albedo * (1 - a) + rgb
 * which is exactly Canvas2D source-over of this layer on top of the albedo.
 */
function* genLight(c: Cell, cls: number, dst: Uint8Array): Generator<void> {
  const s = c.s, rt = c.rt, half = s / 2;
  // [flatten, ambient, diffuse, ao, specK, shininess, lift]
  const P = [
    [0.55, 0.56, 0.58, 0.42, 0.05, 6, 0.40],  // sand (matte)
    [0.70, 0.58, 0.58, 0.36, 0.22, 26, 0.55], // pebble (water-worn sheen)
    [0.62, 0.55, 0.62, 0.42, 0.08, 10, 0.45], // rock (rough)
  ][cls];
  const [flat, amb, kd, ao, ks, shin, lift] = P;
  let lx = -0.48, ly = -0.62, lz = 0.62;
  const ll = Math.sqrt(lx * lx + ly * ly + lz * lz); lx /= ll; ly /= ll; lz /= ll;
  let hx = lx, hy = ly, hz = lz + 1;
  const hl = Math.sqrt(hx * hx + hy * hy + hz * hz); hx /= hl; hy /= hl; hz /= hl;
  for (let y = 0; y < s; y++) {
    if ((y & 63) === 63) yield;
    for (let x = 0; x < s; x++) {
      let u = (x + 0.5 - half) / rt, v = (y + 0.5 - half) / rt;
      let rr = u * u + v * v;
      if (rr > 1) { const q = 1 / Math.sqrt(rr); u *= q; v *= q; rr = 1; }
      const z = Math.sqrt(Math.max(0, 1 - rr)) / flat;
      const nl = Math.sqrt(u * u + v * v + z * z);
      const nx = u / nl, ny = v / nl, nz = z / nl;
      const diff = Math.max(0, nx * lx + ny * ly + nz * lz);
      let shade = amb + kd * diff;
      const rdist = Math.sqrt(rr);
      shade *= 1 - ao * smoothstep(0.62, 1.0, rdist) * (0.6 + 0.4 * (1 - diff));
      const ndh = Math.max(0, nx * hx + ny * hy + nz * hz);
      const spec = ks * Math.pow(ndh, shin);
      const t = shade + spec;
      let a: number, pr: number, pg: number, pb: number;
      if (t < 1) {
        a = Math.min(1, 1 - t);
        // warm-dark shadow tint
        pr = 0.035 * a; pg = 0.025 * a; pb = 0.02 * a;
      } else {
        a = Math.min(0.75, (t - 1) * lift * 1.6);
        pr = a; pg = 0.97 * a; pb = 0.91 * a;
      }
      const di = ((c.y + y) * ATLAS_SIZE + c.x + x) * 4;
      dst[di] = pr * 255 + 0.5; dst[di + 1] = pg * 255 + 0.5; dst[di + 2] = pb * 255 + 0.5; dst[di + 3] = a * 255 + 0.5;
    }
  }
}

/** Soft contact shadow; the cell spans SHADOW_EXTENT particle radii. */
export const SHADOW_EXTENT = 1.45;
/** Shadow offset (in particle radii) away from the top-left key light. */
export const SHADOW_DX = 0.10;
export const SHADOW_DY = 0.16;
/** fraction of the shadow cell sampled by the GPU quads (alpha is 0 beyond 0.91) */
const SHADOW_UV_INSET = 0.9;
function* genShadow(c: Cell, dst: Uint8Array): Generator<void> {
  yield;
  const s = c.s, half = s / 2;
  for (let y = 0; y < s; y++) {
    for (let x = 0; x < s; x++) {
      const u = (x + 0.5 - half) / half, v = (y + 0.5 - half) / half;
      const d = Math.sqrt(u * u + v * v) * SHADOW_EXTENT; // in particle radii
      const a = 0.62 * smoothstep(1.32, 0.62, d);
      const di = ((c.y + y) * ATLAS_SIZE + c.x + x) * 4;
      dst[di] = 0.03 * a * 255; dst[di + 1] = 0.02 * a * 255; dst[di + 2] = 0.015 * a * 255; dst[di + 3] = a * 255 + 0.5;
    }
  }
}

// ---------------------------------------------------------------
// Canvas2D sprites (built from the same mips)
// ---------------------------------------------------------------

function makeCanvas(w: number, h: number): HTMLCanvasElement {
  const c = document.createElement('canvas');
  c.width = Math.max(1, w); c.height = Math.max(1, h);
  return c;
}

let scratchCanvas: HTMLCanvasElement | null = null;

/**
 * Sprite of a cell rendered to ~`px` device pixels across the cell's disc
 * diameter (never above the cell's own resolution). `mask` clips to the disc.
 * Returns a canvas covering the full cell square; draw it with half-size
 * `radius * cell.s / (2 * cell.rt)` around the particle centre.
 */
function buildSprite(set: TextureSet, ci: number, px: number, mask: boolean): HTMLCanvasElement {
  const c = set.cells[ci];
  if (!c.ready) set.ensureCell(ci);
  const full = c.s * px / (2 * c.rt);
  const target = Math.max(4, Math.min(c.s, Math.ceil(full)));
  let m = 0;
  while (m + 1 < set.mipCount && (c.s >> (m + 1)) >= target && (c.s >> (m + 1)) >= 1) m++;
  const sm = c.s >> m;
  const aw = ATLAS_SIZE >> m;
  const src = set.mips[m];
  const img = new ImageData(sm, sm);
  const d = img.data;
  const x0 = c.x >> m, y0 = c.y >> m;
  for (let y = 0; y < sm; y++) {
    let si = ((y0 + y) * aw + x0) * 4, di = y * sm * 4;
    for (let x = 0; x < sm; x++) {
      const a = src[si + 3];
      if (a === 255) { d[di] = src[si]; d[di + 1] = src[si + 1]; d[di + 2] = src[si + 2]; d[di + 3] = 255; }
      else if (a > 0) {
        const k = 255 / a;
        d[di] = Math.min(255, src[si] * k); d[di + 1] = Math.min(255, src[si + 1] * k); d[di + 2] = Math.min(255, src[si + 2] * k); d[di + 3] = a;
      }
      si += 4; di += 4;
    }
  }
  if (!scratchCanvas || scratchCanvas.width < sm || scratchCanvas.height < sm) scratchCanvas = makeCanvas(Math.max(sm, 64), Math.max(sm, 64));
  const sctx = scratchCanvas.getContext('2d')!;
  sctx.clearRect(0, 0, sm, sm);
  sctx.putImageData(img, 0, 0);
  const out = makeCanvas(target, target);
  const o = out.getContext('2d')!;
  o.imageSmoothingEnabled = true;
  (o as { imageSmoothingQuality?: string }).imageSmoothingQuality = 'high';
  o.drawImage(scratchCanvas, 0, 0, sm, sm, 0, 0, target, target);
  if (mask) {
    o.globalCompositeOperation = 'destination-in';
    o.beginPath();
    o.arc(target / 2, target / 2, c.rt * target / c.s, 0, Math.PI * 2);
    o.fillStyle = '#000';
    o.fill();
    o.globalCompositeOperation = 'source-over';
  }
  return out;
}

/** px -> smallest ladder size >= px (every integer up to 16, then x2^(1/8) steps). */
const PX_LADDER = (() => {
  const t = new Uint16Array(4096);
  let v = 1;
  for (let px = 1; px < 4096; px++) {
    while (v < px) v = v < 16 ? v + 1 : Math.max(v + 1, Math.ceil(v * 1.0905));
    t[px] = Math.min(4095, v);
  }
  return t;
})();

/**
 * Cache of Canvas2D sprites at the current device scale. The renderer calls
 * setScale() on resize; sprites are (re)built lazily.
 */
export class SpriteCache {
  readonly set = getTextureSet();
  private map = new Map<number, HTMLCanvasElement>();
  private pxPerWorld = 1;

  setScale(pxPerWorld: number) {
    if (Math.abs(pxPerWorld - this.pxPerWorld) > 1e-3) {
      this.pxPerWorld = pxPerWorld;
      this.clear();
    }
  }

  /**
   * Sprite resolution bucket (device px across the disc) for radius r.
   * Radii change continuously while a merge product grows (physics eases
   * pRadius up to the level radius), so exact pixel keys would build a new
   * sprite almost every frame and grow the cache without bound. Sizes are
   * rounded UP to a geometric ladder (8 steps per octave, <= 9% downscale
   * at draw time) and capped at the cell's own resolution.
   */
  private pxFor(ci: number, r: number): number {
    const c = this.set.cells[ci];
    let px = Math.ceil(2 * r * this.pxPerWorld);
    const cap = Math.ceil(2 * c.rt);
    if (px > cap) px = cap;
    return PX_LADDER[px < 1 ? 1 : px > 4095 ? 4095 : px];
  }

  /** Half-size (world units) of a cell sprite for a disc of radius r. */
  halfSizeFor(ci: number, r: number): number {
    const c = this.set.cells[ci];
    return r * c.s / (2 * c.rt);
  }

  /** Sprite of cell `ci` for a particle of world radius r (cached per scale). */
  get(ci: number, r: number, mask = true): HTMLCanvasElement {
    const px = this.pxFor(ci, r);
    const key = (ci * 4096 + px) * 2 + (mask ? 1 : 0);
    let sp = this.map.get(key);
    if (!sp) {
      sp = buildSprite(this.set, ci, px, mask);
      this.map.set(key, sp);
    }
    return sp;
  }

  clear() { this.map.clear(); this.warmCursor = 0; }

  private warmCursor = 0;
  /**
   * Build at most one missing sprite (particle variant / light / shadow for
   * each level at the current scale) so first appearances never hitch.
   * Returns false when everything that is ready has been built.
   */
  prewarm(): boolean {
    const set = this.set;
    const L = LEVELS.length;
    while (this.warmCursor < L * 8) {
      const l = this.warmCursor % L;
      const slot = (this.warmCursor / L) | 0; // 0..5 variants, 6 light, 7 shadow
      const r = LEVELS[l].radius;
      let ci = -1, mask = true;
      if (slot < 6) { if (slot < VARIANTS[l]) ci = set.particleCell[l][slot]; }
      else if (slot === 6) ci = set.lightCell[MATERIALS[l].kind];
      else { ci = set.shadowCell; mask = false; }
      if (ci >= 0 && !set.cells[ci].ready) return true; // wait for generation
      this.warmCursor++;
      if (ci < 0) continue;
      const key = (ci * 4096 + this.pxFor(ci, r)) * 2 + (mask ? 1 : 0);
      if (this.map.has(key)) continue;
      this.get(ci, r, mask);
      return true;
    }
    return false;
  }
}

let iconCache: SpriteCache | null = null;

/**
 * Draw a particle (unrotated, lit) centred at (cx, cy) with radius r into any
 * 2D context, in that context's current units. Used by the "next" preview.
 */
export function drawParticleIcon(ctx: CanvasRenderingContext2D, level: number, cx: number, cy: number, r: number, variant = 0) {
  if (!iconCache) iconCache = new SpriteCache();
  const t = ctx.getTransform();
  iconCache.setScale(Math.max(0.25, Math.hypot(t.a, t.b)));
  drawLitParticle(ctx, iconCache, level, variant, cx, cy, r, true);
}

/**
 * Draw albedo + light layer + (optionally) the contact shadow for an
 * unrotated particle. Shared by the overlay (drop preview) and icons.
 */
export function drawLitParticle(ctx: CanvasRenderingContext2D, cache: SpriteCache, level: number, variant: number, cx: number, cy: number, r: number, shadow: boolean) {
  const set = cache.set;
  const v = Math.min(variant, VARIANTS[level] - 1);
  if (shadow) {
    const sh = cache.get(set.shadowCell, r, false);
    const hs = r * SHADOW_EXTENT;
    ctx.drawImage(sh, cx + SHADOW_DX * r - hs, cy + SHADOW_DY * r - hs, hs * 2, hs * 2);
  }
  const ci = set.particleCell[level][v];
  const hs = cache.halfSizeFor(ci, r);
  ctx.drawImage(cache.get(ci, r), cx - hs, cy - hs, hs * 2, hs * 2);
  const li = set.lightCell[lightClassFor(level)];
  const hl = cache.halfSizeFor(li, r);
  ctx.drawImage(cache.get(li, r), cx - hl, cy - hl, hl * 2, hl * 2);
}

// ---------------------------------------------------------------
// Background / container art (identical for every backend)
// ---------------------------------------------------------------

let noiseTile: HTMLCanvasElement | null = null;
function getNoiseTile(): HTMLCanvasElement {
  if (noiseTile) return noiseTile;
  const n = 128;
  const c = makeCanvas(n, n);
  const g = c.getContext('2d')!;
  const img = g.createImageData(n, n);
  for (let i = 0; i < n * n; i++) {
    const x = i % n, y = (i / n) | 0;
    const v = hash01(x, y + 77) * 0.6 + vnoise(x * 0.11, y * 0.11) * 0.4;
    const b = (v * 255) | 0;
    img.data[i * 4] = b; img.data[i * 4 + 1] = b; img.data[i * 4 + 2] = b; img.data[i * 4 + 3] = 255;
  }
  g.putImageData(img, 0, 0);
  noiseTile = c;
  return c;
}

/**
 * Paint the static scene (backdrop, container interior, walls, floor) into a
 * w×h canvas mapped to GAME_W×GAME_H world units.
 */
export function paintBackground(target: HTMLCanvasElement) {
  const w = target.width, h = target.height;
  const g = target.getContext('2d')!;
  const sx = w / GAME_W, sy = h / GAME_H;
  g.setTransform(sx, 0, 0, sy, 0, 0);
  g.globalAlpha = 1;
  g.globalCompositeOperation = 'source-over';

  // backdrop
  let gr = g.createLinearGradient(0, 0, 0, GAME_H);
  gr.addColorStop(0, '#10162a'); gr.addColorStop(1, '#0b0f1d');
  g.fillStyle = gr; g.fillRect(0, 0, GAME_W, GAME_H);

  // container interior: cool slate so the warm earth tones pop
  gr = g.createLinearGradient(0, 0, 0, CB);
  gr.addColorStop(0, '#1d2740'); gr.addColorStop(0.55, '#182036'); gr.addColorStop(1, '#121a2b');
  g.fillStyle = gr; g.fillRect(CL, 0, CR - CL, CB);
  // soft centre glow
  const rg = g.createRadialGradient(GAME_W * 0.45, CB * 0.42, 40, GAME_W * 0.5, CB * 0.5, CB * 0.75);
  rg.addColorStop(0, 'rgba(120,140,190,0.10)'); rg.addColorStop(1, 'rgba(120,140,190,0)');
  g.fillStyle = rg; g.fillRect(CL, 0, CR - CL, CB);

  // faint lab grid (50 world units)
  g.strokeStyle = 'rgba(170,190,240,0.045)';
  g.lineWidth = 1 / Math.min(sx, sy);
  g.beginPath();
  for (let x = CL + 50; x < CR; x += 50) { g.moveTo(x, 0); g.lineTo(x, CB); }
  for (let y = CB - 50; y > 0; y -= 50) { g.moveTo(CL, y); g.lineTo(CR, y); }
  g.stroke();
  // scale ticks on the left inner wall (every 25, long every 100)
  g.strokeStyle = 'rgba(200,215,255,0.16)';
  g.lineWidth = 1.4 / Math.min(sx, sy);
  g.beginPath();
  for (let y = CB, i = 0; y > 30; y -= 25, i++) {
    const len = i % 4 === 0 ? 14 : 7;
    g.moveTo(CL, y); g.lineTo(CL + len, y);
    g.moveTo(CR, y); g.lineTo(CR - len, y);
  }
  g.stroke();

  // grain on the interior (device-pixel noise pattern)
  const pat = g.createPattern(getNoiseTile(), 'repeat');
  if (pat) {
    g.save();
    g.setTransform(1, 0, 0, 1, 0, 0);
    g.globalAlpha = 0.045;
    g.globalCompositeOperation = 'overlay';
    g.fillStyle = pat;
    g.fillRect(0, 0, w, h);
    g.restore();
  }

  // inner ambient occlusion along walls & floor
  const ao = (x0: number, y0: number, x1: number, y1: number, rx: number, ry: number, rw: number, rh: number) => {
    const l = g.createLinearGradient(x0, y0, x1, y1);
    l.addColorStop(0, 'rgba(3,5,12,0.55)'); l.addColorStop(1, 'rgba(3,5,12,0)');
    g.fillStyle = l; g.fillRect(rx, ry, rw, rh);
  };
  ao(CL, 0, CL + 22, 0, CL, 0, 22, CB);
  ao(CR, 0, CR - 22, 0, CR - 22, 0, 22, CB);
  ao(0, CB, 0, CB - 26, CL, CB - 26, CR - CL, 26);

  // walls & floor: anodised steel frame
  const wallGrad = (x0: number, x1: number) => {
    const l = g.createLinearGradient(x0, 0, x1, 0);
    l.addColorStop(0, '#2a3247'); l.addColorStop(0.45, '#3b4661'); l.addColorStop(1, '#232a3c');
    return l;
  };
  g.fillStyle = wallGrad(0, WALL_T); g.fillRect(0, 0, WALL_T, CB);
  g.fillStyle = wallGrad(CR + WALL_T, CR); g.fillRect(CR, 0, WALL_T, CB);
  const fl = g.createLinearGradient(0, CB, 0, GAME_H);
  fl.addColorStop(0, '#3e4966'); fl.addColorStop(0.35, '#2f3850'); fl.addColorStop(1, '#1d2335');
  g.fillStyle = fl; g.fillRect(0, CB, GAME_W, GAME_H - CB);
  // brushed texture on the frame
  if (pat) {
    g.save();
    g.beginPath();
    g.rect(0, 0, WALL_T, CB); g.rect(CR, 0, WALL_T, CB); g.rect(0, CB, GAME_W, GAME_H - CB);
    g.clip();
    g.setTransform(1, 0, 0, 1, 0, 0);
    g.globalAlpha = 0.08;
    g.globalCompositeOperation = 'overlay';
    g.fillStyle = pat;
    g.fillRect(0, 0, w, h);
    g.restore();
  }
  // bevel highlights / edges
  const px1 = 1 / Math.min(sx, sy);
  g.fillStyle = 'rgba(160,180,230,0.35)';
  g.fillRect(CL - 2 * px1, 0, 2 * px1, CB);
  g.fillRect(CR, 0, 2 * px1, CB);
  g.fillRect(CL - 2 * px1, CB, CR - CL + 4 * px1, 2 * px1);
  g.fillStyle = 'rgba(0,0,0,0.35)';
  g.fillRect(0, 0, 2 * px1, GAME_H);
  g.fillRect(GAME_W - 2 * px1, 0, 2 * px1, GAME_H);
  // rivets
  g.fillStyle = 'rgba(15,18,28,0.75)';
  for (let y = 60; y < CB; y += 140) {
    for (const x of [WALL_T / 2, CR + WALL_T / 2]) {
      g.beginPath(); g.arc(x, y, 3.4, 0, Math.PI * 2); g.fill();
    }
  }
  g.fillStyle = 'rgba(190,205,240,0.25)';
  for (let y = 60; y < CB; y += 140) {
    for (const x of [WALL_T / 2, CR + WALL_T / 2]) {
      g.beginPath(); g.arc(x - 0.9, y - 0.9, 1.6, 0, Math.PI * 2); g.fill();
    }
  }
  g.setTransform(1, 0, 0, 1, 0, 0);
}

/**
 * Atlas cell for a particle: its id-selected variant if generated, else the
 * level's variant 0 (generated on demand). Allocation-free.
 */
export function particleCellFor(set: TextureSet, level: number, id: number): number {
  const list = set.particleCell[level];
  let ci = list[variantFor(level, id)];
  if (!set.cells[ci].ready) {
    ci = list[0];
    if (!set.cells[ci].ready) set.ensureCell(ci);
  }
  return ci;
}

// ---------------------------------------------------------------
// GPU instance packing (shared by the WebGL and WebGPU backends)
// ---------------------------------------------------------------

/** x, y, r, angle, albedo(u, v, rUv), light(u, v, rUv) */
export const PARTICLE_FLOATS = 10;
/** x, y, halfSize, alpha, uv(u, v, halfUv) */
export const SHADOW_FLOATS = 7;

interface PackSource {
  count: number;
  px: Float32Array; py: Float32Array; radius: Float32Array; angle: Float32Array;
  level: Int32Array; id: Int32Array;
}

/** Fill particle instances; returns the instance count. Allocation-free. */
export function packParticleInstances(set: TextureSet, s: PackSource, out: Float32Array): number {
  const inv = 1 / ATLAS_SIZE;
  const cells = set.cells;
  const n = Math.min(s.count, (out.length / PARTICLE_FLOATS) | 0);
  for (let i = 0; i < n; i++) {
    const lv = s.level[i];
    const c = cells[particleCellFor(set, lv, s.id[i])];
    const l = cells[set.lightCell[MATERIALS[lv].kind]];
    const o = i * PARTICLE_FLOATS;
    out[o] = s.px[i]; out[o + 1] = s.py[i]; out[o + 2] = s.radius[i]; out[o + 3] = s.angle[i];
    out[o + 4] = (c.x + c.s * 0.5) * inv; out[o + 5] = (c.y + c.s * 0.5) * inv; out[o + 6] = c.rt * inv;
    out[o + 7] = (l.x + l.s * 0.5) * inv; out[o + 8] = (l.y + l.s * 0.5) * inv; out[o + 9] = l.rt * inv;
  }
  return n;
}

/** Fill contact-shadow instances; returns the instance count. Allocation-free. */
export function packShadowInstances(set: TextureSet, s: PackSource, out: Float32Array): number {
  const inv = 1 / ATLAS_SIZE;
  const c = set.cells[set.shadowCell];
  // The shadow fades to zero at 91% of the cell half-size; sampling only the
  // inner SHADOW_UV_INSET of the cell keeps bilinear/mip footprints from
  // bleeding the neighbouring (opaque) atlas cells into the quad edges.
  const k = SHADOW_UV_INSET;
  const u = (c.x + c.s * 0.5) * inv, v = (c.y + c.s * 0.5) * inv, h = c.s * 0.5 * k * inv;
  const n = Math.min(s.count, (out.length / SHADOW_FLOATS) | 0);
  for (let i = 0; i < n; i++) {
    const r = s.radius[i];
    const o = i * SHADOW_FLOATS;
    out[o] = s.px[i] + SHADOW_DX * r; out[o + 1] = s.py[i] + SHADOW_DY * r; out[o + 2] = r * SHADOW_EXTENT * k; out[o + 3] = 1;
    out[o + 4] = u; out[o + 5] = v; out[o + 6] = h;
  }
  return n;
}

/** Copy one atlas cell's rect at mip m into a tight buffer (for WebGL1, which lacks UNPACK_ROW_LENGTH). */
export function copyCellMip(set: TextureSet, c: Cell, m: number, out: Uint8Array): Uint8Array {
  const sm = c.s >> m, aw = ATLAS_SIZE >> m;
  const src = set.mips[m];
  const x0 = c.x >> m, y0 = c.y >> m;
  const view = out.subarray(0, sm * sm * 4);
  for (let y = 0; y < sm; y++) {
    const si = ((y0 + y) * aw + x0) * 4;
    view.set(src.subarray(si, si + sm * 4), y * sm * 4);
  }
  return view;
}
