// ================================================================
// Shared 2D overlay — drawn with Canvas2D on top of every backend so the
// UI layer is pixel-identical on WebGPU / WebGL / Canvas2D:
//   force chains (DEM), particle labels, danger line, drop guide + preview,
//   effects, score popups, combo meter, paused / game-over dim.
// All drawing is in world units (GAME_W x GAME_H) via one setTransform;
// sizes that must stay legible are specified in CSS px and converted.
// Hot paths are allocation-free (typed-array buckets, cached sprites,
// cached font strings / dash arrays).
// ================================================================

import { LEVELS, GAME_W, GAME_H, CL, CR, CB, DANGER_Y, DROP_Y, MU_PP, MU_PW } from './constants';
import { SpriteCache, drawLitParticle, hexToRgb01, hash01 } from './textures';
import type { RenderState, Effect, ScorePopup, RendererKind } from './types';

/**
 * A scene backend draws the background, contact shadows and particles into
 * its surface. The overlay (this module) is drawn on top by renderer.ts.
 */
export interface SceneBackend {
  readonly kind: RendererKind;
  /** set when the backend can no longer draw (context / device lost) */
  lost: boolean;
  resize(view: View, background: HTMLCanvasElement): void;
  drawScene(s: RenderState): void;
  destroy(): void;
}

/** Backing-store mapping shared by the scene and the overlay. */
export interface View {
  /** backing store size (device px) */
  w: number;
  h: number;
  /** device px per world unit */
  sx: number;
  sy: number;
  /** CSS px per world unit (legibility sizing) */
  css: number;
}

/**
 * Backing store size for a canvas laid out at cssW x cssH: CSS size x
 * min(dpr, 2), capped at ~2.5 MP on compact (phone) profiles.
 */
export function computeView(cssW: number, cssH: number, dpr: number, compact: boolean, maxSide = 8192): View {
  const d = Math.max(1, Math.min(dpr || 1, 2));
  let w = Math.max(1, cssW * d), h = Math.max(1, cssH * d);
  const cap = compact ? 2.5e6 : 8.5e6;
  if (w * h > cap) { const f = Math.sqrt(cap / (w * h)); w *= f; h *= f; }
  if (w > maxSide) { h *= maxSide / w; w = maxSide; }
  if (h > maxSide) { w *= maxSide / h; h = maxSide; }
  w = Math.round(w); h = Math.round(h);
  return { w, h, sx: w / GAME_W, sy: h / GAME_H, css: cssW / GAME_W };
}

const TAU = Math.PI * 2;
const SLIDE_RATIO = 0.95;
/** Force-chain buckets: NB magnitude bins for sticking + NS for sliding contacts. */
const NB = 8;
const NS = 4;
const BIN_TMAX = 2; // t = fn / ref is binned over [0, TMAX)

function clamp01(x: number) { return x < 0 ? 0 : x > 1 ? 1 : x; }
function easeOut(t: number) { const u = 1 - t; return 1 - u * u * u; }

function rgba(r: number, g: number, b: number, a: number) {
  return `rgba(${Math.round(r * 255)},${Math.round(g * 255)},${Math.round(b * 255)},${a.toFixed(3)})`;
}

/** k-th smallest of a[0..n) (in place, Hoare quickselect, no allocation). */
function quickselect(a: Float32Array, n: number, k: number): number {
  let lo = 0, hi = n - 1;
  while (lo < hi) {
    const pivot = a[(lo + hi) >> 1];
    let i = lo, j = hi;
    while (i <= j) {
      while (a[i] < pivot) i++;
      while (a[j] > pivot) j--;
      if (i <= j) { const t = a[i]; a[i] = a[j]; a[j] = t; i++; j--; }
    }
    if (k <= j) hi = j;
    else if (k >= i) lo = i;
    else break;
  }
  return a[k];
}

export class Overlay {
  private view: View = computeView(GAME_W, GAME_H, 1, false);
  // --- force chains ---
  private fnScratch = new Float32Array(1024);
  private bucketIdx: Int32Array[] = [];
  private bucketCount = new Int32Array(NB + NS);
  private bucketStroke: string[] = [];
  private bucketGlow: string[] = [];
  private bucketWidth = new Float32Array(NB + NS);
  private refForce = 0;
  private lastTime = 0;
  // --- labels / dust sprites (rebuilt on resize) ---
  private labels: (HTMLCanvasElement | null)[] = [];
  private dust: HTMLCanvasElement[] = [];
  private dustWhite: HTMLCanvasElement | null = null;
  private ringColor: string[] = [];
  // --- cached strings ---
  private fontCache = new Map<number, string>();
  private comboText = '';
  private comboFor = -1;
  private comboPulseT = -10;
  private dashGuide = [0, 0];
  private dashDanger = [0, 0];
  private noDash: number[] = [];

  constructor(private sprites: SpriteCache) {
    for (let b = 0; b < NB + NS; b++) this.bucketIdx.push(new Int32Array(256));
    for (let b = 0; b < NB; b++) {
      const t = (b + 0.5) / NB * BIN_TMAX; // 0..2
      const u = clamp01(t / BIN_TMAX);
      // compression colormap: ember orange -> amber -> hot white
      const r = 1.0, g = 0.42 + 0.5 * u, bl = 0.16 + 0.62 * u * u;
      const a = 0.55 + 0.45 * Math.min(1, t);
      this.bucketStroke.push(rgba(r, g, bl, a));
      this.bucketGlow.push(rgba(1.0, 0.55 + 0.3 * u, 0.25, 0.22 * Math.min(1, t)));
    }
    for (let b = 0; b < NS; b++) {
      const t = (b + 0.5) / NS * BIN_TMAX;
      const a = 0.6 + 0.4 * Math.min(1, t);
      this.bucketStroke.push(rgba(0.35, 0.88, 1.0, a));
      this.bucketGlow.push(rgba(0.35, 0.88, 1.0, 0.2));
    }
    for (let l = 0; l < LEVELS.length; l++) {
      const c = hexToRgb01(LEVELS[l].color);
      this.ringColor.push(rgba(Math.min(1, c[0] * 1.25 + 0.1), Math.min(1, c[1] * 1.25 + 0.1), Math.min(1, c[2] * 1.25 + 0.1), 1));
    }
  }

  /** UI scale: 1 on phone-sized boards, up to 1.4 on large desktop boards */
  private ui = 1;

  resize(view: View) {
    this.view = view;
    this.ui = Math.max(1, Math.min(1.4, (view.css * GAME_W) / 520));
    this.fontCache.clear();
    this.buildLabelSprites();
    this.buildDustSprites();
  }

  private font(px: number, weight = 800): string {
    const key = Math.round(px * 4) * 10 + (weight / 100 | 0);
    let f = this.fontCache.get(key);
    if (!f) {
      f = `${weight} ${Math.round(px * 4) / 4}px system-ui,-apple-system,"Segoe UI","Hiragino Sans",sans-serif`;
      this.fontCache.set(key, f);
    }
    return f;
  }

  /** world units for a UI size given in phone CSS px (scaled up on big boards) */
  private cssToWorld(px: number) { return px * this.ui / Math.max(0.05, this.view.css); }
  /** world units for a line width given in phone CSS px (scales gently) */
  private lineToWorld(px: number) { return px * Math.sqrt(this.ui) / Math.max(0.05, this.view.css); }

  /** Upright sieve-size labels (device-resolution sprites with a dark backing). */
  private buildLabelSprites() {
    const v = this.view;
    this.labels = [];
    const devPerCss = v.sx / Math.max(0.05, v.css);
    for (let l = 0; l < LEVELS.length; l++) {
      const rCss = LEVELS[l].radius * v.css;
      const fCss = Math.min(15, Math.max(9.5, rCss * 0.27)) * Math.min(this.ui, 1.25);
      const text = LEVELS[l].sieve;
      const fDev = fCss * devPerCss;
      const c = document.createElement('canvas');
      const g = c.getContext('2d')!;
      g.font = this.font(fDev, 800);
      const tw = g.measureText(text).width;
      const padX = fDev * 0.42, padY = fDev * 0.2;
      const w = Math.ceil(tw + padX * 2), h = Math.ceil(fDev + padY * 2);
      // too small to read at this scale -> skip
      if (rCss < 11 || w / devPerCss > rCss * 1.85) { this.labels.push(null); continue; }
      c.width = w + 2; c.height = h + 2;
      g.font = this.font(fDev, 800);
      g.textAlign = 'center';
      g.textBaseline = 'middle';
      const rr = h / 2;
      g.beginPath();
      g.moveTo(1 + rr, 1); g.lineTo(1 + w - rr, 1);
      g.arc(1 + w - rr, 1 + rr, rr, -Math.PI / 2, Math.PI / 2);
      g.lineTo(1 + rr, 1 + h);
      g.arc(1 + rr, 1 + rr, rr, Math.PI / 2, Math.PI * 1.5);
      g.closePath();
      g.fillStyle = 'rgba(16,12,9,0.58)';
      g.fill();
      g.lineWidth = Math.max(1, devPerCss * 0.75);
      g.strokeStyle = 'rgba(255,240,215,0.22)';
      g.stroke();
      g.fillStyle = '#FFF6E6';
      g.fillText(text, 1 + w / 2, 1 + h / 2 + fDev * 0.04);
      this.labels.push(c);
    }
  }

  private buildDustSprites() {
    const mk = (r: number, g: number, b: number) => {
      const n = 32;
      const c = document.createElement('canvas');
      c.width = c.height = n;
      const x = c.getContext('2d')!;
      const gr = x.createRadialGradient(n / 2, n / 2, 0, n / 2, n / 2, n / 2);
      gr.addColorStop(0, rgba(r, g, b, 0.95));
      gr.addColorStop(0.45, rgba(r, g, b, 0.6));
      gr.addColorStop(1, rgba(r, g, b, 0));
      x.fillStyle = gr;
      x.fillRect(0, 0, n, n);
      return c;
    };
    this.dust = [];
    for (let l = 0; l < LEVELS.length; l++) {
      const c = hexToRgb01(LEVELS[l].color);
      // dust is paler than the stone itself
      this.dust.push(mk(c[0] * 0.7 + 0.3, c[1] * 0.7 + 0.27, c[2] * 0.7 + 0.22));
    }
    this.dustWhite = mk(1, 0.97, 0.9);
  }

  draw(ctx: CanvasRenderingContext2D, s: RenderState, clear: boolean) {
    const v = this.view;
    if (clear) {
      ctx.setTransform(1, 0, 0, 1, 0, 0);
      ctx.clearRect(0, 0, v.w, v.h);
    }
    ctx.setTransform(v.sx, 0, 0, v.sy, 0, 0);
    ctx.globalAlpha = 1;
    ctx.globalCompositeOperation = 'source-over';
    ctx.imageSmoothingEnabled = true;

    const chains = s.showForceChains && s.contacts.count > 0;
    if (chains) this.drawForceChains(ctx, s);
    if (!s.gameOver) this.drawLabels(ctx, s, chains);
    this.drawDangerLine(ctx, s);
    if (s.canDrop && !s.gameOver && !s.paused) this.drawDropPreview(ctx, s);
    this.drawEffects(ctx, s);
    this.drawPopups(ctx, s);
    this.drawCombo(ctx, s);
    if (s.showForceChains) this.drawChainLegend(ctx);
    if (s.paused || s.gameOver) this.drawDim(ctx, s);
    ctx.globalAlpha = 1;
  }

  // -------------------------------------------------------------
  // DEM force chains
  // -------------------------------------------------------------
  private drawForceChains(ctx: CanvasRenderingContext2D, s: RenderState) {
    const c = s.contacts;
    const n = c.count;
    if (this.fnScratch.length < n) this.fnScratch = new Float32Array(Math.max(n, this.fnScratch.length * 2));
    const sc = this.fnScratch;
    // non-finite forces (should never happen) must not poison the EMA
    for (let k = 0; k < n; k++) { const f = c.fn[k]; sc[k] = f >= 0 && f < 1e30 ? f : 0; }
    const p90 = Math.max(1e-6, quickselect(sc, n, Math.min(n - 1, Math.floor(0.9 * (n - 1)))));
    // temporally smoothed robust reference (EMA, tau ~0.6 s)
    const dt = this.lastTime > 0 ? Math.min(0.25, Math.max(0, s.time - this.lastTime)) : 1;
    this.lastTime = s.time;
    if (!(this.refForce > 0 && this.refForce < 1e30)) this.refForce = p90;
    else this.refForce += (p90 - this.refForce) * (1 - Math.exp(-dt / 0.6));
    const inv = 1 / this.refForce;

    const counts = this.bucketCount;
    counts.fill(0);
    for (let k = 0; k < n; k++) {
      const fn = c.fn[k];
      const t = fn * inv;
      if (!(t >= 0.04 && t < 1e30)) continue;
      const mu = c.wall[k] ? MU_PW : MU_PP;
      const sliding = c.ft[k] >= SLIDE_RATIO * mu * fn;
      const b = sliding
        ? NB + Math.min(NS - 1, Math.floor(t / BIN_TMAX * NS))
        : Math.min(NB - 1, Math.floor(t / BIN_TMAX * NB));
      let arr = this.bucketIdx[b];
      if (counts[b] >= arr.length) {
        const grown = new Int32Array(arr.length * 2);
        grown.set(arr);
        this.bucketIdx[b] = arr = grown;
      }
      arr[counts[b]++] = k;
    }

    // dim the scene so the chains read clearly
    ctx.fillStyle = 'rgba(8,10,18,0.30)';
    ctx.fillRect(CL, 0, CR - CL, CB);

    ctx.lineCap = 'round';
    ctx.setLineDash(this.noDash);
    const wpx = this.lineToWorld(1);
    const glow = s.profile.tier === 0;
    for (let b = 0; b < NB + NS; b++) {
      const cnt = counts[b];
      if (cnt === 0) continue;
      const sliding = b >= NB;
      const t = sliding ? ((b - NB) + 0.5) / NS * BIN_TMAX : (b + 0.5) / NB * BIN_TMAX;
      const width = (0.9 + 2.7 * Math.pow(t, 0.8)) * wpx;
      const idx = this.bucketIdx[b];
      ctx.beginPath();
      for (let q = 0; q < cnt; q++) {
        const k = idx[q];
        ctx.moveTo(c.x1[k], c.y1[k]);
        ctx.lineTo(c.x2[k], c.y2[k]);
      }
      if (glow && (t > 0.9 || sliding)) {
        ctx.strokeStyle = this.bucketGlow[b];
        ctx.lineWidth = width * 2.6;
        ctx.stroke();
      }
      // dark casing keeps thin chains visible on light stones
      if (t <= 0.9 && !sliding) {
        ctx.strokeStyle = 'rgba(20,10,4,0.35)';
        ctx.lineWidth = width + 1.6 * wpx;
        ctx.stroke();
      }
      ctx.strokeStyle = this.bucketStroke[b];
      ctx.lineWidth = width;
      ctx.stroke();
    }
    // contact points at the Coulomb limit: small cyan dots
    const sl = NB;
    let any = false;
    for (let b = sl; b < NB + NS; b++) if (counts[b] > 0) { any = true; break; }
    if (any) {
      ctx.fillStyle = 'rgba(190,245,255,0.95)';
      ctx.beginPath();
      const rr = 1.8 * wpx;
      for (let b = sl; b < NB + NS; b++) {
        const idx = this.bucketIdx[b];
        for (let q = 0; q < counts[b]; q++) {
          const k = idx[q];
          ctx.moveTo(c.x[k] + rr, c.y[k]);
          ctx.arc(c.x[k], c.y[k], rr, 0, TAU);
        }
      }
      ctx.fill();
    }
  }

  private drawChainLegend(ctx: CanvasRenderingContext2D) {
    const u = this.cssToWorld(1);
    const fs = 10.5 * u;
    const x1 = CR - 10 * u, y = DANGER_Y + 16 * u;
    ctx.font = this.font(fs, 700);
    ctx.textBaseline = 'middle';
    ctx.textAlign = 'right';
    ctx.globalAlpha = 0.9;
    ctx.fillStyle = 'rgba(10,14,24,0.55)';
    const w = 150 * u, h = 18 * u;
    ctx.fillRect(x1 - w, y - h / 2, w + 4 * u, h);
    ctx.lineCap = 'round';
    // compression swatch (thin -> thick)
    let x = x1 - w + 8 * u;
    for (let i = 0; i < 4; i++) {
      const b = Math.min(NB - 1, i * 2 + 1);
      ctx.strokeStyle = this.bucketStroke[b];
      ctx.lineWidth = (1 + i * 1.1) * u;
      ctx.beginPath(); ctx.moveTo(x, y); ctx.lineTo(x + 9 * u, y); ctx.stroke();
      x += 12 * u;
    }
    ctx.fillStyle = '#ffd9a8';
    ctx.textAlign = 'left';
    ctx.fillText('Fn', x, y);
    x += 22 * u;
    ctx.strokeStyle = this.bucketStroke[NB + 1];
    ctx.lineWidth = 2.5 * u;
    ctx.beginPath(); ctx.moveTo(x, y); ctx.lineTo(x + 12 * u, y); ctx.stroke();
    ctx.fillStyle = '#aef0ff';
    ctx.fillText('滑り/slip', x + 16 * u, y);
    ctx.globalAlpha = 1;
  }

  // -------------------------------------------------------------
  // Labels
  // -------------------------------------------------------------
  private drawLabels(ctx: CanvasRenderingContext2D, s: RenderState, chains: boolean) {
    const v = this.view;
    ctx.globalAlpha = chains ? 0.72 : 0.95;
    const isx = 1 / v.sx, isy = 1 / v.sy;
    for (let i = 0; i < s.count; i++) {
      const sp = this.labels[s.level[i]];
      if (!sp) continue;
      const w = sp.width * isx, h = sp.height * isy;
      // snap to device pixels so the text stays crisp
      const x = Math.round((s.px[i] - w / 2) * v.sx) * isx;
      const y = Math.round((s.py[i] - h / 2) * v.sy) * isy;
      ctx.drawImage(sp, x, y, w, h);
    }
    ctx.globalAlpha = 1;
  }

  // -------------------------------------------------------------
  // Danger line
  // -------------------------------------------------------------
  private drawDangerLine(ctx: CanvasRenderingContext2D, s: RenderState) {
    const u = this.cssToWorld(1);
    const d = clamp01(s.danger);
    const pulse = d > 0 ? 0.5 + 0.5 * Math.sin(s.time * (5 + 9 * d)) : 0;
    if (d > 0) {
      // red haze above the line
      const a = (0.12 + 0.33 * d) * (0.6 + 0.4 * pulse);
      ctx.globalAlpha = a;
      ctx.fillStyle = this.dangerGradient(ctx);
      ctx.fillRect(CL, DANGER_Y - 70, CR - CL, 70);
      ctx.globalAlpha = 1;
    }
    const r = 1, g = 0.67 - 0.45 * d, b = 0.24 - 0.1 * d;
    const alpha = d > 0 ? 0.7 + 0.3 * pulse : 0.55;
    const lineColor = rgbaCached(r, g, b, alpha);
    ctx.strokeStyle = lineColor;
    ctx.lineWidth = (2 + 2.5 * d * (0.5 + 0.5 * pulse)) * u;
    this.dashDanger[0] = 10 * u; this.dashDanger[1] = 7 * u;
    ctx.setLineDash(this.dashDanger);
    ctx.lineDashOffset = d > 0 ? -s.time * 40 * u * (1 + 2 * d) : 0;
    ctx.lineCap = 'butt';
    ctx.beginPath();
    ctx.moveTo(CL, DANGER_Y); ctx.lineTo(CR, DANGER_Y);
    ctx.stroke();
    ctx.setLineDash(this.noDash);
    ctx.lineDashOffset = 0;
    ctx.font = this.font(9.5 * u, 800);
    ctx.textAlign = 'left';
    ctx.textBaseline = 'bottom';
    ctx.fillStyle = lineColor;
    ctx.fillText(d > 0.5 ? 'DANGER!' : 'DEAD LINE', CL + 6 * u, DANGER_Y - 3 * u);
  }

  private dangerGrad: CanvasGradient | null = null;
  private dangerGradCtx: CanvasRenderingContext2D | null = null;
  private dangerGradient(ctx: CanvasRenderingContext2D): CanvasGradient {
    if (!this.dangerGrad || this.dangerGradCtx !== ctx) {
      const g = ctx.createLinearGradient(0, DANGER_Y - 70, 0, DANGER_Y);
      g.addColorStop(0, 'rgba(255,40,30,0)');
      g.addColorStop(1, 'rgba(255,40,30,1)');
      this.dangerGrad = g;
      this.dangerGradCtx = ctx;
    }
    return this.dangerGrad;
  }

  // -------------------------------------------------------------
  // Drop guide + preview particle
  // -------------------------------------------------------------
  private drawDropPreview(ctx: CanvasRenderingContext2D, s: RenderState) {
    const u = this.cssToWorld(1);
    const lv = s.currentLevel;
    const r = LEVELS[lv].radius;
    const x = Math.max(CL + r + 2, Math.min(CR - r - 2, s.dropX));
    if (s.profile.showDropGuide) {
      ctx.strokeStyle = 'rgba(235,240,255,0.22)';
      ctx.lineWidth = 1.5 * u;
      this.dashGuide[0] = 5 * u; this.dashGuide[1] = 6 * u;
      ctx.setLineDash(this.dashGuide);
      ctx.beginPath();
      ctx.moveTo(x, DROP_Y + r + 4 * u);
      ctx.lineTo(x, CB);
      ctx.stroke();
      ctx.setLineDash(this.noDash);
      // landing tick on the floor
      ctx.fillStyle = 'rgba(235,240,255,0.25)';
      ctx.fillRect(x - r, CB - 2 * u, 2 * r, 2 * u);
    }
    // gentle hover bob
    const bob = Math.sin(s.time * 3) * 1.5 * u;
    drawLitParticle(ctx, this.sprites, lv, 0, x, DROP_Y + bob, r, true);
    const lab = this.labels[lv];
    if (lab) {
      const v = this.view;
      const w = lab.width / v.sx, h = lab.height / v.sy;
      ctx.globalAlpha = 0.95;
      ctx.drawImage(lab, x - w / 2, DROP_Y + bob - h / 2, w, h);
      ctx.globalAlpha = 1;
    }
  }

  // -------------------------------------------------------------
  // Effects
  // -------------------------------------------------------------
  private drawEffects(ctx: CanvasRenderingContext2D, s: RenderState) {
    const tier = s.profile.tier;
    const u = this.cssToWorld(1);
    const list = s.effects;
    for (let i = 0; i < list.length; i++) {
      const e = list[i];
      const t = clamp01(e.age / Math.max(1, e.life));
      if (e.kind === 'merge') this.fxMerge(ctx, e, t, tier, u, false);
      else if (e.kind === 'max') this.fxMerge(ctx, e, t, tier, u, true);
      else this.fxPuff(ctx, e, t, tier, e.kind === 'drop');
    }
    ctx.globalAlpha = 1;
  }

  private fxMerge(ctx: CanvasRenderingContext2D, e: Effect, t: number, tier: number, u: number, max: boolean) {
    const R = LEVELS[Math.min(e.level, LEVELS.length - 1)].radius * (max ? 1.25 : 1);
    const k = easeOut(t);
    // flash
    if (t < 0.3 && this.dustWhite) {
      const fa = (0.3 - t) / 0.3;
      ctx.globalAlpha = fa * (max ? 0.75 : 0.45);
      const fr = R * (max ? 0.9 + 0.3 * k : 1.0 + 0.4 * k);
      ctx.drawImage(this.dustWhite, e.x - fr, e.y - fr, fr * 2, fr * 2);
    }
    // ring(s)
    const rings = max ? 2 : 1;
    for (let q = 0; q < rings; q++) {
      const tq = clamp01(t * (max ? 1.15 : 1) - q * 0.18);
      if (tq <= 0 || tq >= 1) continue;
      const kq = easeOut(tq);
      ctx.globalAlpha = Math.pow(1 - tq, 1.5) * 0.85;
      ctx.strokeStyle = max && q === 0 ? '#FFD86B' : this.ringColor[e.level];
      ctx.lineWidth = Math.max(1.5 * u, Math.min(R, 90) * 0.09 * (1 - tq));
      ctx.beginPath();
      ctx.arc(e.x, e.y, R * (max ? 0.55 + 0.6 * kq : 0.75 + 0.55 * kq), 0, TAU);
      ctx.stroke();
    }
    // sand-dust burst
    const sp = this.dust[e.level] ?? this.dustWhite!;
    const n = (max ? 28 : 14) >> (tier > 1 ? 2 : tier);
    const fall = R * 0.5 * t * t;
    for (let i = 0; i < n; i++) {
      const h1 = hash01(e.seed, i * 3), h2 = hash01(e.seed, i * 3 + 1), h3 = hash01(e.seed, i * 3 + 2);
      const a = (i + h1 * 0.8) / n * TAU;
      const dist = R * (0.5 + (0.55 + 0.9 * h2) * k * (max ? 1.5 : 1));
      const x = e.x + Math.cos(a) * dist;
      const y = e.y + Math.sin(a) * dist + fall;
      const sz = Math.min(R, 70) * (0.10 + 0.12 * h3) * (1 - 0.5 * t) * (max ? 1.3 : 1);
      ctx.globalAlpha = (1 - t) * (0.55 + 0.4 * h3);
      ctx.drawImage(sp, x - sz, y - sz, sz * 2, sz * 2);
    }
  }

  private fxPuff(ctx: CanvasRenderingContext2D, e: Effect, t: number, tier: number, drop: boolean) {
    const R = LEVELS[Math.min(e.level, LEVELS.length - 1)].radius;
    const sp = this.dust[e.level] ?? this.dustWhite!;
    const n = (drop ? 6 : 8) >> (tier > 1 ? 1 : 0);
    const k = easeOut(t);
    const baseY = drop ? e.y : e.y + R * 0.85;
    for (let i = 0; i < n; i++) {
      const h1 = hash01(e.seed, i * 2), h2 = hash01(e.seed, i * 2 + 1);
      const side = i % 2 === 0 ? -1 : 1;
      const x = e.x + side * R * (0.3 + (0.6 + 0.7 * h1) * k);
      const y = baseY - R * (drop ? 0.15 : 0.25) * k * (0.5 + h2);
      const sz = R * (0.16 + 0.12 * h2) * (0.7 + 0.6 * k);
      ctx.globalAlpha = (1 - t) * (drop ? 0.35 : 0.5);
      ctx.drawImage(sp, x - sz, y - sz, sz * 2, sz * 2);
    }
  }

  // -------------------------------------------------------------
  // Popups / combo
  // -------------------------------------------------------------
  private drawPopups(ctx: CanvasRenderingContext2D, s: RenderState) {
    const u = this.cssToWorld(1);
    const list = s.popups;
    const start = Math.max(0, list.length - s.profile.maxScorePopups);
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.lineJoin = 'round';
    for (let i = start; i < list.length; i++) {
      const p: ScorePopup = list[i];
      const t = clamp01(p.age / Math.max(1, p.life));
      let size: number, fill: string, stroke: string;
      switch (p.kind) {
        case 'max': size = 30; fill = '#FFD54F'; stroke = '#4a2200'; break;
        case 'step': size = 15; fill = '#A8ECFF'; stroke = '#062a3d'; break;
        case 'combo': size = 20; fill = '#FFA45E'; stroke = '#3d1400'; break;
        default: size = 19; fill = '#FFF0C2'; stroke = '#3a2210'; break;
      }
      const pop = 1 + 0.35 * Math.max(0, 1 - t * 7);
      const fs = size * pop * u;
      const rise = (p.kind === 'max' ? 70 : 46) * u * easeOut(t);
      const a = t < 0.65 ? 1 : (1 - t) / 0.35;
      const halfW = p.text.length * fs * 0.3;
      const x = Math.max(CL + halfW + 4 * u, Math.min(CR - halfW - 4 * u, p.x));
      const y = Math.max(fs, p.y - rise);
      ctx.globalAlpha = a;
      ctx.font = this.font(fs, 900);
      ctx.lineWidth = fs * 0.2;
      ctx.strokeStyle = stroke;
      ctx.strokeText(p.text, x, y);
      ctx.fillStyle = fill;
      ctx.fillText(p.text, x, y);
    }
    ctx.globalAlpha = 1;
  }

  private drawCombo(ctx: CanvasRenderingContext2D, s: RenderState) {
    if (s.comboCount <= 1 || s.gameOver) { this.comboFor = -1; return; }
    const u = this.cssToWorld(1);
    if (this.comboFor !== s.comboCount) {
      this.comboFor = s.comboCount;
      this.comboText = `COMBO ×${s.comboCount}`;
      this.comboPulseT = s.time;
    }
    const pt = clamp01((s.time - this.comboPulseT) / 0.25);
    const scale = 1 + 0.3 * (1 - pt);
    const x = CL + 12 * u, y = 22 * u;
    const fs = 19 * scale * u;
    // Fade the meter while the drop preview sits underneath it (left side,
    // narrow phone boards) so the aim particle stays visible.
    let alpha = 1;
    if (s.canDrop && !s.paused) {
      const r = LEVELS[s.currentLevel].radius;
      const right = x + Math.max(116 * u, this.comboText.length * fs * 0.62);
      const px = Math.max(CL + r + 2, Math.min(CR - r - 2, s.dropX));
      if (px - r < right && DROP_Y - r < y + 22 * u) alpha = 0.4;
    }
    ctx.globalAlpha = alpha;
    ctx.font = this.font(fs, 900);
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    ctx.lineJoin = 'round';
    ctx.lineWidth = fs * 0.22;
    ctx.strokeStyle = '#3d1400';
    ctx.strokeText(this.comboText, x, y);
    ctx.fillStyle = s.comboCount >= 5 ? '#FF7A45' : '#FFC24A';
    ctx.fillText(this.comboText, x, y);
    // remaining-window bar
    const bw = 112 * u, bh = 5 * u, by = y + 14 * u;
    ctx.fillStyle = 'rgba(0,0,0,0.45)';
    ctx.fillRect(x - u, by - u, bw + 2 * u, bh + 2 * u);
    ctx.fillStyle = 'rgba(255,255,255,0.12)';
    ctx.fillRect(x, by, bw, bh);
    const ratio = clamp01(s.comboRatio);
    ctx.fillStyle = ratio < 0.3 ? '#FF6B4A' : '#FFC24A';
    ctx.fillRect(x, by, bw * ratio, bh);
    ctx.globalAlpha = 1;
  }

  private drawDim(ctx: CanvasRenderingContext2D, s: RenderState) {
    ctx.fillStyle = s.paused ? 'rgba(6,9,18,0.55)' : 'rgba(6,9,18,0.3)';
    ctx.fillRect(0, 0, GAME_W, GAME_H);
    if (s.paused && !s.gameOver) {
      const u = this.cssToWorld(1);
      ctx.font = this.font(26 * u, 900);
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillStyle = '#f2f4ff';
      ctx.fillText('一時停止 / PAUSED', GAME_W / 2, GAME_H * 0.45);
    }
  }
}

// small cache for the few dynamic danger colours (quantised)
const rgbaMap = new Map<number, string>();
function rgbaCached(r: number, g: number, b: number, a: number): string {
  const key = (((Math.round(r * 31) * 32 + Math.round(g * 31)) * 32 + Math.round(b * 31)) * 64) + Math.round(a * 63);
  let s = rgbaMap.get(key);
  if (!s) { s = rgba(Math.round(r * 31) / 31, Math.round(g * 31) / 31, Math.round(b * 31) / 31, Math.round(a * 63) / 63); rgbaMap.set(key, s); }
  return s;
}
