// ================================================================
// Canvas2D scene backend (fallback + reference look).
// Uses the shared procedural texture set via pre-scaled sprites:
//   pass 1 contact shadows, pass 2 rotated albedo, pass 3 unrotated
//   world-space lighting layer — the same composite the GPU shaders do.
// No per-particle save/restore or gradients; sprites are cached per scale.
// ================================================================

import type { RenderState } from './types';
import type { SceneBackend, View } from './overlay';
import { SpriteCache, particleCellFor, lightClassFor, SHADOW_EXTENT, SHADOW_DX, SHADOW_DY } from './textures';

export class Canvas2DScene implements SceneBackend {
  readonly kind = 'canvas2d' as const;
  lost = false;
  private view: View | null = null;
  private bg: HTMLCanvasElement | null = null;

  constructor(private ctx: CanvasRenderingContext2D, private sprites: SpriteCache) {}

  resize(view: View, background: HTMLCanvasElement) {
    this.view = view;
    this.bg = background;
    this.warming = true;
  }

  drawScene(s: RenderState) {
    const v = this.view;
    if (!v || !this.bg) return;
    const ctx = this.ctx;
    const sp = this.sprites;
    const set = sp.set;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.globalAlpha = 1;
    ctx.globalCompositeOperation = 'source-over';
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(this.bg, 0, 0);

    const sx = v.sx, sy = v.sy;
    const n = s.count;
    ctx.setTransform(sx, 0, 0, sy, 0, 0);

    // 1. soft contact shadows (skipped only on the minimal tier)
    if (s.profile.tier < 2) {
      for (let i = 0; i < n; i++) {
        const r = s.radius[i];
        const img = sp.get(set.shadowCell, r, false);
        const hs = r * SHADOW_EXTENT;
        ctx.drawImage(img, s.px[i] + SHADOW_DX * r - hs, s.py[i] + SHADOW_DY * r - hs, hs * 2, hs * 2);
      }
    }

    // 2. per particle: rotated albedo, then the unrotated world-space
    //    lighting layer (interleaved so overlaps stack like the GPU path)
    const lightCells = set.lightCell;
    for (let i = 0; i < n; i++) {
      const r = s.radius[i];
      const lv = s.level[i];
      const x = s.px[i], y = s.py[i];
      const ci = particleCellFor(set, lv, s.id[i]);
      const img = sp.get(ci, r);
      const hs = sp.halfSizeFor(ci, r);
      const a = s.angle[i];
      const c = Math.cos(a), sn = Math.sin(a);
      ctx.setTransform(c * sx, sn * sy, -sn * sx, c * sy, x * sx, y * sy);
      ctx.drawImage(img, -hs, -hs, hs * 2, hs * 2);
      const li = lightCells[lightClassFor(lv)];
      const lim = sp.get(li, r);
      const hl = sp.halfSizeFor(li, r);
      ctx.setTransform(sx, 0, 0, sy, x * sx, y * sy);
      ctx.drawImage(lim, -hl, -hl, hl * 2, hl * 2);
    }
    ctx.setTransform(sx, 0, 0, sy, 0, 0);
    // build upcoming sprites ahead of time (one per frame)
    if (this.warming) this.warming = sp.prewarm();
  }

  private warming = true;

  destroy() { /* nothing owned */ }
}
