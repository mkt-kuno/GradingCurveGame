// ================================================================
// Canvas2D renderer (fallback) — TODO: share textures/overlay with GPU paths
// ================================================================

import { LEVELS, GAME_W, GAME_H, WALL_T, CL, CR, CB, CONTAINER_W, DANGER_Y, DROP_Y } from './constants';
import { drawParticleIcon } from './textures';
import type { Renderer, RenderState } from './types';

export class Canvas2DRenderer implements Renderer {
  readonly kind = 'canvas2d' as const;
  private ctx: CanvasRenderingContext2D;
  private scale = 1;

  constructor(private canvas: HTMLCanvasElement) {
    this.ctx = canvas.getContext('2d')!;
  }

  resize(cssW: number, _cssH: number, dpr: number) {
    const s = Math.max(0.5, Math.min(2, (cssW * Math.min(dpr, 2)) / GAME_W));
    this.scale = s;
    const w = Math.round(GAME_W * s);
    const h = Math.round(GAME_H * s);
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
    }
  }

  draw(s: RenderState) {
    const ctx = this.ctx;
    ctx.setTransform(this.scale, 0, 0, this.scale, 0, 0);
    ctx.fillStyle = '#0f0f23';
    ctx.fillRect(0, 0, GAME_W, GAME_H);
    ctx.fillStyle = '#151530';
    ctx.fillRect(CL, 0, CONTAINER_W, GAME_H);
    ctx.fillStyle = '#1e1e45';
    ctx.fillRect(0, 0, WALL_T, GAME_H);
    ctx.fillRect(CR, 0, WALL_T, GAME_H);
    ctx.fillRect(0, CB, GAME_W, WALL_T);

    ctx.strokeStyle = `rgba(255,160,0,${0.6 + 0.4 * s.danger})`;
    ctx.lineWidth = 5;
    ctx.setLineDash([12, 6]);
    ctx.beginPath();
    ctx.moveTo(CL, DANGER_Y); ctx.lineTo(CR, DANGER_Y);
    ctx.stroke();
    ctx.setLineDash([]);

    for (let i = 0; i < s.count; i++) {
      ctx.save();
      ctx.translate(s.px[i], s.py[i]);
      ctx.rotate(s.angle[i]);
      drawParticleIcon(ctx, s.level[i], 0, 0, s.radius[i]);
      ctx.restore();
    }

    if (s.showForceChains) {
      const c = s.contacts;
      let maxF = 1;
      for (let k = 0; k < c.count; k++) if (c.fn[k] > maxF) maxF = c.fn[k];
      ctx.strokeStyle = 'rgba(255,60,30,0.8)';
      for (let k = 0; k < c.count; k++) {
        ctx.lineWidth = 1 + 8 * c.fn[k] / maxF;
        ctx.beginPath();
        ctx.moveTo(c.x1[k], c.y1[k]);
        ctx.lineTo(c.x2[k], c.y2[k]);
        ctx.stroke();
      }
    }

    for (const p of s.popups) {
      const a = 1 - p.age / p.life;
      ctx.font = 'bold 20px sans-serif';
      ctx.textAlign = 'center';
      ctx.fillStyle = `rgba(255,215,0,${a})`;
      ctx.fillText(p.text, p.x, p.y - p.age * 0.8);
    }

    if (s.canDrop && !s.gameOver) {
      const r = LEVELS[s.currentLevel].radius;
      const cx = Math.max(CL + r + 2, Math.min(CR - r - 2, s.dropX));
      drawParticleIcon(ctx, s.currentLevel, cx, DROP_Y, r);
    }
  }
}
