// ================================================================
// Particle textures — shared by every renderer (WebGPU / WebGL / Canvas2D)
// and by DOM previews, so particles look identical on every platform.
// ================================================================

import { LEVELS } from './constants';

function lighten(hex: string, amt: number): string {
  const n = parseInt(hex.slice(1), 16);
  const r = Math.min(255, ((n >> 16) & 0xFF) + amt);
  const g = Math.min(255, ((n >> 8) & 0xFF) + amt);
  const b = Math.min(255, (n & 0xFF) + amt);
  return `#${((r << 16) | (g << 8) | b).toString(16).padStart(6, '0')}`;
}

/**
 * Draw a particle icon (static, unrotated, lit) centred at (cx, cy) with
 * radius r into any 2D context. Used by the "next" preview and HUD.
 */
export function drawParticleIcon(ctx: CanvasRenderingContext2D, level: number, cx: number, cy: number, r: number) {
  const info = LEVELS[level];
  const grad = ctx.createRadialGradient(cx - r * 0.25, cy - r * 0.25, r * 0.05, cx, cy, r);
  grad.addColorStop(0, lighten(info.color, 35));
  grad.addColorStop(1, info.color);
  ctx.beginPath();
  ctx.arc(cx, cy, r, 0, Math.PI * 2);
  ctx.fillStyle = grad;
  ctx.fill();
  ctx.strokeStyle = info.strokeColor;
  ctx.lineWidth = Math.max(1, r * 0.04);
  ctx.stroke();
  ctx.font = `bold ${Math.max(6, Math.floor(r * 0.3))}px sans-serif`;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillStyle = '#3E2723';
  ctx.fillText(info.sieve, cx, cy);
}
