// ================================================================
// Renderer front-end: WebGPU -> WebGL -> Canvas2D with graceful fallback.
// `?renderer=webgpu|webgl|canvas2d` forces the first backend tried.
//
// Layering: GPU backends draw into their own "surface" canvas inserted
// behind the game canvas; the game canvas itself always carries a 2D
// context used for the shared overlay (overlay.ts). With Canvas2D the scene
// and the overlay share that one context. Owning the surface lets us swap
// backends at runtime (WebGPU device lost -> WebGL, WebGL context lost ->
// fresh WebGL -> Canvas2D) without touching the canvas that receives input.
// ================================================================

import { GAME_W, GAME_H } from './constants';
import { Canvas2DScene } from './renderer-canvas2d';
import { WebGLScene } from './renderer-webgl';
import { WebGPUScene } from './renderer-webgpu';
import { Overlay, computeView, type SceneBackend, type View } from './overlay';
import { SpriteCache, paintBackground } from './textures';
import type { Renderer, RendererKind, RenderState } from './types';

const ORDER: RendererKind[] = ['webgpu', 'webgl', 'canvas2d'];
const MAX_SIDE = 4096;

class ManagedRenderer implements Renderer {
  private ctx2d: CanvasRenderingContext2D;
  private sprites = new SpriteCache();
  private overlay = new Overlay(this.sprites);
  private scene!: SceneBackend;
  private surface: HTMLCanvasElement | null = null;
  private bg = document.createElement('canvas');
  private cssW = GAME_W;
  private cssH = GAME_H;
  private dpr = 1;
  private compact = false;
  private view: View | null = null;
  private webglRecoveries = 0;

  constructor(private canvas: HTMLCanvasElement) {
    const ctx = canvas.getContext('2d');
    if (!ctx) throw new Error('2D canvas unavailable');
    this.ctx2d = ctx;
    // The overlay canvas must stack above the GPU surface. Both stay at
    // z-index auto/0 and the surface is inserted BEFORE the canvas, so tree
    // order puts the canvas on top; no explicit z-index on the canvas, which
    // would also lift it above later siblings such as the #game-section
    // ::after danger glow (hidden on Canvas2D, where the canvas is opaque).
    if (getComputedStyle(canvas).position === 'static') canvas.style.position = 'relative';
    const parent = canvas.parentElement;
    if (parent && getComputedStyle(parent).position === 'static') parent.style.position = 'relative';
    const rect = canvas.getBoundingClientRect();
    if (rect.width > 1 && rect.height > 1) { this.cssW = rect.width; this.cssH = rect.height; }
    this.dpr = window.devicePixelRatio || 1;
    this.compact = document.body.classList.contains('compact');
  }

  get kind(): RendererKind { return this.scene.kind; }

  async init(forced: RendererKind | null) {
    const fi = forced ? ORDER.indexOf(forced) : -1;
    const order = fi > 0 ? ORDER.slice(fi) : ORDER;
    for (const kind of order) {
      try {
        this.scene = await this.make(kind);
        break;
      } catch (err) {
        console.warn(`[render] ${kind} unavailable, falling back:`, err);
      }
    }
    console.info(`[render] using ${this.scene.kind}`);
    this.applySize();
  }

  private newSurface(): HTMLCanvasElement {
    const s = document.createElement('canvas');
    s.setAttribute('aria-hidden', 'true');
    s.style.cssText = 'position:absolute;left:0;top:0;width:100%;height:100%;border-radius:12px;pointer-events:none;display:block';
    if (this.view) { s.width = this.view.w; s.height = this.view.h; }
    this.canvas.parentElement!.insertBefore(s, this.canvas);
    return s;
  }

  private dropSurface() {
    this.surface?.remove();
    this.surface = null;
  }

  private async make(kind: RendererKind): Promise<SceneBackend> {
    if (kind === 'canvas2d') {
      this.dropSurface();
      return new Canvas2DScene(this.ctx2d, this.sprites);
    }
    const surface = this.newSurface();
    try {
      const scene = kind === 'webgpu' ? await WebGPUScene.create(surface) : new WebGLScene(surface);
      this.dropSurface();
      this.surface = surface;
      return scene;
    } catch (err) {
      surface.remove();
      throw err;
    }
  }

  /** Synchronous recovery after a lost device / context. */
  private recover() {
    const lostKind = this.scene.kind;
    try { this.scene.destroy(); } catch { /* ignore */ }
    let next: SceneBackend | null = null;
    if (this.webglRecoveries < 2) {
      const surface = this.newSurface();
      try {
        next = new WebGLScene(surface);
        this.webglRecoveries++;
        this.dropSurface();
        this.surface = surface;
      } catch (err) {
        surface.remove();
        console.warn('[render] WebGL recovery failed:', err);
      }
    }
    if (!next) {
      this.dropSurface();
      next = new Canvas2DScene(this.ctx2d, this.sprites);
    }
    console.warn(`[render] ${lostKind} lost -> ${next.kind}`);
    this.scene = next;
    if (this.view) this.scene.resize(this.view, this.bg);
  }

  resize(cssW: number, cssH: number, dpr: number) {
    if (cssW < 2 || cssH < 2) return;
    this.cssW = cssW;
    this.cssH = cssH;
    this.dpr = dpr;
    this.applySize();
  }

  private applySize() {
    const v = computeView(this.cssW, this.cssH, this.dpr, this.compact, MAX_SIDE);
    const same = this.view && this.view.w === v.w && this.view.h === v.h && Math.abs(this.view.css - v.css) < 1e-4;
    if (same) return;
    this.view = v;
    if (this.canvas.width !== v.w || this.canvas.height !== v.h) {
      this.canvas.width = v.w;
      this.canvas.height = v.h;
    }
    this.bg.width = v.w;
    this.bg.height = v.h;
    paintBackground(this.bg);
    this.sprites.setScale(v.sx);
    this.overlay.resize(v);
    this.scene.resize(v, this.bg);
  }

  draw(s: RenderState) {
    if (s.profile.compact !== this.compact) {
      this.compact = s.profile.compact;
      this.applySize();
    }
    if (this.scene.lost) this.recover();
    const set = this.sprites.set;
    if (!set.complete) set.pump(this.compact ? 0.8 : 1.5);
    this.scene.drawScene(s);
    this.overlay.draw(this.ctx2d, s, this.scene.kind !== 'canvas2d');
  }
}

export async function createRenderer(canvas: HTMLCanvasElement, forced?: RendererKind | null): Promise<Renderer> {
  const r = new ManagedRenderer(canvas);
  await r.init(forced ?? null);
  return r;
}
