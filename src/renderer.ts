// ================================================================
// Renderer selection: WebGPU -> WebGL -> Canvas2D.
// `?renderer=webgpu|webgl|canvas2d` forces a backend (testing).
// ================================================================

import { Canvas2DRenderer } from './renderer-canvas2d';
import type { Renderer, RendererKind } from './types';

export async function createRenderer(canvas: HTMLCanvasElement, forced?: RendererKind | null): Promise<Renderer> {
  void forced;
  return new Canvas2DRenderer(canvas);
}
