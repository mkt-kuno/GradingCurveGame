// ================================================================
// WebGPU scene backend. Same look as WebGL/Canvas2D: background texture,
// instanced soft contact shadows and textured particles from the shared
// procedural atlas (CPU mip chain — WebGPU has no generateMipmap).
//
// Creation validates everything (shader compilation info + a validation
// error scope around pipeline/resource creation) BEFORE the canvas gets a
// 'webgpu' context, so a failure leaves the surface reusable for WebGL.
// device.lost marks the backend `lost`; renderer.ts swaps in WebGL.
// ================================================================

import { GAME_W, GAME_H } from './constants';
import type { RenderState } from './types';
import type { SceneBackend, View } from './overlay';
import {
  getTextureSet, packParticleInstances, packShadowInstances,
  PARTICLE_FLOATS, SHADOW_FLOATS, ATLAS_SIZE, COARSE_MIP_START, type TextureSet,
} from './textures';

const MAX_INST = 1024;

const WGSL = /* wgsl */ `
struct U { xf: vec4f };
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var samp: sampler;
@group(0) @binding(2) var tex: texture_2d<f32>;

struct PO {
  @builtin(position) pos: vec4f,
  @location(0) alb: vec2f,
  @location(1) lit: vec2f,
  @location(2) c: vec2f,
  @location(3) rpx: f32,
};

@vertex fn vs_particle(@location(0) corner: vec2f, @location(1) a: vec4f, @location(2) b: vec3f, @location(3) l: vec3f) -> PO {
  var o: PO;
  let rpx = a.z * u.xf.z;
  let c = corner * (1.0 + 1.5 / max(rpx, 1.0));
  let w = a.xy + c * a.z;
  o.pos = vec4f(w.x * u.xf.x - 1.0, 1.0 - w.y * u.xf.y, 0.0, 1.0);
  let cs = cos(a.w);
  let sn = sin(a.w);
  let rc = vec2f(c.x * cs + c.y * sn, -c.x * sn + c.y * cs);
  o.alb = b.xy + rc * b.z;
  o.lit = l.xy + c * l.z;
  o.c = c;
  o.rpx = rpx;
  return o;
}

@fragment fn fs_particle(i: PO) -> @location(0) vec4f {
  let alb = textureSample(tex, samp, i.alb).rgb;
  let L = textureSample(tex, samp, i.lit);
  let cov = clamp((1.0 - length(i.c)) * i.rpx + 0.5, 0.0, 1.0);
  let col = alb * (1.0 - L.a) + L.rgb;
  return vec4f(col * cov, cov);
}

struct SO {
  @builtin(position) pos: vec4f,
  @location(0) uv: vec2f,
  @location(1) a: f32,
};

@vertex fn vs_sprite(@location(0) corner: vec2f, @location(1) a: vec4f, @location(2) b: vec3f) -> SO {
  var o: SO;
  let w = a.xy + corner * a.z;
  o.pos = vec4f(w.x * u.xf.x - 1.0, 1.0 - w.y * u.xf.y, 0.0, 1.0);
  o.uv = b.xy + corner * b.z;
  o.a = a.w;
  return o;
}

@fragment fn fs_sprite(i: SO) -> @location(0) vec4f {
  return textureSample(tex, samp, i.uv) * i.a;
}

struct BO {
  @builtin(position) pos: vec4f,
  @location(0) uv: vec2f,
};

@vertex fn vs_bg(@location(0) corner: vec2f) -> BO {
  var o: BO;
  o.pos = vec4f(corner, 0.0, 1.0);
  o.uv = vec2f(corner.x * 0.5 + 0.5, 0.5 - corner.y * 0.5);
  return o;
}

@fragment fn fs_bg(i: BO) -> @location(0) vec4f {
  return textureSample(tex, samp, i.uv);
}
`;

/** Reject if a promise does not settle in time (a hung driver must not block start-up). */
function withTimeout<T>(p: Promise<T>, ms: number, what: string): Promise<T> {
  return new Promise<T>((resolve, reject) => {
    const t = setTimeout(() => reject(new Error(what + ' timed out')), ms);
    p.then((v) => { clearTimeout(t); resolve(v); }, (e) => { clearTimeout(t); reject(e); });
  });
}

// GPUBufferUsage / GPUTextureUsage flags as literals (globals may be absent)
const BU_VERTEX = 0x20, BU_UNIFORM = 0x40, BU_COPY_DST = 0x08;
const TU_COPY_DST = 0x02, TU_TEXTURE_BINDING = 0x04, TU_RENDER_ATTACHMENT = 0x10;

export class WebGPUScene implements SceneBackend {
  readonly kind = 'webgpu' as const;
  lost = false;
  private ctx: GPUCanvasContext | null = null;
  private set: TextureSet = getTextureSet();
  private uploaded = 0;
  private coarseUploaded = -1;
  private pData = new Float32Array(MAX_INST * PARTICLE_FLOATS);
  private sData = new Float32Array(MAX_INST * SHADOW_FLOATS);
  private uData = new Float32Array(4);
  private bgTex: GPUTexture | null = null;
  private bgGroup: GPUBindGroup | null = null;
  private view: View | null = null;
  private passDesc: GPURenderPassDescriptor;
  private colorAtt: GPURenderPassColorAttachment;

  private constructor(
    private canvas: HTMLCanvasElement,
    private device: GPUDevice,
    private format: GPUTextureFormat,
    private pParticle: GPURenderPipeline,
    private pSprite: GPURenderPipeline,
    private pBg: GPURenderPipeline,
    private layout: GPUBindGroupLayout,
    private sampler: GPUSampler,
    private bgSampler: GPUSampler,
    private atlas: GPUTexture,
    private atlasGroup: GPUBindGroup,
    private uBuf: GPUBuffer,
    private quad: GPUBuffer,
    private pBuf: GPUBuffer,
    private sBuf: GPUBuffer,
  ) {
    this.colorAtt = {
      view: undefined as unknown as GPUTextureView,
      clearValue: { r: 0.04, g: 0.06, b: 0.11, a: 1 },
      loadOp: 'clear',
      storeOp: 'store',
    };
    this.passDesc = { colorAttachments: [this.colorAtt] };
    device.lost.then((info) => {
      console.warn('[render] WebGPU device lost:', info.reason, info.message);
      this.lost = true;
    });
  }

  /** Create and fully validate a WebGPU backend; throws on any failure. */
  static async create(canvas: HTMLCanvasElement): Promise<WebGPUScene> {
    const gpu = (navigator as Navigator & { gpu?: GPU }).gpu;
    if (!gpu) throw new Error('navigator.gpu missing');
    const adapter = await withTimeout(gpu.requestAdapter({ powerPreference: 'high-performance' }), 2500, 'requestAdapter');
    if (!adapter) throw new Error('no WebGPU adapter');
    const device = await withTimeout(adapter.requestDevice(), 2500, 'requestDevice');
    const format = gpu.getPreferredCanvasFormat();
    device.pushErrorScope('validation');
    device.pushErrorScope('out-of-memory');

    const module = device.createShaderModule({ code: WGSL });
    const info = await module.getCompilationInfo();
    const errs = info.messages.filter(m => m.type === 'error');
    if (errs.length) {
      await device.popErrorScope(); await device.popErrorScope();
      device.destroy();
      throw new Error('WGSL: ' + errs.map(m => `${m.lineNum}:${m.linePos} ${m.message}`).join('; '));
    }

    const layout = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: 1 | 2, buffer: { type: 'uniform' } },
        { binding: 1, visibility: 2, sampler: { type: 'filtering' } },
        { binding: 2, visibility: 2, texture: { sampleType: 'float' } },
      ],
    });
    const pl = device.createPipelineLayout({ bindGroupLayouts: [layout] });
    const blend: GPUBlendState = {
      color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' },
      alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' },
    };
    const quadLayout: GPUVertexBufferLayout = { arrayStride: 8, attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x2' }] };
    const pParticle = device.createRenderPipeline({
      layout: pl,
      vertex: {
        module, entryPoint: 'vs_particle',
        buffers: [quadLayout, {
          arrayStride: PARTICLE_FLOATS * 4, stepMode: 'instance',
          attributes: [
            { shaderLocation: 1, offset: 0, format: 'float32x4' },
            { shaderLocation: 2, offset: 16, format: 'float32x3' },
            { shaderLocation: 3, offset: 28, format: 'float32x3' },
          ],
        }],
      },
      fragment: { module, entryPoint: 'fs_particle', targets: [{ format, blend }] },
      primitive: { topology: 'triangle-list' },
    });
    const pSprite = device.createRenderPipeline({
      layout: pl,
      vertex: {
        module, entryPoint: 'vs_sprite',
        buffers: [quadLayout, {
          arrayStride: SHADOW_FLOATS * 4, stepMode: 'instance',
          attributes: [
            { shaderLocation: 1, offset: 0, format: 'float32x4' },
            { shaderLocation: 2, offset: 16, format: 'float32x3' },
          ],
        }],
      },
      fragment: { module, entryPoint: 'fs_sprite', targets: [{ format, blend }] },
      primitive: { topology: 'triangle-list' },
    });
    const pBg = device.createRenderPipeline({
      layout: pl,
      vertex: { module, entryPoint: 'vs_bg', buffers: [quadLayout] },
      fragment: { module, entryPoint: 'fs_bg', targets: [{ format }] },
      primitive: { topology: 'triangle-list' },
    });

    const sampler = device.createSampler({
      magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear',
      addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge',
    });
    const bgSampler = device.createSampler({ magFilter: 'linear', minFilter: 'linear' });

    const set = getTextureSet();
    const atlas = device.createTexture({
      size: [ATLAS_SIZE, ATLAS_SIZE], format: 'rgba8unorm', mipLevelCount: set.mipCount,
      usage: TU_TEXTURE_BINDING | TU_COPY_DST,
    });
    for (let m = 0; m < set.mipCount; m++) {
      const s = ATLAS_SIZE >> m;
      device.queue.writeTexture({ texture: atlas, mipLevel: m }, set.mips[m], { bytesPerRow: s * 4, rowsPerImage: s }, [s, s]);
    }

    const uBuf = device.createBuffer({ size: 16, usage: BU_UNIFORM | BU_COPY_DST });
    const atlasGroup = device.createBindGroup({
      layout,
      entries: [
        { binding: 0, resource: { buffer: uBuf } },
        { binding: 1, resource: sampler },
        { binding: 2, resource: atlas.createView() },
      ],
    });
    const quadData = new Float32Array([-1, -1, 1, -1, -1, 1, -1, 1, 1, -1, 1, 1]);
    const quad = device.createBuffer({ size: quadData.byteLength, usage: BU_VERTEX | BU_COPY_DST });
    device.queue.writeBuffer(quad, 0, quadData);
    const pBuf = device.createBuffer({ size: MAX_INST * PARTICLE_FLOATS * 4, usage: BU_VERTEX | BU_COPY_DST });
    const sBuf = device.createBuffer({ size: MAX_INST * SHADOW_FLOATS * 4, usage: BU_VERTEX | BU_COPY_DST });

    const oom = await device.popErrorScope();
    const val = await device.popErrorScope();
    if (oom || val) {
      device.destroy();
      throw new Error('WebGPU validation: ' + (val ?? oom)!.message);
    }

    const ctx = canvas.getContext('webgpu') as GPUCanvasContext | null;
    if (!ctx) { device.destroy(); throw new Error('webgpu canvas context unavailable'); }
    ctx.configure({ device, format, alphaMode: 'opaque' });

    const scene = new WebGPUScene(canvas, device, format, pParticle, pSprite, pBg, layout, sampler, bgSampler, atlas, atlasGroup, uBuf, quad, pBuf, sBuf);
    scene.ctx = ctx;
    scene.uploaded = set.readyOrder.length;
    scene.coarseUploaded = set.coarseVersion;
    device.addEventListener('uncapturederror', (e) => {
      console.warn('[render] WebGPU error:', (e as GPUUncapturedErrorEvent).error.message);
    });
    return scene;
  }

  resize(view: View, background: HTMLCanvasElement) {
    this.view = view;
    if (this.canvas.width !== view.w || this.canvas.height !== view.h) {
      this.canvas.width = view.w;
      this.canvas.height = view.h;
    }
    if (this.lost) return;
    const d = this.device;
    this.bgTex?.destroy();
    this.bgTex = d.createTexture({
      size: [background.width, background.height], format: 'rgba8unorm',
      usage: TU_TEXTURE_BINDING | TU_COPY_DST | TU_RENDER_ATTACHMENT,
    });
    d.queue.copyExternalImageToTexture({ source: background }, { texture: this.bgTex }, [background.width, background.height]);
    this.bgGroup = d.createBindGroup({
      layout: this.layout,
      entries: [
        { binding: 0, resource: { buffer: this.uBuf } },
        { binding: 1, resource: this.bgSampler },
        { binding: 2, resource: this.bgTex.createView() },
      ],
    });
  }

  private syncAtlas() {
    const set = this.set;
    if (this.uploaded >= set.readyOrder.length && this.coarseUploaded === set.coarseVersion) return;
    const q = this.device.queue;
    while (this.uploaded < set.readyOrder.length) {
      const c = set.cells[set.readyOrder[this.uploaded++]];
      for (let m = 0; m < set.mipCount; m++) {
        const sm = c.s >> m;
        if (sm < 1) break;
        const aw = ATLAS_SIZE >> m;
        q.writeTexture(
          { texture: this.atlas, mipLevel: m, origin: [c.x >> m, c.y >> m] },
          set.mips[m],
          { offset: (((c.y >> m) * aw) + (c.x >> m)) * 4, bytesPerRow: aw * 4 },
          [sm, sm],
        );
      }
    }
    if (this.coarseUploaded !== set.coarseVersion) {
      this.coarseUploaded = set.coarseVersion;
      for (let m = COARSE_MIP_START; m < set.mipCount; m++) {
        const s = ATLAS_SIZE >> m;
        q.writeTexture({ texture: this.atlas, mipLevel: m }, set.mips[m], { bytesPerRow: s * 4 }, [s, s]);
      }
    }
  }

  drawScene(s: RenderState) {
    const v = this.view;
    if (!v || this.lost || !this.ctx || !this.bgGroup) return;
    this.syncAtlas();
    const d = this.device;
    const q = d.queue;
    this.uData[0] = 2 / GAME_W; this.uData[1] = 2 / GAME_H; this.uData[2] = v.sx; this.uData[3] = 0;
    q.writeBuffer(this.uBuf, 0, this.uData.buffer, 0, 16);

    const n = Math.min(s.count, MAX_INST);
    const shadows = s.profile.tier < 2;
    let ns = 0, np = 0;
    if (n > 0) {
      if (shadows) {
        ns = packShadowInstances(this.set, s, this.sData);
        q.writeBuffer(this.sBuf, 0, this.sData.buffer, 0, ns * SHADOW_FLOATS * 4);
      }
      np = packParticleInstances(this.set, s, this.pData);
      q.writeBuffer(this.pBuf, 0, this.pData.buffer, 0, np * PARTICLE_FLOATS * 4);
    }

    let tex: GPUTexture;
    try { tex = this.ctx.getCurrentTexture(); } catch { this.lost = true; return; }
    this.colorAtt.view = tex.createView();
    const enc = d.createCommandEncoder();
    const pass = enc.beginRenderPass(this.passDesc);
    pass.setVertexBuffer(0, this.quad);
    pass.setPipeline(this.pBg);
    pass.setBindGroup(0, this.bgGroup);
    pass.draw(6);
    if (np > 0) {
      pass.setBindGroup(0, this.atlasGroup);
      if (ns > 0) {
        pass.setPipeline(this.pSprite);
        pass.setVertexBuffer(1, this.sBuf);
        pass.draw(6, ns);
      }
      pass.setPipeline(this.pParticle);
      pass.setVertexBuffer(1, this.pBuf);
      pass.draw(6, np);
    }
    pass.end();
    q.submit([enc.finish()]);
  }

  destroy() {
    try { this.ctx?.unconfigure(); } catch { /* ignore */ }
    this.bgTex?.destroy();
    this.atlas.destroy();
    this.device.destroy();
  }

  get preferredFormat() { return this.format; }
}
