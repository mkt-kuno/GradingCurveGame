// ================================================================
// WebGL1 scene backend (+ANGLE_instanced_arrays; OES_vertex_array_object
// optional). Draws background, soft contact shadows and textured particles
// from the shared procedural atlas (CPU-built mip chain, POT 2048²).
// Particle shader: albedo sampled in the particle's rotating frame, lighting
// layer sampled unrotated (world-space light), analytic AA disc mask.
// Context loss marks the backend `lost`; renderer.ts swaps in a new one.
// ================================================================

import { GAME_W, GAME_H } from './constants';
import type { RenderState } from './types';
import type { SceneBackend, View } from './overlay';
import {
  getTextureSet, packParticleInstances, packShadowInstances, copyCellMip,
  PARTICLE_FLOATS, SHADOW_FLOATS, ATLAS_SIZE, COARSE_MIP_START, type TextureSet,
} from './textures';

const MAX_INST = 1024;

const HP = `
#ifdef GL_FRAGMENT_PRECISION_HIGH
precision highp float;
#else
precision mediump float;
#endif
`;

const VS_PARTICLE = `
attribute vec2 aCorner;
attribute vec4 aA;   // x, y, r, angle
attribute vec3 aB;   // albedo uv centre, uv radius
attribute vec3 aL;   // light uv centre, uv radius
uniform vec3 uXf;    // 2/W, 2/H, device px per world unit
varying vec2 vAlb;
varying vec2 vLit;
varying vec2 vC;
varying float vRpx;
void main() {
  float rpx = aA.z * uXf.z;
  vec2 c = aCorner * (1.0 + 1.5 / max(rpx, 1.0));
  vec2 w = aA.xy + c * aA.z;
  gl_Position = vec4(w.x * uXf.x - 1.0, 1.0 - w.y * uXf.y, 0.0, 1.0);
  float cs = cos(aA.w), sn = sin(aA.w);
  vec2 rc = vec2(c.x * cs + c.y * sn, -c.x * sn + c.y * cs);
  vAlb = aB.xy + rc * aB.z;
  vLit = aL.xy + c * aL.z;
  vC = c;
  vRpx = rpx;
}
`;

const FS_PARTICLE = HP + `
uniform sampler2D uAtlas;
varying vec2 vAlb;
varying vec2 vLit;
varying vec2 vC;
varying float vRpx;
void main() {
  vec3 alb = texture2D(uAtlas, vAlb).rgb;
  vec4 L = texture2D(uAtlas, vLit);
  float cov = clamp((1.0 - length(vC)) * vRpx + 0.5, 0.0, 1.0);
  vec3 col = alb * (1.0 - L.a) + L.rgb;
  gl_FragColor = vec4(col * cov, cov);
}
`;

const VS_SPRITE = `
attribute vec2 aCorner;
attribute vec4 aA;   // x, y, halfSize, alpha
attribute vec3 aB;   // uv centre, uv half size
uniform vec3 uXf;
varying vec2 vUv;
varying float vA;
void main() {
  vec2 w = aA.xy + aCorner * aA.z;
  gl_Position = vec4(w.x * uXf.x - 1.0, 1.0 - w.y * uXf.y, 0.0, 1.0);
  vUv = aB.xy + aCorner * aB.z;
  vA = aA.w;
}
`;

const FS_SPRITE = HP + `
uniform sampler2D uAtlas;
varying vec2 vUv;
varying float vA;
void main() { gl_FragColor = texture2D(uAtlas, vUv) * vA; }
`;

const VS_BG = `
attribute vec2 aCorner;
varying vec2 vUv;
void main() {
  gl_Position = vec4(aCorner, 0.0, 1.0);
  vUv = vec2(aCorner.x * 0.5 + 0.5, 0.5 - aCorner.y * 0.5);
}
`;

const FS_BG = HP + `
uniform sampler2D uTex;
varying vec2 vUv;
void main() { gl_FragColor = texture2D(uTex, vUv); }
`;

interface Prog {
  p: WebGLProgram;
  corner: number;
  attrs: number[];
  uXf: WebGLUniformLocation | null;
  uTex: WebGLUniformLocation | null;
}

export class WebGLScene implements SceneBackend {
  readonly kind = 'webgl' as const;
  lost = false;
  private gl: WebGLRenderingContext;
  private inst: ANGLE_instanced_arrays;
  private vao: OES_vertex_array_object | null;
  private particle: Prog;
  private sprite: Prog;
  private bgProg: Prog;
  private quad: WebGLBuffer;
  private pBuf: WebGLBuffer;
  private sBuf: WebGLBuffer;
  private pVao: WebGLVertexArrayObjectOES | null = null;
  private sVao: WebGLVertexArrayObjectOES | null = null;
  private bgVao: WebGLVertexArrayObjectOES | null = null;
  private atlas: WebGLTexture;
  private bgTex: WebGLTexture;
  private pData = new Float32Array(MAX_INST * PARTICLE_FLOATS);
  private sData = new Float32Array(MAX_INST * SHADOW_FLOATS);
  private pViews: (Float32Array | undefined)[] = [];
  private sViews: (Float32Array | undefined)[] = [];
  private set: TextureSet = getTextureSet();
  private uploaded = 0;
  private coarseUploaded = -1;
  private cellBuf = new Uint8Array(512 * 512 * 4);
  private view: View | null = null;
  private onLost = (e: Event) => { e.preventDefault(); this.lost = true; };

  constructor(private canvas: HTMLCanvasElement) {
    const gl = canvas.getContext('webgl', {
      alpha: false, antialias: false, depth: false, stencil: false,
      premultipliedAlpha: true, preserveDrawingBuffer: false, powerPreference: 'high-performance',
    }) as WebGLRenderingContext | null;
    if (!gl) throw new Error('WebGL unavailable');
    this.gl = gl;
    const inst = gl.getExtension('ANGLE_instanced_arrays');
    if (!inst) throw new Error('ANGLE_instanced_arrays unavailable');
    this.inst = inst;
    this.vao = gl.getExtension('OES_vertex_array_object');
    canvas.addEventListener('webglcontextlost', this.onLost);
    if (gl.getParameter(gl.MAX_TEXTURE_SIZE) < ATLAS_SIZE) throw new Error('MAX_TEXTURE_SIZE too small');

    this.particle = this.program(VS_PARTICLE, FS_PARTICLE, ['aA', 'aB', 'aL']);
    this.sprite = this.program(VS_SPRITE, FS_SPRITE, ['aA', 'aB']);
    this.bgProg = this.program(VS_BG, FS_BG, []);

    this.quad = this.buffer(new Float32Array([-1, -1, 1, -1, -1, 1, -1, 1, 1, -1, 1, 1]), gl.STATIC_DRAW);
    this.pBuf = this.buffer(this.pData.byteLength, gl.DYNAMIC_DRAW);
    this.sBuf = this.buffer(this.sData.byteLength, gl.DYNAMIC_DRAW);

    // atlas with the full CPU mip chain (premultiplied data)
    this.atlas = gl.createTexture()!;
    gl.bindTexture(gl.TEXTURE_2D, this.atlas);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
    for (let m = 0; m < this.set.mipCount; m++) {
      const s = ATLAS_SIZE >> m;
      gl.texImage2D(gl.TEXTURE_2D, m, gl.RGBA, s, s, 0, gl.RGBA, gl.UNSIGNED_BYTE, this.set.mips[m]);
    }
    this.uploaded = this.set.readyOrder.length;
    this.coarseUploaded = this.set.coarseVersion;
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);

    this.bgTex = gl.createTexture()!;
    gl.bindTexture(gl.TEXTURE_2D, this.bgTex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);

    // static uniforms
    gl.useProgram(this.particle.p); gl.uniform1i(this.particle.uTex, 0);
    gl.useProgram(this.sprite.p); gl.uniform1i(this.sprite.uTex, 0);
    gl.useProgram(this.bgProg.p); gl.uniform1i(this.bgProg.uTex, 0);

    if (this.vao) {
      this.pVao = this.vao.createVertexArrayOES();
      this.vao.bindVertexArrayOES(this.pVao); this.bindParticle();
      this.sVao = this.vao.createVertexArrayOES();
      this.vao.bindVertexArrayOES(this.sVao); this.bindSprite();
      this.bgVao = this.vao.createVertexArrayOES();
      this.vao.bindVertexArrayOES(this.bgVao); this.bindBg();
      this.vao.bindVertexArrayOES(null);
    }
    const err = gl.getError();
    if (err !== gl.NO_ERROR && !gl.isContextLost()) throw new Error('WebGL init error 0x' + err.toString(16));
  }

  private program(vs: string, fs: string, attrs: string[]): Prog {
    const gl = this.gl;
    const sh = (type: number, src: string) => {
      const s = gl.createShader(type)!;
      gl.shaderSource(s, src);
      gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS) && !gl.isContextLost()) throw new Error('shader: ' + gl.getShaderInfoLog(s));
      return s;
    };
    const p = gl.createProgram()!;
    gl.attachShader(p, sh(gl.VERTEX_SHADER, vs));
    gl.attachShader(p, sh(gl.FRAGMENT_SHADER, fs));
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS) && !gl.isContextLost()) throw new Error('link: ' + gl.getProgramInfoLog(p));
    return {
      p,
      corner: gl.getAttribLocation(p, 'aCorner'),
      attrs: attrs.map(a => gl.getAttribLocation(p, a)),
      uXf: gl.getUniformLocation(p, 'uXf'),
      uTex: gl.getUniformLocation(p, attrs.length ? 'uAtlas' : 'uTex'),
    };
  }

  private buffer(data: Float32Array | number, usage: number): WebGLBuffer {
    const gl = this.gl;
    const b = gl.createBuffer()!;
    gl.bindBuffer(gl.ARRAY_BUFFER, b);
    if (typeof data === 'number') gl.bufferData(gl.ARRAY_BUFFER, data, usage);
    else gl.bufferData(gl.ARRAY_BUFFER, data, usage);
    return b;
  }

  private bindCorner(prog: Prog) {
    const gl = this.gl;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.quad);
    gl.enableVertexAttribArray(prog.corner);
    gl.vertexAttribPointer(prog.corner, 2, gl.FLOAT, false, 0, 0);
    this.inst.vertexAttribDivisorANGLE(prog.corner, 0);
  }

  private bindInstanced(prog: Prog, buf: WebGLBuffer, stride: number, sizes: number[]) {
    const gl = this.gl;
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    let off = 0;
    for (let i = 0; i < sizes.length; i++) {
      const loc = prog.attrs[i];
      if (loc >= 0) {
        gl.enableVertexAttribArray(loc);
        gl.vertexAttribPointer(loc, sizes[i], gl.FLOAT, false, stride * 4, off * 4);
        this.inst.vertexAttribDivisorANGLE(loc, 1);
      }
      off += sizes[i];
    }
  }

  private bindParticle() { this.bindCorner(this.particle); this.bindInstanced(this.particle, this.pBuf, PARTICLE_FLOATS, [4, 3, 3]); }
  private bindSprite() { this.bindCorner(this.sprite); this.bindInstanced(this.sprite, this.sBuf, SHADOW_FLOATS, [4, 3]); }
  private bindBg() { this.bindCorner(this.bgProg); }

  /** Without VAOs, attribute state is shared: disable instanced arrays of the other programs. */
  private resetAttribs() {
    const gl = this.gl;
    for (const prog of [this.particle, this.sprite, this.bgProg]) {
      for (const loc of prog.attrs) if (loc >= 0) { gl.disableVertexAttribArray(loc); this.inst.vertexAttribDivisorANGLE(loc, 0); }
    }
  }

  private use(which: 0 | 1 | 2) {
    if (this.vao) {
      this.vao.bindVertexArrayOES(which === 0 ? this.pVao : which === 1 ? this.sVao : this.bgVao);
    } else {
      this.resetAttribs();
      if (which === 0) this.bindParticle(); else if (which === 1) this.bindSprite(); else this.bindBg();
    }
  }

  resize(view: View, background: HTMLCanvasElement) {
    this.view = view;
    if (this.canvas.width !== view.w || this.canvas.height !== view.h) {
      this.canvas.width = view.w;
      this.canvas.height = view.h;
    }
    const gl = this.gl;
    if (gl.isContextLost()) return;
    gl.bindTexture(gl.TEXTURE_2D, this.bgTex);
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, background);
  }

  /** Upload atlas cells finished since the last frame (all their mips). */
  private syncAtlas() {
    const set = this.set;
    const gl = this.gl;
    if (this.uploaded >= set.readyOrder.length && this.coarseUploaded === set.coarseVersion) return;
    gl.bindTexture(gl.TEXTURE_2D, this.atlas);
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
    while (this.uploaded < set.readyOrder.length) {
      const c = set.cells[set.readyOrder[this.uploaded++]];
      for (let m = 0; m < set.mipCount; m++) {
        const sm = c.s >> m;
        if (sm < 1) break;
        const data = copyCellMip(set, c, m, this.cellBuf);
        gl.texSubImage2D(gl.TEXTURE_2D, m, c.x >> m, c.y >> m, sm, sm, gl.RGBA, gl.UNSIGNED_BYTE, data);
      }
    }
    if (this.coarseUploaded !== set.coarseVersion) {
      this.coarseUploaded = set.coarseVersion;
      for (let m = COARSE_MIP_START; m < set.mipCount; m++) {
        const s = ATLAS_SIZE >> m;
        gl.texSubImage2D(gl.TEXTURE_2D, m, 0, 0, s, s, gl.RGBA, gl.UNSIGNED_BYTE, set.mips[m]);
      }
    }
  }

  drawScene(s: RenderState) {
    const gl = this.gl;
    const v = this.view;
    if (!v || this.lost) return;
    if (gl.isContextLost()) { this.lost = true; return; }
    this.syncAtlas();

    gl.viewport(0, 0, v.w, v.h);
    gl.disable(gl.DEPTH_TEST);
    gl.activeTexture(gl.TEXTURE0);

    // background (opaque)
    gl.disable(gl.BLEND);
    gl.useProgram(this.bgProg.p);
    gl.bindTexture(gl.TEXTURE_2D, this.bgTex);
    this.use(2);
    gl.drawArrays(gl.TRIANGLES, 0, 6);

    const n = Math.min(s.count, MAX_INST);
    if (n > 0) {
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
      gl.bindTexture(gl.TEXTURE_2D, this.atlas);
      const xf0 = 2 / GAME_W, xf1 = 2 / GAME_H, pxw = v.sx;

      // contact shadows
      if (s.profile.tier < 2) {
        const ns = packShadowInstances(this.set, s, this.sData);
        gl.useProgram(this.sprite.p);
        gl.uniform3f(this.sprite.uXf, xf0, xf1, pxw);
        gl.bindBuffer(gl.ARRAY_BUFFER, this.sBuf);
        gl.bufferSubData(gl.ARRAY_BUFFER, 0, this.sView(ns));
        this.use(1);
        this.inst.drawArraysInstancedANGLE(gl.TRIANGLES, 0, 6, ns);
      }

      // particles
      const np = packParticleInstances(this.set, s, this.pData);
      gl.useProgram(this.particle.p);
      gl.uniform3f(this.particle.uXf, xf0, xf1, pxw);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.pBuf);
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, this.pView(np));
      this.use(0);
      this.inst.drawArraysInstancedANGLE(gl.TRIANGLES, 0, 6, np);
    }
    if (this.vao) this.vao.bindVertexArrayOES(null);
  }

  // cached sub-views (one per distinct count -> no per-frame allocation)
  private pView(n: number) { return this.pViews[n] ??= this.pData.subarray(0, n * PARTICLE_FLOATS); }
  private sView(n: number) { return this.sViews[n] ??= this.sData.subarray(0, n * SHADOW_FLOATS); }

  destroy() {
    this.canvas.removeEventListener('webglcontextlost', this.onLost);
    const gl = this.gl;
    if (!gl.isContextLost()) {
      gl.deleteTexture(this.atlas);
      gl.deleteTexture(this.bgTex);
      gl.deleteBuffer(this.quad); gl.deleteBuffer(this.pBuf); gl.deleteBuffer(this.sBuf);
      gl.getExtension('WEBGL_lose_context')?.loseContext();
    }
  }
}
