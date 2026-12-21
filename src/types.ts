// ================================================================
// Shared types — the contract between game logic, physics, renderers
// and the grading chart. Keep this file stable: every module imports it.
// ================================================================

export type ContactModel = 'hooke' | 'hertz';
export type RendererKind = 'webgpu' | 'webgl' | 'canvas2d';

/**
 * Contact visualisation buffer (SoA, filled by physics on the last substep
 * of a tick when requested). Particle-particle contacts have wall = 0;
 * wall contacts have wall = 1 and (x2, y2) is the wall contact point.
 */
export interface ContactVisBuffer {
  count: number;
  /** contact point */
  x: Float32Array;
  y: Float32Array;
  /** centre of particle A / centre of particle B (or wall point) */
  x1: Float32Array;
  y1: Float32Array;
  x2: Float32Array;
  y2: Float32Array;
  /** normal force magnitude (>= 0) */
  fn: Float32Array;
  /** tangential force magnitude (>= 0) */
  ft: Float32Array;
  wall: Uint8Array;
}

/** Semantic visual event; the renderer decides the look from kind/age/life. */
export type EffectKind = 'merge' | 'max' | 'drop' | 'land';
export interface Effect {
  kind: EffectKind;
  x: number;
  y: number;
  /** particle level involved (resulting level for merges) */
  level: number;
  /** ticks elapsed (60 Hz), advanced by game logic */
  age: number;
  /** total lifetime in ticks */
  life: number;
  /** deterministic per-effect seed for randomised visuals */
  seed: number;
}

export type PopupKind = 'merge' | 'step' | 'max' | 'combo';
export interface ScorePopup {
  kind: PopupKind;
  x: number;
  y: number;
  text: string;
  /** ticks elapsed */
  age: number;
  /** total lifetime in ticks */
  life: number;
}

/** Render-only quality knobs. Physics never reads these. */
export interface RenderProfile {
  /** small touch device (phone) */
  compact: boolean;
  /** 0 = full, 1 = reduced, 2 = minimal (fps adaptive) */
  tier: number;
  maxScorePopups: number;
  showDropGuide: boolean;
}

export interface RenderState {
  count: number;
  px: Float32Array;
  py: Float32Array;
  vx: Float32Array;
  vy: Float32Array;
  radius: Float32Array;
  angle: Float32Array;
  level: Int32Array;
  /** stable per-particle id (use for texture variant selection) */
  id: Int32Array;

  contacts: ContactVisBuffer;
  showForceChains: boolean;

  effects: readonly Effect[];
  popups: readonly ScorePopup[];

  comboCount: number;
  /** 0..1 remaining combo window */
  comboRatio: number;

  /** level of the particle waiting to be dropped */
  currentLevel: number;
  dropX: number;
  canDrop: boolean;
  gameOver: boolean;
  paused: boolean;
  /** 0 = safe; (0, 1] = a particle is over the dead line, 1 = game over imminent */
  danger: number;

  /** seconds, monotonic (performance.now()/1000) */
  time: number;
  profile: RenderProfile;
}

export interface Renderer {
  readonly kind: RendererKind;
  /**
   * Canvas was laid out at cssW x cssH CSS px with the given devicePixelRatio.
   * The renderer chooses its backing-store resolution (world is always
   * GAME_W x GAME_H logical units).
   */
  resize(cssW: number, cssH: number, dpr: number): void;
  draw(state: RenderState): void;
}
