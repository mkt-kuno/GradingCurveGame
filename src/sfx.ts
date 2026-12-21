// ================================================================
// Audio engine: one shared AudioContext for BGM + synthesized SFX.
// No audio files for SFX — everything is built from oscillators and a
// cached noise buffer so it works offline and costs nothing to load.
//
// Graph:
//   BGM (MediaElementSource) -> bgmBus ─┐
//   SFX voices ─────────────────> sfxBus ┴> compressor -> master -> destination
//
// `master` is the user-facing volume (volume pill). The compressor acts as a
// mild limiter so chain merges never clip.
// ================================================================

type AC = AudioContext;

let ctx: AC | null = null;
let master: GainNode | null = null;
let comp: DynamicsCompressorNode | null = null;
let bgmBus: GainNode | null = null;
let sfxBus: GainNode | null = null;
let noiseBuf: AudioBuffer | null = null;

let masterVolume = 0.5;
let sfxEnabled = true;
let bgmDuck = 1;

/** Max simultaneous SFX voices (each voice = a few nodes). */
const MAX_VOICES = 32;
let activeVoices = 0;
/** Minimum spacing between two sounds of the same kind (seconds). */
const MIN_GAP = 0.04;
const lastPlayed: Record<string, number> = {};

const BGM_LEVEL = 0.8;
const SFX_LEVEL = 0.9;

/** Create (once) and return the shared AudioContext; null if Web Audio is unavailable. */
export function ensureAudio(): AC | null {
  if (ctx) return ctx;
  try {
    const Ctor = window.AudioContext || (window as any).webkitAudioContext;
    if (!Ctor) return null;
    ctx = new Ctor({ latencyHint: 'interactive' }) as AC;
  } catch {
    try {
      const Ctor = window.AudioContext || (window as any).webkitAudioContext;
      ctx = new Ctor() as AC;
    } catch { ctx = null; return null; }
  }
  const c = ctx!;
  master = c.createGain();
  master.gain.value = masterVolume;
  comp = c.createDynamicsCompressor();
  comp.threshold.value = -16;
  comp.knee.value = 10;
  comp.ratio.value = 8;
  comp.attack.value = 0.003;
  comp.release.value = 0.18;
  bgmBus = c.createGain();
  bgmBus.gain.value = BGM_LEVEL * bgmDuck;
  sfxBus = c.createGain();
  sfxBus.gain.value = sfxEnabled ? SFX_LEVEL : 0;
  bgmBus.connect(comp);
  sfxBus.connect(comp);
  comp.connect(master);
  master.connect(c.destination);

  // 1 s of white noise, reused by every noisy voice (random start offset).
  const len = Math.floor(c.sampleRate);
  noiseBuf = c.createBuffer(1, len, c.sampleRate);
  const d = noiseBuf.getChannelData(0);
  let seed = 0x9e3779b9;
  for (let i = 0; i < len; i++) {
    seed ^= seed << 13; seed ^= seed >>> 17; seed ^= seed << 5;
    d[i] = ((seed >>> 0) / 4294967296) * 2 - 1;
  }
  return c;
}

export function getAudioContext(): AC | null { return ctx; }
/** Node the BGM source should connect to (null before ensureAudio()). */
export function getBgmInput(): AudioNode | null { return bgmBus; }

/**
 * iOS unlock: must run inside a user gesture. Resumes the context and plays
 * a 1-sample silent buffer (required by older WebKit).
 */
export function unlockAudio() {
  const c = ensureAudio();
  if (!c) return;
  if (c.state !== 'running') c.resume().catch(() => {});
  try {
    const b = c.createBuffer(1, 1, 22050);
    const s = c.createBufferSource();
    s.buffer = b;
    s.connect(c.destination);
    s.start(0);
  } catch { /* ignore */ }
}

export function isAudioRunning(): boolean { return !!ctx && ctx.state === 'running'; }

export function resumeAudio() {
  if (ctx && ctx.state !== 'running' && ctx.state !== 'closed') ctx.resume().catch(() => {});
}

export function suspendAudio() {
  if (ctx && ctx.state === 'running') ctx.suspend().catch(() => {});
}

/** Master volume 0..1 (applies to BGM and SFX). */
export function setMasterVolume(v: number) {
  masterVolume = Math.max(0, Math.min(1, v));
  if (ctx && master) master.gain.setTargetAtTime(masterVolume, ctx.currentTime, 0.02);
}

export function setSfxEnabled(on: boolean) {
  sfxEnabled = on;
  if (ctx && sfxBus) sfxBus.gain.setTargetAtTime(on ? SFX_LEVEL : 0, ctx.currentTime, 0.02);
}

export function isSfxEnabled(): boolean { return sfxEnabled; }

/** Lower BGM (e.g. while paused / on overlays). 1 = normal. */
export function setBgmDuck(d: number) {
  if (d === bgmDuck) return;
  bgmDuck = d;
  if (ctx && bgmBus) bgmBus.gain.setTargetAtTime(BGM_LEVEL * d, ctx.currentTime, 0.15);
}

// ================================================================
// Voice helpers
// ================================================================

function canPlay(kind: string): AC | null {
  const c = ctx;
  if (!c || !sfxEnabled || !sfxBus || c.state !== 'running' || masterVolume <= 0) return null;
  if (activeVoices >= MAX_VOICES) return null;
  const t = c.currentTime;
  const last = lastPlayed[kind];
  if (last !== undefined && t - last < MIN_GAP) return null;
  lastPlayed[kind] = t;
  return c;
}

function track(node: AudioScheduledSourceNode) {
  activeVoices++;
  node.onended = () => { activeVoices--; };
}

/** Exponential-ish envelope on a fresh gain node feeding `dest`. */
function env(c: AC, dest: AudioNode, t0: number, peak: number, attack: number, decay: number): GainNode {
  const g = c.createGain();
  g.gain.setValueAtTime(0.0001, t0);
  g.gain.linearRampToValueAtTime(peak, t0 + attack);
  g.gain.exponentialRampToValueAtTime(0.0001, t0 + attack + decay);
  g.connect(dest);
  return g;
}

function tone(c: AC, type: OscillatorType, f0: number, f1: number, t0: number, dur: number, peak: number, attack = 0.004, dest: AudioNode = sfxBus!) {
  const o = c.createOscillator();
  o.type = type;
  o.frequency.setValueAtTime(f0, t0);
  if (f1 !== f0) o.frequency.exponentialRampToValueAtTime(Math.max(20, f1), t0 + dur);
  const g = env(c, dest, t0, peak, attack, dur);
  o.connect(g);
  o.start(t0);
  o.stop(t0 + attack + dur + 0.02);
  track(o);
}

function noise(c: AC, filterType: BiquadFilterType, freq: number, q: number, t0: number, dur: number, peak: number, attack = 0.002, dest: AudioNode = sfxBus!) {
  if (!noiseBuf) return;
  const s = c.createBufferSource();
  s.buffer = noiseBuf;
  const f = c.createBiquadFilter();
  f.type = filterType;
  f.frequency.value = freq;
  f.Q.value = q;
  const g = env(c, dest, t0, peak, attack, dur);
  s.connect(f).connect(g);
  const off = Math.random() * 0.7;
  s.start(t0, off, attack + dur + 0.03);
  track(s);
}

// ================================================================
// Game sounds
// ================================================================

/** Soft release click when a particle is dropped. */
export function sfxDrop(level: number) {
  const c = canPlay('drop'); if (!c) return;
  const t = c.currentTime;
  noise(c, 'highpass', 2500, 0.7, t, 0.035, 0.12);
  tone(c, 'sine', 520 - level * 30, 380 - level * 25, t, 0.05, 0.08);
}

/** Landing thud; `impact` 0..1 scales loudness, heavier levels sound lower. */
export function sfxLand(level: number, impact: number) {
  const c = canPlay('land'); if (!c) return;
  const t = c.currentTime;
  const k = Math.max(0.15, Math.min(1, impact));
  const f = 150 * Math.pow(0.9, level);
  tone(c, 'sine', f, f * 0.45, t, 0.16, 0.5 * k, 0.003);
  noise(c, 'lowpass', 900 - level * 50, 0.8, t, 0.09, 0.35 * k);
  // gritty top: a short band of sand hiss
  noise(c, 'bandpass', 3200, 1.2, t + 0.005, 0.05, 0.08 * k);
}

/** Merge: sandy crunch (filtered noise grains) + short tone, lower with level. */
export function sfxMerge(level: number) {
  const c = canPlay('merge'); if (!c) return;
  const t = c.currentTime;
  const lv = Math.max(0, level);
  const center = 3400 * Math.pow(0.8, lv);
  // three staggered grains -> "crunch"
  noise(c, 'bandpass', center, 1.6, t, 0.06, 0.45);
  noise(c, 'bandpass', center * 0.7, 1.4, t + 0.022, 0.07, 0.32);
  noise(c, 'bandpass', center * 1.3, 2.0, t + 0.045, 0.05, 0.2);
  const f = 880 * Math.pow(0.87, lv);
  tone(c, 'triangle', f, f * 0.82, t + 0.01, 0.18, 0.22);
}

const PENTA = [0, 2, 4, 7, 9, 12, 14, 16, 19, 21, 24];

/** Combo chime rising with combo count (n >= 2). */
export function sfxCombo(n: number) {
  const c = canPlay('combo'); if (!c) return;
  const t = c.currentTime + 0.03;
  const step = PENTA[Math.min(PENTA.length - 1, Math.max(0, n - 2))];
  const f = 784 * Math.pow(2, step / 12);
  tone(c, 'sine', f, f, t, 0.35, 0.22, 0.004);
  tone(c, 'sine', f * 2, f * 2, t, 0.2, 0.07, 0.004);
  tone(c, 'triangle', f * 1.5, f * 1.5, t + 0.06, 0.25, 0.08, 0.004);
}

/** Largest grain completed — short fanfare. */
export function sfxMax() {
  const c = canPlay('max'); if (!c) return;
  const t = c.currentTime;
  const notes = [523.25, 659.25, 783.99, 1046.5];
  notes.forEach((f, i) => {
    tone(c, 'square', f, f, t + i * 0.09, i === 3 ? 0.55 : 0.14, 0.07, 0.006);
    tone(c, 'triangle', f / 2, f / 2, t + i * 0.09, i === 3 ? 0.6 : 0.16, 0.12, 0.006);
  });
  noise(c, 'highpass', 6000, 0.7, t + 0.27, 0.4, 0.08, 0.01);
}

/** Warning when something first crosses the dead line. */
export function sfxDangerOnset() {
  const c = canPlay('dangerOnset'); if (!c) return;
  const t = c.currentTime;
  tone(c, 'square', 880, 880, t, 0.09, 0.07);
  tone(c, 'square', 660, 660, t + 0.12, 0.12, 0.07);
}

/** Ticking while the danger timer runs; `intensity` 0..1. */
export function sfxDangerTick(intensity: number) {
  const c = canPlay('dangerTick'); if (!c) return;
  const t = c.currentTime;
  const f = 1100 + 700 * intensity;
  tone(c, 'square', f, f, t, 0.025, 0.035 + 0.04 * intensity, 0.001);
}

export function sfxGameOver() {
  const c = canPlay('gameOver'); if (!c) return;
  const t = c.currentTime;
  const notes = [392, 349.23, 311.13, 261.63];
  notes.forEach((f, i) => {
    tone(c, 'sawtooth', f, i === 3 ? f * 0.94 : f, t + i * 0.16, i === 3 ? 0.8 : 0.15, 0.05, 0.01);
    tone(c, 'triangle', f / 2, f / 2, t + i * 0.16, i === 3 ? 0.9 : 0.18, 0.14, 0.01);
  });
  noise(c, 'lowpass', 500, 0.7, t, 0.5, 0.15, 0.02);
}

/** Small UI click (buttons / overlays). */
export function sfxUi() {
  const c = canPlay('ui'); if (!c) return;
  const t = c.currentTime;
  tone(c, 'sine', 1200, 900, t, 0.04, 0.06, 0.002);
}
