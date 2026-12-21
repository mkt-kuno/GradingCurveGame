// ================================================================
// 粒度分布ゲーム - 土質工学メロンゲーム
// Game flow, input, UI, audio. Physics: physics.ts. Rendering: renderer*.ts.
// Grading chart: chart.ts. Sound effects: sfx.ts.
// ================================================================

import {
  LEVELS, GAME_W, CL, CR, CB, DROP_Y, DANGER_Y, SUB_STEPS,
  COMBO_TIMEOUT_STEPS, GRACE_STEPS,
} from './constants';
import {
  px, py, pvx, pvy, pRadius, pMass, pAngle, pLevel, pActive, pGrace, pId,
  world, spawnParticle, removeParticle, findIndexById, resetWorld, stepTick,
  notifyTopologyChanged, overlapsAnyParticle, contactVis, mergeCandidates,
} from './physics';
import { createRenderer } from './renderer';
import { initChart, updateChart, getGradingSummary } from './chart';
import { drawParticleIcon, getTextureSet, lightClassFor } from './textures';
import {
  ensureAudio, getAudioContext, getBgmInput, unlockAudio, isAudioRunning, resumeAudio, suspendAudio,
  setMasterVolume, setSfxEnabled, setBgmDuck,
  sfxDrop, sfxLand, sfxMerge, sfxCombo, sfxMax, sfxDangerOnset, sfxDangerTick, sfxGameOver, sfxUi,
} from './sfx';
import type { ContactModel, Effect, Renderer, RendererKind, RenderProfile, RenderState, ScorePopup } from './types';
import { Workbox } from 'workbox-window';
import pkg from '../package.json';

const APP_VERSION: string = pkg.version;

// ================================================================
// Tunables (game flow)
// ================================================================

/** Ticks (60 Hz) a particle may stay over the dead line before game over. */
const DANGER_RISE_TICKS = 120;
/** Ticks to fully recover once the line is clear. */
const DANGER_FALL_TICKS = 60;
/** Quiet ticks required before a new danger onset re-triggers the alarm. */
const DANGER_REARM_TICKS = 30;
/** Ignore board taps for this long after an overlay closes (ms). */
const INPUT_GUARD_MS = 320;
/** Game over screen ignores "again" for this long (ms) to avoid accidental restarts. */
const OVER_GUARD_MS = 700;

// ================================================================
// State
// ================================================================

type Mode = 'title' | 'play' | 'over';

let mode: Mode = 'title';
let paused = false;
let confirmOpen = false;

let effects: Effect[] = [];
let scorePopups: ScorePopup[] = [];
let effectSeed = 1;

let score = 0;
let shownScore = 0;
let currentLevel = 0;
let nextLevel = 0;
let dropX = GAME_W / 2;
let canDrop = true;
let mergeCount = 0;
let maxLevelReached = 0;
let maxCompletions = 0;
let contactModel: ContactModel = 'hooke';
let showForceChains = true;
let comboCount = 0;
let comboTimer = 0;
let lastDroppedId: number | null = null;
let lastDroppedLevel = 0;
let lastDropAnchorX = GAME_W / 2;
let lastDropAnchorY = DROP_Y;
let stepsSinceDrop = 0;

let danger = 0;
let dangerQuiet = DANGER_REARM_TICKS;
let dangerTickCountdown = 0;
let dangerClassOn = false;

// landing detection for the last dropped particle (thud SFX + 'land' effect)
let landingId = -1;
let landingTicks = 0;
let landingMaxVy = 0;

let chartDirty = true;
let lastChartFrame = 0;
const levelMass = new Float64Array(LEVELS.length);

let renderer: Renderer | null = null;

// fps-adaptive render quality (never affects physics)
let fpsEma = 60;
let lastFrameTime = 0;
let qualityTier = 0;
let lastAdaptTime = 0;

let inputBlockUntil = 0;
let overShownAt = 0;

// ================================================================
// DOM
// ================================================================

const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;

const gameCanvas = $<HTMLCanvasElement>('game-canvas');
const chartWrap = $('chart-wrap');
const nextCanvas = $<HTMLCanvasElement>('next-canvas');
const nCtx = nextCanvas.getContext('2d')!;

const scoreEl = $('score-value');
const highScoreEl = $('high-score');
const nextNameEl = $('next-name');
const paramsEl = $('grading-params');
const btnHooke = $<HTMLButtonElement>('btn-hooke');
const btnHertz = $<HTMLButtonElement>('btn-hertz');
const chkForces = $<HTMLInputElement>('chk-forces');
const compactHintEl = $('compact-hint');
const compactScoreEl = $('compact-score');
const compactNextEl = $('compact-next');
const compactHiEl = $('compact-hi');
const hiChipEl = $('hi-chip');
const compactNextDot = $('compact-next-dot');
const compactResetBtn = $<HTMLButtonElement>('compact-reset-btn');
const compactModelBtn = $<HTMLButtonElement>('compact-model-btn');
const compactForceBtn = $<HTMLButtonElement>('compact-force-btn');
const pauseBtn = $<HTMLButtonElement>('pause-btn');
const mPauseBtn = $<HTMLButtonElement>('m-pause-btn');
const pauseBtnIcon = pauseBtn.querySelector('.bi') as HTMLElement;
const pauseBtnLabel = pauseBtn.querySelector('.bl') as HTMLElement;
const scoreRestartBtn = $<HTMLButtonElement>('score-restart-btn');
const bgmEl = $<HTMLAudioElement>('bgm');
const muteBtn = $<HTMLButtonElement>('mute-btn');
const sfxBtn = $<HTMLButtonElement>('sfx-btn');
const volSlider = $<HTMLInputElement>('vol-slider');
const pauseVol = $<HTMLInputElement>('pause-vol');
const pauseSfxBtn = $<HTMLButtonElement>('pause-sfx');

const startScreen = $('start-screen');
const startBtn = $<HTMLButtonElement>('start-btn');
const startBestEl = $('start-best');
const startTopEl = $('start-top');
const pauseScreen = $('pause-screen');
const pauseScoreEl = $('pause-score');
const resumeBtn = $<HTMLButtonElement>('resume-btn');
const pauseRestartBtn = $<HTMLButtonElement>('pause-restart-btn');
const gameOverEl = $('game-over');
const finalScoreEl = $('final-score');
const goRecordEl = $('go-record');
const goMergesEl = $('go-merges');
const goCountEl = $('go-count');
const goLargestEl = $('go-largest');
const goGradingEl = $('go-grading');
const goGradingCell = $('go-grading-cell');
const goUcEl = $('go-uc');
const topScoresEl = $('top-scores');
const restartBtn = $<HTMLButtonElement>('restart-btn');
const confirmEl = $('confirm-dialog');
const confirmYes = $<HTMLButtonElement>('confirm-yes');
const confirmNo = $<HTMLButtonElement>('confirm-no');

const pressedKeys = new Set<string>();
let cachedCanvasRect = new DOMRect(0, 0, GAME_W, 925);
let activePointerId: number | null = null;
let activePointerType = '';
let pointerStartX = 0;
let pointerStartY = 0;
let pointerDragDistance = 0;
let pointerVerticalDistance = 0;
let pointerSwipeDropTriggered = false;

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

/** textContent write that skips the DOM when nothing changed. */
const textCache = new WeakMap<HTMLElement, string>();
function setText(el: HTMLElement, s: string) {
  if (textCache.get(el) === s) return;
  textCache.set(el, s);
  el.textContent = s;
}

function simRunning(): boolean {
  return mode === 'play' && !paused && !confirmOpen;
}

// ================================================================
// Persistence: scores + preferences (localStorage)
// ================================================================

function getTodayKey(): string {
  const d = new Date();
  return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, '0')}-${String(d.getDate()).padStart(2, '0')}`;
}

function loadHighScore(): number {
  try {
    const data = localStorage.getItem('granularity_highscore');
    if (!data) return 0;
    const parsed = JSON.parse(data) as { date: string; score: number };
    if (parsed.date === getTodayKey()) return Number(parsed.score) || 0;
    return 0;
  } catch { return 0; }
}

function saveHighScore(s: number) {
  try { localStorage.setItem('granularity_highscore', JSON.stringify({ date: getTodayKey(), score: s })); } catch { /* private mode */ }
}

interface TopScoreEntry { date: string; version: string; model: string; score: number; }

function loadTopScores(): TopScoreEntry[] {
  try {
    const data = localStorage.getItem('granularity_top3');
    if (!data) return [];
    const arr = JSON.parse(data);
    return Array.isArray(arr) ? (arr as TopScoreEntry[]).filter(e => e && typeof e.score === 'number').slice(0, 3) : [];
  } catch { return []; }
}

function saveTopScores(scores: TopScoreEntry[]) {
  try { localStorage.setItem('granularity_top3', JSON.stringify(scores.slice(0, 3))); } catch { /* private mode */ }
}

/** Insert a score; returns the new top-3 and the rank of this entry (-1 if not placed). */
function addScoreToTop(s: number): { top3: TopScoreEntry[]; rank: number } {
  const scores = loadTopScores();
  const entry: TopScoreEntry = { date: getTodayKey(), version: APP_VERSION, model: contactModel, score: s };
  scores.push(entry);
  scores.sort((a, b) => b.score - a.score);
  const top3 = scores.slice(0, 3);
  saveTopScores(top3);
  return { top3, rank: top3.indexOf(entry) };
}

interface Prefs { model: ContactModel; chains: boolean; sfx: boolean; }

function loadPrefs(): Prefs {
  const p: Prefs = { model: 'hooke', chains: true, sfx: true };
  try {
    const raw = localStorage.getItem('granularity_prefs');
    if (raw) {
      const o = JSON.parse(raw);
      if (o.model === 'hooke' || o.model === 'hertz') p.model = o.model;
      if (typeof o.chains === 'boolean') p.chains = o.chains;
      if (typeof o.sfx === 'boolean') p.sfx = o.sfx;
    }
  } catch { /* ignore */ }
  return p;
}

let sfxOn = true;

function savePrefs() {
  try {
    localStorage.setItem('granularity_prefs', JSON.stringify({ model: contactModel, chains: showForceChains, sfx: sfxOn }));
  } catch { /* private mode */ }
}

// ================================================================
// Audio: master volume (BGM + SFX), persisted in cookies.
// HTMLMediaElement.volume is read-only on iOS, so BGM goes through a Web
// Audio graph shared with the SFX (sfx.ts); falls back to element volume.
// ================================================================

function readCookie(name: string): string | null {
  const m = document.cookie.match(new RegExp(`(?:^|;\\s*)${name}=([^;]*)`));
  return m ? m[1] : null;
}

function writeCookie(name: string, value: string) {
  const expires = new Date(Date.now() + 365 * 864e5).toUTCString();
  document.cookie = `${name}=${value}; expires=${expires}; path=/; SameSite=Lax`;
}

let bgmMuted = readCookie('bgm_muted') === '1';
let bgmVolume = (() => {
  const raw = readCookie('bgm_volume');
  const v = Number(raw);
  return raw !== null && Number.isFinite(v) ? clamp(v, 0, 1) : 0.5;
})();
let bgmStarted = false;
let bgmViaWebAudio = false;
/** BGM should be playing (false while the page is hidden). */
let bgmWanted = false;

function applyAudioState() {
  const silent = bgmMuted || bgmVolume <= 0;
  const gain = silent ? 0 : bgmVolume;
  setMasterVolume(gain);
  if (bgmViaWebAudio) {
    bgmEl.muted = false;
    try { bgmEl.volume = 1; } catch { /* read-only */ }
  } else {
    bgmEl.muted = silent;
    try { bgmEl.volume = gain; } catch { /* read-only on some platforms */ }
  }
  setText(muteBtn, silent ? '\u{1F507}' : bgmVolume < 0.4 ? '\u{1F509}' : '\u{1F50A}');
  muteBtn.classList.toggle('muted', silent);
  muteBtn.setAttribute('aria-label', silent ? 'Unmute' : 'Mute');
  muteBtn.setAttribute('aria-pressed', silent ? 'true' : 'false');
  const pct = Math.round(bgmVolume * 100);
  for (const sl of [volSlider, pauseVol]) {
    if (sl.value !== String(pct)) sl.value = String(pct);
    sl.style.setProperty('--fill', `${pct}%`);
  }
  sfxBtn.classList.toggle('off', !sfxOn);
  sfxBtn.setAttribute('aria-pressed', sfxOn ? 'true' : 'false');
  setText(pauseSfxBtn, `効果音 / SE: ${sfxOn ? 'ON' : 'OFF'}`);
  pauseSfxBtn.classList.toggle('is-active', sfxOn);
  pauseSfxBtn.setAttribute('aria-pressed', sfxOn ? 'true' : 'false');
}

function startBgm() {
  if (bgmStarted) return;
  bgmStarted = true;
  const ctx = ensureAudio();
  const input = getBgmInput();
  if (ctx && input) {
    try {
      const src = ctx.createMediaElementSource(bgmEl);
      src.connect(input);
      bgmViaWebAudio = true;
    } catch (err) {
      console.warn('Web Audio BGM routing unavailable, using element volume:', err);
      bgmViaWebAudio = false;
    }
  }
  applyAudioState();
  bgmWanted = true;
  bgmEl.play().catch(err => console.warn('BGM playback failed:', err));
}

/** Every user gesture: unlock / resume audio (iOS needs a gesture after interruptions). */
function onAudioGesture() {
  if (!isAudioRunning()) unlockAudio();
  if (!bgmStarted) startBgm();
  else if (bgmWanted && bgmEl.paused && !document.hidden) bgmEl.play().catch(() => {});
}

function updateBgmDuck() {
  setBgmDuck(mode === 'play' && !paused && !confirmOpen ? 1 : 0.45);
}

function setupAudio() {
  setSfxEnabled(sfxOn);
  applyAudioState();
  for (const ev of ['pointerdown', 'touchend', 'keydown', 'click']) {
    document.addEventListener(ev, onAudioGesture, { capture: true, passive: true });
  }
  muteBtn.addEventListener('click', () => {
    if (bgmMuted || bgmVolume <= 0) {
      bgmMuted = false;
      if (bgmVolume <= 0) bgmVolume = 0.5;
    } else {
      bgmMuted = true;
    }
    writeCookie('bgm_muted', bgmMuted ? '1' : '0');
    writeCookie('bgm_volume', bgmVolume.toFixed(2));
    applyAudioState();
  });
  const toggleSfx = () => {
    sfxOn = !sfxOn;
    setSfxEnabled(sfxOn);
    savePrefs();
    applyAudioState();
    if (sfxOn) sfxUi();
  };
  sfxBtn.addEventListener('click', toggleSfx);
  pauseSfxBtn.addEventListener('click', toggleSfx);
  for (const sl of [volSlider, pauseVol]) {
    sl.addEventListener('input', () => {
      bgmVolume = clamp(Number(sl.value) / 100, 0, 1);
      bgmMuted = bgmVolume <= 0;
      applyAudioState();
    });
    sl.addEventListener('change', () => {
      writeCookie('bgm_muted', bgmMuted ? '1' : '0');
      writeCookie('bgm_volume', bgmVolume.toFixed(2));
    });
    sl.addEventListener('keydown', (e) => { if (e.key.startsWith('Arrow') || e.key === 'Home' || e.key === 'End') e.stopPropagation(); });
  }
}

function audioToBackground() {
  if (!bgmStarted) return;
  bgmEl.pause();
  suspendAudio();
}

function audioToForeground() {
  if (!bgmStarted) return;
  resumeAudio();
  if (bgmWanted) bgmEl.play().catch(() => {});
}

// ================================================================
// HUD
// ================================================================

let highScore = loadHighScore();
let recordShown = false;

function setHighScoreText() {
  const best = Math.max(highScore, mode === 'play' || mode === 'over' ? score : 0);
  const record = mode !== 'title' && score > highScore && score > 0;
  setText(highScoreEl, `今日のベスト / Today's best: ${best.toLocaleString()}`);
  setText(compactHiEl, best.toLocaleString());
  if (record !== recordShown) {
    recordShown = record;
    highScoreEl.classList.toggle('record', record);
    hiChipEl.classList.toggle('record', record);
  }
}

let lastBumpTime = 0;

/** Called whenever `score` changes; the visible number counts up in the frame loop. */
function onScoreChanged() {
  setHighScoreText();
  const now = performance.now();
  if (now - lastBumpTime > 140 && typeof scoreEl.animate === 'function') {
    lastBumpTime = now;
    const kf = [{ transform: 'scale(1.16)' }, { transform: 'scale(1)' }];
    const target = document.body.classList.contains('tall') ? compactScoreEl : scoreEl;
    try { target.animate(kf, { duration: 220, easing: 'ease-out' }); } catch { /* ignore */ }
  }
}

function renderScoreText(v: number) {
  setText(scoreEl, v.toLocaleString());
  setText(compactScoreEl, v.toLocaleString());
}

/** Count-up animation; DOM is touched only while the number is moving. */
function tickScoreDisplay() {
  if (shownScore === score) return;
  const diff = score - shownScore;
  if (diff < 0) shownScore = score;
  else shownScore += Math.max(1, Math.ceil(diff * 0.18));
  renderScoreText(shownScore);
}

let finalTween: { t0: number; to: number } | null = null;
function tickFinalScore(now: number) {
  if (!finalTween) return;
  const t = Math.min(1, (now - finalTween.t0) / 900);
  const e = 1 - Math.pow(1 - t, 3);
  setText(finalScoreEl, Math.round(finalTween.to * e).toLocaleString());
  if (t >= 1) finalTween = null;
}

function syncControlState() {
  btnHooke.classList.toggle('active', contactModel === 'hooke');
  btnHertz.classList.toggle('active', contactModel === 'hertz');
  setText(compactModelBtn, contactModel === 'hertz' ? 'HERTZ' : 'HOOKE');
  compactModelBtn.classList.toggle('is-active', contactModel === 'hertz');
  chkForces.checked = showForceChains;
  setText(compactForceBtn, showForceChains ? 'CHAIN ON' : 'CHAIN OFF');
  compactForceBtn.classList.toggle('is-active', showForceChains);
}

function setContactModel(model: ContactModel) {
  contactModel = model;
  world.model = model;
  syncControlState();
  savePrefs();
}

function setForceChains(on: boolean) {
  showForceChains = on;
  syncControlState();
  savePrefs();
}

// ================================================================
// Layout: "wide" (landscape, FHD reference) vs "tall" (portrait).
// "compact" = small touch device -> lighter render profile.
// ================================================================

const renderProfile: RenderProfile = { compact: false, tier: 0, maxScorePopups: 12, showDropGuide: true };
let isCoarse = false;

let shownRendererKind: string | null = null;
function refreshRendererHint() {
  shownRendererKind = renderer?.kind ?? null;
  const tall = document.body.classList.contains('tall');
  setText(compactHintEl, `${tall ? 'Portrait' : 'Landscape'} layout (${shownRendererKind ?? '-'})`);
}

function applyLayout() {
  const w = window.innerWidth;
  const h = window.innerHeight;
  if (w < 2 || h < 2) return;
  const tall = w / h < 1.0;
  isCoarse = window.matchMedia('(pointer: coarse)').matches;
  const cl = document.body.classList;
  cl.toggle('tall', tall);
  cl.toggle('wide', !tall);
  cl.toggle('short', !tall && h < 560);
  const compact = isCoarse && Math.min(w, h) < 600;
  cl.toggle('compact', compact);
  renderProfile.compact = compact;
  renderProfile.maxScorePopups = compact ? 6 : 12;
  refreshRendererHint();
  updateCanvasRect();
  resizeRenderer();
  resizeNextCanvas();
  chartDirty = true;
}

function updateFpsAdaptation(now: number) {
  if (lastFrameTime > 0) {
    const dt = now - lastFrameTime;
    if (dt > 0 && dt < 500) fpsEma += (1000 / dt - fpsEma) * 0.05;
  }
  lastFrameTime = now;
  if (now - lastAdaptTime >= 2000) {
    lastAdaptTime = now;
    if (fpsEma < 50 && qualityTier < 2) qualityTier++;
    else if (fpsEma > 58 && qualityTier > 0) qualityTier--;
    renderProfile.tier = qualityTier;
  }
}

function pushScorePopup(p: Omit<ScorePopup, 'age'>) {
  const maxPopups = renderProfile.maxScorePopups;
  if (scorePopups.length >= maxPopups) scorePopups.splice(0, scorePopups.length - maxPopups + 1);
  scorePopups.push({ ...p, age: 0 });
}

function pushEffect(kind: Effect['kind'], x: number, y: number, level: number, life: number) {
  if (effects.length > 48) effects.shift();
  effects.push({ kind, x, y, level, age: 0, life, seed: effectSeed++ });
}

// ================================================================
// Game rules
// ================================================================

function updateCanvasRect() {
  cachedCanvasRect = gameCanvas.getBoundingClientRect();
}

function setDropFromClientX(clientX: number) {
  const width = Math.max(cachedCanvasRect.width, 1);
  dropX = clamp((clientX - cachedCanvasRect.left) * (GAME_W / width), CL + 20, CR - 20);
}

function computeStepBonus(steps: number, level: number): number {
  const base = LEVELS[level].score;
  if (steps <= SUB_STEPS * 6) return base * 3;
  if (steps <= SUB_STEPS * 12) return base * 2;
  if (steps <= SUB_STEPS * 20) return base;
  return 0;
}

function vibrate(pattern: number | number[]) {
  if (typeof navigator.vibrate === 'function') {
    try { navigator.vibrate(pattern); } catch { /* ignore */ }
  }
}

function releaseDropGate(anchorX?: number, anchorY?: number) {
  const bonus = computeStepBonus(stepsSinceDrop, lastDroppedLevel);
  if (bonus > 0) {
    score += bonus;
    onScoreChanged();
    pushScorePopup({ kind: 'step', x: anchorX ?? lastDropAnchorX, y: anchorY ?? lastDropAnchorY, text: `STEP +${bonus}`, life: 55 });
  }
  canDrop = true;
  lastDroppedId = null;
  stepsSinceDrop = 0;
}

/**
 * Dead line: a settled particle (active, grace over) whose centre is above
 * DANGER_Y, or a fresh particle that cannot fall in (overlaps something
 * while still above the line), charges the danger timer.
 */
function isOverDeadLine(): boolean {
  for (let i = 0; i < world.count; i++) {
    if (pGrace[i] > 0 || py[i] >= DANGER_Y) continue;
    if (pActive[i] === 1) return true;
    if (overlapsAnyParticle(i)) return true;
  }
  return false;
}

function updateDanger() {
  const over = isOverDeadLine();
  const prev = danger;
  if (over) {
    danger = Math.min(1, danger + 1 / DANGER_RISE_TICKS);
    if (prev === 0 && dangerQuiet >= DANGER_REARM_TICKS) {
      sfxDangerOnset();
      vibrate(20);
      dangerTickCountdown = 24;
    }
    dangerQuiet = 0;
    if (--dangerTickCountdown <= 0) {
      sfxDangerTick(danger);
      dangerTickCountdown = Math.max(7, Math.round(30 - 22 * danger));
    }
  } else {
    danger = Math.max(0, danger - 1 / DANGER_FALL_TICKS);
    if (danger === 0 && dangerQuiet < DANGER_REARM_TICKS) dangerQuiet++;
  }
  const on = danger > 0.04;
  if (on !== dangerClassOn) {
    dangerClassOn = on;
    document.body.classList.toggle('danger', on);
  }
  if (danger >= 1) doGameOver();
}

function levelLabel(l: number): string {
  const info = LEVELS[Math.max(0, Math.min(LEVELS.length - 1, l))];
  return `${info.name} ${info.sieve}`;
}

function fmtCoef(v: number | null): string {
  return v === null || !Number.isFinite(v) ? '—' : v >= 100 ? v.toFixed(0) : v.toFixed(2);
}

function doGameOver() {
  if (mode === 'over') return;
  mode = 'over';
  paused = false;
  activePointerId = null;
  overShownAt = performance.now();
  if (dangerClassOn) { dangerClassOn = false; document.body.classList.remove('danger'); }

  // Grading of the final heap
  refreshChart();
  chartDirty = false;
  const g = getGradingSummary();

  const prevAllTime = loadTopScores()[0]?.score ?? 0;
  const prevToday = highScore;
  const { top3, rank } = addScoreToTop(score);
  if (score > highScore) {
    highScore = score;
    saveHighScore(highScore);
  }
  setHighScoreText();

  if (score > 0 && score > prevAllTime) {
    goRecordEl.textContent = 'NEW RECORD! 自己ベスト更新';
    goRecordEl.classList.remove('today');
    goRecordEl.hidden = false;
  } else if (score > 0 && score > prevToday) {
    goRecordEl.textContent = "TODAY'S BEST! 今日のベスト更新";
    goRecordEl.classList.add('today');
    goRecordEl.hidden = false;
  } else {
    goRecordEl.hidden = true;
  }

  finalScoreEl.textContent = '0';
  finalTween = { t0: performance.now() + 150, to: score };
  goMergesEl.textContent = mergeCount.toLocaleString();
  goCountEl.textContent = world.count.toLocaleString();
  goLargestEl.textContent = maxCompletions > 0
    ? `MAX ×${maxCompletions} (${levelLabel(LEVELS.length - 1)})`
    : levelLabel(maxLevelReached);
  goGradingEl.textContent = g.label || '----';
  goGradingCell.classList.toggle('good', g.wellGraded);
  goUcEl.textContent = `Uc ${fmtCoef(g.uc)}   Uc' ${fmtCoef(g.ucp)}`;

  topScoresEl.textContent = '';
  top3.forEach((e, i) => {
    const li = document.createElement('li');
    li.className = 'top-score-row' + (i === rank ? ' me' : '');
    const n = document.createElement('span');
    n.textContent = `${i + 1}.`;
    const meta = document.createElement('em');
    meta.textContent = `${e.date}  v${e.version}  ${e.model === 'hertz' ? 'Hertz' : 'Hooke'}`;
    const b = document.createElement('b');
    b.textContent = Number(e.score).toLocaleString();
    li.append(n, meta, b);
    topScoresEl.appendChild(li);
  });

  pauseScreen.hidden = true;
  closeConfirm(false);
  gameOverEl.hidden = false;
  gameOverEl.style.display = 'flex';
  updateBgmDuck();
  sfxGameOver();
  vibrate([40, 60, 90]);
}

const consumedIds = new Set<number>();

function processMerges() {
  consumedIds.clear();
  let mergedAny = false;
  let bestLevel = -1;
  let bestX = 0, bestY = 0;
  for (let k = 0; k < mergeCandidates.count; k++) {
    const idA = mergeCandidates.a[k];
    const idB = mergeCandidates.b[k];
    if (consumedIds.has(idA) || consumedIds.has(idB)) continue;
    const ia = findIndexById(idA);
    const ib = findIndexById(idB);
    if (ia < 0 || ib < 0 || pLevel[ia] !== pLevel[ib]) continue;

    const mx = (px[ia] + px[ib]) / 2;
    const my = (py[ia] + py[ib]) / 2;
    const level = pLevel[ia];
    const newLevel = level + 1;
    consumedIds.add(idA);
    consumedIds.add(idB);

    const ma = pMass[ia];
    const mb = pMass[ib];
    const tm = ma + mb;
    const avgVx = (pvx[ia] * ma + pvx[ib] * mb) / tm;
    const avgVy = (pvy[ia] * ma + pvy[ib] * mb) / tm;
    const wasActive = pActive[ia] === 1 || pActive[ib] === 1;

    if (ia > ib) { removeParticle(ia); removeParticle(ib); }
    else { removeParticle(ib); removeParticle(ia); }
    mergedAny = true;

    if (newLevel >= LEVELS.length) {
      const pts = LEVELS[level].score * 5;
      score += pts;
      mergeCount++;
      maxCompletions++;
      comboCount++;
      comboTimer = COMBO_TIMEOUT_STEPS;
      pushEffect('max', mx, my, level, 60);
      pushScorePopup({ kind: 'max', x: mx, y: my, text: `+${pts} MAX!`, life: 90 });
      sfxMax();
      vibrate([20, 40, 30]);
      continue;
    }

    const ni = spawnParticle(mx, my, newLevel);
    if (ni >= 0) {
      pvx[ni] = avgVx * 0.15;
      pvy[ni] = Math.max(avgVy * 0.15, 0);
      pActive[ni] = wasActive ? 1 : 0;
      pGrace[ni] = GRACE_STEPS;
    }
    pushEffect('merge', mx, my, newLevel, 40);
    if (newLevel > maxLevelReached) maxLevelReached = newLevel;

    comboCount++;
    comboTimer = COMBO_TIMEOUT_STEPS;
    const pts = Math.floor(LEVELS[newLevel].score * (1 + (comboCount - 1) * 0.5));
    score += pts;
    mergeCount++;
    pushScorePopup({ kind: 'merge', x: mx, y: my, text: `+${pts}`, life: 60 });
    if (newLevel > bestLevel) { bestLevel = newLevel; bestX = mx; bestY = my; }
  }
  mergeCandidates.count = 0;

  if (mergedAny) {
    notifyTopologyChanged();
    onScoreChanged();
    if (bestLevel >= 0) {
      sfxMerge(bestLevel);
      if (bestLevel >= 6) vibrate(15);
    }
    if (comboCount >= 2) {
      sfxCombo(comboCount);
      pushScorePopup({ kind: 'combo', x: bestLevel >= 0 ? bestX : GAME_W / 2, y: (bestLevel >= 0 ? bestY : DANGER_Y) - 46, text: `${comboCount} COMBO!`, life: 70 });
    }
    chartDirty = true;
  }

  if (comboTimer > 0) {
    comboTimer -= SUB_STEPS;
    if (comboTimer <= 0) { comboTimer = 0; comboCount = 0; }
  }
}

function getRandomLevel(): number {
  const r = Math.random();
  if (r < 0.35) return 0;
  if (r < 0.65) return 1;
  if (r < 0.85) return 2;
  return 3;
}

function drop() {
  if (!canDrop || !simRunning()) return;
  const r = LEVELS[currentLevel].radius;
  const jitter = (Math.random() - 0.5) * 2;
  const cx = Math.max(CL + r + 2, Math.min(CR - r - 2, dropX + jitter));
  lastDroppedLevel = currentLevel;
  const i = spawnParticle(cx, DROP_Y, currentLevel);
  if (i < 0) return;
  notifyTopologyChanged();
  canDrop = false;
  lastDroppedId = pId[i];
  landingId = pId[i];
  landingTicks = 0;
  landingMaxVy = 0;
  lastDropAnchorX = cx;
  lastDropAnchorY = DROP_Y;
  stepsSinceDrop = 0;
  if (currentLevel > maxLevelReached) maxLevelReached = currentLevel;
  pushEffect('drop', cx, DROP_Y, currentLevel, 20);
  sfxDrop(currentLevel);
  currentLevel = nextLevel;
  nextLevel = getRandomLevel();
  updateNextPreview();
  chartDirty = true;
  vibrate(10);
}

function resetGameState() {
  resetWorld();
  world.model = contactModel;
  effects = [];
  scorePopups = [];
  score = 0;
  shownScore = 0;
  currentLevel = getRandomLevel();
  nextLevel = getRandomLevel();
  dropX = GAME_W / 2;
  canDrop = true;
  comboCount = 0;
  comboTimer = 0;
  mergeCount = 0;
  maxLevelReached = 0;
  maxCompletions = 0;
  lastDroppedId = null;
  lastDroppedLevel = 0;
  lastDropAnchorX = GAME_W / 2;
  lastDropAnchorY = DROP_Y;
  stepsSinceDrop = 0;
  landingId = -1;
  danger = 0;
  dangerQuiet = DANGER_REARM_TICKS;
  if (dangerClassOn) { dangerClassOn = false; document.body.classList.remove('danger'); }
  finalTween = null;
  renderScoreText(0);
  highScore = loadHighScore();
  setHighScoreText();
  updateNextPreview();
  chartDirty = true;
  syncControlState();
}

/** Start a fresh game (from title, game over, or a confirmed reset). */
function restart() {
  resetGameState();
  mode = 'play';
  paused = false;
  startScreen.hidden = true;
  pauseScreen.hidden = true;
  gameOverEl.hidden = true;
  gameOverEl.style.display = 'none';
  closeConfirm(false);
  blockInput();
  updateBgmDuck();
  updatePauseButtons();
}

function blockInput() {
  inputBlockUntil = performance.now() + INPUT_GUARD_MS;
  activePointerId = null;
  pressedKeys.clear();
}

// ================================================================
// Pause / overlays / confirm
// ================================================================

function updatePauseButtons() {
  setText(pauseBtnIcon, paused ? '\u25B6\uFE0E' : '\u275A\u275A');
  setText(pauseBtnLabel, paused ? '再開 / Resume' : '一時停止 / Pause');
  pauseBtn.setAttribute('aria-label', paused ? '再開 / Resume' : '一時停止 / Pause');
  setText(mPauseBtn, paused ? '\u25B6\uFE0E' : '\u275A\u275A');
  pauseBtn.disabled = mode !== 'play';
  mPauseBtn.disabled = mode !== 'play';
}

function setPaused(p: boolean) {
  if (mode !== 'play') return;
  if (paused === p) return;
  paused = p;
  if (p) {
    activePointerId = null;
    pressedKeys.clear();
    setText(pauseScoreEl, score.toLocaleString());
    pauseScreen.hidden = false;
  } else {
    pauseScreen.hidden = true;
    blockInput();
  }
  updateBgmDuck();
  updatePauseButtons();
}

function autoPause() {
  if (mode === 'play' && !paused) setPaused(true);
}

let confirmAction: (() => void) | null = null;

function openConfirm(onYes: () => void) {
  if (confirmOpen) return;
  confirmOpen = true;
  confirmAction = onYes;
  activePointerId = null;
  pressedKeys.clear();
  confirmEl.hidden = false;
  updateBgmDuck();
  try { confirmNo.focus({ preventScroll: true }); } catch { /* ignore */ }
}

function closeConfirm(accept: boolean) {
  if (!confirmOpen) return;
  confirmOpen = false;
  confirmEl.hidden = true;
  const act = confirmAction;
  confirmAction = null;
  try { (document.activeElement as HTMLElement | null)?.blur(); } catch { /* ignore */ }
  if (accept && act) act();
  else blockInput();
  updateBgmDuck();
}

/** Reset request from buttons / R key: confirm only when progress would be lost. */
function requestReset() {
  if (mode === 'title') return;
  if (mode === 'over' || (world.count === 0 && score === 0)) { restart(); return; }
  openConfirm(restart);
}

function showTitle() {
  mode = 'title';
  const top = loadTopScores()[0]?.score ?? 0;
  startBestEl.textContent = highScore.toLocaleString();
  startTopEl.textContent = Math.max(top, highScore).toLocaleString();
  startScreen.hidden = false;
  updatePauseButtons();
  updateBgmDuck();
}

function startFromTitle() {
  if (mode !== 'title') return;
  sfxUi();
  restart();
}

// ================================================================
// Grading chart + next preview
// ================================================================

function refreshChart() {
  levelMass.fill(0);
  for (let i = 0; i < world.count; i++) levelMass[pLevel[i]] += pMass[i];
  updateChart(levelMass);
}

let nextCssSize = 0;

function resizeNextCanvas() {
  const rect = nextCanvas.getBoundingClientRect();
  if (rect.width < 2) return;
  const dpr = Math.min(3, window.devicePixelRatio || 1);
  const px2 = Math.round(rect.width * dpr);
  if (nextCanvas.width !== px2 || nextCanvas.height !== px2) {
    nextCanvas.width = px2;
    nextCanvas.height = px2;
  }
  nextCssSize = rect.width;
  drawNextCanvas();
}

/**
 * Texture cells are generated progressively; the icon sprite cache would
 * otherwise keep a blank sprite built from a not-yet-ready cell.
 */
function ensureIconTextures(level: number) {
  try {
    const set = getTextureSet();
    set.ensureLevel(level);
    set.ensureCell(set.lightCell[lightClassFor(level)]);
    set.ensureCell(set.shadowCell);
  } catch { /* texture module unavailable: icon falls back to whatever it draws */ }
}

/**
 * After a GPU reset the icon sprite canvases cached inside textures.ts are
 * blank too. drawParticleIcon() drops its cache whenever the context scale
 * changes, so one off-canvas draw at another scale forces a rebuild.
 */
function invalidateIconSprites() {
  try {
    nCtx.save();
    nCtx.setTransform(0.5, 0, 0, 0.5, -10000, -10000);
    drawParticleIcon(nCtx, 0, 0, 0, 1);
  } catch { /* ignore */ } finally { nCtx.restore(); }
}

function drawNextCanvas() {
  if (nextCanvas.getClientRects().length === 0) return; // hidden (tall layout)
  ensureIconTextures(nextLevel);
  const s = nextCanvas.width;
  nCtx.setTransform(1, 0, 0, 1, 0, 0);
  nCtx.clearRect(0, 0, s, nextCanvas.height);
  const info = LEVELS[nextLevel];
  // size grows with level so the preview conveys the grain size
  const frac = 0.22 + 0.2 * (nextLevel / 3);
  const r = Math.min(info.radius * (s / Math.max(1, nextCssSize || s)), s * Math.min(0.46, frac + 0.04));
  drawParticleIcon(nCtx, nextLevel, s / 2, nextCanvas.height / 2, Math.max(4, r));
}

function updateNextPreview() {
  drawNextCanvas();
  const info = LEVELS[nextLevel];
  setText(nextNameEl, `${info.name} (${info.sieve})`);
  setText(compactNextEl, info.sieve.replace('mm', ''));
  compactNextDot.style.background = info.color;
  compactNextDot.style.borderColor = info.strokeColor;
  const dot = Math.round(10 + 14 * (nextLevel / (LEVELS.length - 1)));
  compactNextDot.style.width = compactNextDot.style.height = `${dot}px`;
}

// ================================================================
// Input
// ================================================================

function resizeRenderer() {
  if (!renderer) return;
  const rect = gameCanvas.getBoundingClientRect();
  if (rect.width < 2 || rect.height < 2) return;
  renderer.resize(rect.width, rect.height, window.devicePixelRatio || 1);
}

function watchDevicePixelRatio() {
  const mq = window.matchMedia(`(resolution: ${window.devicePixelRatio || 1}dppx)`);
  const onChange = () => {
    resizeRenderer();
    resizeNextCanvas();
    watchDevicePixelRatio();
  };
  if (typeof mq.addEventListener === 'function') mq.addEventListener('change', onChange, { once: true });
  else if (typeof (mq as any).addListener === 'function') {
    const legacy = () => { (mq as any).removeListener(legacy); onChange(); };
    (mq as any).addListener(legacy);
  }
}

function cancelPointer() {
  activePointerId = null;
  pointerDragDistance = 0;
  pointerVerticalDistance = 0;
  pointerSwipeDropTriggered = false;
}

let layoutTimer = 0;
function scheduleLayout() {
  applyLayout();
  // iOS reports stale sizes right after rotation: settle once more.
  clearTimeout(layoutTimer);
  layoutTimer = window.setTimeout(applyLayout, 260);
}

function blurAfterPointerClick(el: HTMLElement) {
  el.addEventListener('click', (e) => { if ((e as MouseEvent).detail > 0) el.blur(); });
}

function setupInput() {
  updateCanvasRect();
  if (typeof ResizeObserver !== 'undefined') {
    new ResizeObserver(() => { updateCanvasRect(); resizeRenderer(); }).observe(gameCanvas);
    new ResizeObserver(() => { chartDirty = true; }).observe(chartWrap);
    new ResizeObserver(() => resizeNextCanvas()).observe(nextCanvas);
  }
  // 2D canvas backing stores can be dropped on GPU resets / backgrounding
  nextCanvas.addEventListener('contextrestored', () => { invalidateIconSprites(); drawNextCanvas(); });
  window.addEventListener('resize', scheduleLayout);
  window.addEventListener('orientationchange', () => { cancelPointer(); scheduleLayout(); });
  window.visualViewport?.addEventListener('resize', scheduleLayout);
  watchDevicePixelRatio();

  gameCanvas.addEventListener('pointerdown', (e) => {
    if (!e.isPrimary) return;
    if (e.pointerType === 'mouse' && e.button !== 0) return;
    if (!simRunning() || performance.now() < inputBlockUntil) return;
    updateCanvasRect();
    activePointerId = e.pointerId;
    activePointerType = e.pointerType;
    pointerStartX = e.clientX;
    pointerStartY = e.clientY;
    pointerDragDistance = 0;
    pointerVerticalDistance = 0;
    pointerSwipeDropTriggered = false;
    setDropFromClientX(e.clientX);
    try { gameCanvas.setPointerCapture(e.pointerId); } catch { /* ignore */ }
  });

  gameCanvas.addEventListener('pointermove', (e) => {
    if (!simRunning()) return;
    if (activePointerId !== null && e.pointerId === activePointerId) {
      pointerDragDistance = Math.max(pointerDragDistance, Math.abs(e.clientX - pointerStartX));
      pointerVerticalDistance = Math.max(pointerVerticalDistance, e.clientY - pointerStartY);
      if (!pointerSwipeDropTriggered && e.pointerType !== 'mouse' && pointerVerticalDistance > 36 && pointerVerticalDistance > pointerDragDistance) {
        pointerSwipeDropTriggered = true;
        activePointerId = null;
        pointerDragDistance = 0;
        drop();
      }
      setDropFromClientX(e.clientX);
    } else if (e.pointerType === 'mouse' && activePointerId === null) {
      // hover aiming with a mouse
      setDropFromClientX(e.clientX);
    }
  });

  gameCanvas.addEventListener('pointerup', (e) => {
    if (activePointerId !== e.pointerId) return;
    const type = activePointerType;
    // dragging off the top of the board cancels the drop (accident guard)
    const cancelled = e.clientY < cachedCanvasRect.top - 24;
    if (!cancelled) setDropFromClientX(e.clientX);
    const shouldDrop = !cancelled && !pointerSwipeDropTriggered && (type !== 'mouse' || pointerDragDistance < 8);
    cancelPointer();
    if (shouldDrop) drop();
  });

  gameCanvas.addEventListener('pointercancel', cancelPointer);
  gameCanvas.addEventListener('contextmenu', (e) => e.preventDefault());

  // ---- keyboard ----
  document.addEventListener('keydown', (e) => {
    const k = e.key;
    const isActivate = k === ' ' || k === 'Enter';
    if (confirmOpen) {
      if (k === 'Escape' || k === 'n' || k === 'N') { e.preventDefault(); closeConfirm(false); }
      else if (k === 'y' || k === 'Y') { e.preventDefault(); closeConfirm(true); }
      else if (isActivate) {
        const a = document.activeElement;
        if (!(a instanceof HTMLButtonElement && confirmEl.contains(a))) { e.preventDefault(); closeConfirm(true); }
      }
      return;
    }
    if (mode === 'title') {
      if (isActivate) { e.preventDefault(); if (!e.repeat) startFromTitle(); }
      return;
    }
    if (mode === 'over') {
      if ((isActivate || k === 'r' || k === 'R') && !e.repeat) {
        e.preventDefault();
        if (performance.now() - overShownAt > OVER_GUARD_MS) restart();
      }
      return;
    }
    // play
    if (k === 'p' || k === 'P' || k === 'Escape') {
      e.preventDefault();
      if (!e.repeat) setPaused(!paused);
      return;
    }
    if (k === 'r' || k === 'R') { if (!e.repeat) requestReset(); return; }
    if (paused) {
      if (isActivate) { e.preventDefault(); if (!e.repeat) setPaused(false); }
      return;
    }
    if (isActivate) {
      e.preventDefault();
      if (!e.repeat) drop();
      return;
    }
    if (k === 'ArrowLeft' || k === 'ArrowRight' || k === 'ArrowUp' || k === 'ArrowDown') e.preventDefault();
    pressedKeys.add(k.length === 1 ? k.toLowerCase() : k);
  });
  document.addEventListener('keyup', (e) => pressedKeys.delete(e.key.length === 1 ? e.key.toLowerCase() : e.key));

  // ---- lifecycle: auto-pause when hidden / backgrounded ----
  document.addEventListener('visibilitychange', () => {
    if (document.hidden) {
      autoPause();
      cancelPointer();
      audioToBackground();
    } else {
      audioToForeground();
      lastTickTime = 0;
      drawNextCanvas();
    }
  });
  window.addEventListener('pagehide', () => { autoPause(); audioToBackground(); });
  window.addEventListener('pageshow', () => { if (!document.hidden) audioToForeground(); });
  window.addEventListener('blur', () => {
    pressedKeys.clear();
    cancelPointer();
    if (isCoarse) autoPause();
  });
  window.addEventListener('focus', () => { if (!document.hidden) resumeAudio(); });

  // ---- buttons ----
  const all: HTMLElement[] = [pauseBtn, mPauseBtn, scoreRestartBtn, compactResetBtn, compactModelBtn, compactForceBtn, btnHooke, btnHertz, muteBtn, sfxBtn];
  all.forEach(blurAfterPointerClick);
  pauseBtn.addEventListener('click', () => setPaused(!paused));
  mPauseBtn.addEventListener('click', () => setPaused(!paused));
  scoreRestartBtn.addEventListener('click', requestReset);
  compactResetBtn.addEventListener('click', requestReset);
  btnHooke.addEventListener('click', () => setContactModel('hooke'));
  btnHertz.addEventListener('click', () => setContactModel('hertz'));
  chkForces.addEventListener('change', () => setForceChains(chkForces.checked));
  compactModelBtn.addEventListener('click', () => setContactModel(contactModel === 'hooke' ? 'hertz' : 'hooke'));
  compactForceBtn.addEventListener('click', () => setForceChains(!showForceChains));

  // overlays
  startScreen.addEventListener('click', () => startFromTitle());
  startBtn.addEventListener('click', (e) => { e.stopPropagation(); startFromTitle(); });
  resumeBtn.addEventListener('click', () => { sfxUi(); setPaused(false); });
  pauseRestartBtn.addEventListener('click', () => { sfxUi(); openConfirm(restart); });
  restartBtn.addEventListener('click', () => {
    if (performance.now() - overShownAt < OVER_GUARD_MS) return;
    sfxUi();
    restart();
  });
  confirmYes.addEventListener('click', () => closeConfirm(true));
  confirmNo.addEventListener('click', () => closeConfirm(false));
  confirmEl.addEventListener('click', (e) => { if (e.target === confirmEl) closeConfirm(false); });

  // ---- mobile browser gestures: no pinch / double-tap zoom, no pull-to-refresh ----
  const prevent = (e: Event) => e.preventDefault();
  document.addEventListener('gesturestart', prevent, { passive: false } as AddEventListenerOptions);
  document.addEventListener('gesturechange', prevent, { passive: false } as AddEventListenerOptions);
  document.addEventListener('dblclick', prevent, { passive: false });
  document.addEventListener('touchmove', (e) => {
    if (e.touches.length > 1) { e.preventDefault(); return; }
    const t = e.target as Element | null;
    // allow native scrolling only inside overlay cards and the volume slider
    if (t && t.closest && t.closest('.ov-card, input[type=range]')) return;
    e.preventDefault();
  }, { passive: false });

  syncControlState();
  applyLayout();
}

// ================================================================
// Main loop: fixed 60 Hz logical tick, decoupled from rAF
// ================================================================

const TICK_MS = 1000 / 60;
const MAX_TICKS_PER_FRAME = 3;
let tickAccum = 0;
let lastTickTime = 0;
let lastRenderTime = 0;

/** Contact test shared by the drop gate and landing detection (one grid build). */
function touchesSomething(i: number, margin: number): boolean {
  if (py[i] + pRadius[i] >= CB - margin) return true;
  return overlapsAnyParticle(i, margin);
}

function updateDropAndLanding() {
  // landing (thud) for the last dropped particle
  if (landingId >= 0) {
    const li = findIndexById(landingId);
    if (li < 0 || ++landingTicks > 300) landingId = -1;
    else {
      if (pvy[li] > landingMaxVy) landingMaxVy = pvy[li];
      if (touchesSomething(li, 1.5)) {
        const impact = landingMaxVy / 900;
        pushEffect('land', px[li], py[li] + pRadius[li], pLevel[li], 18);
        sfxLand(pLevel[li], impact);
        landingId = -1;
      }
    }
  }
  if (!canDrop && lastDroppedId !== null) {
    const di = findIndexById(lastDroppedId);
    if (di === -1) {
      releaseDropGate();
    } else {
      const fullyBelowLine = (py[di] - pRadius[di]) > DANGER_Y;
      const hasContact = !fullyBelowLine && overlapsAnyParticle(di, 2);
      if (fullyBelowLine || hasContact) releaseDropGate(px[di], py[di]);
    }
  }
}

function simTick() {
  if (pressedKeys.has('ArrowLeft') || pressedKeys.has('a')) dropX = Math.max(CL + 20, dropX - 6);
  if (pressedKeys.has('ArrowRight') || pressedKeys.has('d')) dropX = Math.min(CR - 20, dropX + 6);
  stepTick(showForceChains);
  if (!canDrop) stepsSinceDrop += SUB_STEPS;
  processMerges();
  updateDanger();
  if (mode !== 'play') return;
  for (let i = 0; i < world.count; i++) {
    if (pGrace[i] > 0) pGrace[i] -= SUB_STEPS;
  }
  updateDropAndLanding();

  // age effects / popups (in-place compaction, no per-tick allocation)
  let w = 0;
  for (let r = 0; r < effects.length; r++) {
    const e = effects[r];
    if (++e.age < e.life) effects[w++] = e;
  }
  effects.length = w;
  w = 0;
  for (let r = 0; r < scorePopups.length; r++) {
    const p = scorePopups[r];
    if (++p.age < p.life) scorePopups[w++] = p;
  }
  scorePopups.length = w;
}

const renderState: RenderState = {
  count: 0, px, py, vx: pvx, vy: pvy, radius: pRadius, angle: pAngle, level: pLevel, id: pId,
  contacts: contactVis, showForceChains: true,
  effects: [], popups: [],
  comboCount: 0, comboRatio: 0,
  currentLevel: 0, dropX: GAME_W / 2, canDrop: true, gameOver: false, paused: false, danger: 0,
  time: 0, profile: renderProfile,
};

function render(now: number) {
  if (!renderer) return;
  const s = renderState;
  s.count = world.count;
  s.showForceChains = showForceChains;
  s.effects = effects;
  s.popups = scorePopups;
  s.comboCount = comboCount;
  s.comboRatio = comboCount > 1 ? Math.max(0, comboTimer / COMBO_TIMEOUT_STEPS) : 0;
  s.currentLevel = currentLevel;
  s.dropX = dropX;
  s.canDrop = canDrop && mode !== 'over';
  s.gameOver = mode === 'over';
  s.paused = mode === 'title' || paused || confirmOpen;
  s.danger = danger;
  s.time = now / 1000;
  s.profile = renderProfile;
  renderer.draw(s);
  // Backend may fall back at runtime (device/context loss): keep the hint current
  if (renderer.kind !== shownRendererKind) refreshRendererHint();
  lastRenderTime = now;
}

function update(now: number) {
  requestAnimationFrame(update);
  let ticks = 0;
  if (simRunning()) {
    updateFpsAdaptation(now);
    if (lastTickTime === 0) lastTickTime = now - TICK_MS;
    let elapsed = now - lastTickTime;
    lastTickTime = now;
    if (elapsed > 250) elapsed = TICK_MS; // tab was hidden: don't fast-forward
    tickAccum += elapsed;
    while (tickAccum >= TICK_MS - 0.5 && ticks < MAX_TICKS_PER_FRAME && simRunning()) {
      simTick();
      tickAccum -= TICK_MS;
      ticks++;
    }
    if (tickAccum > TICK_MS) tickAccum = 0;
    if (tickAccum < -TICK_MS) tickAccum = 0;
  } else {
    // paused / title / game over: keep drawing (renderer animations) at ~30 fps, no simulation
    lastTickTime = 0;
    tickAccum = 0;
    lastFrameTime = 0;
  }

  tickScoreDisplay();
  tickFinalScore(now);

  if (ticks > 0 || (!simRunning() && now - lastRenderTime >= 32)) render(now);

  const interval = renderProfile.compact ? 700 : 400;
  if (chartDirty && now - lastChartFrame > interval) {
    refreshChart();
    chartDirty = false;
    lastChartFrame = now;
  }
}

// ================================================================
// Init
// ================================================================

function forcedRenderer(): RendererKind | null {
  const q = new URLSearchParams(location.search).get('renderer');
  return q === 'webgpu' || q === 'webgl' || q === 'canvas2d' ? q : null;
}

async function main() {
  const prefs = loadPrefs();
  contactModel = prefs.model;
  showForceChains = prefs.chains;
  sfxOn = prefs.sfx;
  world.model = contactModel;

  applyLayout();
  renderer = await createRenderer(gameCanvas, forcedRenderer());
  resizeRenderer();
  initChart(chartWrap, paramsEl);
  setupAudio();
  currentLevel = getRandomLevel();
  nextLevel = getRandomLevel();
  updateNextPreview();
  renderScoreText(0);
  setHighScoreText();
  setupInput();
  refreshChart();
  showTitle();
  requestAnimationFrame(update);
}

main().catch(console.error);

// Read-only state probe for automated UI tests (no gameplay influence).
(window as any).__gcg = {
  state: () => ({ mode, paused, confirmOpen, danger, score, count: world.count, canDrop, dropX: Math.round(dropX), steps: world.steps, renderer: renderer?.kind ?? null, audio: getAudioContext()?.state ?? 'none' }),
};

// PWA: Register Service Worker using Workbox
if ('serviceWorker' in navigator && (location.protocol === 'https:' || location.hostname === 'localhost' || location.hostname === '127.0.0.1')) {
  const wb = new Workbox('sw.js');
  wb.register().catch((err) => console.warn('[PWA] Service Worker registration failed:', err));
}
