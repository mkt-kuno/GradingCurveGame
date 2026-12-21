// ================================================================
// 粒度分布ゲーム - 土質工学メロンゲーム
// Game flow, input, UI, audio. Physics: physics.ts. Rendering: renderer*.ts.
// Grading chart: chart.ts.
// ================================================================

import {
  LEVELS, GAME_W, CL, CR, DROP_Y, DANGER_Y, SUB_STEPS,
  COMBO_TIMEOUT_STEPS, GRACE_STEPS,
} from './constants';
import {
  px, py, pvx, pvy, pRadius, pMass, pAngle, pLevel, pActive, pGrace, pId,
  world, spawnParticle, removeParticle, findIndexById, resetWorld, stepTick,
  notifyTopologyChanged, overlapsAnyParticle, contactVis, mergeCandidates,
} from './physics';
import { createRenderer } from './renderer';
import { initChart, updateChart } from './chart';
import { drawParticleIcon } from './textures';
import type { ContactModel, Effect, Renderer, RendererKind, RenderProfile, RenderState, ScorePopup } from './types';
import { Workbox } from 'workbox-window';
import pkg from '../package.json';

const APP_VERSION: string = pkg.version;

// ================================================================
// State
// ================================================================

let effects: Effect[] = [];
let scorePopups: ScorePopup[] = [];
let effectSeed = 1;

let score = 0;
let currentLevel = 0;
let nextLevel = 0;
let dropX = GAME_W / 2;
let canDrop = true;
let gameOver = false;
let paused = false;
let mergeCount = 0;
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

let chartDirty = true;
let lastChartFrame = 0;
const levelMass = new Float64Array(LEVELS.length);

let renderer: Renderer | null = null;

// fps-adaptive render quality (never affects physics)
let fpsEma = 60;
let lastFrameTime = 0;
let qualityTier = 0;
let lastAdaptTime = 0;

// ================================================================
// DOM
// ================================================================

const gameCanvas = document.getElementById('game-canvas') as HTMLCanvasElement;
const chartWrap = document.getElementById('chart-wrap')!;
const nextCanvas = document.getElementById('next-canvas') as HTMLCanvasElement;
const nCtx = nextCanvas.getContext('2d')!;

const scoreEl = document.getElementById('score-value')!;
const highScoreEl = document.getElementById('high-score')!;
const nextNameEl = document.getElementById('next-name')!;
const gameOverEl = document.getElementById('game-over')!;
const finalScoreEl = document.getElementById('final-score')!;
const topScoresEl = document.getElementById('top-scores')!;
const restartBtn = document.getElementById('restart-btn')!;
const paramsEl = document.getElementById('grading-params')!;
const btnHooke = document.getElementById('btn-hooke') as HTMLButtonElement;
const btnHertz = document.getElementById('btn-hertz') as HTMLButtonElement;
const chkForces = document.getElementById('chk-forces') as HTMLInputElement;
const compactHintEl = document.getElementById('compact-hint')!;
const compactScoreEl = document.getElementById('compact-score')!;
const compactNextEl = document.getElementById('compact-next')!;
const compactHiEl = document.getElementById('compact-hi')!;
const compactNextDot = document.getElementById('compact-next-dot')!;
const compactResetBtn = document.getElementById('compact-reset-btn') as HTMLButtonElement;
const compactModelBtn = document.getElementById('compact-model-btn') as HTMLButtonElement;
const compactForceBtn = document.getElementById('compact-force-btn') as HTMLButtonElement;
const bgmEl = document.getElementById('bgm') as HTMLAudioElement;
const muteBtn = document.getElementById('mute-btn') as HTMLButtonElement;
const volSlider = document.getElementById('vol-slider') as HTMLInputElement;

const pressedKeys = new Set<string>();
let cachedCanvasRect = new DOMRect(0, 0, GAME_W, 925);
let activePointerId: number | null = null;
let pointerStartX = 0;
let pointerStartY = 0;
let pointerDragDistance = 0;
let pointerVerticalDistance = 0;
let pointerSwipeDropTriggered = false;

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

// ================================================================
// Scores (localStorage)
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
    if (parsed.date === getTodayKey()) return parsed.score;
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
    return (JSON.parse(data) as TopScoreEntry[]).slice(0, 3);
  } catch { return []; }
}

function saveTopScores(scores: TopScoreEntry[]) {
  try { localStorage.setItem('granularity_top3', JSON.stringify(scores.slice(0, 3))); } catch { /* private mode */ }
}

function addScoreToTop(s: number): TopScoreEntry[] {
  const scores = loadTopScores();
  scores.push({ date: getTodayKey(), version: APP_VERSION, model: contactModel, score: s });
  scores.sort((a, b) => b.score - a.score);
  const top3 = scores.slice(0, 3);
  saveTopScores(top3);
  return top3;
}

// ================================================================
// BGM: mute + volume (persisted in cookies)
// HTMLMediaElement.volume is read-only on iOS, so volume goes through a
// Web Audio GainNode when available (falls back to element.volume).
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
  const v = Number(readCookie('bgm_volume'));
  return Number.isFinite(v) && readCookie('bgm_volume') !== null ? clamp(v, 0, 1) : 0.5;
})();
let audioCtx: AudioContext | null = null;
let bgmGain: GainNode | null = null;
let bgmStarted = false;

function applyAudioState() {
  const silent = bgmMuted || bgmVolume <= 0;
  const gain = silent ? 0 : bgmVolume;
  if (bgmGain && audioCtx) {
    bgmGain.gain.setTargetAtTime(gain, audioCtx.currentTime, 0.02);
    bgmEl.muted = false;
    bgmEl.volume = 1;
  } else {
    bgmEl.muted = silent;
    try { bgmEl.volume = gain; } catch { /* read-only on some platforms */ }
  }
  muteBtn.textContent = silent ? '\u{1F507}' : bgmVolume < 0.4 ? '\u{1F509}' : '\u{1F50A}';
  muteBtn.classList.toggle('muted', silent);
  muteBtn.setAttribute('aria-label', silent ? 'Unmute BGM' : 'Mute BGM');
  muteBtn.setAttribute('aria-pressed', silent ? 'true' : 'false');
  volSlider.value = String(Math.round(bgmVolume * 100));
  volSlider.style.setProperty('--fill', `${Math.round(bgmVolume * 100)}%`);
}

function startBgm() {
  if (bgmStarted) return;
  bgmStarted = true;
  try {
    const AC = window.AudioContext || (window as any).webkitAudioContext;
    if (AC) {
      audioCtx = new AC() as AudioContext;
      const src = audioCtx.createMediaElementSource(bgmEl);
      bgmGain = audioCtx.createGain();
      bgmGain.gain.value = 0;
      src.connect(bgmGain).connect(audioCtx.destination);
      audioCtx.resume().catch(() => {});
    }
  } catch (err) {
    console.warn('Web Audio unavailable, using element volume:', err);
    audioCtx = null;
    bgmGain = null;
  }
  applyAudioState();
  bgmEl.play().catch(err => console.warn('BGM playback failed:', err));
}

function setupAudio() {
  applyAudioState();
  const kick = () => startBgm();
  for (const ev of ['pointerdown', 'keydown', 'touchend']) {
    document.addEventListener(ev, kick, { once: true, capture: true, passive: true });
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
  volSlider.addEventListener('input', () => {
    bgmVolume = clamp(Number(volSlider.value) / 100, 0, 1);
    bgmMuted = bgmVolume <= 0;
    applyAudioState();
  });
  volSlider.addEventListener('change', () => {
    writeCookie('bgm_muted', bgmMuted ? '1' : '0');
    writeCookie('bgm_volume', bgmVolume.toFixed(2));
  });
  volSlider.addEventListener('keydown', (e) => e.stopPropagation());
  document.addEventListener('visibilitychange', () => {
    if (!bgmStarted) return;
    if (document.hidden) {
      bgmEl.pause();
      audioCtx?.suspend().catch(() => {});
    } else {
      audioCtx?.resume().catch(() => {});
      bgmEl.play().catch(() => {});
    }
  });
}

// ================================================================
// HUD
// ================================================================

let highScore = loadHighScore();

function setHighScoreText() {
  highScoreEl.textContent = `今日のハイスコア / Todays HighScore: ${highScore}`;
  compactHiEl.textContent = highScore.toLocaleString();
}

function updateScoreDisplays() {
  scoreEl.textContent = score.toString();
  compactScoreEl.textContent = score.toLocaleString();
}

function syncControlState() {
  btnHooke.classList.toggle('active', contactModel === 'hooke');
  btnHertz.classList.toggle('active', contactModel === 'hertz');
  compactModelBtn.textContent = contactModel === 'hertz' ? 'HERTZ' : 'HOOKE';
  compactModelBtn.classList.toggle('is-active', contactModel === 'hertz');
  chkForces.checked = showForceChains;
  compactForceBtn.textContent = showForceChains ? 'CHAIN ON' : 'CHAIN OFF';
  compactForceBtn.classList.toggle('is-active', showForceChains);
}

function setContactModel(model: ContactModel) {
  contactModel = model;
  world.model = model;
  syncControlState();
}

// ================================================================
// Layout: "wide" (landscape, FHD reference) vs "tall" (phone portrait).
// "compact" = small touch device -> lighter render profile.
// ================================================================

function applyLayout() {
  const w = window.innerWidth;
  const h = window.innerHeight;
  const tall = w / h < 1.0;
  const coarse = window.matchMedia('(pointer: coarse)').matches;
  const cl = document.body.classList;
  cl.toggle('tall', tall);
  cl.toggle('wide', !tall);
  cl.toggle('short', !tall && h < 560);
  cl.toggle('compact', coarse && Math.min(w, h) < 600);
  compactHintEl.textContent = `${tall ? 'Portrait' : 'Landscape'} layout (${renderer?.kind ?? '-'})`;
  updateCanvasRect();
  chartDirty = true;
}

function getRenderProfile(): RenderProfile {
  const compact = document.body.classList.contains('compact');
  return {
    compact,
    tier: qualityTier,
    maxScorePopups: compact ? 6 : 12,
    showDropGuide: true,
  };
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
  }
}

function pushScorePopup(p: Omit<ScorePopup, 'age'>) {
  const maxPopups = getRenderProfile().maxScorePopups;
  if (scorePopups.length >= maxPopups) scorePopups.splice(0, scorePopups.length - maxPopups + 1);
  scorePopups.push({ ...p, age: 0 });
}

function pushEffect(kind: Effect['kind'], x: number, y: number, level: number, life: number) {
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
    updateScoreDisplays();
    pushScorePopup({ kind: 'step', x: anchorX ?? lastDropAnchorX, y: anchorY ?? lastDropAnchorY, text: `STEP +${bonus}`, life: 55 });
  }
  canDrop = true;
  lastDroppedId = null;
  stepsSinceDrop = 0;
}

function doGameOver() {
  gameOver = true;
  finalScoreEl.textContent = score.toString();
  const top3 = addScoreToTop(score);
  topScoresEl.innerHTML = top3.map((e, i) =>
    `<div class="top-score-row">${i + 1}. ${e.date} &nbsp; v${e.version} &nbsp; ${e.model === 'hertz' ? 'Hertz' : 'Hooke'} &nbsp; <b>${e.score}</b></div>`
  ).join('');
  gameOverEl.style.display = 'flex';
  if (score > highScore) {
    highScore = score;
    saveHighScore(highScore);
    setHighScoreText();
  }
}

function checkGameOver() {
  for (let i = 0; i < world.count; i++) {
    if (pGrace[i] > 0) continue;
    if (pActive[i] === 1 && py[i] < DANGER_Y) { doGameOver(); return; }
    if (pActive[i] === 0 && py[i] < DANGER_Y && overlapsAnyParticle(i)) { doGameOver(); return; }
  }
}

const consumedIds = new Set<number>();

function processMerges() {
  consumedIds.clear();
  let mergedAny = false;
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
      comboCount++;
      comboTimer = COMBO_TIMEOUT_STEPS;
      pushEffect('max', mx, my, level, 60);
      pushScorePopup({ kind: 'max', x: mx, y: my, text: `+${pts} MAX!`, life: 90 });
      updateScoreDisplays();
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

    comboCount++;
    comboTimer = COMBO_TIMEOUT_STEPS;
    const pts = Math.floor(LEVELS[newLevel].score * (1 + (comboCount - 1) * 0.5));
    score += pts;
    mergeCount++;
    pushScorePopup({ kind: 'merge', x: mx, y: my, text: `+${pts}`, life: 60 });
    updateScoreDisplays();
  }
  mergeCandidates.count = 0;

  if (comboTimer > 0) {
    comboTimer -= SUB_STEPS;
    if (comboTimer <= 0) { comboTimer = 0; comboCount = 0; }
  }
  if (mergedAny) notifyTopologyChanged();
  chartDirty = true;
}

function getRandomLevel(): number {
  const r = Math.random();
  if (r < 0.35) return 0;
  if (r < 0.65) return 1;
  if (r < 0.85) return 2;
  return 3;
}

function drop() {
  if (!canDrop || gameOver || paused) return;
  const r = LEVELS[currentLevel].radius;
  const jitter = (Math.random() - 0.5) * 2;
  const cx = Math.max(CL + r + 2, Math.min(CR - r - 2, dropX + jitter));
  lastDroppedLevel = currentLevel;
  const i = spawnParticle(cx, DROP_Y, currentLevel);
  if (i < 0) return;
  notifyTopologyChanged();
  canDrop = false;
  lastDroppedId = pId[i];
  lastDropAnchorX = cx;
  lastDropAnchorY = DROP_Y;
  stepsSinceDrop = 0;
  pushEffect('drop', cx, DROP_Y, currentLevel, 20);
  currentLevel = nextLevel;
  nextLevel = getRandomLevel();
  updateNextPreview();
  chartDirty = true;
  vibrate(12);
}

function restart() {
  resetWorld();
  world.model = contactModel;
  effects = [];
  scorePopups = [];
  score = 0;
  currentLevel = getRandomLevel();
  nextLevel = getRandomLevel();
  dropX = GAME_W / 2;
  canDrop = true;
  gameOver = false;
  paused = false;
  comboCount = 0;
  comboTimer = 0;
  mergeCount = 0;
  lastDroppedId = null;
  lastDroppedLevel = 0;
  lastDropAnchorX = GAME_W / 2;
  lastDropAnchorY = DROP_Y;
  stepsSinceDrop = 0;
  danger = 0;
  updateScoreDisplays();
  gameOverEl.style.display = 'none';
  topScoresEl.innerHTML = '';
  highScore = loadHighScore();
  setHighScoreText();
  updateNextPreview();
  chartDirty = true;
  syncControlState();
}

// ================================================================
// Grading chart + next preview
// ================================================================

function refreshChart() {
  levelMass.fill(0);
  for (let i = 0; i < world.count; i++) levelMass[pLevel[i]] += pMass[i];
  updateChart(levelMass);
}

function updateNextPreview() {
  const s = nextCanvas.width;
  nCtx.setTransform(1, 0, 0, 1, 0, 0);
  nCtx.clearRect(0, 0, s, nextCanvas.height);
  const info = LEVELS[nextLevel];
  const r = Math.min(info.radius, s * 0.42);
  drawParticleIcon(nCtx, nextLevel, s / 2, nextCanvas.height / 2, r);
  nextNameEl.textContent = `${info.name} (${info.sieve})`;
  compactNextEl.textContent = info.sieve;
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

function setupInput() {
  updateCanvasRect();
  if (typeof ResizeObserver !== 'undefined') {
    new ResizeObserver(() => { updateCanvasRect(); resizeRenderer(); }).observe(gameCanvas);
    new ResizeObserver(() => { chartDirty = true; }).observe(chartWrap);
  }
  window.addEventListener('resize', applyLayout);
  window.addEventListener('orientationchange', applyLayout);
  window.visualViewport?.addEventListener('resize', applyLayout);

  gameCanvas.addEventListener('pointerdown', (e) => {
    if (!e.isPrimary) return;
    updateCanvasRect();
    activePointerId = e.pointerId;
    pointerStartX = e.clientX;
    pointerStartY = e.clientY;
    pointerDragDistance = 0;
    pointerVerticalDistance = 0;
    pointerSwipeDropTriggered = false;
    setDropFromClientX(e.clientX);
    try { gameCanvas.setPointerCapture(e.pointerId); } catch { /* ignore */ }
  });

  gameCanvas.addEventListener('pointermove', (e) => {
    if (activePointerId !== null && e.pointerId === activePointerId) {
      pointerDragDistance = Math.max(pointerDragDistance, Math.abs(e.clientX - pointerStartX));
      pointerVerticalDistance = Math.max(pointerVerticalDistance, e.clientY - pointerStartY);
      if (!pointerSwipeDropTriggered && e.pointerType !== 'mouse' && pointerVerticalDistance > 36 && pointerVerticalDistance > pointerDragDistance) {
        pointerSwipeDropTriggered = true;
        activePointerId = null;
        pointerDragDistance = 0;
        drop();
      }
    }
    setDropFromClientX(e.clientX);
  });

  gameCanvas.addEventListener('pointerup', (e) => {
    if (activePointerId !== e.pointerId) return;
    setDropFromClientX(e.clientX);
    const shouldDrop = !pointerSwipeDropTriggered && (e.pointerType !== 'mouse' || pointerDragDistance < 8);
    activePointerId = null;
    pointerDragDistance = 0;
    pointerVerticalDistance = 0;
    pointerSwipeDropTriggered = false;
    if (shouldDrop) drop();
  });

  gameCanvas.addEventListener('pointercancel', () => {
    activePointerId = null;
    pointerDragDistance = 0;
    pointerVerticalDistance = 0;
    pointerSwipeDropTriggered = false;
  });

  document.addEventListener('keydown', (e) => {
    pressedKeys.add(e.key);
    if (e.key === ' ') { e.preventDefault(); drop(); }
  });
  document.addEventListener('keyup', (e) => pressedKeys.delete(e.key));
  window.addEventListener('blur', () => pressedKeys.clear());

  restartBtn.addEventListener('click', restart);
  document.getElementById('score-restart-btn')!.addEventListener('click', restart);

  btnHooke.addEventListener('click', () => setContactModel('hooke'));
  btnHertz.addEventListener('click', () => setContactModel('hertz'));
  chkForces.addEventListener('change', () => {
    showForceChains = chkForces.checked;
    syncControlState();
  });
  compactResetBtn.addEventListener('click', () => {
    if (!gameOver && world.count > 0 && !window.confirm('リセットしますか？ / Reset game?')) return;
    restart();
  });
  compactModelBtn.addEventListener('click', () => setContactModel(contactModel === 'hooke' ? 'hertz' : 'hooke'));
  compactForceBtn.addEventListener('click', () => {
    showForceChains = !showForceChains;
    syncControlState();
  });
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

function simTick() {
  if (!gameOver && !paused) {
    if (pressedKeys.has('ArrowLeft') || pressedKeys.has('a') || pressedKeys.has('A')) dropX = Math.max(CL + 20, dropX - 6);
    if (pressedKeys.has('ArrowRight') || pressedKeys.has('d') || pressedKeys.has('D')) dropX = Math.min(CR - 20, dropX + 6);
    stepTick(showForceChains);
    if (!canDrop) stepsSinceDrop += SUB_STEPS;
    processMerges();
    checkGameOver();
    for (let i = 0; i < world.count; i++) {
      if (pGrace[i] > 0) pGrace[i] -= SUB_STEPS;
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

  for (const e of effects) e.age++;
  if (effects.length) effects = effects.filter(e => e.age < e.life);
  for (const sp of scorePopups) sp.age++;
  if (scorePopups.length) scorePopups = scorePopups.filter(sp => sp.age < sp.life);
}

const renderState: RenderState = {
  count: 0, px, py, vx: pvx, vy: pvy, radius: pRadius, angle: pAngle, level: pLevel, id: pId,
  contacts: contactVis, showForceChains: true,
  effects: [], popups: [],
  comboCount: 0, comboRatio: 0,
  currentLevel: 0, dropX: GAME_W / 2, canDrop: true, gameOver: false, paused: false, danger: 0,
  time: 0, profile: { compact: false, tier: 0, maxScorePopups: 12, showDropGuide: true },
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
  s.canDrop = canDrop;
  s.gameOver = gameOver;
  s.paused = paused;
  s.danger = danger;
  s.time = now / 1000;
  s.profile = getRenderProfile();
  renderer.draw(s);
}

function update(now: number) {
  updateFpsAdaptation(now);
  if (lastTickTime === 0) lastTickTime = now - TICK_MS;
  let elapsed = now - lastTickTime;
  lastTickTime = now;
  if (elapsed > 250) elapsed = TICK_MS; // tab was hidden: don't fast-forward
  tickAccum += elapsed;
  let ticks = 0;
  while (tickAccum >= TICK_MS - 0.5 && ticks < MAX_TICKS_PER_FRAME) {
    simTick();
    tickAccum -= TICK_MS;
    ticks++;
  }
  if (tickAccum > TICK_MS) tickAccum = 0;
  if (tickAccum < -TICK_MS) tickAccum = 0;
  if (ticks === 0) { requestAnimationFrame(update); return; }

  render(now);

  const interval = getRenderProfile().compact ? 700 : 400;
  if (chartDirty && now - lastChartFrame > interval) {
    refreshChart();
    chartDirty = false;
    lastChartFrame = now;
  }
  requestAnimationFrame(update);
}

// ================================================================
// Init
// ================================================================

function forcedRenderer(): RendererKind | null {
  const q = new URLSearchParams(location.search).get('renderer');
  return q === 'webgpu' || q === 'webgl' || q === 'canvas2d' ? q : null;
}

async function main() {
  applyLayout();
  renderer = await createRenderer(gameCanvas, forcedRenderer());
  resizeRenderer();
  initChart(chartWrap, paramsEl);
  setupAudio();
  world.model = contactModel;
  currentLevel = getRandomLevel();
  nextLevel = getRandomLevel();
  updateNextPreview();
  updateScoreDisplays();
  setHighScoreText();
  setupInput();
  refreshChart();
  requestAnimationFrame(update);
}

main().catch(console.error);

// PWA: Register Service Worker using Workbox
if ('serviceWorker' in navigator && (location.protocol === 'https:' || location.hostname === 'localhost' || location.hostname === '127.0.0.1')) {
  const wb = new Workbox('sw.js');
  wb.register().catch((err) => console.warn('[PWA] Service Worker registration failed:', err));
}
