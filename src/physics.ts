// ================================================================
// DEM physics — SoA Float32Array particle store, allocation-free hot loop.
// Public API (used by game.ts / bench): keep signatures stable.
// ================================================================

import {
  LEVELS, CL, CR, CB, DANGER_Y, GRAVITY, ESTAR_PP, ESTAR_PW, KN_PP, KN_PW,
  MU_PP, MU_PW, MU_ROLL_PP, MU_ROLL_PW,
  SUB_STEPS, MAX_DELTA_RATIO, MAX_VEL, MAX_OMEGA, VEL_DAMP, ANG_DAMP,
  BETA_PP, BETA_PW,
} from './constants';
import { UniformGrid } from './spatial';
import type { ContactModel, ContactVisBuffer } from './types';

export const MAX_PARTICLES = 1024;

// ---- Particle store (SoA) ----
export const px = new Float32Array(MAX_PARTICLES);
export const py = new Float32Array(MAX_PARTICLES);
export const pvx = new Float32Array(MAX_PARTICLES);
export const pvy = new Float32Array(MAX_PARTICLES);
export const pRadius = new Float32Array(MAX_PARTICLES);
export const pMass = new Float32Array(MAX_PARTICLES);
export const pInertia = new Float32Array(MAX_PARTICLES);
export const pAngle = new Float32Array(MAX_PARTICLES);
export const pOmega = new Float32Array(MAX_PARTICLES);
export const pLevel = new Int32Array(MAX_PARTICLES);
/** 1 once the particle has fallen below the dead line (eligible for game over) */
export const pActive = new Int32Array(MAX_PARTICLES);
/** remaining grace substeps after a merge spawn (no game over while > 0) */
export const pGrace = new Int32Array(MAX_PARTICLES);
export const pId = new Int32Array(MAX_PARTICLES);

/** Mutable world scalars. `count` is the number of live particles. */
export const world = {
  count: 0,
  nextId: 0,
  model: 'hooke' as ContactModel,
  /** total substeps simulated since reset */
  steps: 0,
};

/** Particle mass from radius (2D disc, constant areal density). */
export function massForRadius(r: number): number {
  return r * r * 0.008;
}

export function spawnParticle(x: number, y: number, level: number): number {
  if (world.count >= MAX_PARTICLES) return -1;
  const i = world.count++;
  const r = LEVELS[level].radius;
  const m = massForRadius(r);
  px[i] = x; py[i] = y;
  pvx[i] = 0; pvy[i] = 0;
  pRadius[i] = r; pMass[i] = m;
  pInertia[i] = 0.5 * m * r * r;
  pAngle[i] = 0; pOmega[i] = 0;
  pLevel[i] = level;
  pActive[i] = 0; pGrace[i] = 0;
  pId[i] = world.nextId++;
  return i;
}

/** Swap-remove; the particle previously at the last slot now occupies slot i. */
export function removeParticle(i: number) {
  const last = --world.count;
  if (i !== last) {
    px[i] = px[last]; py[i] = py[last];
    pvx[i] = pvx[last]; pvy[i] = pvy[last];
    pRadius[i] = pRadius[last]; pMass[i] = pMass[last];
    pInertia[i] = pInertia[last]; pAngle[i] = pAngle[last];
    pOmega[i] = pOmega[last]; pLevel[i] = pLevel[last];
    pActive[i] = pActive[last]; pGrace[i] = pGrace[last];
    pId[i] = pId[last];
  }
}

export function findIndexById(id: number): number {
  for (let i = 0; i < world.count; i++) if (pId[i] === id) return i;
  return -1;
}

export function resetWorld() {
  world.count = 0;
  world.nextId = 0;
  world.steps = 0;
  contactVis.count = 0;
  mergeCandidates.count = 0;
  contactedPairs.clear();
  scratchPairs.clear();
}

// ---- Outputs ----
const VIS_CAP = MAX_PARTICLES * 8;
export const contactVis: ContactVisBuffer = {
  count: 0,
  x: new Float32Array(VIS_CAP), y: new Float32Array(VIS_CAP),
  x1: new Float32Array(VIS_CAP), y1: new Float32Array(VIS_CAP),
  x2: new Float32Array(VIS_CAP), y2: new Float32Array(VIS_CAP),
  fn: new Float32Array(VIS_CAP), ft: new Float32Array(VIS_CAP),
  wall: new Uint8Array(VIS_CAP),
};

/**
 * Same-level particle pairs (by pId) found touching during the last tick,
 * de-duplicated. game.ts consumes and merges them after stepTick().
 */
export const mergeCandidates = {
  count: 0,
  a: new Int32Array(MAX_PARTICLES * 4),
  b: new Int32Array(MAX_PARTICLES * 4),
};

// ---- Internals ----
const grid = new UniformGrid(96, MAX_PARTICLES);
let contactedPairs = new Set<number>();
let scratchPairs = new Set<number>();

function pairKey(a: number, b: number): number {
  return a < b ? a * 65536 + b : b * 65536 + a;
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function pushVis(cx: number, cy: number, x1: number, y1: number, x2: number, y2: number, fn: number, ft: number, wall: number) {
  const k = contactVis.count;
  if (k >= VIS_CAP) return;
  contactVis.x[k] = cx; contactVis.y[k] = cy;
  contactVis.x1[k] = x1; contactVis.y1[k] = y1;
  contactVis.x2[k] = x2; contactVis.y2[k] = y2;
  contactVis.fn[k] = fn; contactVis.ft[k] = ft;
  contactVis.wall[k] = wall;
  contactVis.count = k + 1;
}

function computeNormalForce(estar: number, kn: number, beta: number, delta: number, rEff: number, mEff: number, vn: number): number {
  let fElastic: number;
  let kEff: number;
  if (world.model === 'hertz') {
    fElastic = (4 / 3) * estar * Math.sqrt(rEff) * delta * Math.sqrt(delta);
    kEff = 2 * estar * Math.sqrt(Math.max(rEff * delta, 0.01));
  } else {
    fElastic = kn * delta;
    kEff = kn;
  }
  const eta = 2 * beta * Math.sqrt(mEff * kEff);
  const f = fElastic - eta * vn;
  return f > 0 ? f : 0;
}

function tangentialDamp(estar: number, kn: number, beta: number, delta: number, rEff: number, mEff: number): number {
  const kT = world.model === 'hertz' ? 2 * estar * Math.sqrt(Math.max(rEff * delta, 0.01)) : kn;
  return 2 * beta * Math.sqrt(mEff * kT);
}

let mergeSeen = new Set<number>();

function physicsStep(dt: number, collectVis: boolean) {
  const n = world.count;
  if (collectVis) contactVis.count = 0;

  for (let i = 0; i < n; i++) pvy[i] += GRAVITY * dt;

  grid.build(px, py, pRadius, n);
  const newPairs = scratchPairs;
  newPairs.clear();
  const pairTotal = grid.collectPairs(px, py, pRadius, n);

  for (let k = 0; k < pairTotal; k++) {
    const i = grid.getPairI(k);
    const j = grid.getPairJ(k);
    const dx = px[j] - px[i];
    const dy = py[j] - py[i];
    const distSq = dx * dx + dy * dy;
    const minDist = pRadius[i] + pRadius[j];
    if (distSq >= minDist * minDist) continue;
    const dist = Math.sqrt(distSq > 1e-8 ? distSq : 1e-8);
    let delta = minDist - dist;
    if (delta <= 0) continue;
    const ri = pRadius[i];
    const rj = pRadius[j];
    const maxDelta = MAX_DELTA_RATIO * (ri < rj ? ri : rj);
    if (delta > maxDelta) delta = maxDelta;
    const nx = dx / dist;
    const ny = dy / dist;
    const tx = -ny;
    const ty = nx;
    const dvx = pvx[j] - pvx[i];
    const dvy = pvy[j] - pvy[i];
    const vn = dvx * nx + dvy * ny;
    const vSlide = (dvx * tx + dvy * ty) - pOmega[i] * ri - pOmega[j] * rj;
    const mi = pMass[i];
    const mj = pMass[j];
    const mEff = (mi * mj) / (mi + mj);
    const rEff = (ri * rj) / (ri + rj);
    const fn = computeNormalForce(ESTAR_PP, KN_PP, BETA_PP, delta, rEff, mEff, vn);
    const ftDamp = tangentialDamp(ESTAR_PP, KN_PP, BETA_PP, delta, rEff, mEff);
    const ftCap = MU_PP * fn;
    const ftRaw = ftDamp * Math.abs(vSlide);
    const ftMag = ftCap < ftRaw ? ftCap : ftRaw;
    const ftSign = vSlide > 0 ? -1 : vSlide < 0 ? 1 : 0;
    const fx = fn * nx + ftSign * ftMag * tx;
    const fy = fn * ny + ftSign * ftMag * ty;
    pvx[j] += (fx / mj) * dt;
    pvy[j] += (fy / mj) * dt;
    pvx[i] -= (fx / mi) * dt;
    pvy[i] -= (fy / mi) * dt;
    const torqueSign = -ftSign;
    pOmega[i] += (torqueSign * ftMag * ri / pInertia[i]) * dt;
    pOmega[j] += (torqueSign * ftMag * rj / pInertia[j]) * dt;
    const omegaRel = pOmega[j] - pOmega[i];
    if (omegaRel > 1e-6 || omegaRel < -1e-6) {
      const tauRoll = MU_ROLL_PP * rEff * fn;
      const rollSign = omegaRel > 0 ? 1 : -1;
      const ii = pInertia[i];
      const ij = pInertia[j];
      const maxImpulse = Math.abs(omegaRel) * 0.5 * (ii * ij) / (ii + ij);
      const rollImpulse = Math.min(tauRoll * dt, maxImpulse);
      pOmega[i] += rollSign * rollImpulse / ii;
      pOmega[j] -= rollSign * rollImpulse / ij;
    }
    const totalM = mi + mj;
    const corr = delta * 0.2;
    px[i] -= nx * corr * (mj / totalM);
    py[i] -= ny * corr * (mj / totalM);
    px[j] += nx * corr * (mi / totalM);
    py[j] += ny * corr * (mi / totalM);

    if (collectVis) {
      pushVis((px[i] * rj + px[j] * ri) / (ri + rj), (py[i] * rj + py[j] * ri) / (ri + rj),
        px[i], py[i], px[j], py[j], fn, ftMag, 0);
    }

    const key = pairKey(pId[i], pId[j]);
    newPairs.add(key);
    if (pLevel[i] === pLevel[j] && !mergeSeen.has(key) && mergeCandidates.count < mergeCandidates.a.length) {
      mergeSeen.add(key);
      mergeCandidates.a[mergeCandidates.count] = pId[i];
      mergeCandidates.b[mergeCandidates.count] = pId[j];
      mergeCandidates.count++;
    }
  }

  // Wall contacts (bottom, left, right)
  for (let i = 0; i < n; i++) {
    const r = pRadius[i];
    const m = pMass[i];
    const oBot = py[i] + r - CB;
    if (oBot > 0) {
      const d = Math.min(oBot, MAX_DELTA_RATIO * r);
      const fn = computeNormalForce(ESTAR_PW, KN_PW, BETA_PW, d, r, m, -pvy[i]);
      pvy[i] -= (fn / m) * dt;
      const vSlide = pvx[i] - pOmega[i] * r;
      const ft = Math.min(MU_PW * fn, tangentialDamp(ESTAR_PW, KN_PW, BETA_PW, d, r, m) * Math.abs(vSlide));
      const ftDir = vSlide > 0 ? 1 : vSlide < 0 ? -1 : 0;
      pvx[i] -= ftDir * (ft / m) * dt;
      pOmega[i] += ftDir * (ft * r / pInertia[i]) * dt;
      const tauR = MU_ROLL_PW * r * fn;
      const imp = Math.min(tauR * dt, Math.abs(pOmega[i]) * pInertia[i] * 0.5);
      if (Math.abs(pOmega[i]) > 1e-6) pOmega[i] -= Math.sign(pOmega[i]) * imp / pInertia[i];
      if (py[i] > CB - r) py[i] = CB - r;
      if (collectVis && fn > 1) pushVis(px[i], CB, px[i], py[i], px[i], CB, fn, ft, 1);
    }
    const oL = CL - (px[i] - r);
    if (oL > 0) {
      const d = Math.min(oL, MAX_DELTA_RATIO * r);
      const fn = computeNormalForce(ESTAR_PW, KN_PW, BETA_PW, d, r, m, pvx[i]);
      pvx[i] += (fn / m) * dt;
      const vSlide = pvy[i] - pOmega[i] * r;
      const ft = Math.min(MU_PW * fn, tangentialDamp(ESTAR_PW, KN_PW, BETA_PW, d, r, m) * Math.abs(vSlide));
      const ftDir = vSlide > 0 ? 1 : vSlide < 0 ? -1 : 0;
      pvy[i] -= ftDir * (ft / m) * dt;
      pOmega[i] += ftDir * (ft * r / pInertia[i]) * dt;
      const tauR = MU_ROLL_PW * r * fn;
      const imp = Math.min(tauR * dt, Math.abs(pOmega[i]) * pInertia[i] * 0.5);
      if (Math.abs(pOmega[i]) > 1e-6) pOmega[i] -= Math.sign(pOmega[i]) * imp / pInertia[i];
      if (px[i] < CL + r) px[i] = CL + r;
      if (collectVis && fn > 1) pushVis(CL, py[i], px[i], py[i], CL, py[i], fn, ft, 1);
    }
    const oR = (px[i] + r) - CR;
    if (oR > 0) {
      const d = Math.min(oR, MAX_DELTA_RATIO * r);
      const fn = computeNormalForce(ESTAR_PW, KN_PW, BETA_PW, d, r, m, -pvx[i]);
      pvx[i] -= (fn / m) * dt;
      const vSlide = pvy[i] + pOmega[i] * r;
      const ft = Math.min(MU_PW * fn, tangentialDamp(ESTAR_PW, KN_PW, BETA_PW, d, r, m) * Math.abs(vSlide));
      const ftDir = vSlide > 0 ? 1 : vSlide < 0 ? -1 : 0;
      pvy[i] -= ftDir * (ft / m) * dt;
      pOmega[i] -= ftDir * (ft * r / pInertia[i]) * dt;
      const tauR = MU_ROLL_PW * r * fn;
      const imp = Math.min(tauR * dt, Math.abs(pOmega[i]) * pInertia[i] * 0.5);
      if (Math.abs(pOmega[i]) > 1e-6) pOmega[i] -= Math.sign(pOmega[i]) * imp / pInertia[i];
      if (px[i] > CR - r) px[i] = CR - r;
      if (collectVis && fn > 1) pushVis(CR, py[i], px[i], py[i], CR, py[i], fn, ft, 1);
    }
  }

  for (let i = 0; i < n; i++) {
    pvx[i] *= VEL_DAMP;
    pvy[i] *= VEL_DAMP;
    pOmega[i] *= ANG_DAMP;
    pvx[i] = clamp(pvx[i], -MAX_VEL, MAX_VEL);
    pvy[i] = clamp(pvy[i], -MAX_VEL, MAX_VEL);
    pOmega[i] = clamp(pOmega[i], -MAX_OMEGA, MAX_OMEGA);
    px[i] += pvx[i] * dt;
    py[i] += pvy[i] * dt;
    pAngle[i] += pOmega[i] * dt;
    if (pActive[i] === 0 && py[i] > DANGER_Y) pActive[i] = 1;
  }

  // Iterative position correction (fixed count: device independent)
  for (let iter = 0; iter < 2; iter++) {
    const pc = grid.collectPairs(px, py, pRadius, n);
    for (let k = 0; k < pc; k++) {
      const i = grid.getPairI(k);
      const j = grid.getPairJ(k);
      const dx = px[j] - px[i];
      const dy = py[j] - py[i];
      const distSq = dx * dx + dy * dy;
      const minDist = pRadius[i] + pRadius[j];
      if (distSq >= minDist * minDist) continue;
      const dist = Math.sqrt(distSq > 1e-8 ? distSq : 1e-8);
      const overlap = minDist - dist;
      if (overlap <= 0) continue;
      const nx = dx / dist;
      const ny = dy / dist;
      const totalM = pMass[i] + pMass[j];
      const corr = overlap * 0.3;
      px[i] -= nx * corr * (pMass[j] / totalM);
      py[i] -= ny * corr * (pMass[j] / totalM);
      px[j] += nx * corr * (pMass[i] / totalM);
      py[j] += ny * corr * (pMass[i] / totalM);
    }
    for (let i = 0; i < n; i++) {
      const r = pRadius[i];
      if (py[i] + r > CB) py[i] = CB - r;
      if (px[i] - r < CL) px[i] = CL + r;
      if (px[i] + r > CR) px[i] = CR - r;
    }
  }

  scratchPairs = contactedPairs;
  contactedPairs = newPairs;
  world.steps++;
}

/**
 * Advance the world by one logical tick (1/60 s) using a FIXED number of
 * substeps. Physics is independent of device / frame rate / render quality.
 * mergeCandidates is reset at the start of every tick.
 * @param collectVis fill contactVis on the final substep (for force-chain rendering)
 */
export function stepTick(collectVis: boolean) {
  mergeCandidates.count = 0;
  mergeSeen.clear();
  const dt = (1 / 60) / SUB_STEPS;
  for (let s = 0; s < SUB_STEPS; s++) {
    physicsStep(dt, collectVis && s === SUB_STEPS - 1);
  }
  if (!collectVis) contactVis.count = 0;
}

/** Call after spawning/removing particles outside stepTick (merges, drops). */
export function notifyTopologyChanged() {
  grid.build(px, py, pRadius, world.count);
}

/** True if particle `index` overlaps any other particle (with extra margin). */
export function overlapsAnyParticle(index: number, extra = 0): boolean {
  const n = world.count;
  grid.build(px, py, pRadius, n);
  const nc = grid.collectNearby(px, py, pRadius, n, index, extra);
  const r = pRadius[index];
  for (let k = 0; k < nc; k++) {
    const j = grid.getNearby(k);
    const dx = px[j] - px[index];
    const dy = py[j] - py[index];
    const minDist = r + pRadius[j] + extra;
    if (dx * dx + dy * dy < minDist * minDist) return true;
  }
  return false;
}
