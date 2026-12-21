// ================================================================
// DEM physics — soft-sphere discrete element method (2D discs).
//
//  * SoA Float32Array particle store (shared with game logic / renderers).
//  * Fixed PHYS_SUBSTEPS substeps per 1/60 s tick: identical behaviour on
//    every device, frame rate and render quality. Same input sequence =>
//    bitwise identical state (no Math.random, no clock, only + - * / sqrt
//    in the solver, which are correctly rounded IEEE-754 everywhere).
//  * Jacobi force accumulation: every contact force/torque of a substep is
//    summed into accumulators first, then all particles are integrated with
//    semi-implicit (symplectic) Euler. Results do not depend on the order
//    in which contacts are visited beyond float summation order.
//  * Contact model (world.model):
//      normal     Hooke  F = k_n d - eta_n v_n,   k_n = KN_PER_R * R_eff
//                 Hertz  F = 4/3 E* sqrt(R) d^1.5 - eta_n v_n  (Hertz-Mindlin damping)
//      tangential incremental spring with history (Cundall-Strack / Mindlin),
//                 per contact keyed by the pair of particle ids, Coulomb cap
//                 |F_t| <= mu F_n with spring rescaling on slip (static ->
//                 kinetic transition), plus tangential dashpot.
//      rolling    elastic-plastic spring-dashpot on the relative rotation
//                 (w_B - w_A), |M| <= mu_r R_eff F_n with rescaling: static
//                 rolling resistance, so settled piles do not creep.
//    Walls (bottom/left/right) use the same model with w_wall = 0 and their
//    own per-particle tangential history.
//  * Broad phase: Verlet neighbour list built by sort-and-sweep with a
//    per-particle velocity-dependent skin; reused across substeps and ticks
//    until any particle moved farther than its skin or the particle set
//    changed (exact: no contact can be missed).
//  * Allocation-free hot loop (typed arrays only).
// Public API (used by game.ts / renderers / bench): keep signatures stable.
// ================================================================

import { LEVELS, CL, CR, CB, DANGER_Y, GAME_W, DROP_Y } from './constants';
import {
  PHYS_SUBSTEPS, DT, GRAVITY,
  KN_PER_R_PP, KN_PER_R_PW, ESTAR_PP, ESTAR_PW, KT_RATIO, SQRT_KT_RATIO,
  BETA_PP, BETA_PW, HM_DAMP, MU_PP, MU_PW, MU_ROLL_PP, MU_ROLL_PW, KR_FACTOR, BETA_ROLL,
  LIN_DAMP_STEP, ANG_DAMP_STEP, MAX_VEL, MAX_OMEGA, V_SEP_CAP, DEEP_RATIO, DEEP_CORR_FRAC, DEEP_MAX_STEP, DEEP_V_SEP, DEEP_HARDEN,
  SKIN_MIN, SKIN_MAX, SKIN_LOOKAHEAD, VIS_WALL_MIN_FN, GROW_RATE, GROW_EASE, GROW_MIN_FRAC, GROW_BLOCK, GROW_CREEP,
} from './dem-params';
import { SweepAndPrune } from './spatial';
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
  /** total DEM substeps simulated since reset (PHYS_SUBSTEPS per tick) */
  steps: 0,
};

/** Diagnostics (read by the bench; cheap counters, never affect the result). */
export const physStats = {
  /** neighbour-list rebuilds since reset */
  rebuilds: 0,
  /** pairs in the current neighbour list */
  listPairs: 0,
  /** touching particle-particle contacts in the last substep */
  contacts: 0,
  /** deep-overlap safety-net activations since reset */
  deepCorrections: 0,
  /** non-finite state recoveries since reset */
  nanRecoveries: 0,
};

// ---- Internal per-particle state ----
const invMass = new Float64Array(MAX_PARTICLES);
const invInertia = new Float64Array(MAX_PARTICLES);
/** wall tangential spring history: [bottom, left, right] per particle */
const wallXi = new Float64Array(MAX_PARTICLES * 3);
/** wall rolling spring history (relative rotation), same layout */
const wallTh = new Float64Array(MAX_PARTICLES * 3);
const skin = new Float64Array(MAX_PARTICLES);
/** final radius of the particle's level (pRadius grows towards it after an overlapping spawn) */
const rTarget = new Float32Array(MAX_PARTICLES);
/** set during the contact pass when a growing particle is already pressing hard */
const growBlocked = new Uint8Array(MAX_PARTICLES);
/** bit mask of walls (1 bottom, 2 left, 4 right) penetrated beyond DEEP_RATIO this substep */
const deepWall = new Uint8Array(MAX_PARTICLES);
const buildX = new Float64Array(MAX_PARTICLES);
const buildY = new Float64Array(MAX_PARTICLES);
const accFx = new Float64Array(MAX_PARTICLES);
const accFy = new Float64Array(MAX_PARTICLES);
const accT = new Float64Array(MAX_PARTICLES);
const corrX = new Float64Array(MAX_PARTICLES);
const corrY = new Float64Array(MAX_PARTICLES);

const INV_DT = 1 / DT;

let topologyDirty = true;
let listStale = true;
let anyCorrection = false;
let tickStamp = 0;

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
  pMass[i] = m;
  pInertia[i] = 0.5 * m * r * r;
  rTarget[i] = r;
  // Overlap-free insertion: a particle spawned inside its neighbours (merge
  // product at the parents' midpoint) starts with the largest radius that
  // fits and grows to its level radius at GROW_RATE. Neighbours are pushed
  // aside at ~GROW_RATE instead of being blasted by a deeply compressed
  // spring. A normal drop fits, so it starts at full size.
  let r0 = r;
  for (let j = 0; j < i; j++) {
    const dx = px[j] - x, dy = py[j] - y;
    const md = r0 + pRadius[j];
    const d2 = dx * dx + dy * dy;
    if (d2 < md * md) r0 = Math.sqrt(d2) - pRadius[j];
  }
  if (x - CL < r0) r0 = x - CL;
  if (CR - x < r0) r0 = CR - x;
  if (CB - y < r0) r0 = CB - y;
  if (!(r0 >= GROW_MIN_FRAC * r)) r0 = GROW_MIN_FRAC * r;
  pRadius[i] = r0;
  pAngle[i] = 0; pOmega[i] = 0;
  pLevel[i] = level;
  pActive[i] = 0; pGrace[i] = 0;
  pId[i] = world.nextId++;
  invMass[i] = 1 / pMass[i];
  invInertia[i] = 1 / pInertia[i];
  wallXi[i * 3] = 0; wallXi[i * 3 + 1] = 0; wallXi[i * 3 + 2] = 0;
  wallTh[i * 3] = 0; wallTh[i * 3 + 1] = 0; wallTh[i * 3 + 2] = 0;
  corrX[i] = 0; corrY[i] = 0;
  topologyDirty = true;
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
    invMass[i] = invMass[last]; invInertia[i] = invInertia[last];
    rTarget[i] = rTarget[last];
    wallXi[i * 3] = wallXi[last * 3];
    wallXi[i * 3 + 1] = wallXi[last * 3 + 1];
    wallXi[i * 3 + 2] = wallXi[last * 3 + 2];
    wallTh[i * 3] = wallTh[last * 3];
    wallTh[i * 3 + 1] = wallTh[last * 3 + 1];
    wallTh[i * 3 + 2] = wallTh[last * 3 + 2];
    corrX[i] = 0; corrY[i] = 0;
  }
  topologyDirty = true;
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
  nlCount = 0;
  sap.reset();
  topologyDirty = true;
  listStale = true;
  anyCorrection = false;
  tickStamp = 0;
  physStats.rebuilds = 0;
  physStats.listPairs = 0;
  physStats.contacts = 0;
  physStats.deepCorrections = 0;
  physStats.nanRecoveries = 0;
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
 * Same-level particle pairs (by pId) found touching (overlap > 0) during
 * the last tick, de-duplicated. game.ts consumes and merges them after
 * stepTick(). Reset at the start of every stepTick().
 */
export const mergeCandidates = {
  count: 0,
  a: new Int32Array(MAX_PARTICLES * 4),
  b: new Int32Array(MAX_PARTICLES * 4),
};

function pushVis(cx: number, cy: number, x1: number, y1: number, x2: number, y2: number, fn: number, ft: number, wall: number) {
  const k = contactVis.count;
  if (k >= VIS_CAP) return;
  contactVis.x[k] = cx; contactVis.y[k] = cy;
  contactVis.x1[k] = x1; contactVis.y1[k] = y1;
  contactVis.x2[k] = x2; contactVis.y2[k] = y2;
  contactVis.fn[k] = fn; contactVis.ft[k] = ft < 0 ? -ft : ft;
  contactVis.wall[k] = wall;
  contactVis.count = k + 1;
}

function addMergeCandidate(idA: number, idB: number) {
  const a = idA < idB ? idA : idB;
  const b = idA < idB ? idB : idA;
  const mc = mergeCandidates;
  for (let q = 0; q < mc.count; q++) {
    if (mc.a[q] === a && mc.b[q] === b) return;
  }
  if (mc.count >= mc.a.length) return;
  mc.a[mc.count] = a;
  mc.b[mc.count] = b;
  mc.count++;
}

// ================================================================
// Neighbour list (persistent; carries the tangential contact history)
// ================================================================

const sap = new SweepAndPrune(MAX_PARTICLES);

let nlCap = 0;
let nlCount = 0;
let nlI = new Int32Array(0);
let nlJ = new Int32Array(0);
let nlIdA = new Int32Array(0);
let nlIdB = new Int32Array(0);
/** tangential spring displacement along the current tangent (history) */
let nlXi = new Float64Array(0);
let nlMEff = new Float64Array(0);
let nlRMin = new Float64Array(0);
let nlWA = new Float64Array(0);       // position-correction share of A (m_B / (m_A + m_B))
let nlKn = new Float64Array(0);       // Hooke stiffness
let nlEtaN = new Float64Array(0);     // Hooke normal damping
let nlHzF = new Float64Array(0);      // Hertz: 4/3 E* sqrt(R)
let nlHzS = new Float64Array(0);      // Hertz: 2 E* sqrt(R)  (stiffness / sqrt(d))
let nlHzEta = new Float64Array(0);    // Hertz: eta_n / d^(1/4)
/** rolling spring relative rotation (history), sign canonical to (i, j) order */
let nlTh = new Float64Array(0);
/** +1 if pId[i] < pId[j] else -1 (canonical orientation for theta transfer) */
let nlSgn = new Int8Array(0);
let nlRoll = new Float64Array(0);     // mu_r * R_eff
let nlKr = new Float64Array(0);       // KR_FACTOR * R_eff^2  (k_r = nlKr * k_t)
let nlEtaR = new Float64Array(0);     // Hooke rolling damping
let nlEtaRHz = new Float64Array(0);   // Hertz rolling damping / d^(1/4)
let nlSame = new Uint8Array(0);
let nlMerge = new Int32Array(0);

function ensureListCapacity(n: number) {
  if (n <= nlCap) return;
  let cap = nlCap > 0 ? nlCap : 1024;
  while (cap < n) cap *= 2;
  nlI = new Int32Array(cap); nlJ = new Int32Array(cap);
  nlIdA = new Int32Array(cap); nlIdB = new Int32Array(cap);
  nlXi = new Float64Array(cap); nlMEff = new Float64Array(cap);
  nlRMin = new Float64Array(cap); nlWA = new Float64Array(cap);
  nlKn = new Float64Array(cap); nlEtaN = new Float64Array(cap);
  nlHzF = new Float64Array(cap); nlHzS = new Float64Array(cap); nlHzEta = new Float64Array(cap);
  nlRoll = new Float64Array(cap); nlKr = new Float64Array(cap);
  nlEtaR = new Float64Array(cap); nlEtaRHz = new Float64Array(cap);
  nlTh = new Float64Array(cap); nlSgn = new Int8Array(cap);
  nlSame = new Uint8Array(cap); nlMerge = new Int32Array(cap);
  // (old history was already stashed in the hash table by rebuildList)
  nlCap = cap;
}

// ---- History hash table: (idA, idB) -> xi. Open addressing, linear probing.
let tabCap = 1 << 13;
let tabMask = tabCap - 1;
let tabA = new Int32Array(tabCap).fill(-1);
let tabB = new Int32Array(tabCap);
let tabXi = new Float64Array(tabCap);
let tabTh = new Float64Array(tabCap);
let tabHit = -1;
let tabUsed = new Int32Array(tabCap);
let tabUsedCount = 0;

function tabHash(a: number, b: number): number {
  return ((Math.imul(a, 0x9E3779B1) ^ Math.imul(b + 0x7F4A7C15, 0x85EBCA77)) >>> 7) & tabMask;
}

function tabEnsure(n: number) {
  if (n * 2 <= tabCap) return;
  let cap = tabCap;
  while (cap < n * 2) cap *= 2;
  tabCap = cap; tabMask = cap - 1;
  tabA = new Int32Array(cap).fill(-1);
  tabB = new Int32Array(cap);
  tabXi = new Float64Array(cap);
  tabTh = new Float64Array(cap);
  tabUsed = new Int32Array(cap);
  tabUsedCount = 0;
}

function tabInsert(a: number, b: number, xi: number, th: number) {
  let h = tabHash(a, b);
  while (tabA[h] !== -1) {
    if (tabA[h] === a && tabB[h] === b) { tabXi[h] = xi; tabTh[h] = th; return; }
    h = (h + 1) & tabMask;
  }
  tabA[h] = a; tabB[h] = b; tabXi[h] = xi; tabTh[h] = th;
  tabUsed[tabUsedCount++] = h;
}

/** Sets tabHit to the slot of (a, b) or -1. */
function tabLookup(a: number, b: number) {
  let h = tabHash(a, b);
  while (tabA[h] !== -1) {
    if (tabA[h] === a && tabB[h] === b) { tabHit = h; return; }
    h = (h + 1) & tabMask;
  }
  tabHit = -1;
}

function tabClear() {
  for (let q = 0; q < tabUsedCount; q++) tabA[tabUsed[q]] = -1;
  tabUsedCount = 0;
}

function rebuildList() {
  const n = world.count;

  // 1. Stash live tangential history by id pair (orientation invariant:
  //    swapping A/B flips both n and t, so the scalar xi is unchanged;
  //    the rolling rotation theta flips sign, so it is stored canonically).
  let live = 0;
  for (let k = 0; k < nlCount; k++) if (nlXi[k] !== 0 || nlTh[k] !== 0) live++;
  tabEnsure(live);
  if (live > 0) {
    for (let k = 0; k < nlCount; k++) {
      if (nlXi[k] !== 0 || nlTh[k] !== 0) tabInsert(nlIdA[k], nlIdB[k], nlXi[k], nlTh[k] * nlSgn[k]);
    }
  }

  // 2. Skins from current speed.
  for (let i = 0; i < n; i++) {
    const vx = pvx[i], vy = pvy[i];
    let s = SKIN_MIN + Math.sqrt(vx * vx + vy * vy) * SKIN_LOOKAHEAD;
    if (!(s <= SKIN_MAX)) s = SKIN_MAX; // also catches NaN
    skin[i] = s;
    buildX[i] = px[i];
    buildY[i] = py[i];
  }

  // 3. Broad phase.
  // (target radius: the list stays valid while a spawned particle grows)
  const pc = sap.build(px, py, rTarget, skin, n);
  ensureListCapacity(pc);
  const sI = sap.pairI, sJ = sap.pairJ;

  // 4. Per-pair invariants + history transfer.
  for (let k = 0; k < pc; k++) {
    const i = sI[k], j = sJ[k];
    const ri = rTarget[i], rj = rTarget[j];
    const mi = pMass[i], mj = pMass[j];
    const rEff = (ri * rj) / (ri + rj);
    const mEff = (mi * mj) / (mi + mj);
    const iEff = (pInertia[i] * pInertia[j]) / (pInertia[i] + pInertia[j]);
    const sqR = Math.sqrt(rEff);
    let a = pId[i], b = pId[j];
    let sgn = 1;
    if (a > b) { const t = a; a = b; b = t; sgn = -1; }
    nlI[k] = i; nlJ[k] = j;
    nlIdA[k] = a; nlIdB[k] = b;
    nlMEff[k] = mEff;
    nlRMin[k] = ri < rj ? ri : rj;
    nlWA[k] = mj / (mi + mj);
    const kn = KN_PER_R_PP * rEff;
    nlKn[k] = kn;
    nlEtaN[k] = 2 * BETA_PP * Math.sqrt(mEff * kn);
    nlHzF[k] = (4 / 3) * ESTAR_PP * sqR;
    nlHzS[k] = 2 * ESTAR_PP * sqR;
    nlHzEta[k] = HM_DAMP * BETA_PP * Math.sqrt(mEff * 2 * ESTAR_PP * sqR);
    nlRoll[k] = MU_ROLL_PP * rEff;
    const kr0 = KR_FACTOR * rEff * rEff;
    nlKr[k] = kr0;
    nlEtaR[k] = 2 * BETA_ROLL * Math.sqrt(iEff * kr0 * KT_RATIO * kn);
    nlEtaRHz[k] = 2 * BETA_ROLL * Math.sqrt(iEff * kr0 * KT_RATIO * 2 * ESTAR_PP * sqR);
    nlSame[k] = pLevel[i] === pLevel[j] ? 1 : 0;
    nlMerge[k] = 0;
    nlSgn[k] = sgn;
    nlXi[k] = 0; nlTh[k] = 0;
    if (live > 0) {
      tabLookup(a, b);
      if (tabHit >= 0) { nlXi[k] = tabXi[tabHit]; nlTh[k] = tabTh[tabHit] * sgn; }
    }
  }
  nlCount = pc;
  if (live > 0) tabClear();

  topologyDirty = false;
  listStale = false;
  physStats.rebuilds++;
  physStats.listPairs = pc;
}

// ================================================================
// Wall contact (particle = A, wall = B with v = 0, w = 0, R = inf)
// nx, ny: unit normal from the particle centre into the wall.
// ================================================================

function wallContact(
  i: number, w: number, delta: number, nx: number, ny: number,
  hertz: boolean, collectVis: boolean, cx: number, cy: number,
) {
  const r = pRadius[i];
  const m = pMass[i];
  const tx = -ny, ty = nx;
  const vx = pvx[i], vy = pvy[i], om = pOmega[i];
  const vn = -(vx * nx + vy * ny);                // > 0: separating
  const vt = -(vx * tx + vy * ty) - om * r;

  if (r < rTarget[i] && delta > GROW_BLOCK * r) growBlocked[i] = 1;

  // Safety net for pathological penetration (beyond DEEP_RATIO * r): the
  // spring hardens (quadratic extra term) so heavy impacts are stopped, the
  // separation speed is capped low (dissipative) and the excess is projected
  // out (position only, no kick; the wall is immovable: all of it at once).
  const dMax = DEEP_RATIO * r;
  let vSepCap = V_SEP_CAP;
  if (delta > dMax) {
    vSepCap = DEEP_V_SEP;
    const excess = delta - dMax;
    corrX[i] -= nx * excess;
    corrY[i] -= ny * excess;
    deepWall[i] |= 1 << w;
    anyCorrection = true;
    physStats.deepCorrections++;
  }

  let kn: number, fel: number, etaN: number;
  if (hertz) {
    const sd = Math.sqrt(delta);
    const sqR = Math.sqrt(r);
    kn = 2 * ESTAR_PW * sqR * sd;
    fel = (4 / 3) * ESTAR_PW * sqR * delta * sd;
    etaN = HM_DAMP * BETA_PW * Math.sqrt(m * kn);
  } else {
    kn = KN_PER_R_PW * r;
    fel = kn * delta;
    etaN = 2 * BETA_PW * Math.sqrt(m * kn);
  }
  if (delta > dMax) { // hardening (see dem-params DEEP_HARDEN), damping keeps beta
    const e = delta - dMax;
    fel += DEEP_HARDEN * kn * e * e / dMax;
    etaN *= Math.sqrt(1 + 2 * DEEP_HARDEN * e / dMax);
  }
  let fn = fel - etaN * vn;
  if (fn < 0) fn = 0;
  if (vn > -vSepCap) { // separation cap (not during a genuine fast impact)
    const cap = (vSepCap - vn) * m * INV_DT;
    if (fn > cap) fn = cap > 0 ? cap : 0;
  }

  // Tangential spring with history (scalar along the fixed wall tangent).
  const kt = KT_RATIO * kn;
  const etaT = SQRT_KT_RATIO * etaN;
  const hk = i * 3 + w;
  let xi = wallXi[hk] + vt * DT;
  let ft = -kt * xi - etaT * vt;
  const ftMax = MU_PW * fn;
  if (ft > ftMax || ft < -ftMax) {
    ft = ft > 0 ? ftMax : -ftMax;
    xi = kt > 1e-9 ? -(ft + etaT * vt) / kt : 0;
  }
  if (!(xi - xi === 0)) { xi = 0; ft = 0; }
  wallXi[hk] = xi;

  // Force on the particle = -(fn n + ft t); torque = -r ft.
  accFx[i] -= fn * nx + ft * tx;
  accFy[i] -= fn * ny + ft * ty;
  let tq = -r * ft;

  // Rolling resistance (EPSD) on the relative spin w_wall - w = -w.
  // M is the moment on the wall; the particle receives -M.
  {
    const kr = KR_FACTOR * r * r * kt;
    const wr = -om;
    let th = wallTh[hk] + wr * DT;
    const etaR = 2 * BETA_ROLL * Math.sqrt(pInertia[i] * kr);
    let M = -kr * th - etaR * wr;
    const mMax = MU_ROLL_PW * r * fn;
    if (M > mMax || M < -mMax) {
      M = M > 0 ? mMax : -mMax;
      th = kr > 1e-9 ? -(M + etaR * wr) / kr : 0;
    }
    if (!(th - th === 0)) { th = 0; M = 0; }
    wallTh[hk] = th;
    tq -= M;
  }
  accT[i] += tq;

  if (collectVis && fn > VIS_WALL_MIN_FN) pushVis(cx, cy, px[i], py[i], cx, cy, fn, ft, 1);
}

// ================================================================
// One DEM substep
// ================================================================

const TWO_PI = 6.283185307179586;
const MAX_VEL_SQ = MAX_VEL * MAX_VEL;

function substep(collectVis: boolean) {
  const n = world.count;
  if (topologyDirty || listStale) rebuildList();
  if (collectVis) contactVis.count = 0;
  const hertz = world.model === 'hertz';

  for (let i = 0; i < n; i++) { accFx[i] = 0; accFy[i] = 0; accT[i] = 0; }

  // ---- Particle-particle contacts ----
  // (module-level list arrays are reassigned on growth: hoist them into
  //  locals so the JIT sees loop-invariant typed arrays)
  const lI = nlI, lJ = nlJ, lXi = nlXi, lTh = nlTh, lMEff = nlMEff, lRMin = nlRMin, lWA = nlWA;
  const lKn = nlKn, lEtaN = nlEtaN, lHzF = nlHzF, lHzS = nlHzS, lHzEta = nlHzEta;
  const lRoll = nlRoll, lKr = nlKr, lEtaR = nlEtaR, lEtaRHz = nlEtaRHz, lSame = nlSame, lMerge = nlMerge;
  const X = px, Y = py, VX = pvx, VY = pvy, W = pOmega, R = pRadius, RT = rTarget;
  const FX = accFx, FY = accFy, TQ = accT, CX = corrX, CY = corrY;
  const stamp = tickStamp;
  let contacts = 0;
  const nc = nlCount;
  for (let k = 0; k < nc; k++) {
    const i = lI[k], j = lJ[k];
    const dx = X[j] - X[i];
    const dy = Y[j] - Y[i];
    const ri = R[i], rj = R[j];
    const rs = ri + rj;
    const d2 = dx * dx + dy * dy;
    if (!(d2 < rs * rs)) { // (also catches a NaN position: no contact)
      lXi[k] = 0; lTh[k] = 0; // contact (if any) broke: history is erased
      continue;
    }
    contacts++;
    let d = Math.sqrt(d2);
    let nx: number, ny: number;
    if (d > 1e-9) { const inv = 1 / d; nx = dx * inv; ny = dy * inv; }
    else { nx = 0; ny = 1; d = 0; }
    let delta = rs - d;
    // A growing (just spawned) particle waits while its contacts are
    // compressed: growth is quasi-static, it never loads springs hard.
    if (ri < RT[i] || rj < RT[j]) {
      if (delta > GROW_BLOCK * (ri < rj ? ri : rj)) { growBlocked[i] = 1; growBlocked[j] = 1; }
    }
    // Pathological overlap safety net (beyond DEEP_RATIO * r_min): the
    // spring hardens (quadratic extra term) so a falling stone cannot crush
    // through a grain, separation speed is capped low (dissipative), and the
    // excess is projected out gently (positions only, mass weighted,
    // <= DEEP_MAX_STEP per substep, no velocity kick).
    const dMax = DEEP_RATIO * lRMin[k];
    let vSepCap = V_SEP_CAP;
    if (delta > dMax) {
      vSepCap = DEEP_V_SEP;
      let c = (delta - dMax) * DEEP_CORR_FRAC;
      if (c > DEEP_MAX_STEP) c = DEEP_MAX_STEP;
      const wa = lWA[k];
      CX[i] -= nx * c * wa; CY[i] -= ny * c * wa;
      CX[j] += nx * c * (1 - wa); CY[j] += ny * c * (1 - wa);
      anyCorrection = true;
      physStats.deepCorrections++;
    }
    const tx = -ny, ty = nx;
    const dvx = VX[j] - VX[i];
    const dvy = VY[j] - VY[i];
    const vn = dvx * nx + dvy * ny;
    const wi = W[i], wj = W[j];
    const vt = dvx * tx + dvy * ty - (wi * ri + wj * rj);
    const mEff = lMEff[k];

    let kn: number, fel: number, etaN: number;
    let sq4 = 1;
    if (hertz) {
      const sd = Math.sqrt(delta);
      sq4 = Math.sqrt(sd);
      kn = lHzS[k] * sd;
      fel = lHzF[k] * delta * sd;
      etaN = lHzEta[k] * sq4;
    } else {
      kn = lKn[k];
      fel = kn * delta;
      etaN = lEtaN[k];
    }
    if (delta > dMax) { // hardening (see dem-params DEEP_HARDEN), damping keeps beta
      const e = delta - dMax;
      fel += DEEP_HARDEN * kn * e * e / dMax;
      etaN *= Math.sqrt(1 + 2 * DEEP_HARDEN * e / dMax);
    }
    let fn = fel - etaN * vn;
    if (fn < 0) fn = 0;
    // Separation-speed cap: the spring may not push the pair apart faster
    // than vSepCap within one substep (stored-overlap energy, e.g. merge
    // spawns). Not applied while closing faster than vSepCap: that is a
    // genuine impact whose kinetic energy the full spring must absorb.
    if (vn > -vSepCap) {
      const cap = (vSepCap - vn) * mEff * INV_DT;
      if (fn > cap) fn = cap > 0 ? cap : 0;
    }

    // Incremental tangential spring (Cundall-Strack). In 2D the tangent
    // plane is a line, so storing xi as a scalar along the *current*
    // tangent is exactly "rotate the spring with the contact frame".
    const kt = KT_RATIO * kn;
    const etaT = SQRT_KT_RATIO * etaN;
    let xi = lXi[k] + vt * DT;
    let ft = -kt * xi - etaT * vt;
    const ftMax = MU_PP * fn;
    if (ft > ftMax || ft < -ftMax) {
      // Sliding: force sits on the Coulomb cap, spring rescaled so that
      // it reproduces exactly that force (Luding / LAMMPS gran history).
      ft = ft > 0 ? ftMax : -ftMax;
      xi = kt > 1e-9 ? -(ft + etaT * vt) / kt : 0;
    }
    if (!(xi - xi === 0)) { xi = 0; ft = 0; }
    lXi[k] = xi;

    // Force on B = fn n + ft t (A gets the opposite); torque = -r ft on both.
    const fx = fn * nx + ft * tx;
    const fy = fn * ny + ft * ty;
    FX[j] += fx; FY[j] += fy;
    FX[i] -= fx; FY[i] -= fy;
    let tqi = -ri * ft;
    let tqj = -rj * ft;

    // Rolling resistance (EPSD spring + dashpot, plastic cap) on the
    // relative spin w_B - w_A. M acts on B, -M on A.
    {
      const wr = wj - wi;
      const kr = lKr[k] * kt;
      const etaR = hertz ? lEtaRHz[k] * sq4 : lEtaR[k];
      let th = lTh[k] + wr * DT;
      let M = -kr * th - etaR * wr;
      const mMax = lRoll[k] * fn;
      if (M > mMax || M < -mMax) {
        M = M > 0 ? mMax : -mMax;
        th = kr > 1e-9 ? -(M + etaR * wr) / kr : 0;
      }
      if (!(th - th === 0)) { th = 0; M = 0; }
      lTh[k] = th;
      tqj += M;
      tqi -= M;
    }
    TQ[i] += tqi;
    TQ[j] += tqj;

    if (lSame[k] === 1 && lMerge[k] !== stamp) {
      lMerge[k] = stamp;
      addMergeCandidate(nlIdA[k], nlIdB[k]);
    }

    if (collectVis) {
      const s = ri - 0.5 * delta;
      pushVis(X[i] + nx * s, Y[i] + ny * s, X[i], Y[i], X[j], Y[j], fn, ft, 0);
    }
  }
  physStats.contacts = contacts;

  // ---- Wall contacts (bottom, left, right) ----
  for (let i = 0; i < n; i++) {
    const r = pRadius[i];
    const x = px[i], y = py[i];
    const oB = y + r - CB;
    if (oB > 0) wallContact(i, 0, oB, 0, 1, hertz, collectVis, x, CB);
    else { wallXi[i * 3] = 0; wallTh[i * 3] = 0; }
    const oL = CL - (x - r);
    if (oL > 0) wallContact(i, 1, oL, -1, 0, hertz, collectVis, CL, y);
    else { wallXi[i * 3 + 1] = 0; wallTh[i * 3 + 1] = 0; }
    const oR = x + r - CR;
    if (oR > 0) wallContact(i, 2, oR, 1, 0, hertz, collectVis, CR, y);
    else { wallXi[i * 3 + 2] = 0; wallTh[i * 3 + 2] = 0; }
  }

  // ---- Integrate (semi-implicit Euler) ----
  const useCorr = anyCorrection;
  let stale = false;
  for (let i = 0; i < n; i++) {
    const im = invMass[i];
    let vx = (pvx[i] + accFx[i] * im * DT) * LIN_DAMP_STEP;
    let vy = (pvy[i] + (accFy[i] * im + GRAVITY) * DT) * LIN_DAMP_STEP;
    let w = (pOmega[i] + accT[i] * invInertia[i] * DT) * ANG_DAMP_STEP;
    const v2 = vx * vx + vy * vy;
    if (v2 > MAX_VEL_SQ) {
      const s = MAX_VEL / Math.sqrt(v2);
      vx *= s; vy *= s;
    }
    if (w > MAX_OMEGA) w = MAX_OMEGA; else if (w < -MAX_OMEGA) w = -MAX_OMEGA;
    let x = px[i] + vx * DT;
    let y = py[i] + vy * DT;
    if (useCorr) {
      x += corrX[i]; y += corrY[i];
      corrX[i] = 0; corrY[i] = 0;
      // Deep in a wall: the wall acts as a hard constraint, the velocity
      // component into it is removed (dissipative, never a kick).
      const dw = deepWall[i];
      if (dw !== 0) {
        if ((dw & 1) !== 0 && vy > 0) vy = 0;
        if ((dw & 2) !== 0 && vx < 0) vx = 0;
        if ((dw & 4) !== 0 && vx > 0) vx = 0;
        deepWall[i] = 0;
      }
    }

    // Non-finite guard: recover this particle, never poison the world.
    if (!(x - x === 0 && y - y === 0 && vx - vx === 0 && vy - vy === 0 && w - w === 0)) {
      const ox = px[i], oy = py[i];
      if (ox - ox === 0 && oy - oy === 0) { x = ox; y = oy; }
      else { x = GAME_W * 0.5; y = DROP_Y; }
      vx = 0; vy = 0; w = 0;
      wallXi[i * 3] = 0; wallXi[i * 3 + 1] = 0; wallXi[i * 3 + 2] = 0;
      wallTh[i * 3] = 0; wallTh[i * 3 + 1] = 0; wallTh[i * 3 + 2] = 0;
      physStats.nanRecoveries++;
      listStale = true;
    }

    // Growth after an overlapping spawn (see spawnParticle).
    let r = pRadius[i];
    if (r === rTarget[i]) growBlocked[i] = 0;
    const rt = rTarget[i];
    if (r < rt) {
      // eased: rate = min(GROW_RATE, GROW_EASE * remaining) -> pushed
      // neighbours are never driven faster than GROW_RATE and the push
      // fades out smoothly instead of stopping abruptly.
      let dr = GROW_EASE * (rt - r);
      if (dr > GROW_RATE) dr = GROW_RATE;
      if (growBlocked[i] === 1) { growBlocked[i] = 0; if (dr > GROW_CREEP) dr = GROW_CREEP; }
      r += dr * DT;
      if (rt - r < 0.05) r = rt;
      pRadius[i] = r;
    }

    // Hard containment: the centre can never leave the box (bottom/sides).
    const lo = CL + 0.5 * r, hi = CR - 0.5 * r, bot = CB - 0.5 * r;
    if (x < lo) { x = lo; if (vx < 0) vx = 0; }
    else if (x > hi) { x = hi; if (vx > 0) vx = 0; }
    if (y > bot) { y = bot; if (vy > 0) vy = 0; }

    pvx[i] = vx; pvy[i] = vy; pOmega[i] = w;
    px[i] = x; py[i] = y;
    let a = pAngle[i] + w * DT;
    if (a > TWO_PI) a -= TWO_PI; else if (a < -TWO_PI) a += TWO_PI;
    pAngle[i] = a;
    if (pActive[i] === 0 && y > DANGER_Y) pActive[i] = 1;

    // Verlet-list validity: rebuild once anyone moved beyond its skin.
    const ddx = x - buildX[i], ddy = y - buildY[i];
    const sk = skin[i];
    if (ddx * ddx + ddy * ddy > sk * sk) stale = true;
  }
  anyCorrection = false;
  if (stale) listStale = true;
  world.steps++;
}

/**
 * Repair state written from outside (game logic) before it can spread
 * through contact forces: non-finite position -> container top centre,
 * non-finite velocity/spin -> 0. O(N), once per tick.
 */
function sanitize() {
  const n = world.count;
  for (let i = 0; i < n; i++) {
    const x = px[i], y = py[i];
    let bad = false;
    if (!(x - x === 0 && y - y === 0)) { px[i] = GAME_W * 0.5; py[i] = DROP_Y; bad = true; }
    const vx = pvx[i], vy = pvy[i], w = pOmega[i];
    if (!(vx - vx === 0 && vy - vy === 0 && w - w === 0)) { pvx[i] = 0; pvy[i] = 0; pOmega[i] = 0; bad = true; }
    const a = pAngle[i];
    if (!(a - a === 0)) pAngle[i] = 0;
    if (bad) {
      wallXi[i * 3] = 0; wallXi[i * 3 + 1] = 0; wallXi[i * 3 + 2] = 0;
      wallTh[i * 3] = 0; wallTh[i * 3 + 1] = 0; wallTh[i * 3 + 2] = 0;
      physStats.nanRecoveries++;
      listStale = true;
    }
  }
}

/**
 * Advance the world by one logical tick (1/60 s) using a FIXED number of
 * substeps (PHYS_SUBSTEPS). Physics is independent of device / frame rate /
 * render quality. mergeCandidates is reset at the start of every tick.
 * @param collectVis fill contactVis on the final substep (for force-chain rendering)
 */
export function stepTick(collectVis: boolean) {
  mergeCandidates.count = 0;
  sanitize();
  tickStamp = (tickStamp + 1) | 0;
  if (tickStamp === 0) tickStamp = 1;
  for (let s = 0; s < PHYS_SUBSTEPS; s++) {
    substep(collectVis && s === PHYS_SUBSTEPS - 1);
  }
  if (!collectVis) contactVis.count = 0;
}

/** Call after spawning/removing particles outside stepTick (merges, drops). */
export function notifyTopologyChanged() {
  topologyDirty = true;
}

/**
 * True if particle `index` overlaps any other particle (with extra margin).
 * Brute force O(N) over live particles: ~N distance tests (< 2 us for 300),
 * always exact, independent of the neighbour-list state.
 */
export function overlapsAnyParticle(index: number, extra = 0): boolean {
  const n = world.count;
  const x = px[index], y = py[index];
  const r = pRadius[index] + extra;
  for (let j = 0; j < n; j++) {
    if (j === index) continue;
    const dx = px[j] - x;
    const dy = py[j] - y;
    const md = r + pRadius[j];
    if (dx * dx + dy * dy < md * md) return true;
  }
  return false;
}
