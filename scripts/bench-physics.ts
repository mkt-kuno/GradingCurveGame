// ================================================================
// DEM physics bench + regression checks.
//
//   bun run scripts/bench-physics.ts            # full report, both models
//   bun run scripts/bench-physics.ts --quick    # shorter runs
//   PHYS_MODULE=/abs/path/physics.ts bun run scripts/bench-physics.ts
//       # A/B: run the same scenarios against another physics.ts with the
//       # same public API (e.g. a copy of an older revision)
//
// Everything is driven by a seeded PRNG: two runs of a scenario must end in
// a bitwise identical state (determinism hash).
// ================================================================

import { LEVELS, CL, CR, CB, DANGER_Y, DROP_Y, GAME_W } from '../src/constants';

type Phys = typeof import('../src/physics');
const modPath = process.env.PHYS_MODULE ?? '../src/physics';
const P: Phys = await import(modPath);
const quick = process.argv.includes('--quick');

let DP: typeof import('../src/dem-params') | null = null;
if (!process.env.PHYS_MODULE) DP = await import('../src/dem-params');

// ---- Seeded PRNG (mulberry32) ----
function makeRng(seed: number) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6D2B79F5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// ---- Helpers ----
function stateHash(): string {
  const n = P.world.count;
  let h = 0x811c9dc5 >>> 0;
  const mix = (u: number) => { h = Math.imul(h ^ u, 0x01000193) >>> 0; };
  const arrs = [P.px, P.py, P.pvx, P.pvy, P.pOmega, P.pAngle];
  for (const a of arrs) {
    const u = new Uint32Array(a.buffer, a.byteOffset, n);
    for (let i = 0; i < n; i++) mix(u[i]);
  }
  for (let i = 0; i < n; i++) { mix(P.pId[i]); mix(P.pLevel[i]); }
  mix(n);
  return h.toString(16).padStart(8, '0');
}

interface OverlapStat { max: number; mean: number; contacts: number; maxPair: string }
function overlapStats(): OverlapStat {
  const n = P.world.count;
  let max = 0, sum = 0, c = 0, maxPair = '';
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      const dx = P.px[j] - P.px[i], dy = P.py[j] - P.py[i];
      const rs = P.pRadius[i] + P.pRadius[j];
      const d2 = dx * dx + dy * dy;
      if (d2 >= rs * rs) continue;
      const ov = (rs - Math.sqrt(d2)) / Math.min(P.pRadius[i], P.pRadius[j]);
      sum += ov; c++;
      if (ov > max) { max = ov; maxPair = `L${P.pLevel[i]}-L${P.pLevel[j]}`; }
    }
  }
  return { max, mean: c ? sum / c : 0, contacts: c, maxPair };
}

function wallOverlapMax(): number {
  let m = 0;
  for (let i = 0; i < P.world.count; i++) {
    const r = P.pRadius[i];
    const o = Math.max(P.py[i] + r - CB, CL - (P.px[i] - r), P.px[i] + r - CR) / r;
    if (o > m) m = o;
  }
  return m;
}

function countEscapes(): number {
  let e = 0;
  for (let i = 0; i < P.world.count; i++) {
    if (P.px[i] < CL || P.px[i] > CR || P.py[i] > CB) e++;
  }
  return e;
}

function countNaN(): number {
  let e = 0;
  for (let i = 0; i < P.world.count; i++) {
    if (!Number.isFinite(P.px[i]) || !Number.isFinite(P.py[i]) || !Number.isFinite(P.pvx[i])
      || !Number.isFinite(P.pvy[i]) || !Number.isFinite(P.pOmega[i])) e++;
  }
  return e;
}

function kinetic(): { ke: number; vMean: number; vMax: number } {
  let ke = 0, vs = 0, vm = 0;
  const n = P.world.count;
  for (let i = 0; i < n; i++) {
    const v2 = P.pvx[i] * P.pvx[i] + P.pvy[i] * P.pvy[i];
    ke += 0.5 * P.pMass[i] * v2 + 0.5 * P.pInertia[i] * P.pOmega[i] * P.pOmega[i];
    const v = Math.sqrt(v2);
    vs += v; if (v > vm) vm = v;
  }
  return { ke, vMean: n ? vs / n : 0, vMax: vm };
}

/** Merge handling identical to game.ts processMerges (minus score/effects). */
function processMerges(): number {
  const mc = P.mergeCandidates;
  const consumed = new Set<number>();
  let merged = 0;
  for (let k = 0; k < mc.count; k++) {
    const idA = mc.a[k], idB = mc.b[k];
    if (consumed.has(idA) || consumed.has(idB)) continue;
    const ia = P.findIndexById(idA), ib = P.findIndexById(idB);
    if (ia < 0 || ib < 0 || P.pLevel[ia] !== P.pLevel[ib]) continue;
    const mx = (P.px[ia] + P.px[ib]) / 2, my = (P.py[ia] + P.py[ib]) / 2;
    const level = P.pLevel[ia];
    consumed.add(idA); consumed.add(idB);
    const ma = P.pMass[ia], mb = P.pMass[ib], tm = ma + mb;
    const avgVx = (P.pvx[ia] * ma + P.pvx[ib] * mb) / tm;
    const avgVy = (P.pvy[ia] * ma + P.pvy[ib] * mb) / tm;
    const wasActive = P.pActive[ia] === 1 || P.pActive[ib] === 1;
    if (ia > ib) { P.removeParticle(ia); P.removeParticle(ib); }
    else { P.removeParticle(ib); P.removeParticle(ia); }
    merged++;
    if (level + 1 >= LEVELS.length) continue;
    const ni = P.spawnParticle(mx, my, level + 1);
    if (ni >= 0) {
      P.pvx[ni] = avgVx * 0.15;
      P.pvy[ni] = Math.max(avgVy * 0.15, 0);
      P.pActive[ni] = wasActive ? 1 : 0;
    }
  }
  mc.count = 0;
  if (merged) P.notifyTopologyChanged();
  return merged;
}

function pct(sorted: number[], p: number): number {
  if (!sorted.length) return 0;
  return sorted[Math.min(sorted.length - 1, Math.floor(p * sorted.length))];
}
function timing(ts: number[]) {
  const s = [...ts].sort((a, b) => a - b);
  const mean = ts.reduce((a, b) => a + b, 0) / Math.max(1, ts.length);
  return { mean, p50: pct(s, 0.5), p95: pct(s, 0.95), p99: pct(s, 0.99), max: s[s.length - 1] ?? 0 };
}
const f2 = (v: number) => v.toFixed(3);
const pc1 = (v: number) => (v * 100).toFixed(1) + '%';

function timedTick(collectVis: boolean): number {
  const t0 = performance.now();
  P.stepTick(collectVis);
  return performance.now() - t0;
}

// ================================================================
// Scenario A: game-like play with merges (incl. big stones on sand)
// ================================================================
function gameScenario(model: 'hooke' | 'hertz', seed: number, ticks: number) {
  P.resetWorld();
  P.world.model = model;
  const rng = makeRng(seed);
  const gameLevel = () => {
    const r = rng();
    return r < 0.35 ? 0 : r < 0.65 ? 1 : r < 0.85 ? 2 : 3;
  };
  /** spawn tick per id of merge products (excluded from the overlap metric for 30 ticks) */
  const bornAt = new Map<number, number>();
  let lastId = -1, waitTicks = 0, drops = 0, merges = 0, maxCount = 0, games = 1;
  let maxOv = 0, maxOvPair = '', sumOv = 0, ovSamples = 0, maxWall = 0, maxWallMerge = 0, escapes = 0, nans = 0;
  let rebuilds = 0, deep = 0, nanRec = 0, maxUp = 0, sumUp = 0;
  const times: number[] = [];
  const accStats = () => {
    const st = (P as any).physStats;
    if (st) { rebuilds += st.rebuilds; deep += st.deepCorrections; nanRec += st.nanRecoveries; }
  };
  for (let t = 0; t < ticks; t++) {
    // game over (settled particle above the dead line) -> new game, same model
    // (same rule as game.ts checkGameOver, merge products get 30 ticks grace)
    let over = false;
    for (let i = 0; i < P.world.count; i++) {
      const bi = bornAt.get(P.pId[i]);
      if (bi !== undefined && t - bi < 30) continue;
      if (P.py[i] >= DANGER_Y) continue;
      if (P.pActive[i] === 1 || P.overlapsAnyParticle(i)) { over = true; break; }
    }
    if (over) {
      accStats();
      P.resetWorld(); P.world.model = model; games++; lastId = -1; bornAt.clear();
    }
    // drop gate like game.ts: wait until the last drop touched something / sank below the line
    let canDrop = lastId < 0;
    if (!canDrop) {
      const di = P.findIndexById(lastId);
      if (di < 0 || P.py[di] - P.pRadius[di] > DANGER_Y || P.overlapsAnyParticle(di, 2) || waitTicks > 120) canDrop = true;
    }
    if (canDrop && waitTicks >= 12) {
      // every 17th drop: a large stone (26.5-53 mm) dropped onto whatever is there
      const big = drops % 17 === 16;
      const level = big ? 5 + Math.floor(rng() * 3) : gameLevel();
      const r = LEVELS[level].radius;
      const x = Math.max(CL + r + 2, Math.min(CR - r - 2, CL + rng() * (CR - CL)));
      const i = P.spawnParticle(x, DROP_Y, level);
      P.notifyTopologyChanged();
      lastId = P.pId[i]; waitTicks = 0; drops++;
    }
    waitTicks++;
    times.push(timedTick(t % 2 === 0));
    const before = P.world.nextId;
    merges += processMerges();
    for (let id = before; id < P.world.nextId; id++) bornAt.set(id, t);
    maxCount = Math.max(maxCount, P.world.count);
    // "explosion" metric: fastest upward motion (falling never produces it)
    let up = 0;
    for (let i = 0; i < P.world.count; i++) if (-P.pvy[i] > up) up = -P.pvy[i];
    if (up > maxUp) maxUp = up;
    sumUp += up;
    if (t % 4 === 0) {
      const n = P.world.count;
      let mx = 0, sum = 0, c = 0, pair = '';
      for (let i = 0; i < n; i++) {
        const bi = bornAt.get(P.pId[i]);
        if (bi !== undefined && t - bi < 30) continue;
        if (P.pRadius[i] < LEVELS[P.pLevel[i]].radius) continue; // still growing (insertion)
        for (let j = i + 1; j < n; j++) {
          const bj = bornAt.get(P.pId[j]);
          if (bj !== undefined && t - bj < 30) continue;
          if (P.pRadius[j] < LEVELS[P.pLevel[j]].radius) continue;
          const dx = P.px[j] - P.px[i], dy = P.py[j] - P.py[i];
          const rs = P.pRadius[i] + P.pRadius[j];
          const d2 = dx * dx + dy * dy;
          if (d2 >= rs * rs) continue;
          const ov = (rs - Math.sqrt(d2)) / Math.min(P.pRadius[i], P.pRadius[j]);
          sum += ov; c++;
          if (ov > mx) { mx = ov; pair = `L${P.pLevel[i]}-L${P.pLevel[j]}`; }
        }
      }
      if (mx > maxOv) { maxOv = mx; maxOvPair = pair; }
      if (c) { sumOv += sum / c; ovSamples++; }
      for (let i = 0; i < n; i++) {
        const bi = bornAt.get(P.pId[i]);
        const r = P.pRadius[i];
        const o = Math.max(P.py[i] + r - CB, CL - (P.px[i] - r), P.px[i] + r - CR) / r;
        if (bi !== undefined && t - bi < 30) { if (o > maxWallMerge) maxWallMerge = o; }
        else if (o > maxWall) maxWall = o;
      }
      escapes += countEscapes();
      nans += countNaN();
    }
  }
  // settle without input
  const settleTicks = quick ? 300 : 600;
  for (let t = 0; t < settleTicks; t++) { P.stepTick(false); merges += processMerges(); }
  const k1 = kinetic();
  const x0 = Float64Array.from(P.px.subarray(0, P.world.count));
  const y0 = Float64Array.from(P.py.subarray(0, P.world.count));
  const ids0 = Int32Array.from(P.pId.subarray(0, P.world.count));
  for (let t = 0; t < 120; t++) { P.stepTick(false); merges += processMerges(); }
  let creep = 0;
  for (let k = 0; k < ids0.length; k++) {
    const i = P.findIndexById(ids0[k]);
    if (i < 0) continue;
    creep = Math.max(creep, Math.hypot(P.px[i] - x0[k], P.py[i] - y0[k]));
  }
  const k2 = kinetic();
  const settledOv = overlapStats();
  accStats();
  return {
    model, drops, merges, maxCount, count: P.world.count, games,
    t: timing(times), maxUp, meanUp: sumUp / ticks, maxOv, maxOvPair, meanOv: ovSamples ? sumOv / ovSamples : 0,
    settledOv, maxWall, maxWallMerge, escapes, nans: nans + countNaN(),
    keSettled: k1, keLater: k2, creep2s: creep,
    hash: stateHash(),
    stats: (P as any).physStats ? { rebuilds, deepCorrections: deep, nanRecoveries: nanRec } : null,
  };
}

// ================================================================
// Scenario B: fill to N particles (no merges), settle, time settled ticks
// ================================================================
function fillScenario(model: 'hooke' | 'hertz', target: number, seed: number) {
  P.resetWorld();
  P.world.model = model;
  const rng = makeRng(seed);
  // sand-heavy mix so that 400 particles still form a pile (box has no lid)
  const lvl = () => { const r = rng(); return r < 0.5 ? 0 : r < 0.8 ? 1 : r < 0.95 ? 2 : 3; };
  const fillTimes: number[] = [];
  let t = 0;
  while (P.world.count < target && t < 20000) {
    if (t % 2 === 0) {
      const level = lvl();
      const r = LEVELS[level].radius;
      const x = CL + r + 1 + rng() * (CR - CL - 2 * r - 2);
      let top = DROP_Y + r;
      for (let i = 0; i < P.world.count; i++) {
        const tt = P.py[i] - P.pRadius[i];
        if (Math.abs(P.px[i] - x) < r + P.pRadius[i] && tt < top) top = tt;
      }
      P.spawnParticle(x, Math.min(DROP_Y, top - r - 6), level);
      P.notifyTopologyChanged();
    }
    fillTimes.push(timedTick(false));
    P.mergeCandidates.count = 0;
    t++;
  }
  for (let s = 0; s < (quick ? 300 : 600); s++) P.stepTick(false);
  const ts: number[] = [];
  const tsVis: number[] = [];
  for (let s = 0; s < (quick ? 200 : 600); s++) {
    ts.push(timedTick(false));
  }
  for (let s = 0; s < 120; s++) tsVis.push(timedTick(true));
  const ke = kinetic();
  return {
    model, n: P.world.count, fill: timing(fillTimes), settled: timing(ts), vis: timing(tsVis),
    ov: overlapStats(), wall: wallOverlapMax(), ke, escapes: countEscapes(), nans: countNaN(),
    stats: (P as any).physStats ? { ...(P as any).physStats } : null,
  };
}

// ================================================================
// Scenario C: restitution (single grain onto the floor)
// ================================================================
function restitution(model: 'hooke' | 'hertz', level: number) {
  P.resetWorld();
  P.world.model = model;
  const r = LEVELS[level].radius;
  const i0 = P.spawnParticle(GAME_W / 2, CB - r - 200, level);
  P.notifyTopologyChanged();
  const id = P.pId[i0];
  let vIn = 0, vOut = 0, phase = 0, maxPen = 0;
  for (let t = 0; t < 240; t++) {
    const i = P.findIndexById(id);
    if (phase === 0) vIn = P.pvy[i]; // last pre-contact sample
    P.stepTick(false);
    const j = P.findIndexById(id);
    const pen = (P.py[j] + r - CB) / r;
    maxPen = Math.max(maxPen, pen);
    if (phase === 0 && pen > 0) phase = 1;
    if (phase >= 1 && pen <= 0 && P.pvy[j] < 0) phase = 2;
    if (phase === 2) { vOut = Math.max(vOut, -P.pvy[j]); if (P.pvy[j] >= 0) phase = 3; }
  }
  return { model, level, vIn, vOut, e: vIn > 0 ? vOut / vIn : 0, maxPen };
}

// ================================================================
// Scenario D: big stones resting on a sand bed
// ================================================================
function stoneOnSand(model: 'hooke' | 'hertz') {
  P.resetWorld();
  P.world.model = model;
  const r0 = LEVELS[0].radius;
  // 3 layers of sand (no merges handled -> same-level contacts just stay)
  for (let layer = 0; layer < 3; layer++) {
    for (let x = CL + r0 + 1 + (layer % 2) * r0; x < CR - r0; x += 2 * r0 + 0.5) {
      P.spawnParticle(x, CB - r0 - layer * (2 * r0 - 4) - 1, 0);
    }
  }
  P.notifyTopologyChanged();
  for (let t = 0; t < 120; t++) { P.stepTick(false); P.mergeCandidates.count = 0; }
  const sandTop = (() => { let m = 1e9; for (let i = 0; i < P.world.count; i++) m = Math.min(m, P.py[i] - P.pRadius[i]); return m; })();
  // one 100mm stone dropped on the bed, then a 75mm stone dropped onto it
  const s1 = P.pId[P.spawnParticle(GAME_W / 2 - 30, sandTop - LEVELS[9].radius - 30, 9)];
  P.notifyTopologyChanged();
  let maxOv = 0;
  for (let t = 0; t < 150; t++) { P.stepTick(false); P.mergeCandidates.count = 0; maxOv = Math.max(maxOv, overlapStats().max); }
  const s2 = P.pId[P.spawnParticle(GAME_W / 2 + 60, -LEVELS[8].radius, 8)];
  P.notifyTopologyChanged();
  for (let t = 0; t < 600; t++) {
    P.stepTick(false); P.mergeCandidates.count = 0;
    if (t % 3 === 0) maxOv = Math.max(maxOv, overlapStats().max);
  }
  const gap = (id: number) => { const i = P.findIndexById(id); return CB - (P.py[i] + P.pRadius[i]); };
  const ov = overlapStats();
  return {
    model, maxOvTransient: maxOv, settledOvMax: ov.max, settledPair: ov.maxPair,
    sandTop: CB - sandTop, gapStone1: gap(s1), gapStone2: gap(s2), ke: kinetic(),
  };
}

// ================================================================
// Scenario E: angle of repose (pour sand from a point)
// ================================================================
function repose(model: 'hooke' | 'hertz') {
  P.resetWorld();
  P.world.model = model;
  const rng = makeRng(7);
  const cx = GAME_W / 2;
  const total = 45;
  const r0 = LEVELS[0].radius;
  let spawned = 0;
  // gentle pour: each grain is released just above the current heap top,
  // once the previous one has come to rest
  let lastId = -1, t = 0;
  while (t < 20000) {
    const li = lastId < 0 ? -1 : P.findIndexById(lastId);
    const calm = li < 0 || (Math.abs(P.pvx[li]) + Math.abs(P.pvy[li]) < 20);
    if (spawned < total && calm && t % 6 === 0) {
      let top = CB;
      for (let i = 0; i < P.world.count; i++) {
        if (Math.abs(P.px[i] - cx) < 2 * r0) top = Math.min(top, P.py[i] - P.pRadius[i]);
      }
      const lv = rng() < 0.5 ? 0 : 1; // bidisperse: monodisperse discs crystallise at 60 deg
      const k = P.spawnParticle(cx + (rng() - 0.5) * 4, top - LEVELS[lv].radius - 4, lv);
      lastId = P.pId[k];
      P.notifyTopologyChanged();
      spawned++;
    }
    P.stepTick(false);
    P.mergeCandidates.count = 0;
    t++;
    if (spawned >= total && calm) break;
  }
  for (let s2 = 0; s2 < 600; s2++) { P.stepTick(false); P.mergeCandidates.count = 0; }
  // surface profile: highest grain top per 22 px column, fit both flanks
  const cols = new Map<number, number>();
  for (let i = 0; i < P.world.count; i++) {
    const c = Math.round((P.px[i] - cx) / 22);
    const top = CB - (P.py[i] - P.pRadius[i]);
    cols.set(c, Math.max(cols.get(c) ?? 0, top));
  }
  const peak = Math.max(...cols.values());
  // fit h(x) on each flank between 15% and 85% of the peak height
  const fit = (sign: number) => {
    const xs: number[] = [], hs: number[] = [];
    for (const [c, h] of cols) {
      if (c * sign <= 0) continue;
      if (h < 0.15 * peak || h > 0.85 * peak) continue;
      xs.push(Math.abs(c * 22)); hs.push(h);
    }
    if (xs.length < 2) return NaN;
    const mx = xs.reduce((a, b) => a + b) / xs.length, mh = hs.reduce((a, b) => a + b) / hs.length;
    let sxy = 0, sxx = 0;
    for (let k = 0; k < xs.length; k++) { sxy += (xs[k] - mx) * (hs[k] - mh); sxx += (xs[k] - mx) ** 2; }
    return Math.atan(-sxy / sxx) * 180 / Math.PI;
  };
  let minX = 1e9, maxX = -1e9;
  for (let i = 0; i < P.world.count; i++) { minX = Math.min(minX, P.px[i]); maxX = Math.max(maxX, P.px[i]); }
  return { model, n: P.world.count, peak, left: fit(-1), right: fit(1), spread: maxX - minX, ke: kinetic() };
}

// ================================================================
// Scenario F: robustness (NaN injection, escape attempt, coincident spawn)
// ================================================================
function robustness(model: 'hooke' | 'hertz') {
  P.resetWorld();
  P.world.model = model;
  const rng = makeRng(99);
  for (let k = 0; k < 60; k++) {
    const lv = Math.floor(rng() * 3);
    P.spawnParticle(CL + 40 + rng() * (CR - CL - 80), CB - 40 - rng() * 400, lv);
  }
  P.notifyTopologyChanged();
  for (let t = 0; t < 240; t++) { P.stepTick(false); P.mergeCandidates.count = 0; }
  // 1) poison one particle's velocity and another's position
  P.pvx[5] = NaN; P.pvy[5] = Infinity;
  P.px[9] = NaN;
  // 2) teleport one particle far outside the box (sideways and below)
  P.px[12] = CL - 300; P.py[13] = CB + 500;
  // 3) two particles spawned at exactly the same point
  P.spawnParticle(GAME_W / 2, DROP_Y, 2);
  P.spawnParticle(GAME_W / 2, DROP_Y, 2);
  P.notifyTopologyChanged();
  let maxSpeed = 0;
  for (let t = 0; t < 600; t++) {
    P.stepTick(false); P.mergeCandidates.count = 0;
    for (let i = 0; i < P.world.count; i++) maxSpeed = Math.max(maxSpeed, Math.hypot(P.pvx[i], P.pvy[i]));
  }
  const st = (P as any).physStats;
  return { model, nans: countNaN(), escapes: countEscapes(), recoveries: st ? st.nanRecoveries : -1, maxSpeed, ke: kinetic() };
}

// ================================================================
// Report
// ================================================================
const label = process.env.PHYS_MODULE ? `module ${process.env.PHYS_MODULE}` : 'src/physics.ts';
console.log(`# DEM bench — ${label}${quick ? ' (quick)' : ''}`);
if (DP) {
  const m0 = P.massForRadius(LEVELS[0].radius);
  const r0 = LEVELS[0].radius, r9 = LEVELS[9].radius;
  const rEffSS = r0 / 2, rEffSStone = (r0 * r9) / (r0 + r9);
  const kSS = DP.KN_PER_R_PP * rEffSS;
  const kSandwich = DP.KN_PER_R_PP * rEffSStone + DP.KN_PER_R_PW * r0;
  console.log(`substeps/tick=${DP.PHYS_SUBSTEPS} dt=${DP.DT.toExponential(3)} s`);
  console.log(`critical-step check (omega*dt, target <= ~0.2-0.25):`);
  console.log(`  sand-sand (Hooke)           ${f2(Math.sqrt(kSS / (m0 / 2)) * DP.DT)}`);
  console.log(`  sand between 100mm stone & floor (Hooke) ${f2(Math.sqrt(kSandwich / m0) * DP.DT)}`);
  // Hertz at 10% overlap of the grain, same sandwich
  const d = 0.1 * r0;
  const kH = 2 * DP.ESTAR_PP * Math.sqrt(rEffSStone * d) + 2 * DP.ESTAR_PW * Math.sqrt(r0 * d);
  console.log(`  same, Hertz at 10% overlap  ${f2(Math.sqrt(kH / m0) * DP.DT)}`);
  console.log(`  max travel per substep at MAX_VEL: ${(DP.MAX_VEL * DP.DT).toFixed(2)} px (r_min=${r0})`);
}

const models: ('hooke' | 'hertz')[] = ['hooke', 'hertz'];

console.log('\n## Restitution (sand grain / 100mm stone onto floor, from 200 px)');
for (const m of models) for (const lv of [0, 9]) {
  const r = restitution(m, lv);
  console.log(`  ${m.padEnd(5)} L${lv}: v_in=${r.vIn.toFixed(0)} v_out=${r.vOut.toFixed(0)} e=${r.e.toFixed(3)} max floor overlap=${pc1(r.maxPen)}`);
}

console.log('\n## Big stones on a 3-layer sand bed (100mm, then 75mm dropped on top)');
for (const m of models) {
  const r = stoneOnSand(m);
  console.log(`  ${m.padEnd(5)} transient max overlap=${pc1(r.maxOvTransient)} settled max=${pc1(r.settledOvMax)} (${r.settledPair}) ` +
    `bed=${r.sandTop.toFixed(0)}px stone bottoms above floor: 100mm=${r.gapStone1.toFixed(1)} 75mm=${r.gapStone2.toFixed(1)} px  vMax=${r.ke.vMax.toFixed(3)}`);
}

console.log('\n## Angle of repose (0.75/2 mm grains gently poured at the centre, no merging)');
for (const m of models) {
  const r = repose(m);
  console.log(`  ${m.padEnd(5)} n=${r.n} peak=${r.peak.toFixed(0)}px spread=${r.spread.toFixed(0)}px angle L=${r.left.toFixed(1)}° R=${r.right.toFixed(1)}°  vMax=${r.ke.vMax.toFixed(2)}`);
}

console.log('\n## Robustness (NaN/Inf injected, particles teleported outside, coincident spawn)');
for (const m of models) {
  const r = robustness(m);
  console.log(`  ${m.padEnd(5)} NaN left=${r.nans} escapes left=${r.escapes} recoveries=${r.recoveries} max speed afterwards=${r.maxSpeed.toFixed(0)} px/s (falling)  vMax after 10 s=${r.ke.vMax.toFixed(2)}`);
}

console.log('\n## Settled box: ms per tick (fill without merges, settle, time)');
console.log('  model  N    settled mean/p50/p95/max        +vis mean  fill mean/p95   ovMax   ovMean  wall   vMean  esc nan rebuilds');
for (const m of models) for (const N of [100, 200, 300, 400]) {
  const r = fillScenario(m, N, 1000 + N);
  const st = r.stats;
  console.log(`  ${m.padEnd(5)} ${String(r.n).padStart(4)}  ${f2(r.settled.mean)}/${f2(r.settled.p50)}/${f2(r.settled.p95)}/${f2(r.settled.max)}  ` +
    `${f2(r.vis.mean)}   ${f2(r.fill.mean)}/${f2(r.fill.p95)}   ${pc1(r.ov.max)}  ${pc1(r.ov.mean)}  ${pc1(r.wall)}  ${r.ke.vMean.toFixed(3)}  ${r.escapes}   ${r.nans}   ${st ? st.rebuilds : '-'}`);
}

console.log('\n## Game scenario (seeded drops incl. big stones, merges like game.ts) x2 for determinism');
const gTicks = quick ? 2400 : 6000;
for (const m of models) {
  const a = gameScenario(m, 42, gTicks);
  const b = gameScenario(m, 42, gTicks);
  console.log(`  ${m}: games=${a.games} drops=${a.drops} merges=${a.merges} maxN=${a.maxCount} finalN=${a.count}`);
  console.log(`    ms/tick mean=${f2(a.t.mean)} p50=${f2(a.t.p50)} p95=${f2(a.t.p95)} p99=${f2(a.t.p99)} max=${f2(a.t.max)}`);
  console.log(`    overlap (excl. merge spawns <0.5s old / still growing) max=${pc1(a.maxOv)} (${a.maxOvPair}) mean=${pc1(a.meanOv)}  settled max=${pc1(a.settledOv.max)} mean=${pc1(a.settledOv.mean)}  wall max=${pc1(a.maxWall)} (merge spawns: ${pc1(a.maxWallMerge)})`);
  console.log(`    max upward speed (merge-spawn pops / rebounds) max=${a.maxUp.toFixed(0)} mean=${a.meanUp.toFixed(1)} px/s`);
  console.log(`    escapes=${a.escapes} NaN=${a.nans}  settled KE=${a.keSettled.ke.toExponential(2)} vMean=${a.keSettled.vMean.toFixed(3)} vMax=${a.keSettled.vMax.toFixed(2)}  +2s KE=${a.keLater.ke.toExponential(2)} creep(2s)=${a.creep2s.toFixed(3)}px`);
  if (a.stats) console.log(`    stats: rebuilds=${a.stats.rebuilds} deepCorrections=${a.stats.deepCorrections} nanRecoveries=${a.stats.nanRecoveries}`);
  console.log(`    determinism: hash run1=${a.hash} run2=${b.hash} ${a.hash === b.hash ? 'IDENTICAL' : 'MISMATCH'}`);
}
