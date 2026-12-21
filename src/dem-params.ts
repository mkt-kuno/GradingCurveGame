// ================================================================
// DEM parameters — everything the contact solver needs, in one place.
//
// Units are game units: length = logical px (GAME_W x GAME_H world),
// time = s, mass = massForRadius(r) = 0.008 r^2.
//
// Determinism: every derived constant below is produced with + - * / and
// Math.sqrt only (IEEE-754 correctly rounded on every JS engine), or is a
// literal. No Math.pow / exp / log in anything the solver uses, so the
// simulation is bitwise identical on every device and browser.
// ================================================================

import {
  GRAVITY as G_CONST, MU_PP as MU_PP_C, MU_PW as MU_PW_C,
  MU_ROLL_PP as MU_ROLL_PP_C, MU_ROLL_PW as MU_ROLL_PW_C,
  MAX_VEL as MAX_VEL_C, MAX_OMEGA as MAX_OMEGA_C,
} from './constants';

/** Logical tick (game logic, rendering cadence). */
export const TICK_DT = 1 / 60;

/**
 * Fixed number of DEM substeps per 1/60 s tick. Never depends on fps,
 * render tier or device. (game.ts keeps SUB_STEPS = 16 as its timer unit;
 * that is independent of this value.)
 */
export const PHYS_SUBSTEPS = 32;
export const DT = TICK_DT / PHYS_SUBSTEPS;

export const GRAVITY = G_CONST;

// ---- Normal contact -------------------------------------------------
//
// Hooke: k_n = KN_PER_R * R_eff (R_eff = r1 r2 / (r1 + r2); wall: R_eff = r).
//   Scaling k with contact size gives Hooke the same size scaling as Hertz
//   (k_Hertz = 2 E* sqrt(R d) ~ R at equal relative overlap). Big stones
//   colliding at the same speed then get the same *relative* overlap as
//   sand grains instead of 10x more, and stone-on-sand contacts are as stiff
//   as the small partner allows.
// Hertz: F_n = 4/3 E* sqrt(R_eff) d^1.5, tangent stiffness 2 E* sqrt(R_eff d).
//
// Critical time step (stiffest realistic case): a 0.75 mm grain (r = 22,
// m = 3.87) squeezed between a 100 mm stone (R_eff = 20.1) and the floor
// (R_eff = 22): k_sum = KN_PER_R * 42.1 = 6.7e5 -> omega = sqrt(k/m) = 417 /s,
// omega * DT = 0.22 (rule of thumb: <= ~0.2-0.3). Sand-sand single contact:
// omega * DT = 0.16. Explicit-Euler stability limit (with beta = 0.5) is
// ~1.2, so even 6 simultaneous stiff contacts (Gershgorin bound ~0.6) stay
// well inside it. scripts/bench-physics.ts prints these numbers.
export const KN_PER_R_PP = 16000;
export const KN_PER_R_PW = 16000;
export const ESTAR_PP = 25000;
export const ESTAR_PW = 25000;

/** Tangential / normal stiffness ratio (2/7: equal normal & tangential periods). */
export const KT_RATIO = 2 / 7;
export const SQRT_KT_RATIO = Math.sqrt(KT_RATIO);

/**
 * Damping ratio from the coefficient of restitution:
 *   beta = -ln e / sqrt(pi^2 + ln^2 e).
 * Target *effective* restitution is REST = 0.25 (silica sand, conservative).
 * Because the normal force is clipped at 0 (no attraction at the end of
 * the contact), a dashpot tuned for e_nom rebounds a bit more than e_nom,
 * so beta is taken for e_nom = 0.16, which measures e ~ 0.26 (Hooke) /
 * 0.20-0.27 (Hertz) in scripts/bench-physics.ts. Literal (computed offline)
 * so no transcendental runs at load time. Hooke: eta = 2 beta sqrt(m k);
 * Hertz: Hertz-Mindlin (Tsuji) eta = 2 sqrt(5/6) beta sqrt(m S_n),
 * S_n = 2 E* sqrt(R d).
 */
export const REST_PP = 0.25;
export const REST_PW = 0.25;
export const BETA_PP = 0.5038681020461064; // beta(e_nom = 0.16)
export const BETA_PW = 0.5038681020461064; // beta(e_nom = 0.16)
export const HM_DAMP = 2 * Math.sqrt(5 / 6);

// ---- Friction ---------------------------------------------------------
/** Coulomb coefficients (sand-like: piles keep an angle of repose). */
export const MU_PP = MU_PP_C;
export const MU_PW = MU_PW_C;
/** Rolling resistance: |M_r| <= MU_ROLL * R_eff * F_n (models grain angularity). */
export const MU_ROLL_PP = MU_ROLL_PP_C;
export const MU_ROLL_PW = MU_ROLL_PW_C;
/**
 * Rolling resistance is an elastic-plastic spring-dashpot (EPSD, Ai et al.
 * 2011, "type C"): an incremental rolling spring on the relative rotation
 * (w_B - w_A), k_r = KR_FACTOR * k_t * R_eff^2, capped at the plastic limit
 * mu_r R_eff F_n with rescaling (like Coulomb sliding), plus a dashpot with
 * damping ratio BETA_ROLL. Unlike a purely viscous model it gives *static*
 * rolling resistance: grains on a slope stop instead of creeping forever.
 * Stability: omega_r * DT ~ 0.06 for sand-sand (k_r / I_eff ~ k_t / m).
 */
export const KR_FACTOR = 1.0;
export const BETA_ROLL = 0.6;

// ---- Global damping (air drag; keeps the familiar feel) ------------------
// Previous engine: v *= 0.999 per 1/960 s  ->  lambda = -ln(0.999) * 960 = 0.9605 /s.
// Expressed as a rate so the feel does not depend on PHYS_SUBSTEPS.
export const LIN_DRAG = 0.9605;
export const ANG_DRAG = 1.9219;
export const LIN_DAMP_STEP = 1 - LIN_DRAG * DT;
export const ANG_DAMP_STEP = 1 - ANG_DRAG * DT;

// ---- Safety limits --------------------------------------------------------
/** Speed cap (px/s). 3000 * DT = 1.6 px per substep << r_min = 22: no tunnelling. */
export const MAX_VEL = MAX_VEL_C;
export const MAX_OMEGA = MAX_OMEGA_C;
/**
 * Max separating normal speed a contact spring may produce within one
 * substep (px/s): F_n <= (V_SEP_CAP - v_n) m_eff / DT. It bites only when
 * stored overlap energy would launch a pair (overlapping spawns); normal
 * rebounds (~e * 730 px/s ~ 200 px/s) and static support forces stay below
 * it. Not applied while the pair closes faster than the cap (a genuine
 * impact must be stopped by the full spring). Only ever reduces force.
 */
export const V_SEP_CAP = 300;
/**
 * Pathological overlap safety net, active beyond DEEP_RATIO * r_min:
 *  - the normal spring hardens: F += H k (d - d_max)^2 / d_max, H =
 *    DEEP_HARDEN (C1-continuous; tangent stiffness k (1 + 2H e/d_max): 7k at
 *    2 d_max -> omega*DT ~ 0.6, still well inside the explicit stability
 *    limit), with the dashpot scaled to keep the damping ratio, so a 53 mm
 *    stone falling on a lone grain is stopped instead of crushing through,
 *  - the separation speed of that contact is capped at DEEP_V_SEP (only
 *    removes energy),
 *  - the excess overlap is projected out (DEEP_CORR_FRAC of it, at most
 *    DEEP_MAX_STEP px per substep for particle pairs; all of it for walls).
 * Velocities are never kicked. Settled piles never reach it (max ~5-9 %).
 */
export const DEEP_RATIO = 0.18;
export const DEEP_HARDEN = 3;
export const DEEP_CORR_FRAC = 0.25;
/** max projection per pair per substep (px): 0.1 px * 1920/s ~ 190 px/s */
export const DEEP_MAX_STEP = 0.1;
/** separation-speed cap while a contact is beyond DEEP_RATIO (px/s) */
export const DEEP_V_SEP = 120;

/**
 * Overlap-free insertion of merge products: start at the largest radius
 * that fits between the neighbours (but >= GROW_MIN_FRAC * r) and grow to
 * the level radius with rate min(GROW_RATE, GROW_EASE * remaining) px/s:
 * neighbours are pushed aside at <= 150 px/s (a ~16 px hop at most) and
 * the growth eases out (visually a ~0.2-0.3 s "pop").
 */
export const GROW_RATE = 150;
export const GROW_EASE = 12;
export const GROW_MIN_FRAC = 0.5;
/**
 * Growth pauses (creeps at GROW_CREEP px/s) while any contact of the growing
 * particle is compressed beyond GROW_BLOCK * r_min: neighbours that cannot
 * move away are never squeezed hard, so nothing gets squirted out.
 */
export const GROW_BLOCK = 0.03;
export const GROW_CREEP = 15;

// ---- Neighbour (Verlet) list ---------------------------------------------
/**
 * Per-particle skin s_i = min(SKIN_MAX, SKIN_MIN + |v_i| * SKIN_LOOKAHEAD).
 * A pair is listed when dist < r_i + r_j + s_i + s_j; the list is rebuilt
 * when any particle has moved more than its own skin (exact criterion:
 * no contact can be missed) or the particle set changed.
 */
export const SKIN_MIN = 3;
export const SKIN_MAX = 48;
export const SKIN_LOOKAHEAD = 0.05;

/** Minimum wall normal force drawn in the contact visualisation. */
export const VIS_WALL_MIN_FN = 1;
