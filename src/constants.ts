// ================================================================
// Game Constants — shared across modules
// ================================================================

export interface ParticleLevel {
  name: string;
  sieve: string;
  upperSieveMM: number;
  radius: number;
  color: string;
  strokeColor: string;
  score: number;
}

export const LEVELS: ParticleLevel[] = [
  { name: '砂',     sieve: '0.75mm',  upperSieveMM: 2,     radius: 22, color: '#DCC08F', strokeColor: '#9C7E4E', score: 1 },
  { name: '細礫',   sieve: '2mm',     upperSieveMM: 4.75,  radius: 30, color: '#CFA06A', strokeColor: '#8E673A', score: 2 },
  { name: '中礫',   sieve: '4.75mm',  upperSieveMM: 9.5,   radius: 42, color: '#B4744A', strokeColor: '#7A4526', score: 4 },
  { name: '中礫',   sieve: '9.5mm',   upperSieveMM: 19,    radius: 60, color: '#A99D8E', strokeColor: '#6E6457', score: 7 },
  { name: '粗礫',   sieve: '19mm',    upperSieveMM: 26.5,  radius: 81, color: '#9C8C5C', strokeColor: '#645830', score: 11 },
  { name: '粗礫',   sieve: '26.5mm',  upperSieveMM: 37.5,  radius: 105, color: '#96583E', strokeColor: '#5E3220', score: 16 },
  { name: '粗礫',   sieve: '37.5mm',  upperSieveMM: 53,    radius: 132, color: '#6F7784', strokeColor: '#434A55', score: 22 },
  { name: '粗礫',   sieve: '53mm',    upperSieveMM: 75,    radius: 162, color: '#735239', strokeColor: '#47301E', score: 29 },
  { name: '石分',   sieve: '75mm',    upperSieveMM: 100,   radius: 195, color: '#5C5853', strokeColor: '#383532', score: 37 },
  { name: '石分',   sieve: '100mm+',  upperSieveMM: 150,   radius: 231, color: '#4D5A4C', strokeColor: '#2C352B', score: 46 },
];

export const SIEVE_SIZES = [0.75, 2, 4.75, 9.5, 19, 26.5, 37.5, 53, 75];

export const GAME_W = 858;
export const GAME_H = 925;
export const WALL_T = 33;
export const CL = WALL_T;
export const CR = GAME_W - WALL_T;
export const CB = GAME_H - WALL_T;
export const CONTAINER_W = CR - CL;
export const CONTAINER_H = CB - WALL_T;
export const DROP_Y = 72;
export const DANGER_Y = 176;

// Physics inputs shared with dem-params.ts (the DEM solver's full parameter
// set lives there). Silica-sand-like friction; rolling friction toward the
// upper literature bounds.
export const GRAVITY = 700;
export const MU_PP = 0.65;
export const MU_PW = 0.80;
export const MU_ROLL_PP = 0.20;
export const MU_ROLL_PW = 0.35;
export const MAX_VEL = 3000;
export const MAX_OMEGA = 80;

// Game-logic timer unit: SUB_STEPS "steps" per 60 Hz tick (independent of the
// solver's internal substep count, see dem-params.ts PHYS_SUBSTEPS).
export const SUB_STEPS = 16;
export const COMBO_TIMEOUT_FRAMES = 45;
export const GRACE_FRAMES = 30;
export const COMBO_TIMEOUT_STEPS = COMBO_TIMEOUT_FRAMES * SUB_STEPS;
export const GRACE_STEPS = GRACE_FRAMES * SUB_STEPS;
