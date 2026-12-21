// ================================================================
// Grading curve (粒径加積曲線) — TODO: SVG implementation
// ================================================================

let paramsTarget: HTMLElement | null = null;

/** Mount the chart into `container`; grading parameters text goes to `paramsEl`. */
export function initChart(container: HTMLElement, paramsEl: HTMLElement) {
  paramsTarget = paramsEl;
  container.textContent = '';
}

/**
 * Redraw from per-level retained mass (index = level, LEVELS order).
 * Cheap to call; callers may still throttle.
 */
export function updateChart(levelMass: ArrayLike<number>) {
  if (paramsTarget) paramsTarget.textContent = `levels: ${Array.from(levelMass).length}`;
}

export interface GradingSummary {
  d10: number | null;
  d30: number | null;
  d50: number | null;
  d60: number | null;
  /** 均等係数 Uc = D60/D10 */
  uc: number | null;
  /** 曲率係数 Uc' = D30^2/(D10*D60) */
  ucp: number | null;
  /** short classification label, e.g. "粒径幅の広い礫 (GW)" or "----" */
  label: string;
  /** true when the current distribution counts as well graded */
  wellGraded: boolean;
}

/** Summary of the most recent updateChart() input (for HUD / game-over screen). */
export function getGradingSummary(): GradingSummary {
  return { d10: null, d30: null, d50: null, d60: null, uc: null, ucp: null, label: '----', wellGraded: false };
}
