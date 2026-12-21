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
