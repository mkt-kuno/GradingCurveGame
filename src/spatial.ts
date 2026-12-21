// ================================================================
// Broad phase — incremental sort-and-sweep (SAP) along x.
//
// Why SAP instead of a uniform grid: radii range 22..231 (10x), so any
// single cell size is wrong for one end of the spectrum (big stones span
// dozens of cells; small cells waste memory, big cells test too many pairs).
// SAP is size agnostic, needs O(N) memory, and because the sort order is
// kept between rebuilds an insertion sort on the nearly sorted array is
// ~O(N). The output is a candidate pair list (Verlet list) that the
// physics reuses across many substeps.
//
// Allocation-free after warm-up: all buffers are typed arrays that only
// grow (doubling) if a build ever needs more pair slots.
// Deterministic: the output order depends only on the input state and the
// previous order (itself a function of the state history).
// ================================================================

export class SweepAndPrune {
  /** candidate pairs (i < j), valid after build() */
  pairI: Int32Array;
  pairJ: Int32Array;
  pairCount = 0;

  private order: Int32Array;
  private orderLen = 0;
  private mark: Uint8Array;
  private minX: Float64Array;
  private maxX: Float64Array;
  private minY: Float64Array;
  private maxY: Float64Array;
  private ext: Float64Array;

  constructor(maxParticles: number, initialPairs = maxParticles * 8) {
    this.order = new Int32Array(maxParticles);
    this.mark = new Uint8Array(maxParticles);
    this.minX = new Float64Array(maxParticles);
    this.maxX = new Float64Array(maxParticles);
    this.minY = new Float64Array(maxParticles);
    this.maxY = new Float64Array(maxParticles);
    this.ext = new Float64Array(maxParticles);
    this.pairI = new Int32Array(initialPairs);
    this.pairJ = new Int32Array(initialPairs);
  }

  /** Forget the previous sort order (e.g. after a world reset). */
  reset() {
    this.orderLen = 0;
    this.pairCount = 0;
  }

  private grow() {
    const cap = this.pairI.length * 2;
    const ni = new Int32Array(cap);
    const nj = new Int32Array(cap);
    ni.set(this.pairI);
    nj.set(this.pairJ);
    this.pairI = ni;
    this.pairJ = nj;
  }

  /**
   * Collect all pairs whose skin-inflated discs overlap:
   *   |x_i - x_j| < (r_i + s_i) + (r_j + s_j)
   * Returns the pair count (pairs in pairI/pairJ, i < j).
   */
  build(
    px: Float32Array, py: Float32Array, pr: Float32Array,
    skin: Float64Array, count: number,
  ): number {
    const order = this.order;
    const mark = this.mark;
    const minX = this.minX, maxX = this.maxX, minY = this.minY, maxY = this.maxY, ext = this.ext;

    for (let i = 0; i < count; i++) {
      const e = pr[i] + skin[i];
      const x = px[i], y = py[i];
      ext[i] = e;
      minX[i] = x - e; maxX[i] = x + e;
      minY[i] = y - e; maxY[i] = y + e;
      mark[i] = 0;
    }

    // Keep the previous order (minus removed slots), append new indices.
    let n = 0;
    for (let a = 0; a < this.orderLen; a++) {
      const i = order[a];
      if (i < count && mark[i] === 0) { mark[i] = 1; order[n++] = i; }
    }
    for (let i = 0; i < count; i++) {
      if (mark[i] === 0) { mark[i] = 1; order[n++] = i; }
    }
    this.orderLen = n;

    // Insertion sort by minX (nearly sorted between rebuilds -> ~O(N)).
    for (let a = 1; a < n; a++) {
      const i = order[a];
      const key = minX[i];
      let b = a - 1;
      while (b >= 0 && minX[order[b]] > key) {
        order[b + 1] = order[b];
        b--;
      }
      order[b + 1] = i;
    }

    // Sweep.
    let pc = 0;
    for (let a = 0; a < n; a++) {
      const i = order[a];
      const xEnd = maxX[i];
      const y0 = minY[i], y1 = maxY[i];
      const xi = px[i], yi = py[i], ei = ext[i];
      for (let b = a + 1; b < n; b++) {
        const j = order[b];
        if (minX[j] > xEnd) break;
        if (minY[j] > y1 || maxY[j] < y0) continue;
        const dx = px[j] - xi;
        const dy = py[j] - yi;
        const rr = ei + ext[j];
        if (!(dx * dx + dy * dy < rr * rr)) continue;
        if (pc >= this.pairI.length) this.grow();
        if (i < j) { this.pairI[pc] = i; this.pairJ[pc] = j; }
        else { this.pairI[pc] = j; this.pairJ[pc] = i; }
        pc++;
      }
    }
    this.pairCount = pc;
    return pc;
  }
}
