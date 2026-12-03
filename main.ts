// Nonogram solver: exact line solving by forward/backward dynamic programming,
// belief-propagation decimation, cell and whole-line depth-first search, and
// (as a last resort) simulated annealing on the cells decimation left unknown.
// Deterministic: no clock, no network, no unseeded randomness — the only
// pseudo-random draws come from a small generator seeded from the puzzle text,
// and every search is bounded by a fixed node/step count. Plain Node built-ins only.
//
//
// A grid is an Int8Array of width x height cells, row-major: 0 unknown, 1 filled, 2 empty.
// puzzle.txt: "<width> <height>", then one line of block lengths per row, then per column;
// an empty clue is "0". solution.txt: one line per row, '#' filled, '.' empty.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

type Puzzle = { width: number; height: number; rows: number[][]; cols: number[][] };

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const parts = lines[0].trim().split(/\s+/);
  const width = Number(parts[0]);
  const height = Number(parts[1]);
  const clue = (l: string): number[] => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows: number[][] = [];
  const cols: number[][] = [];
  for (let y = 0; y < height; y++) rows.push(clue(lines[1 + y]));
  for (let x = 0; x < width; x++) cols.push(clue(lines[1 + height + x]));
  return { width, height, rows, cols };
}

// ---- scratch buffers, reused so the hot loops allocate nothing -----------------
// Boolean DP tables are sized for the longest line (<= 70) and most blocks (<= 35).
const MAXL = 72;
const MAXK = 36;
const boolFwd = new Uint8Array(MAXK * (MAXL + 1));
const boolBwd = new Uint8Array(MAXK * (MAXL + 2));
const canEmpty = new Uint8Array(MAXL);
const fillMark = new Int32Array(MAXL + 1);
const lineBuf = new Int8Array(MAXL);
const lineOut = new Int8Array(MAXL);
const prefEmpty = new Int32Array(MAXL + 1);
const prefFilled = new Int32Array(MAXL + 1);

// One line solved exactly: every placement of the blocks consistent with the
// known cells is weighed; cells every placement agrees on are written to `out`.
// Returns false when no placement fits (a contradiction).
function solveLineBool(line: Int8Array, clue: number[], out: Int8Array): boolean {
  const L = line.length;
  const k = clue.length;
  const W1 = L + 1;
  for (let i = 0; i < L; i++) {
    prefEmpty[i + 1] = prefEmpty[i] + (line[i] === EMPTY ? 1 : 0);
    prefFilled[i + 1] = prefFilled[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a: number, b: number): boolean => prefEmpty[b] - prefEmpty[a] === 0;
  const noFilled = (a: number, b: number): boolean => prefFilled[b] - prefFilled[a] === 0;
  // Boundary cells the recurrences read but never write: fwd[j][0] is 0 for
  // j >= 1 (no block fits in zero cells) and bwd[j][L] is 0 for j < k (blocks
  // remain for an empty suffix). The scratch tables are reused across calls,
  // so these must be reset explicitly.
  for (let j = 1; j <= k; j++) boolFwd[j * W1] = 0;
  // fwd[j * W1 + i]: blocks 0..j-1 fit in [0, i).
  for (let i = 0; i <= L; i++) boolFwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let ok = boolFwd[base + i - 1] === 1 && line[i - 1] !== FILLED;
      const s = i - len;
      if (!ok && s >= 0 && noEmpty(s, i)) {
        if (j === 1) ok = boolFwd[s] === 1;
        else ok = s >= 1 && line[s - 1] !== FILLED && boolFwd[prev + s - 1] === 1;
      }
      boolFwd[base + i] = ok ? 1 : 0;
    }
  }
  if (boolFwd[k * W1 + L] !== 1) return false;
  // bwd[j * (L+2) + i]: blocks j..k-1 fit in [i, L).
  const W2 = L + 2;
  for (let j = 0; j < k; j++) boolBwd[j * W2 + L] = 0;
  for (let i = 0; i <= L; i++) boolBwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && boolBwd[j * W2 + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && noEmpty(i, e)) {
        if (j === k - 1) ok = boolBwd[k * W2 + e] === 1;
        else ok = e < L && line[e] !== FILLED && boolBwd[next + e + 1] === 1;
      }
      boolBwd[base + i] = ok ? 1 : 0;
    }
  }
  for (let c = 0; c < L; c++) {
    canEmpty[c] = 0;
    if (line[c] !== FILLED) {
      for (let j = 0; j <= k; j++) {
        if (boolFwd[j * W1 + c] === 1 && boolBwd[j * W2 + c + 1] === 1) { canEmpty[c] = 1; break; }
      }
    }
  }
  for (let c = 0; c <= L; c++) fillMark[c] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0 ? boolFwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && boolFwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? boolBwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && boolBwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      fillMark[s]++;
      fillMark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c];
    const f = run > 0;
    const e = canEmpty[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

// Line solving to a fixed point on `grid` (changed in place). Returns
// 'solved' | 'stuck' | 'contradiction'. `work` counts line solves spent.
// With seed cells, only those cells' rows and columns start dirty: use it
// when the grid is already at a fixed point except for the seeded cells.
function propagate(p: Puzzle, grid: Int8Array, seeds: number[] | null = null): { status: string; work: number } {
  const W = p.width;
  const H = p.height;
  const rowDirty = new Uint8Array(H);
  const colDirty = new Uint8Array(W);
  if (seeds === null) { rowDirty.fill(1); colDirty.fill(1); }
  else for (const cell of seeds) { rowDirty[(cell / W) | 0] = 1; colDirty[cell % W] = 1; }
  let work = 0;
  for (let more = true; more; ) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) { lineBuf[x] = grid[y * W + x]; if (lineBuf[x] === UNKNOWN) unknown++; }
      if (unknown === 0) continue;
      work++;
      if (!solveLineBool(lineBuf.subarray(0, W), p.rows[y], lineOut)) return { status: 'contradiction', work };
      for (let x = 0; x < W; x++) {
        if (lineOut[x] !== lineBuf[x]) { grid[y * W + x] = lineOut[x]; colDirty[x] = 1; more = true; }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) { lineBuf[y] = grid[y * W + x]; if (lineBuf[y] === UNKNOWN) unknown++; }
      if (unknown === 0) continue;
      work++;
      if (!solveLineBool(lineBuf.subarray(0, H), p.cols[x], lineOut)) return { status: 'contradiction', work };
      for (let y = 0; y < H; y++) {
        if (lineOut[y] !== lineBuf[y]) { grid[y * W + x] = lineOut[y]; rowDirty[y] = 1; more = true; }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return { status: 'stuck', work };
  return { status: verify(p, grid) ? 'solved' : 'contradiction', work };
}

// Whether a grid with no unknown cell satisfies every clue.
function verify(p: Puzzle, grid: Int8Array): boolean {
  const W = p.width;
  const H = p.height;
  const same = (a: number[], b: number[]): boolean => a.length === b.length && a.every((v, i) => v === b[i]);
  const clueOf = (cells: Int8Array): number[] => {
    const out: number[] = [];
    let run = 0;
    for (const c of cells) {
      if (c === FILLED) run++;
      else if (run > 0) { out.push(run); run = 0; }
    }
    if (run > 0) out.push(run);
    return out;
  };
  for (let y = 0; y < H; y++) if (!same(clueOf(grid.subarray(y * W, (y + 1) * W)), p.rows[y])) return false;
  for (let x = 0; x < W; x++) {
    const col = new Int8Array(H);
    for (let y = 0; y < H; y++) col[y] = grid[y * W + x];
    if (!same(clueOf(col), p.cols[x])) return false;
  }
  return true;
}

// ---- weighted line DP and belief propagation --------------------------------
// For a line, the forward/backward tables hold the total weight of the
// placements, where a placement's weight is the product of per-cell weights
// (wF for a filled cell, wE for an empty one). The cavity message for a cell
// is its marginal with that cell's own weight divided out, so messages do not
// feed back on themselves.
const wFwd = new Float64Array(MAXK * (MAXL + 1));
const wBwd = new Float64Array(MAXK * (MAXL + 2));
const wPrefF = new Float64Array(MAXL + 1);
const wPrefE = new Float64Array(MAXL + 1);
const wZeroF = new Int32Array(MAXL + 1);
const wZeroE = new Int32Array(MAXL + 1);
const cavOut = new Float64Array(MAXL);
const filledMassBuf = new Float64Array(MAXL);
const colBuf = new Int8Array(MAXL);

// Cavity messages for one line: out[c] is P(cell c filled) from this line alone,
// with cell c's own incoming weight removed. Returns false if no placement
// has positive weight (the line contradicts the known cells).
function lineCavity(line: Int8Array, clue: number[], wF: Float64Array, wE: Float64Array, out: Float64Array): boolean {
  const L = line.length;
  const k = clue.length;
  const W1 = L + 1;
  const W2 = L + 2;
  const okF = (i: number): boolean => line[i] !== EMPTY;
  const okE = (i: number): boolean => line[i] !== FILLED;
  // Prefix products of the weights (zeros replaced by 1, counted separately)
  // so a block's weight is a ratio of two prefix products, or 0. A cell that
  // is fixed the other way also counts as a zero for that weight.
  wPrefF[0] = 1; wZeroF[0] = 0;
  wPrefE[0] = 1; wZeroE[0] = 0;
  for (let i = 0; i < L; i++) {
    const fZero = line[i] === EMPTY || wF[i] === 0;
    const eZero = line[i] === FILLED || wE[i] === 0;
    wPrefF[i + 1] = wPrefF[i] * (fZero ? 1 : wF[i]);
    wZeroF[i + 1] = wZeroF[i] + (fZero ? 1 : 0);
    wPrefE[i + 1] = wPrefE[i] * (eZero ? 1 : wE[i]);
    wZeroE[i + 1] = wZeroE[i] + (eZero ? 1 : 0);
  }
  const blockW = (s: number, e: number): number => {
    if (wZeroF[e] - wZeroF[s] > 0) return 0;
    return wPrefF[e] / wPrefF[s];
  };
  const emptyW = (a: number, b: number): number => {
    if (wZeroE[b] - wZeroE[a] > 0) return 0;
    return wPrefE[b] / wPrefE[a];
  };
  // Boundary cells the recurrences read but never write (see solveLineBool):
  // fwd[j][0] is 0 for j >= 1 and bwd[j][L] is 0 for j < k.
  for (let j = 1; j <= k; j++) wFwd[j * W1] = 0;
  for (let j = 0; j < k; j++) wBwd[j * W2 + L] = 0;
  // fwd[j][i]: weight of the first j blocks in the first i cells.
  for (let i = 0; i <= L; i++) wFwd[i] = emptyW(0, i);
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let v = wFwd[base + i - 1] * (okE(i - 1) ? wE[i - 1] : 0);
      const s = i - len;
      if (s >= 0) {
        const bw = blockW(s, i);
        if (bw > 0) {
          let b = 0;
          if (j === 1) b = wFwd[s];
          else if (s >= 1) b = wFwd[prev + s - 1] * (okE(s - 1) ? wE[s - 1] : 0);
          v += b * bw;
        }
      }
      wFwd[base + i] = v;
    }
  }
  const total = wFwd[k * W1 + L];
  if (!(total > 0) || !isFinite(total)) return false;
  // bwd[j][i]: weight of blocks j..k-1 in [i, L).
  for (let i = 0; i <= L; i++) wBwd[k * W2 + i] = emptyW(i, L);
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let v = (okE(i) ? wE[i] : 0) * wBwd[j * W2 + i + 1];
      const e = i + len;
      if (e <= L) {
        const bw = blockW(i, e);
        if (bw > 0) {
          let b = 0;
          if (j === k - 1) b = wBwd[k * W2 + e];
          else if (e < L) b = (okE(e) ? wE[e] : 0) * wBwd[next + e + 1];
          v += b * bw;
        }
      }
      wBwd[base + i] = v;
    }
  }
  // Filled mass per cell: sum of the weights of the placements covering it.
  const filledMass = filledMassBuf.subarray(0, L);
  for (let c = 0; c < L; c++) filledMass[c] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      const bw = blockW(s, s + len);
      if (bw === 0) continue;
      const e = s + len;
      let left = 0;
      if (j === 0) left = wFwd[s];
      else if (s >= 1) left = wFwd[j * W1 + s - 1] * (okE(s - 1) ? wE[s - 1] : 0);
      if (left === 0) continue;
      let right = 0;
      if (j === k - 1) right = wBwd[k * W2 + e];
      else if (e < L) right = (okE(e) ? wE[e] : 0) * wBwd[(j + 1) * W2 + e + 1];
      if (right === 0) continue;
      const wgt = left * bw * right;
      for (let c = s; c < e; c++) filledMass[c] += wgt;
    }
  }
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) { out[c] = 1; continue; }
    if (line[c] === EMPTY) { out[c] = 0; continue; }
    const fm = filledMass[c];
    const a = fm / Math.max(wF[c], 1e-12);
    const b = (total - fm) / Math.max(wE[c], 1e-12);
    out[c] = a + b === 0 ? 0.5 : a / (a + b);
  }
  return true;
}

// Belief propagation between the row factors and the column factors of a
// puzzle. Messages are kept in `rMsg`/`cMsg` (warm-started across calls) and
// damped by one half each iteration. Returns the combined belief per cell, or
// null when a line contradicts the known cells.
function runBP(p: Puzzle, grid: Int8Array, iters: number, rMsg: Float64Array, cMsg: Float64Array): Float64Array | null {
  const W = p.width;
  const H = p.height;
  const wF = new Float64Array(MAXL);
  const wE = new Float64Array(MAXL);
  for (let it = 0; it < iters; it++) {
    let maxChange = 0;
    for (let y = 0; y < H; y++) {
      const line = grid.subarray(y * W, (y + 1) * W);
      for (let x = 0; x < W; x++) {
        if (line[x] === FILLED) { wF[x] = 1; wE[x] = 0; }
        else if (line[x] === EMPTY) { wF[x] = 0; wE[x] = 1; }
        else { const m = cMsg[y * W + x]; wF[x] = m; wE[x] = 1 - m; }
      }
      if (!lineCavity(line, p.rows[y], wF, wE, cavOut)) return null;
      for (let x = 0; x < W; x++) {
        const nv = 0.5 * rMsg[y * W + x] + 0.5 * cavOut[x];
        const d = Math.abs(nv - rMsg[y * W + x]);
        if (d > maxChange) maxChange = d;
        rMsg[y * W + x] = Math.min(0.999, Math.max(0.001, nv));
      }
    }
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) colBuf[y] = grid[y * W + x];
      for (let y = 0; y < H; y++) {
        if (colBuf[y] === FILLED) { wF[y] = 1; wE[y] = 0; }
        else if (colBuf[y] === EMPTY) { wF[y] = 0; wE[y] = 1; }
        else { const m = rMsg[y * W + x]; wF[y] = m; wE[y] = 1 - m; }
      }
      if (!lineCavity(colBuf.subarray(0, H), p.cols[x], wF, wE, cavOut)) return null;
      for (let y = 0; y < H; y++) {
        const nv = 0.5 * cMsg[y * W + x] + 0.5 * cavOut[y];
        const d = Math.abs(nv - cMsg[y * W + x]);
        if (d > maxChange) maxChange = d;
        cMsg[y * W + x] = Math.min(0.999, Math.max(0.001, nv));
      }
    }
    if (maxChange < 0.0005) break;
  }
  const belief = new Float64Array(W * H);
  for (let i = 0; i < W * H; i++) {
    const r = Math.min(0.999, Math.max(0.001, rMsg[i]));
    const c = Math.min(0.999, Math.max(0.001, cMsg[i]));
    const num = r * c;
    const den = num + (1 - r) * (1 - c);
    belief[i] = den === 0 ? 0.5 : num / den;
  }
  return belief;
}

// ---- solver: BP decimation, then depth-first search -------------------------
type DfsResult = Int8Array | null | 'BUDGET';

// The unknown cells whose belief is at least `threshold` sure, most confident
// first (ties by cell index, so the order is deterministic).
function confidentCells(grid: Int8Array, belief: Float64Array, threshold: number, limit: number): number[] {
  const cells: number[] = [];
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] !== UNKNOWN) continue;
    const b = belief[i];
    if (b >= threshold || b <= 1 - threshold) cells.push(i);
  }
  cells.sort((a, b) => {
    const ca = Math.max(belief[a], 1 - belief[a]);
    const cb = Math.max(belief[b], 1 - belief[b]);
    if (cb !== ca) return cb - ca;
    return a - b;
  });
  return cells.slice(0, limit);
}

// Rows and columns of a fully assigned grid whose runs do not match the clue.
function badLines(p: Puzzle, grid: Int8Array): { rows: number[]; cols: number[] } {
  const runs = (cells: number[]): number[] => {
    const r: number[] = [];
    let n = 0;
    for (const c of cells) { if (c === FILLED) n++; else if (n > 0) { r.push(n); n = 0; } }
    if (n > 0) r.push(n);
    return r;
  };
  const same = (a: number[], b: number[]): boolean => a.length === b.length && a.every((v, i) => v === b[i]);
  const rows: number[] = [];
  const cols: number[] = [];
  const line: number[] = [];
  for (let y = 0; y < p.height; y++) {
    for (let x = 0; x < p.width; x++) line[x] = grid[y * p.width + x];
    if (!same(runs(line.slice(0, p.width)), p.rows[y])) rows.push(y);
  }
  for (let x = 0; x < p.width; x++) {
    for (let y = 0; y < p.height; y++) line[y] = grid[y * p.width + x];
    if (!same(runs(line.slice(0, p.height)), p.cols[x])) cols.push(x);
  }
  return { rows, cols };
}

// The decimated grid and the annealing best grid of the most recent attempt,
// used by the outer driver to find suspect cells for a restart.
let lastDecGrid: Int8Array | null = null;
let lastAttemptAbortedIdentical = false;
let lastSaBest: Int8Array | null = null;

function solveAttempt(p: Puzzle, seed: number, forced: [number, number][] | null, light = false, densOverride: number | null = null, prevDecs: Int8Array[] | null = null): Int8Array {
  const W = p.width;
  const H = p.height;
  const N = W * H;
  const grid = new Int8Array(N);
  if (forced !== null) for (const [cell, val] of forced) grid[cell] = val;
  let r = propagate(p, grid);
  if (r.status !== 'stuck') return grid;
  let filled = 0;
  for (const row of p.rows) for (const b of row) filled += b;
  const dens = densOverride !== null ? densOverride : Math.min(0.95, Math.max(0.05, filled / N));
  const rMsg = new Float64Array(N).fill(dens);
  const cMsg = new Float64Array(N).fill(dens);
  let nodeBudget = N <= 1000 ? 600 : N <= 2500 ? 500 : 600;
  let nodes = 0;

  const decThreshold = 0.9999;
  const decBatch = 32;
  // Decimation: fix the cells belief propagation is surest about, in small
  // batches, re-running propagation after each batch. A batch that
  // contradicts is undone and retried one cell at a time.
  let decRounds = 0;
  for (let round = 0; round < 80; round++) {
    decRounds = round + 1;
    const belief = runBP(p, grid, 10, rMsg, cMsg);
    if (belief === null) { if (DEBUG) console.error('  decimation: BP contradiction at round', round); break; }
    const batch = confidentCells(grid, belief, decThreshold, decBatch);
    if (batch.length === 0) break;
    const snapshot = grid.slice();
    for (const cell of batch) grid[cell] = belief[cell] > 0.5 ? FILLED : EMPTY;
    r = propagate(p, grid, batch);
    if (r.status === 'solved') return grid;
    if (r.status === 'contradiction') {
      grid.set(snapshot);
      const cell = batch[0];
      const first = belief[cell] > 0.5 ? FILLED : EMPTY;
      grid[cell] = first;
      r = propagate(p, grid, [cell]);
      if (r.status === 'contradiction') {
        grid.set(snapshot);
        grid[cell] = first === FILLED ? EMPTY : FILLED;
        r = propagate(p, grid, [cell]);
        if (r.status === 'contradiction') { grid.set(snapshot); break; }
      }
      if (r.status === 'solved') return grid;
    }
  }

  // One trial: set a cell and propagate from it (the grid is already at a
  // fixed point except for that cell, so only its row and column restart).
  const trial = (g: Int8Array, cell: number, val: number): { status: string; grid: Int8Array } => {
    const gg = g.slice();
    gg[cell] = val;
    const r = propagate(p, gg, [cell]);
    return { status: r.status, grid: gg };
  };
  let probeTrials = 0;
  let probeBudget = 4000;

  // Depth-first search with backtracking. Branch on the most confident
  // unknown cell; belief propagation runs (warm-started) near the root and
  // the parent's belief is reused deeper down. Before branching, a node
  // probes a few cells both ways: a side that contradicts forces the other
  // value, and cells both sides agree on are forced too.
  const dfs = (g: Int8Array, rm: Float64Array, cm: Float64Array, depth: number, beliefIn: Float64Array | null, seeds: number[] | null): DfsResult => {
    if (++nodes > nodeBudget) return 'BUDGET';
    const pr = propagate(p, g, seeds);
    if (pr.status === 'solved') return g;
    if (pr.status === 'contradiction') return null;
    let belief: Float64Array | null = beliefIn;
    if (depth <= 3) {
      belief = runBP(p, g, depth === 0 ? 10 : 4, rm, cm);
      if (belief !== null) {
        for (let round = 0; round < 3; round++) {
          const batch = confidentCells(g, belief, 0.9999, 16);
          if (batch.length === 0) break;
          for (const cell of batch) g[cell] = belief[cell] > 0.5 ? FILLED : EMPTY;
          const q = propagate(p, g, batch);
          if (q.status === 'solved') return g;
          if (q.status === 'contradiction') return null;
          belief = runBP(p, g, 4, rm, cm);
          if (belief === null) break;
        }
      }
    }
    // Probing.
    for (let probeRound = 0; probeRound < 2 && probeTrials < probeBudget; probeRound++) {
      // Candidate cells: the unknowns of the row and the column with the
      // fewest unknowns, in index order.
      let bestRow = -1, bestRowN = Infinity, bestCol = -1, bestColN = Infinity;
      for (let y = 0; y < H; y++) { let n = 0; for (let x = 0; x < W; x++) if (g[y * W + x] === UNKNOWN) n++; if (n > 0 && n < bestRowN) { bestRowN = n; bestRow = y; } }
      for (let x = 0; x < W; x++) { let n = 0; for (let y = 0; y < H; y++) if (g[y * W + x] === UNKNOWN) n++; if (n > 0 && n < bestColN) { bestColN = n; bestCol = x; } }
      const candSet = new Set<number>();
      if (bestRow >= 0) for (let x = 0; x < W; x++) if (g[bestRow * W + x] === UNKNOWN) candSet.add(bestRow * W + x);
      if (bestCol >= 0) for (let y = 0; y < H; y++) if (g[y * W + bestCol] === UNKNOWN) candSet.add(y * W + bestCol);
      const cands = [...candSet].slice(0, 24);
      if (cands.length === 0) break;
      let changed = false;
      const changedCells: number[] = [];
      for (const c of cands) {
        if (probeTrials + 2 > probeBudget) break;
        probeTrials += 2;
        const a = trial(g, c, FILLED);
        const b = trial(g, c, EMPTY);
        if (a.status === 'contradiction' && b.status === 'contradiction') return null;
        if (a.status === 'solved') return a.grid;
        if (b.status === 'solved') return b.grid;
        if (a.status === 'contradiction') { g[c] = EMPTY; changedCells.push(c); changed = true; break; }
        if (b.status === 'contradiction') { g[c] = FILLED; changedCells.push(c); changed = true; break; }
        for (let i = 0; i < g.length; i++) {
          if (g[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) { g[i] = a.grid[i]; changedCells.push(i); changed = true; }
        }
        if (changed) break;
      }
      if (!changed) break;
      const q = propagate(p, g, changedCells);
      if (q.status === 'solved') return g;
      if (q.status === 'contradiction') return null;
      if (depth <= 3) {
        belief = runBP(p, g, 4, rm, cm);
        if (belief !== null) {
          const batch = confidentCells(g, belief, 0.9999, 16);
          if (batch.length > 0) {
            for (const cell of batch) g[cell] = belief[cell] > 0.5 ? FILLED : EMPTY;
            const q2 = propagate(p, g, batch);
            if (q2.status === 'solved') return g;
            if (q2.status === 'contradiction') return null;
          }
        }
      }
    }
    // Branch cell: the most confident unknown cell, else the first unknown
    // cell of the line with the fewest unknowns.
    let cell = -1;
    if (belief !== null) {
      let bestConf = -1;
      for (let i = 0; i < g.length; i++) {
        if (g[i] !== UNKNOWN) continue;
        const conf = Math.max(belief[i], 1 - belief[i]);
        if (conf > bestConf) { bestConf = conf; cell = i; }
      }
    }
    if (cell < 0) {
      let bestCount = Infinity;
      for (let y = 0; y < H; y++) {
        let n = 0;
        let first = -1;
        for (let x = 0; x < W; x++) if (g[y * W + x] === UNKNOWN) { n++; if (first < 0) first = y * W + x; }
        if (n > 0 && n < bestCount) { bestCount = n; cell = first; }
      }
      for (let x = 0; x < W; x++) {
        let n = 0;
        let first = -1;
        for (let y = 0; y < H; y++) if (g[y * W + x] === UNKNOWN) { n++; if (first < 0) first = y * W + x; }
        if (n > 0 && n < bestCount) { bestCount = n; cell = first; }
      }
    }
    if (cell < 0) return null;
    const firstVal = belief !== null && belief[cell] < 0.5 ? EMPTY : FILLED;
    for (const v of [firstVal, firstVal === FILLED ? EMPTY : FILLED]) {
      const child = g.slice();
      child[cell] = v;
      const res = dfs(child, rm.slice(), cm.slice(), depth + 1, belief, [cell]);
      if (res !== null) return res;
    }
    return null;
  };

  let unkAfterDec = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) unkAfterDec++;
  lastAttemptAbortedIdentical = false;
  if (prevDecs !== null) {
    for (const prevDec of prevDecs) {
      let same = prevDec.length === grid.length;
      if (same) for (let i = 0; i < grid.length; i++) if (prevDec[i] !== grid[i]) { same = false; break; }
      if (same) { lastAttemptAbortedIdentical = true; return grid; }
    }
  }
  if (unkAfterDec > 500) { nodeBudget = 200; probeBudget = 1000; }
  // Pass a copy: the search mutates its grid in place, and the decimated
  // grid must stay pristine for the annealing phase below.
  lastDecGrid = grid.slice();
  const solved = dfs(grid.slice(), rMsg, cMsg, 0, null, null);
  if (DEBUG) console.error('  decimation rounds', decRounds, 'unknowns after decimation', unkAfterDec, 'dfs nodes', nodes, 'result', solved === 'BUDGET' ? 'BUDGET' : solved ? 'SOLVED' : 'FAIL');
  if (solved !== null && solved !== 'BUDGET') return solved;
  if (light) return grid;
  // Placement-set search on the decimated grid: exact, and far cheaper per
  // node than line solving from scratch, because each line's placements are
  // kept as BigInt masks and pruned by arc consistency. This is what cracks
  // cores like i008, whose lines have only a handful of placements each
  // after decimation (24 nodes, ~0.1 s) but defeat cell branching and
  // annealing. Skipped when a line has too many placements to enumerate.
  placeDfsNodes = 0;
  const placeSolved = placeDfs(p, grid.slice(), 1500, null);
  if (DEBUG) console.error('  place-dfs nodes', placeDfsNodes, 'result', placeSolved === 'BUDGET' ? 'BUDGET' : placeSolved ? 'SOLVED' : 'FAIL');
  if (placeSolved !== null && placeSolved !== 'BUDGET') return placeSolved;
  // Whole-line branching on the decimated grid: exact, and strong where
  // cell branching stalls because the remaining lines have few placements.
  lineDfsNodes = 0;
  const lineBudget = 500;
  const lineSolved = lineDfs(p, grid.slice(), lineBudget, null, null);
  if (DEBUG) console.error('  line-dfs nodes', lineDfsNodes, 'result', lineSolved === 'BUDGET' ? 'BUDGET' : lineSolved ? 'SOLVED' : 'FAIL');
  if (lineSolved !== null && lineSolved !== 'BUDGET') return lineSolved;
  // Last resort for a puzzle the exact search could not finish: anneal the
  // cells decimation left unknown, with the decided cells held fixed.
  const sa = anneal(p, grid, seed);
  lastSaBest = sa;
  if (DEBUG) console.error('  anneal result', verify(p, sa) ? 'SOLVED' : 'FAIL');
  if (verify(p, sa)) return sa;
  // Guided placement search: same exact search, with placements ordered by
  // agreement with the annealing best grid, which is usually only a few
  // cells off. Start from the decimated grid (anneal mutates its input
  // grid in place).
  placeDfsNodes = 0;
  const guidedPlace = placeDfs(p, lastDecGrid !== null ? lastDecGrid.slice() : grid.slice(), 1500, sa);
  if (DEBUG) console.error('  guided place-dfs nodes', placeDfsNodes, 'result', guidedPlace === 'BUDGET' ? 'BUDGET' : guidedPlace ? 'SOLVED' : 'FAIL');
  if (guidedPlace !== null && guidedPlace !== 'BUDGET') return guidedPlace;
  // Guided line search: order each line's placements by agreement with the
  // annealing best grid, which is usually only a few cells off, so the
  // search follows it and backtracks only where it is wrong. Start from the
  // decimated grid (anneal mutates its input grid in place).
  lineDfsNodes = 0;
  const guided = lineDfs(p, lastDecGrid !== null ? lastDecGrid.slice() : grid.slice(), 1000, null, sa);
  if (DEBUG) console.error('  guided line-dfs nodes', lineDfsNodes, 'result', guided === 'BUDGET' ? 'BUDGET' : guided ? 'SOLVED' : 'FAIL');
  if (guided !== null && guided !== 'BUDGET') return guided;
  // No solution found within the budget: return the decimated grid; unknown
  // cells are written as empty, which is at least a validly formatted answer.
  return grid;
}

// ---- simulated annealing on the remaining unknown cells -------------------
// The cost of a line is its minimum Hamming distance to a placement that
// satisfies its clue (0 exactly when the line is satisfied), so a total cost
// of 0 is a solution. Flipping one cell only changes its row and column, so
// only those two lines are re-scored per step. The random draws come from a
// small deterministic generator seeded from the puzzle text, and the step
// count is fixed, so two runs agree byte for byte.

const saDp = new Float64Array(MAXK * (MAXL + 1));
const saPref1 = new Int32Array(MAXL + 1);
const saPref0 = new Int32Array(MAXL + 1);

function lineCostDP(line: Int8Array, clue: number[]): number {
  const L = line.length;
  const k = clue.length;
  const W = L + 1;
  const INF = 1e9;
  saPref1[0] = 0;
  saPref0[0] = 0;
  for (let i = 0; i < L; i++) {
    saPref1[i + 1] = saPref1[i] + (line[i] === FILLED ? 1 : 0);
    saPref0[i + 1] = saPref0[i] + (line[i] === EMPTY ? 1 : 0);
  }
  for (let i = 0; i <= L; i++) saDp[i] = saPref1[i];
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W;
    const prev = (j - 1) * W;
    // dp[j][0]: placing j blocks in zero cells is impossible.
    saDp[base] = INF;
    for (let i = 1; i <= L; i++) {
      let v = saDp[base + i - 1] + (line[i - 1] === FILLED ? 1 : 0);
      const s = i - len;
      if (s >= 0) {
        const blockCost = saPref0[i] - saPref0[s];
        let b = 0;
        if (j === 1) b = saPref1[s];
        else b = s >= 1 ? saDp[prev + s - 1] + (line[s - 1] === FILLED ? 1 : 0) : INF;
        const cand = b + blockCost;
        if (cand < v) v = cand;
      }
      saDp[base + i] = v;
    }
  }
  return saDp[k * W + L];
}

function hashText(s: string): number {
  let h = 2166136261;
  for (let i = 0; i < s.length; i++) { h ^= s.charCodeAt(i); h = Math.imul(h, 16777619); }
  return h >>> 0;
}

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// Anneal the unknown cells of `grid` (fixed cells are constants). Returns the
// best grid found (a solution when one is found; the caller verifies).
function anneal(p: Puzzle, grid: Int8Array, seed: number): Int8Array | null {
  const W = p.width;
  const H = p.height;
  const vars: number[] = [];
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) { vars.push(i); grid[i] = EMPTY; }
  if (vars.length === 0 || vars.length > 800) return grid;
  const rowLine = new Int8Array(W);
  const colLine = new Int8Array(H);
  const rowCosts = new Float64Array(H);
  const colCosts = new Float64Array(W);
  const rowCost = (y: number): number => {
    for (let x = 0; x < W; x++) rowLine[x] = grid[y * W + x];
    return lineCostDP(rowLine, p.rows[y]);
  };
  const colCost = (x: number): number => {
    for (let y = 0; y < H; y++) colLine[y] = grid[y * W + x];
    return lineCostDP(colLine, p.cols[x]);
  };
  const totalCost = (): number => {
    let t = 0;
    for (let y = 0; y < H; y++) { rowCosts[y] = rowCost(y); t += rowCosts[y]; }
    for (let x = 0; x < W; x++) { colCosts[x] = colCost(x); t += colCosts[x]; }
    return t;
  };
  let total = totalCost();
  let best = total;
  let bestGrid = grid.slice();
  const CYCLES = 2;
  const STEPS = 25000;
  for (let cycle = 0; cycle < CYCLES; cycle++) {
    const rng = mulberry32((seed ^ Math.imul(cycle + 1, 0x9e3779b9)) >>> 0);
    grid.set(bestGrid);
    total = totalCost();
    for (let step = 0; step < STEPS; step++) {
      const T = 2.0 * Math.pow(0.02 / 2.0, step / STEPS);
      const c1 = vars[Math.floor(rng() * vars.length)];
      const y1 = (c1 / W) | 0;
      const x1 = c1 % W;
      let c2 = -1, y2 = -1, x2 = -1;
      if (rng() < 0.1) {
        c2 = vars[Math.floor(rng() * vars.length)];
        if (c2 !== c1) { y2 = (c2 / W) | 0; x2 = c2 % W; } else c2 = -1;
      }
      const oldR1 = rowCosts[y1], oldC1 = colCosts[x1];
      const oldR2 = y2 >= 0 && y2 !== y1 ? rowCosts[y2] : 0;
      const oldC2 = x2 >= 0 && x2 !== x1 ? colCosts[x2] : 0;
      const oldC = oldR1 + oldC1 + oldR2 + oldC2;
      grid[c1] = 3 - grid[c1];
      if (c2 >= 0) grid[c2] = 3 - grid[c2];
      let newC = (rowCosts[y1] = rowCost(y1)) + (colCosts[x1] = colCost(x1));
      if (y2 >= 0 && y2 !== y1) newC += (rowCosts[y2] = rowCost(y2));
      if (x2 >= 0 && x2 !== x1) newC += (colCosts[x2] = colCost(x2));
      const delta = newC - oldC;
      if (delta <= 0 || rng() < Math.exp(-delta / T)) {
        total += delta;
        if (total < best) {
          best = total;
          bestGrid = grid.slice();
          if (total === 0 && verify(p, grid)) return grid;
        }
      } else {
        grid[c1] = 3 - grid[c1];
        if (c2 >= 0) grid[c2] = 3 - grid[c2];
        rowCosts[y1] = oldR1; colCosts[x1] = oldC1;
        if (y2 >= 0 && y2 !== y1) rowCosts[y2] = oldR2;
        if (x2 >= 0 && x2 !== x1) colCosts[x2] = oldC2;
      }
    }
    if (best === 0) break;
    if (DEBUG) console.error('  anneal cycle', cycle, 'best', best);
  }
  // Polish the best grid found: steepest descent on single flips, then an
  // exhaustive pair flip over the cells of the lines that are still wrong.
  grid.set(bestGrid);
  total = totalCost();
  for (let iter = 0; iter < 100 && total > 0; iter++) {
    let bestDelta = 0, bestCell = -1;
    for (const cell of vars) {
      const y = (cell / W) | 0, x = cell % W;
      const oldC = rowCosts[y] + colCosts[x];
      grid[cell] = 3 - grid[cell];
      const newC = rowCost(y) + colCost(x);
      grid[cell] = 3 - grid[cell];
      if (newC - oldC < bestDelta) { bestDelta = newC - oldC; bestCell = cell; }
    }
    if (bestCell < 0) break;
    const y = (bestCell / W) | 0, x = bestCell % W;
    grid[bestCell] = 3 - grid[bestCell];
    rowCosts[y] = rowCost(y); colCosts[x] = colCost(x);
    total += bestDelta;
    if (total === 0 && verify(p, grid)) return grid;
  }
  if (total > 0) {
    if (DEBUG) console.error('  anneal polish start cost', total);
    // Cells of the lines that are still wrong.
    const candSet = new Set<number>();
    for (let y = 0; y < H; y++) if (rowCosts[y] > 0) for (const cell of vars) if ((cell / W | 0) === y) candSet.add(cell);
    for (let x = 0; x < W; x++) if (colCosts[x] > 0) for (const cell of vars) if (cell % W === x) candSet.add(cell);
    const cands = [...candSet];
    outer: for (let a = 0; a < cands.length; a++) {
      for (let b = a + 1; b < cands.length; b++) {
        const c1 = cands[a], c2 = cands[b];
        const y1 = (c1 / W) | 0, x1 = c1 % W, y2 = (c2 / W) | 0, x2 = c2 % W;
        const lines: number[] = [];
        if (lines.indexOf(y1) < 0) lines.push(y1);
        if (y2 !== y1 && lines.indexOf(y2) < 0) lines.push(y2);
        const cols: number[] = [];
        if (cols.indexOf(x1) < 0) cols.push(x1);
        if (x2 !== x1 && cols.indexOf(x2) < 0) cols.push(x2);
        let oldC = 0;
        for (const y of lines) oldC += rowCosts[y];
        for (const x of cols) oldC += colCosts[x];
        grid[c1] = 3 - grid[c1]; grid[c2] = 3 - grid[c2];
        let newC = 0;
        for (const y of lines) newC += rowCost(y);
        for (const x of cols) newC += colCost(x);
        grid[c1] = 3 - grid[c1]; grid[c2] = 3 - grid[c2];
        if (total + (newC - oldC) === 0) {
          grid[c1] = 3 - grid[c1]; grid[c2] = 3 - grid[c2];
          if (verify(p, grid)) return grid;
          grid[c1] = 3 - grid[c1]; grid[c2] = 3 - grid[c2];
          break outer;
        }
      }
    }
  }
  grid.set(bestGrid);
  return grid;
}

function solvePuzzle(p: Puzzle, seed: number): Int8Array {
  const first = solveAttempt(p, seed, null);
  if (verify(p, first)) return first;
  const firstDec = lastDecGrid !== null ? lastDecGrid.slice() : null;
  // Suspect restart: if the best annealing result is only a few lines off,
  // a cell decimation fixed the wrong way is the likely cause. One wrong
  // cell breaks exactly its row and its column, so it sits at an
  // intersection of a bad row and a bad column. Retry the whole pipeline
  // with each such fixed cell flipped, a few at most.
  const saBest = lastSaBest;
  const decGrid = lastDecGrid;
  if (saBest !== null && decGrid !== null) {
    const bad = badLines(p, saBest);
    if (bad.rows.length > 0 && bad.cols.length > 0 && bad.rows.length + bad.cols.length <= 12) {
      const suspects: number[] = [];
      for (const y of bad.rows) for (const x of bad.cols) {
        const cell = y * p.width + x;
        if (decGrid[cell] !== UNKNOWN && suspects.indexOf(cell) < 0) suspects.push(cell);
      }
      for (const cell of suspects.slice(0, 1)) {
        const flipped = decGrid[cell] === FILLED ? EMPTY : FILLED;
        if (DEBUG) console.error('  suspect restart: cell', cell % p.width, (cell / p.width) | 0, 'flipped to', flipped === FILLED ? '#' : '.');
        // Light retry: decimation + cell search only. If the flipped cell
        // was the error, the puzzle should now fall to those alone.
        const retry = solveAttempt(p, seed, [[cell, flipped]], true);
        if (verify(p, retry)) return retry;
      }
    }
  }
  // Retries with low initial belief-propagation densities. A low-density
  // start changes which cells decimation fixes first, and rescues puzzles
  // whose normal decimation breaks on a joint inconsistency (fresh set 2's
  // i010 is solved at 0.3, fresh set 4's i009 at 0.2; densities 0.2-0.35
  // all work on the first, 0.45+ on neither). Each retry is skipped at
  // once if its decimation comes out identical to an earlier attempt's.
  if (DEBUG) console.error('  density-0.3 retry');
  const retry = solveAttempt(p, seed, null, false, 0.3, firstDec !== null ? [firstDec] : null);
  if (verify(p, retry)) return retry;
  const retryDec = lastDecGrid !== null ? lastDecGrid.slice() : null;
  const prevs: Int8Array[] = [];
  if (firstDec !== null) prevs.push(firstDec);
  if (retryDec !== null) prevs.push(retryDec);
  if (lastAttemptAbortedIdentical) {
    if (DEBUG) console.error('  density-0.2 retry skipped: 0.3 retry decimation was identical');
    return first;
  }
  // Also skip the 0.2 retry when the 0.3 retry's decimation barely moved
  // (a handful of cells): the low-density variants only rescue puzzles
  // whose decimation changes a lot (fresh set 4 i009: 1019 -> 375
  // unknowns), and a near-identical decimation fails the same way, so
  // the extra attempt only burns time on an already-failing puzzle.
  if (retryDec !== null && firstDec !== null && retryDec.length === firstDec.length) {
    let dist = 0;
    for (let i = 0; i < firstDec.length && dist <= 5; i++) if (retryDec[i] !== firstDec[i]) dist++;
    if (dist <= 5) {
      if (DEBUG) console.error('  density-0.2 retry skipped: 0.3 retry decimation moved only', dist, 'cells');
      return first;
    }
  }
  if (DEBUG) console.error('  density-0.2 retry');
  const retry2 = solveAttempt(p, seed, null, false, 0.2, prevs);
  if (verify(p, retry2)) return retry2;
  return first;
}

// ---- line-placement depth-first search --------------------------------------
// An exact search that branches on a whole line instead of one cell: pick the
// line with the fewest consistent placements (counted by a DP, capped), try
// each placement, and propagate to a fixed point after each choice. On a
// decimated grid the placement counts are small, so this closes cores that
// cell branching and annealing both stall on.
const cntDp = new Float64Array(MAXK * (MAXL + 1));
const cntPrefE = new Int32Array(MAXL + 1);
const cntPrefF = new Int32Array(MAXL + 1);

function countPlacements(line: Int8Array, clue: number[], cap: number): number {
  const L = line.length;
  const k = clue.length;
  const W = L + 1;
  cntPrefE[0] = 0;
  cntPrefF[0] = 0;
  for (let i = 0; i < L; i++) {
    cntPrefE[i + 1] = cntPrefE[i] + (line[i] === EMPTY ? 1 : 0);
    cntPrefF[i + 1] = cntPrefF[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a: number, b: number): boolean => cntPrefE[b] - cntPrefE[a] === 0;
  const noFilled = (a: number, b: number): boolean => cntPrefF[b] - cntPrefF[a] === 0;
  for (let i = 0; i <= L; i++) cntDp[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W;
    const prev = (j - 1) * W;
    // cntDp[j][0]: no block fits in zero cells.
    cntDp[base] = 0;
    for (let i = 1; i <= L; i++) {
      let v = line[i - 1] !== FILLED ? cntDp[base + i - 1] : 0;
      const s = i - len;
      if (s >= 0 && noEmpty(s, i)) {
        let b = 0;
        if (j === 1) b = cntDp[s];
        else if (s >= 1 && line[s - 1] !== FILLED) b = cntDp[prev + s - 1];
        v += b;
      }
      cntDp[base + i] = v > cap ? cap + 1 : v;
    }
  }
  return cntDp[k * W + L];
}

const enumCur = new Int8Array(MAXL);

function enumPlacements(line: Int8Array, clue: number[], cap: number): Int8Array[] | null {
  const L = line.length;
  const k = clue.length;
  const out: Int8Array[] = [];
  const rec = (j: number, pos: number): void => {
    if (out.length >= cap) return;
    if (j === k) {
      for (let i = pos; i < L; i++) if (line[i] === FILLED) return;
      out.push(enumCur.slice(0, L));
      return;
    }
    const len = clue[j];
    let need = 0;
    for (let t = j; t < k; t++) need += clue[t] + (t > j ? 1 : 0);
    for (let s = pos; s + need <= L; s++) {
      let ok = true;
      for (let i = pos; i < s; i++) if (line[i] === FILLED) { ok = false; break; }
      if (!ok) break;
      for (let i = s; i < s + len; i++) if (line[i] === EMPTY) { ok = false; break; }
      if (!ok) { if (line[s] === FILLED) break; continue; }
      if (s + len < L && line[s + len] === FILLED) continue;
      for (let i = s; i < s + len; i++) enumCur[i] = FILLED;
      rec(j + 1, s + len + 1);
      for (let i = s; i < s + len; i++) enumCur[i] = line[i] === FILLED ? FILLED : EMPTY;
      if (out.length >= cap) return;
      if (line[s] === FILLED) break;
    }
  };
  for (let i = 0; i < L; i++) enumCur[i] = line[i] === FILLED ? FILLED : EMPTY;
  rec(0, 0);
  return out.length >= cap ? null : out;
}

let lineDfsNodes = 0;
const lineDfsBuf = new Int8Array(MAXL);

function lineDfs(p: Puzzle, g: Int8Array, nodeBudget: number, seeds: number[] | null, guide: Int8Array | null): DfsResult {
  if (++lineDfsNodes > nodeBudget) return 'BUDGET';
  const pr = propagate(p, g, seeds);
  if (pr.status === 'solved') return g;
  if (pr.status === 'contradiction') return null;
  const W = p.width;
  const H = p.height;
  const lineBuf = lineDfsBuf;
  let bestIsRow = true;
  let bestIdx = -1;
  let bestN = Infinity;
  for (let y = 0; y < H; y++) {
    let unk = 0;
    for (let x = 0; x < W; x++) if (g[y * W + x] === UNKNOWN) unk++;
    if (unk === 0) continue;
    for (let x = 0; x < W; x++) lineBuf[x] = g[y * W + x];
    const n = countPlacements(lineBuf.subarray(0, W), p.rows[y], 1000);
    if (n > 1 && n < bestN) { bestN = n; bestIsRow = true; bestIdx = y; }
  }
  for (let x = 0; x < W; x++) {
    let unk = 0;
    for (let y = 0; y < H; y++) if (g[y * W + x] === UNKNOWN) unk++;
    if (unk === 0) continue;
    for (let y = 0; y < H; y++) lineBuf[y] = g[y * W + x];
    const n = countPlacements(lineBuf.subarray(0, H), p.cols[x], 1000);
    if (n > 1 && n < bestN) { bestN = n; bestIsRow = false; bestIdx = x; }
  }
  if (bestIdx < 0) return null;
  let placements: Int8Array[] | null;
  const lineCells: number[] = [];
  if (bestIsRow) {
    for (let x = 0; x < W; x++) { lineBuf[x] = g[bestIdx * W + x]; lineCells.push(bestIdx * W + x); }
    placements = enumPlacements(lineBuf.subarray(0, W), p.rows[bestIdx], bestN + 1);
  } else {
    for (let y = 0; y < H; y++) { lineBuf[y] = g[y * W + bestIdx]; lineCells.push(y * W + bestIdx); }
    placements = enumPlacements(lineBuf.subarray(0, H), p.cols[bestIdx], bestN + 1);
  }
  if (placements === null) return null;
  // With a guide grid (e.g. the annealing best), try first the placements
  // that agree with it most: the guide is usually only a few cells off, so
  // the search follows it and backtracks only where it is wrong.
  let order: number[] = [];
  for (let i = 0; i < placements.length; i++) order.push(i);
  if (guide !== null) {
    const score = (pl: Int8Array): number => {
      let s = 0;
      if (bestIsRow) { for (let x = 0; x < W; x++) if (pl[x] === guide[bestIdx * W + x]) s++; }
      else { for (let y = 0; y < H; y++) if (pl[y] === guide[y * W + bestIdx]) s++; }
      return s;
    };
    order.sort((a, b) => score(placements[b]) - score(placements[a]));
  }
  for (const oi of order) {
    const placement = placements[oi];
    const gg = g.slice();
    if (bestIsRow) { for (let x = 0; x < W; x++) gg[bestIdx * W + x] = placement[x]; }
    else { for (let y = 0; y < H; y++) gg[y * W + bestIdx] = placement[y]; }
    const r = lineDfs(p, gg, nodeBudget, lineCells, guide);
    if (r === 'BUDGET') return 'BUDGET';
    if (r !== null) return r;
  }
  return null;
}

// ---- placement-set depth-first search ---------------------------------------
// An exact search over whole-line placements, kept as BigInt filled-masks.
// State: for every row and column, the list of placements still consistent
// with the known cells. Propagation filters those lists against the known
// cells and fixes any cell every remaining placement of a line agrees on
// (or no placement of a line allows). Branch on the line with the fewest
// placements (> 1); with a guide grid, try first the placements that agree
// with it most. All orders are deterministic; the search is bounded by a
// fixed node count, never the clock. Returns the solved grid, null when the
// whole tree was searched without one, or 'BUDGET' when the node budget ran
// out. A line with more than PLACE_CAP placements makes the whole search
// return null (too big to enumerate); the caller falls through to the other
// finishers.
const PLACE_CAP = 5000;
let placeDfsNodes = 0;

function enumPlaceMasks(line: Int8Array, clue: number[], cap: number): bigint[] | null {
  const L = line.length;
  const k = clue.length;
  const out: bigint[] = [];
  const rec = (j: number, pos: number, mask: bigint): void => {
    if (out.length >= cap) return;
    if (j === k) {
      for (let i = pos; i < L; i++) if (line[i] === FILLED) return;
      out.push(mask);
      return;
    }
    const len = clue[j];
    let need = 0;
    for (let t = j; t < k; t++) need += clue[t] + (t > j ? 1 : 0);
    for (let s = pos; s + need <= L; s++) {
      let ok = true;
      for (let i = pos; i < s; i++) if (line[i] === FILLED) { ok = false; break; }
      if (!ok) break;
      for (let i = s; i < s + len; i++) if (line[i] === EMPTY) { ok = false; break; }
      if (!ok) { if (line[s] === FILLED) break; continue; }
      if (s + len < L && line[s + len] === FILLED) continue;
      let m = mask;
      for (let i = s; i < s + len; i++) m |= 1n << BigInt(i);
      rec(j + 1, s + len + 1, m);
      if (out.length >= cap) return;
      if (line[s] === FILLED) break;
    }
  };
  rec(0, 0, 0n);
  return out.length >= cap ? null : out;
}

// Filter the placement lists against the known cells and fix forced cells,
// to a fixed point. Returns false on contradiction. `rm`/`cm` are mutated.
function placePropagate(p: Puzzle, g: Int8Array, rm: bigint[][], cm: bigint[][]): boolean {
  const W = p.width;
  const H = p.height;
  for (let iter = 0; iter < 500; iter++) {
    let changed = false;
    for (let y = 0; y < H; y++) {
      let fb = 0n;
      let eb = 0n;
      for (let i = 0; i < W; i++) {
        const v = g[y * W + i];
        if (v === FILLED) fb |= 1n << BigInt(i);
        else if (v === EMPTY) eb |= 1n << BigInt(i);
      }
      const kept = rm[y].filter((m) => (m & fb) === fb && (m & eb) === 0n);
      if (kept.length === 0) return false;
      if (kept.length !== rm[y].length) { rm[y] = kept; changed = true; }
    }
    for (let x = 0; x < W; x++) {
      let f = 0n;
      let e = 0n;
      for (let y = 0; y < H; y++) {
        const v = g[y * W + x];
        if (v === FILLED) f |= 1n << BigInt(y);
        else if (v === EMPTY) e |= 1n << BigInt(y);
      }
      const kept = cm[x].filter((m) => (m & f) === f && (m & e) === 0n);
      if (kept.length === 0) return false;
      if (kept.length !== cm[x].length) { cm[x] = kept; changed = true; }
    }
    for (let y = 0; y < H; y++) {
      const ms = rm[y];
      let can = 0n;
      let must = -1n;
      for (const m of ms) { can |= m; must &= m; }
      for (let x = 0; x < W; x++) {
        if (g[y * W + x] !== UNKNOWN) continue;
        const bit = 1n << BigInt(x);
        if ((must & bit) !== 0n) { g[y * W + x] = FILLED; changed = true; }
        else if ((can & bit) === 0n) { g[y * W + x] = EMPTY; changed = true; }
      }
    }
    for (let x = 0; x < W; x++) {
      const ms = cm[x];
      let can = 0n;
      let must = -1n;
      for (const m of ms) { can |= m; must &= m; }
      for (let y = 0; y < H; y++) {
        if (g[y * W + x] !== UNKNOWN) continue;
        const bit = 1n << BigInt(y);
        if ((must & bit) !== 0n) { g[y * W + x] = FILLED; changed = true; }
        else if ((can & bit) === 0n) { g[y * W + x] = EMPTY; changed = true; }
      }
    }
    if (!changed) break;
  }
  return true;
}

function placeDfs(p: Puzzle, g: Int8Array, nodeBudget: number, guide: Int8Array | null): DfsResult {
  const W = p.width;
  const H = p.height;
  // Enumerate placements once, at the root: every later node only filters.
  const rm0: bigint[][] = [];
  const cm0: bigint[][] = [];
  for (let y = 0; y < H; y++) {
    const line = g.slice(y * W, (y + 1) * W);
    const ms = enumPlaceMasks(line, p.rows[y], PLACE_CAP);
    if (ms === null || ms.length === 0) return null;
    rm0.push(ms);
  }
  for (let x = 0; x < W; x++) {
    const line = new Int8Array(H);
    for (let y = 0; y < H; y++) line[y] = g[y * W + x];
    const ms = enumPlaceMasks(line, p.cols[x], PLACE_CAP);
    if (ms === null || ms.length === 0) return null;
    cm0.push(ms);
  }
  const rec = (gg: Int8Array, rm: bigint[][], cm: bigint[][]): DfsResult => {
    if (++placeDfsNodes > nodeBudget) return 'BUDGET';
    const rm2 = rm.map((a) => a.slice());
    const cm2 = cm.map((a) => a.slice());
    const g2 = gg.slice();
    if (!placePropagate(p, g2, rm2, cm2)) return null;
    let solved = true;
    for (let i = 0; i < g2.length; i++) if (g2[i] === UNKNOWN) { solved = false; break; }
    if (solved) return verify(p, g2) ? g2 : null;
    let bestN = Infinity;
    let bestIsRow = true;
    let bestIdx = -1;
    for (let y = 0; y < H; y++) if (rm2[y].length > 1 && rm2[y].length < bestN) { bestN = rm2[y].length; bestIsRow = true; bestIdx = y; }
    for (let x = 0; x < W; x++) if (cm2[x].length > 1 && cm2[x].length < bestN) { bestN = cm2[x].length; bestIsRow = false; bestIdx = x; }
    if (bestIdx < 0) return null;
    let masks = bestIsRow ? rm2[bestIdx] : cm2[bestIdx];
    if (guide !== null) {
      const scored = masks.map((m) => {
        let s = 0;
        if (bestIsRow) {
          for (let x = 0; x < W; x++) {
            const bit = (m >> BigInt(x)) & 1n;
            if ((bit === 1n) === (guide[bestIdx * W + x] === FILLED)) s++;
          }
        } else {
          for (let y = 0; y < H; y++) {
            const bit = (m >> BigInt(y)) & 1n;
            if ((bit === 1n) === (guide[y * W + bestIdx] === FILLED)) s++;
          }
        }
        return [s, m] as [number, bigint];
      });
      scored.sort((a, b) => b[0] - a[0]);
      masks = scored.map((x) => x[1]);
    }
    for (const m of masks) {
      const g3 = g2.slice();
      if (bestIsRow) {
        for (let x = 0; x < W; x++) g3[bestIdx * W + x] = ((m >> BigInt(x)) & 1n) === 1n ? FILLED : EMPTY;
      } else {
        for (let y = 0; y < H; y++) g3[y * W + bestIdx] = ((m >> BigInt(y)) & 1n) === 1n ? FILLED : EMPTY;
      }
      const r = rec(g3, rm2, cm2);
      if (r === 'BUDGET') return 'BUDGET';
      if (r !== null) return r;
    }
    return null;
  };
  return rec(g, rm0, cm0);
}

// ---- entry point ------------------------------------------------------------
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const DEBUG = process.env.MAKEFUN_DEBUG === '1';
for (const id of readdirSync(I).sort()) {
  const text = readFileSync(join(I, id, 'puzzle.txt'), 'utf8');
  const puzzle = parsePuzzle(text);
  if (DEBUG) console.error(id, puzzle.width + 'x' + puzzle.height);
  const grid = solvePuzzle(puzzle, hashText(text));
  const rows: string[] = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < puzzle.width; x++) row += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    rows.push(row);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), rows.join('\n') + '\n');
}
