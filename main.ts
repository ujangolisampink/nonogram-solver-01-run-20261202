// Nonogram solver for make.fun bounty nonogram-solver-01-run-20261202.
//
// Approach (written from my own understanding of the puzzle):
//   1. Exact line solving: for each row/column, a forward/backward dynamic
//      program over the clue's blocks finds every cell that is the same in
//      ALL placements consistent with the known cells. Cells that differ
//      between placements stay unknown; a line with no placement at all is
//      a contradiction.
//   2. Propagation: apply the line solver to rows and columns until a fixed
//      point (no cell changes), a contradiction, or the grid is solved.
//   3. Probing: try each unknown cell both ways (with propagation); a value
//      that contradicts is ruled out, cells both trials agree on are set.
//   4. Depth-first search: branch on the most constrained unknown cell,
//      propagate (and probe) at every node, backtrack on contradiction.
//   All budgets are counted in work (line solves), never wall-clock time,
//   so two runs on the same set produce byte-identical output.
//
// Input : /input/<id>/puzzle.txt  ("<width> <height>", then one clue line
//         per row top to bottom, then one per column left to right; an empty
//         clue is "0", block lengths separated by one space).
// Output: /output/<id>/solution.txt ('#' filled, '.' empty, one line a row).
// Runtime: node /bot/main.ts, Node 22, no network, 1 CPU, 512 MB, 60 s wall
//         for the whole 10-instance set, executed twice, outputs must match.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

/** Parse puzzle.txt into { width, height, rows, cols } (clues are number[]). */
function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + height).map(clue);
  const cols = lines.slice(1 + height, 1 + height + width).map(clue);
  return { width, height, rows, cols };
}

/** The block lengths of a line of cells (FILLED runs). */
function lineClue(cells) {
  const out = [];
  let run = 0;
  for (const c of cells) {
    if (c === FILLED) run++;
    else if (run > 0) { out.push(run); run = 0; }
  }
  if (run > 0) out.push(run);
  return out;
}

/** Whether a solved grid satisfies every clue. */
function verify(puzzle, grid) {
  const { width: W, height: H, rows, cols } = puzzle;
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < H; y++) {
    if (!same(lineClue(grid.subarray(y * W, (y + 1) * W)), rows[y])) return false;
  }
  for (let x = 0; x < W; x++) {
    const col = new Int8Array(H);
    for (let y = 0; y < H; y++) col[y] = grid[y * W + x];
    if (!same(lineClue(col), cols[x])) return false;
  }
  return true;
}

/**
 * One line solved exactly. `line` is an Int8Array of cell states (length L),
 * `clue` the block lengths. Writes the forced cells into `out` (same length)
 * and returns true; returns false when no placement of the blocks fits the
 * known cells (a contradiction).
 *
 * Method: forward table fwd[j][i] = blocks 0..j-1 fit inside line[0..i);
 * backward table bwd[j][i] = blocks j..k-1 fit inside line[i..L). A cell can
 * be empty when some split (j blocks before it, the rest after it) works
 * with it empty; a cell is filled in some placement when some block covers
 * it in a placement whose left and right context both fit. A cell filled in
 * some placement and empty in some other stays UNKNOWN; filled in all (and
 * empty in none) it is FILLED; empty in all it is EMPTY; in neither, the
 * line is contradictory.
 */
function solveLine(line, clue, out) {
  const L = line.length;
  const k = clue.length;
  // Prefix counts for O(1) "no EMPTY in [a,b)" / "no FILLED in [a,b)".
  const emptyBefore = new Int32Array(L + 1);
  const filledBefore = new Int32Array(L + 1);
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a, b) => emptyBefore[b] - emptyBefore[a] === 0;
  const noFilled = (a, b) => filledBefore[b] - filledBefore[a] === 0;

  // Forward: fwd[j*(L+1)+i], blocks 0..j-1 inside [0,i).
  const W1 = L + 1;
  const fwd = new Uint8Array((k + 1) * W1);
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let ok = fwd[j * W1 + i - 1] === 1 && line[i - 1] !== FILLED;
      const s = i - len;
      if (!ok && s >= 0 && noEmpty(s, i)) {
        if (j === 1) ok = fwd[s] === 1;
        else ok = s >= 1 && line[s - 1] !== FILLED && fwd[(j - 1) * W1 + s - 1] === 1;
      }
      fwd[j * W1 + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;

  // Backward: bwd[j*(L+2)+i], blocks j..k-1 inside [i,L).
  const W2 = L + 2;
  const bwd = new Uint8Array((k + 1) * W2);
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[j * W2 + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && noEmpty(i, e)) {
        if (j === k - 1) ok = bwd[k * W2 + e] === 1;
        else ok = e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      }
      bwd[j * W2 + i] = ok ? 1 : 0;
    }
  }

  // canEmpty[c]: some split with c empty. fillMark: difference array over
  // cells covered by at least one valid placement of some block.
  const canEmpty = new Uint8Array(L);
  const fillMark = new Int32Array(L + 1);
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) { canEmpty[c] = 1; break; }
    }
  }
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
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

/**
 * Line solving to a fixed point on `grid` (changed in place). Only the lines
 * marked dirty are (re)checked; a line that changes marks the crossing lines
 * dirty. Returns { status: 'solved' | 'stuck' | 'contradiction', work } where
 * work counts line solves; it stops at `budget` with status 'stuck'.
 */
function propagate(puzzle, grid, budget, dirtyRows, dirtyCols) {
  const { width: W, height: H, rows, cols } = puzzle;
  const rowDirty = dirtyRows ?? new Uint8Array(H).fill(1);
  const colDirty = dirtyCols ?? new Uint8Array(W).fill(1);
  const rowBuf = new Int8Array(W);
  const rowOut = new Int8Array(W);
  const colBuf = new Int8Array(H);
  const colOut = new Int8Array(H);
  let work = 0;
  for (let more = true; more; ) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) {
        rowBuf[x] = grid[y * W + x];
        if (rowBuf[x] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++work > budget) return { status: 'stuck', work };
      if (!solveLine(rowBuf, rows[y], rowOut)) return { status: 'contradiction', work };
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) {
          grid[y * W + x] = rowOut[x];
          colDirty[x] = 1;
          more = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) {
        colBuf[y] = grid[y * W + x];
        if (colBuf[y] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++work > budget) return { status: 'stuck', work };
      if (!solveLine(colBuf, cols[x], colOut)) return { status: 'contradiction', work };
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) {
          grid[y * W + x] = colOut[y];
          rowDirty[y] = 1;
          more = true;
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] === UNKNOWN) return { status: 'stuck', work };
  }
  return { status: verify(puzzle, grid) ? 'solved' : 'contradiction', work };
}

/**
 * Probing on `grid` (changed in place): propagate, then try each unknown
 * cell both ways. A value that contradicts is ruled out (the other value is
 * set, together with everything its trial propagation settled); cells both
 * trials agree on are set. Repeats until a full pass moves nothing.
 * Returns { status: 'solved' | 'stuck' | 'contradiction', work }.
 */
function probe(puzzle, grid, budget) {
  let work = 0;
  let r = propagate(puzzle, grid, budget);
  work += r.work;
  if (r.status !== 'stuck' || work > budget) return { status: r.status, work };
  const { width: W, height: H } = puzzle;
  for (let moved = true; moved; ) {
    moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      // Trial FILLED.
      const gA = grid.slice();
      gA[cell] = FILLED;
      const drA = new Uint8Array(H);
      const dcA = new Uint8Array(W);
      drA[(cell / W) | 0] = 1;
      dcA[cell % W] = 1;
      const a = propagate(puzzle, gA, budget - work, drA, dcA);
      work += a.work;
      if (a.status === 'solved') { grid.set(gA); return { status: 'solved', work }; }
      if (work > budget) return { status: 'stuck', work };
      // Trial EMPTY.
      const gB = grid.slice();
      gB[cell] = EMPTY;
      const drB = new Uint8Array(H);
      const dcB = new Uint8Array(W);
      drB[(cell / W) | 0] = 1;
      dcB[cell % W] = 1;
      const b = propagate(puzzle, gB, budget - work, drB, dcB);
      work += b.work;
      if (work > budget) return { status: 'stuck', work };
      if (b.status === 'solved' && a.status === 'contradiction') { grid.set(gB); return { status: 'solved', work }; }
      if (a.status === 'contradiction' && b.status === 'contradiction') return { status: 'contradiction', work };
      let changed = false;
      if (a.status === 'contradiction') { grid.set(gB); changed = true; }
      else if (b.status === 'contradiction') { grid.set(gA); changed = true; }
      else {
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && gA[i] !== UNKNOWN && gA[i] === gB[i]) {
            grid[i] = gA[i];
            changed = true;
          }
        }
        if (changed) {
          const rr = propagate(puzzle, grid, budget - work);
          work += rr.work;
          if (rr.status !== 'stuck') return { status: rr.status, work };
        }
      }
      if (changed) moved = true;
    }
  }
  return { status: 'stuck', work };
}

/**
 * Belief propagation (loopy BP) on the grid's factor graph, the technique
 * the winning nonogram entries use (BP-guided search). Each cell is a
 * variable with two factors, its row and its column; messages are
 * log-odds. A line factor's message to a cell is the log-odds that the
 * cell is filled given the line's clue and the other cells' messages.
 *
 * The core is a weighted forward/backward dynamic program over a line
 * (the exact line solver's tables, but with weights): a placement's
 * weight is exp(sum of the incoming log-odds over its filled unknown
 * cells), and a cell's marginal is the total weight of the placements
 * filling it over the total weight of all placements. Tables are kept
 * in log space (logsumexp), so nothing overflows; marginals come out
 * through a difference array in linear space, each term exp(v - logZ)
 * in (0, 1]. Known cells are enforced by consistency (as in solveLine),
 * not by weight, so their contribution cancels in the ratio.
 *
 * The iteration is damped (half old, half new) and runs a fixed number
 * of rounds, so it is fully deterministic: no wall clock, no random
 * numbers, no data-dependent stopping. Beliefs only ORDER the search
 * (which placement / cell / value to try first); every cell the solver
 * actually sets is still settled by exact propagation, so a wrong belief
 * costs time, never correctness.
 */
const NEG_INF = -1e100;

function logSumExp2(a, b) {
  if (a === NEG_INF) return b;
  if (b === NEG_INF) return a;
  const m = a > b ? a : b;
  return m + Math.log1p(Math.exp(-Math.abs(a - b)));
}

function logit(p) {
  if (p < 1e-6) p = 1e-6;
  if (p > 1 - 1e-6) p = 1 - 1e-6;
  return Math.log(p / (1 - p));
}

function sigmoid(x) {
  if (x > 30) return 1;
  if (x < -30) return 0;
  return 1 / (1 + Math.exp(-x));
}

const clampMsg = (x) => (x > 30 ? 30 : x < -30 ? -30 : x);

/**
 * Weighted line marginals: P(cell filled) for every cell of one line.
 * `line` is an Int8Array of cell states, `clue` the block lengths,
 * `logOdds` the incoming message log-odds per cell (the product of all
 * OTHER factors' messages; 0 for known cells). Writes the marginals into
 * `out` and returns true; returns false when no placement fits the known
 * cells (a contradiction).
 */
function lineMarginals(line, clue, logOdds, out) {
  const L = line.length;
  const k = clue.length;
  const pre = new Float64Array(L + 1);
  for (let i = 0; i < L; i++) pre[i + 1] = pre[i] + (line[i] === UNKNOWN ? logOdds[i] : 0);
  const emptyBefore = new Int32Array(L + 1);
  const filledBefore = new Int32Array(L + 1);
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a, b) => emptyBefore[b] - emptyBefore[a] === 0;
  const noFilled = (a, b) => filledBefore[b] - filledBefore[a] === 0;

  // Forward: lf[j*(L+1)+i] = log total weight of blocks 0..j-1 in [0,i).
  const W1 = L + 1;
  const lf = new Float64Array((k + 1) * W1).fill(NEG_INF);
  for (let i = 0; i <= L; i++) lf[i] = noFilled(0, i) ? 0 : NEG_INF;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let v = NEG_INF;
      if (line[i - 1] !== FILLED) v = lf[j * W1 + i - 1];
      const s = i - len;
      if (s >= 0 && noEmpty(s, i)) {
        let left = NEG_INF;
        if (j === 1) left = lf[s];
        else if (s >= 1 && line[s - 1] !== FILLED) left = lf[(j - 1) * W1 + s - 1];
        if (left !== NEG_INF) v = logSumExp2(v, left + (pre[i] - pre[s]));
      }
      lf[j * W1 + i] = v;
    }
  }
  const logZ = lf[k * W1 + L];
  if (logZ === NEG_INF) return false;

  // Backward: lb[j*(L+2)+i] = log total weight of blocks j..k-1 in [i,L).
  const W2 = L + 2;
  const lb = new Float64Array((k + 1) * W2).fill(NEG_INF);
  for (let i = 0; i <= L; i++) lb[k * W2 + i] = noFilled(i, L) ? 0 : NEG_INF;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    for (let i = L - 1; i >= 0; i--) {
      let v = NEG_INF;
      if (line[i] !== FILLED) v = lb[j * W2 + i + 1];
      const e = i + len;
      if (e <= L && noEmpty(i, e)) {
        let right = NEG_INF;
        if (j === k - 1) right = lb[k * W2 + e];
        else if (e < L && line[e] !== FILLED) right = lb[(j + 1) * W2 + e + 1];
        if (right !== NEG_INF) v = logSumExp2(v, right + (pre[e] - pre[i]));
      }
      lb[j * W2 + i] = v;
    }
  }

  // Marginals: for each (block j, start s), the placements with block j
  // at s have total log-weight v; add exp(v - logZ) to every cell the
  // block covers (difference array, one pass).
  const diff = new Float64Array(L + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      let left = NEG_INF;
      if (j === 0) left = lf[s];
      else if (s >= 1 && line[s - 1] !== FILLED) left = lf[j * W1 + s - 1];
      if (left === NEG_INF) continue;
      const e = s + len;
      let right = NEG_INF;
      if (j === k - 1) right = lb[k * W2 + e];
      else if (e < L && line[e] !== FILLED) right = lb[(j + 1) * W2 + e + 1];
      if (right === NEG_INF) continue;
      const w = Math.exp(left + (pre[e] - pre[s]) + right - logZ);
      diff[s] += w;
      diff[e] -= w;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += diff[c];
    let p = run;
    if (line[c] === FILLED) p = 1;
    else if (line[c] === EMPTY) p = 0;
    else {
      if (p < 1e-9) p = 1e-9;
      if (p > 1 - 1e-9) p = 1 - 1e-9;
    }
    out[c] = p;
  }
  return true;
}

/**
 * Loopy belief propagation over the whole grid. msgR[c] is the log-odds
 * message from cell c's row factor, msgC[c] from its column factor; a
 * cell's belief is sigmoid(msgR + msgC). Each round updates the row
 * messages from the column messages (the cavity: a row's marginals are
 * computed with the column message as the cell's incoming weight, and
 * the new row message is logit(marginal) minus that column message),
 * then the column messages from the fresh row messages. Damped half
 * and half. `iterations` is fixed. Returns P(cell filled) for every
 * cell (1/0 for known cells).
 */
function beliefPropagation(puzzle, grid, iterations) {
  const { width: W, height: H, rows, cols } = puzzle;
  const N = W * H;
  const msgR = new Float64Array(N);
  const msgC = new Float64Array(N);
  const belief = new Float64Array(N);
  const rowBuf = new Int8Array(W);
  const rowLo = new Float64Array(W);
  const rowOut = new Float64Array(W);
  const colBuf = new Int8Array(H);
  const colLo = new Float64Array(H);
  const colOut = new Float64Array(H);
  for (let it = 0; it < iterations; it++) {
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        rowBuf[x] = grid[y * W + x];
        rowLo[x] = rowBuf[x] === UNKNOWN ? msgC[y * W + x] : 0;
      }
      if (!lineMarginals(rowBuf, rows[y], rowLo, rowOut)) continue;
      for (let x = 0; x < W; x++) {
        if (rowBuf[x] !== UNKNOWN) continue;
        const c = y * W + x;
        msgR[c] = clampMsg(0.5 * msgR[c] + 0.5 * clampMsg(logit(rowOut[x]) - msgC[c]));
      }
    }
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) {
        colBuf[y] = grid[y * W + x];
        colLo[y] = colBuf[y] === UNKNOWN ? msgR[y * W + x] : 0;
      }
      if (!lineMarginals(colBuf, cols[x], colLo, colOut)) continue;
      for (let y = 0; y < H; y++) {
        if (colBuf[y] !== UNKNOWN) continue;
        const c = y * W + x;
        msgC[c] = clampMsg(0.5 * msgC[c] + 0.5 * clampMsg(logit(colOut[y]) - msgR[c]));
      }
    }
  }
  for (let c = 0; c < N; c++) {
    if (grid[c] === FILLED) belief[c] = 1;
    else if (grid[c] === EMPTY) belief[c] = 0;
    else belief[c] = sigmoid(msgR[c] + msgC[c]);
  }
  return belief;
}

/**
 * All valid placements of one line, each a full assignment of its cells.
 * A placement puts the clue's blocks in order, separated by at least one
 * empty cell, covering every known FILLED cell and no known EMPTY cell.
 * Returns the placements (each an Int8Array) or null when there are more
 * than `cap` of them (the line is too unconstrained to branch on).
 */
function linePlacements(line, clue, cap) {
  const L = line.length;
  const k = clue.length;
  const out = [];
  const current = new Int8Array(L);
  for (let i = 0; i < L; i++) current[i] = line[i];
  let over = false;
  const rec = (j, pos) => {
    if (over) return;
    if (j === k) {
      for (let i = pos; i < L; i++) {
        if (line[i] === FILLED) return;
        current[i] = EMPTY;
      }
      out.push(current.slice());
      if (out.length > cap) over = true;
      return;
    }
    const len = clue[j];
    const last = j === k - 1;
    for (let s = pos; s + len <= L; s++) {
      if (over) return;
      let ok = true;
      for (let i = pos; i < s; i++) {
        if (line[i] === FILLED) { ok = false; break; }
      }
      if (!ok) break;
      for (let i = s; i < s + len; i++) {
        if (line[i] === EMPTY) { ok = false; break; }
      }
      if (!ok) continue;
      if (!last) {
        if (s + len >= L) continue;
        if (line[s + len] === FILLED) continue;
      }
      const saved = current.slice();
      for (let i = pos; i < s; i++) current[i] = EMPTY;
      for (let i = s; i < s + len; i++) current[i] = FILLED;
      const nextPos = last ? s + len : s + len + 1;
      if (!last) current[s + len] = EMPTY;
      rec(j + 1, nextPos);
      current.set(saved);
    }
  };
  rec(0, 0);
  return over ? null : out;
}

/**
 * The line to branch on: the row or column with the fewest unknown cells,
 * with its placements enumerated. Returns { isRow, index, placements } or
 * null when that line has too many placements to branch on. When `beliefs`
 * (belief propagation) is given, the placements are ordered most likely
 * first: a placement's score is the sum of the log-odds of its filled
 * unknown cells, so the search tries the placement BP believes in before
 * the others.
 */
function bestLineBranch(puzzle, grid, cap, beliefs) {
  const { width: W, height: H, rows, cols } = puzzle;
  let bestIsRow = true;
  let bestIndex = -1;
  let bestUnknown = Infinity;
  const rowBuf = new Int8Array(W);
  const colBuf = new Int8Array(H);
  for (let y = 0; y < H; y++) {
    let n = 0;
    for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) n++;
    if (n > 0 && n < bestUnknown) { bestUnknown = n; bestIsRow = true; bestIndex = y; }
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) n++;
    if (n > 0 && n < bestUnknown) { bestUnknown = n; bestIsRow = false; bestIndex = x; }
  }
  if (bestIndex < 0) return null;
  let placements;
  if (bestIsRow) {
    for (let x = 0; x < W; x++) rowBuf[x] = grid[bestIndex * W + x];
    placements = linePlacements(rowBuf, rows[bestIndex], cap);
  } else {
    for (let y = 0; y < H; y++) colBuf[y] = grid[y * W + bestIndex];
    placements = linePlacements(colBuf, cols[bestIndex], cap);
  }
  if (placements === null || placements.length < 2) return null;
  if (beliefs) {
    const scored = placements.map((p) => {
      let s = 0;
      if (bestIsRow) {
        for (let x = 0; x < W; x++) {
          if (p[x] === FILLED && grid[bestIndex * W + x] === UNKNOWN) s += logit(beliefs[bestIndex * W + x]);
        }
      } else {
        for (let y = 0; y < H; y++) {
          if (p[y] === FILLED && grid[y * W + bestIndex] === UNKNOWN) s += logit(beliefs[y * W + bestIndex]);
        }
      }
      return { p, s };
    });
    scored.sort((a, b) => b.s - a.s);
    placements = scored.map((e) => e.p);
  }
  return { isRow: bestIsRow, index: bestIndex, placements };
}

/** The unknown cell belief propagation is most sure about (belief farthest from 0.5). */
function bestConfidentCell(puzzle, grid, beliefs) {
  let best = -1;
  let bestGap = -1;
  for (let c = 0; c < grid.length; c++) {
    if (grid[c] !== UNKNOWN) continue;
    const gap = Math.abs(beliefs[c] - 0.5);
    if (gap > bestGap) { bestGap = gap; best = c; }
  }
  return best;
}

/** The unknown cell to branch on: the first unknown cell of the row or column with the fewest unknown cells. */
function branchCell(puzzle, grid) {
  const { width: W, height: H } = puzzle;
  let best = -1;
  let bestCount = Infinity;
  for (let y = 0; y < H; y++) {
    let n = 0;
    let first = -1;
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] === UNKNOWN) { n++; if (first < 0) first = y * W + x; }
    }
    if (n > 0 && n < bestCount) { bestCount = n; best = first; }
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    let first = -1;
    for (let y = 0; y < H; y++) {
      if (grid[y * W + x] === UNKNOWN) { n++; if (first < 0) first = y * W + x; }
    }
    if (n > 0 && n < bestCount) { bestCount = n; best = first; }
  }
  return best;
}

/**
 * Depth-first search for one solution. At every node, propagate; probe as
 * well while the node is shallow (depth <= maxProbeDepth), because probing
 * is powerful but expensive, and deep nodes are cheap to visit with plain
 * propagation. A solved node is the answer, a contradiction backtracks.
 * Branch on the most constrained unknown cell, FILLED first, then EMPTY.
 * `budget` counts line solves across the whole search (shared, deterministic);
 * when it runs out the search stops incomplete. Returns
 * { grid: Int8Array | null, work, complete }.
 *
 * When `useBP` is set (large puzzles, where probing is too expensive to
 * finish and plain DFS never solves), belief propagation runs once on the
 * settled root grid, and the search is guided by it: line placements are
 * tried most likely first, cells are branched on the most uncertain one,
 * and the likelier value is tried first. Beliefs never set a cell; they
 * only order the trials, so correctness still rests on exact propagation.
 */
function search(puzzle, budget, maxProbeDepth, useBP, bpIterations) {
  let work = 0;
  let out = false;
  let answer = null;
  let beliefs = null;
  const settle = (grid, depth, changed) => {
    let r;
    if (depth <= maxProbeDepth) {
      r = probe(puzzle, grid, budget - work);
    } else if (changed >= 0) {
      // Only the row and column of the changed cell can move: the parent
      // already propagated everything else to a fixed point. Seeding the
      // dirty sets with just those two lines makes each node's propagation
      // far cheaper than a full pass, which matters when the search sets
      // thousands of cells one at a time.
      const dr = new Uint8Array(puzzle.height);
      const dc = new Uint8Array(puzzle.width);
      dr[(changed / puzzle.width) | 0] = 1;
      dc[changed % puzzle.width] = 1;
      r = propagate(puzzle, grid, budget - work, dr, dc);
    } else {
      r = propagate(puzzle, grid, budget - work);
    }
    work += r.work;
    if (work > budget) out = true;
    return r.status;
  };
  const visit = (grid, depth, changed) => {
    if (out || answer !== null) return;
    const status = settle(grid, depth, changed);
    if (out || status === 'contradiction') return;
    if (status === 'solved') { answer = grid; return; }
    if (useBP && beliefs === null && depth === 0) {
      beliefs = beliefPropagation(puzzle, grid, bpIterations ?? 30);
    }
    if (beliefs !== null) {
      // BP-guided decimation: set the cell BP is most sure about, likelier
      // value first. BP is usually right about its confident cells, so the
      // first path is mostly correct and each set triggers a cascade of
      // propagation; a wrong confident cell is undone by backtracking that
      // one cell. Line branching is skipped here: a line's dozens of
      // placements make the branching factor huge, and a wrong early
      // placement burns the whole budget in its subtree.
      const cell = bestConfidentCell(puzzle, grid, beliefs);
      if (cell < 0) return;
      const first = beliefs[cell] >= 0.5 ? FILLED : EMPTY;
      const second = first === FILLED ? EMPTY : FILLED;
      for (const v of [first, second]) {
        const g = grid.slice();
        g[cell] = v;
        visit(g, depth + 1, cell);
        if (out || answer !== null) return;
      }
      return;
    }
    // Branch on a whole line first: setting the most constrained line to
    // one of its few placements propagates far more than a single cell.
    const lb = bestLineBranch(puzzle, grid, 200, beliefs);
    if (lb !== null) {
      const { width: W } = puzzle;
      for (const p of lb.placements) {
        const g = grid.slice();
        if (lb.isRow) {
          for (let x = 0; x < W; x++) g[lb.index * W + x] = p[x];
        } else {
          for (let y = 0; y < puzzle.height; y++) g[y * W + lb.index] = p[y];
        }
        visit(g, depth + 1, -1);
        if (out || answer !== null) return;
      }
      return;
    }
    const cell = branchCell(puzzle, grid);
    if (cell < 0) return;
    for (const v of [FILLED, EMPTY]) {
      const g = grid.slice();
      g[cell] = v;
      visit(g, depth + 1, cell);
      if (out || answer !== null) return;
    }
  };
  visit(new Int8Array(puzzle.width * puzzle.height), 0, -1);
  return { grid: answer, work, complete: !out };
}

/** Work budget (line solves) for one puzzle, by its size. Tuned by grade-local timing. */
function budgetFor(width, height) {
  const cells = width * height;
  if (cells <= 700) return 40000;
  if (cells <= 2500) return 120000;
  // Large puzzles (60-70): plain DFS does not solve them even at 400k work
  // (the kit's own unbounded search ran 295 s on i007 without solving), so
  // they run belief-propagation-guided search instead (see solveOne), which
  // finds the solution in far fewer nodes; the cap is generous headroom for
  // a harder final set, and the 60 s wall is the real guard.
  return 300000;
}

/** Solve one puzzle; returns the grid (partial when unsolved, unknowns as EMPTY). */
function solveOne(puzzle) {
  const cells = puzzle.width * puzzle.height;
  const large = cells > 2500;
  if (!large) {
    // Small and medium puzzles keep the proven probing search unchanged
    // (probing at shallow depths is essential for the medium ones).
    const budget = budgetFor(puzzle.width, puzzle.height);
    const r = search(puzzle, budget, 1, false);
    if (r.grid !== null) return { grid: r.grid, solved: true, work: r.work };
    const grid = new Int8Array(puzzle.width * puzzle.height);
    propagate(puzzle, grid, budget);
    return { grid, solved: false, work: r.work };
  }
  // Large puzzles: probing at shallow depths burns the budget without
  // finishing (thousands of unknown cells, two trials each), so skip it
  // and let belief propagation guide the search instead. Loopy BP can
  // settle on a wrong, overconfident fixed point, and which iteration
  // count lands right varies by puzzle, so run a small portfolio: first
  // 30 rounds on a short budget (a correct BP solves in ~5k work, so a
  // wrong one fails fast and cheap), then 15 rounds on the full budget.
  // Either round alone solves only some of the practice large puzzles;
  // together they solve all four.
  let r = search(puzzle, 60000, -1, true, 30);
  if (r.grid !== null) return { grid: r.grid, solved: true, work: r.work };
  r = search(puzzle, 300000, -1, true, 15);
  if (r.grid !== null) return { grid: r.grid, solved: true, work: r.work };
  const grid = new Int8Array(puzzle.width * puzzle.height);
  propagate(puzzle, grid, 300000);
  return { grid, solved: false, work: r.work };
}

/** solution.txt text for a grid: '#' filled, '.' anything else, one line a row. */
function gridText(puzzle, grid) {
  const out = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < puzzle.width; x++) row += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const puzzle = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const { grid } = solveOne(puzzle);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, grid));
}
