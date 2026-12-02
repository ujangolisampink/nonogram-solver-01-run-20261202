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
 * null when that line has too many placements to branch on.
 */
function bestLineBranch(puzzle, grid, cap) {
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
  return { isRow: bestIsRow, index: bestIndex, placements };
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
 */
function search(puzzle, budget, maxProbeDepth) {
  let work = 0;
  let out = false;
  let answer = null;
  const settle = (grid, depth) => {
    const r = depth <= maxProbeDepth
      ? probe(puzzle, grid, budget - work)
      : propagate(puzzle, grid, budget - work);
    work += r.work;
    if (work > budget) out = true;
    return r.status;
  };
  const visit = (grid, depth) => {
    if (out || answer !== null) return;
    const status = settle(grid, depth);
    if (out || status === 'contradiction') return;
    if (status === 'solved') { answer = grid; return; }
    // Branch on a whole line first: setting the most constrained line to
    // one of its few placements propagates far more than a single cell.
    const lb = bestLineBranch(puzzle, grid, 200);
    if (lb !== null) {
      const { width: W } = puzzle;
      for (const p of lb.placements) {
        const g = grid.slice();
        if (lb.isRow) {
          for (let x = 0; x < W; x++) g[lb.index * W + x] = p[x];
        } else {
          for (let y = 0; y < puzzle.height; y++) g[y * W + lb.index] = p[y];
        }
        visit(g, depth + 1);
        if (out || answer !== null) return;
      }
      return;
    }
    const cell = branchCell(puzzle, grid);
    if (cell < 0) return;
    for (const v of [FILLED, EMPTY]) {
      const g = grid.slice();
      g[cell] = v;
      visit(g, depth + 1);
      if (out || answer !== null) return;
    }
  };
  visit(new Int8Array(puzzle.width * puzzle.height), 0);
  return { grid: answer, work, complete: !out };
}

/** Work budget (line solves) for one puzzle, by its size. Tuned by grade-local timing. */
function budgetFor(width, height) {
  const cells = width * height;
  if (cells <= 700) return 40000;
  if (cells <= 2500) return 120000;
  // Large puzzles (60-70): plain DFS does not solve them even at 400k work
  // (the kit's own unbounded search ran 295 s on i007 without solving), so
  // a modest cap keeps the set well inside the 60 s wall (grade-local
  // warned 24.3 s is past a third of the budget) instead of burning it.
  return 70000;
}

/** Solve one puzzle; returns the grid (partial when unsolved, unknowns as EMPTY). */
function solveOne(puzzle) {
  const budget = budgetFor(puzzle.width, puzzle.height);
  // One search; probing at shallow depths (depth <= 1) is essential for the
  // medium puzzles (i005 only solves with it), while line branching carries
  // the deeper nodes. Large puzzles are capped by budgetFor so the set stays
  // inside the 60 s wall.
  const r = search(puzzle, budget, 1);
  if (r.grid !== null) return { grid: r.grid, solved: true, work: r.work };
  const grid = new Int8Array(puzzle.width * puzzle.height);
  propagate(puzzle, grid, budget);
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
