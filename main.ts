// mf-nonogram-solver: a deterministic nonogram solver for make.fun's
// nonogram-solver-01-run-20261202 competition.
//
// Method: exact line solving (forward/backward DP over each row/column's
// placements, intersecting every placement consistent with the known cells),
// propagated to a fixed point, then probing and backtracking search in the
// classic line-solving / probing / backtracking style:
// - probing: every unknown cell is tried both ways with propagation; a
//   value that contradicts forces the other one and the other trial's whole
//   propagated grid is adopted, and cells both trials agree on are forced;
// - branching: when probing stalls, the search branches on the row or
//   column with the fewest consistent placements, or on one cell of the most
//   constrained line when every line still has many placements.
// All budgets are counted in work (line solves), never in wall-clock time,
// so two runs write identical bytes; the per-instance work cap scales with
// the puzzle's size, so a hard puzzle cannot eat the run's whole budget.
//
// Usage: node main.ts reads /input/<id>/puzzle.txt and writes
// /output/<id>/solution.txt (MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR
// override the directories, as the kit's starter does).
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = -1;
const EMPTY = 0;
const FILLED = 1;

// Work budget, counted in line solves across the whole run. The per-instance
// cap keeps one hard puzzle from eating the budget the other nine need, and
// it scales with the puzzle's size: the small and mid puzzles get a generous
// cap (they are the ones this solver can finish), while the 60-70 puzzles
// get a small one -- even the competition's own reference search cannot
// finish those within millions of line solves, so burning the wall on them
// would only risk the whole run timing out.
function instanceWorkLimit(w, h) {
  const area = w * h;
  if (area <= 1000) return 200000;
  if (area <= 2600) return 250000;
  return 40000;
}
let work = 0;

// Scratch buffers for solveLine, reused across calls (solveLine never
// re-enters itself, so sharing them is safe). Grown on demand.
let prefBuf = new Uint8Array(0);
let suffBuf = new Uint8Array(0);
let canEmptyBuf = new Uint8Array(0);
let diffBuf = new Int16Array(0);
let canFillBuf = new Uint8Array(0);
let emptyPrefixBuf = new Int32Array(0);
function ensureScratch(n, k) {
  const size = (n + 1) * (k + 1);
  if (prefBuf.length < size) {
    prefBuf = new Uint8Array(size);
    suffBuf = new Uint8Array(size);
  }
  if (canEmptyBuf.length < n) {
    canEmptyBuf = new Uint8Array(n);
    diffBuf = new Int16Array(n + 1);
    canFillBuf = new Uint8Array(n);
    emptyPrefixBuf = new Int32Array(n + 1);
  }
}

// ---------------------------------------------------------------- puzzle ---

/** Parse puzzle.txt: "<width> <height>", then one clue line per row, then per column; "0" is an empty clue. */
function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [w, h] = lines[0].trim().split(/\s+/).map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + h).map(clue);
  const cols = lines.slice(1 + h, 1 + h + w).map(clue);
  return { w, h, rows, cols };
}

function gridText(w, h, grid) {
  const out = [];
  for (let y = 0; y < h; y++) {
    let row = '';
    for (let x = 0; x < w; x++) row += grid[y * w + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

// ------------------------------------------------------------- line solve ---

/**
 * Solve one line exactly. `cells` holds UNKNOWN / EMPTY / FILLED per cell,
 * `clue` the block lengths. Returns { cells, changed } with every cell that
 * takes the same value in all consistent placements forced, or null when no
 * placement is consistent with the known cells.
 *
 * Two DP tables: pref[i][j] is true when the first j blocks fit in the first
 * i cells; suff[i][j] is true when blocks j.. fit in cells i... A cell can be
 * empty when some split of the blocks leaves it empty, and filled when some
 * block covers it in a placement the two tables both allow, with an empty
 * separator (or the line's edge) on each side of the block.
 */
function solveLine(clue, cells) {
  work++;
  const n = cells.length;
  const k = clue.length;
  const W = k + 1;
  ensureScratch(n, k);
  const pref = prefBuf;
  const suff = suffBuf;
  const size = (n + 1) * W;
  pref.fill(0, 0, size);
  suff.fill(0, 0, size);

  // Prefix counts of known-empty cells: a segment holds no EMPTY cell when
  // its prefix difference is 0, which makes every block-fit check O(1).
  const emptyPrefix = emptyPrefixBuf;
  emptyPrefix[0] = 0;
  for (let c = 0; c < n; c++) emptyPrefix[c + 1] = emptyPrefix[c] + (cells[c] === EMPTY ? 1 : 0);

  pref[0] = 1;
  for (let i = 1; i <= n; i++) {
    const base = i * W;
    const prev = (i - 1) * W;
    pref[base] = pref[prev] === 1 && cells[i - 1] !== FILLED ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      let ok = 0;
      if (pref[prev + j] === 1 && cells[i - 1] !== FILLED) {
        ok = 1; // cell i-1 empty, first j blocks already placed
      } else {
        const L = clue[j - 1];
        if (i >= L && emptyPrefix[i] - emptyPrefix[i - L] === 0) {
          if (i - L === 0) {
            if (j === 1) ok = 1; // block j-1 fills cells 0..i-1, nothing before it
          } else if (cells[i - L - 1] !== FILLED && pref[(i - L - 1) * W + j - 1] === 1) {
            ok = 1; // block ends at i-1, separator cell i-L-1 empty
          }
        }
      }
      pref[base + j] = ok;
    }
  }
  if (pref[n * W + k] !== 1) return null;

  suff[n * W + k] = 1;
  for (let i = n - 1; i >= 0; i--) {
    const base = i * W;
    const next = (i + 1) * W;
    suff[base + k] = suff[next + k] === 1 && cells[i] !== FILLED ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      let ok = 0;
      if (suff[next + j] === 1 && cells[i] !== FILLED) {
        ok = 1; // cell i empty, blocks j.. placed after it
      } else {
        const L = clue[j];
        if (i + L <= n && emptyPrefix[i + L] - emptyPrefix[i] === 0) {
          if (i + L === n) {
            if (j + 1 === k) ok = 1; // block j ends at the line's end, nothing after it
          } else if (cells[i + L] !== FILLED && suff[(i + L + 1) * W + j + 1] === 1) {
            ok = 1; // block j starts at i, separator cell i+L empty
          }
        }
      }
      suff[base + j] = ok;
    }
  }

  // A cell can be empty when some block split leaves it empty.
  const canEmpty = canEmptyBuf;
  for (let c = 0; c < n; c++) {
    canEmpty[c] = 0;
    for (let j = 0; j <= k; j++) {
      if (pref[c * W + j] === 1 && suff[(c + 1) * W + j] === 1) { canEmpty[c] = 1; break; }
    }
  }

  // A cell can be filled when some block covers it in an allowed placement.
  // The block needs an empty separator (or the line's edge) on both sides.
  const diff = diffBuf;
  diff.fill(0, 0, n + 1);
  for (let j = 0; j < k; j++) {
    const L = clue[j];
    for (let s = 0; s + L <= n; s++) {
      const beforeOk = s === 0 ? j === 0
        : (cells[s - 1] !== FILLED && pref[(s - 1) * W + j] === 1);
      if (!beforeOk) continue;
      let afterOk = false;
      if (s + L === n) afterOk = j + 1 === k;
      else afterOk = cells[s + L] !== FILLED && suff[(s + L + 1) * W + j + 1] === 1;
      if (afterOk && emptyPrefix[s + L] - emptyPrefix[s] === 0) {
        diff[s]++;
        diff[s + L]--;
      }
    }
  }
  const canFill = canFillBuf;
  let run = 0;
  for (let c = 0; c < n; c++) {
    run += diff[c];
    canFill[c] = run > 0 ? 1 : 0;
  }

  const out = cells.slice();
  let changed = false;
  for (let c = 0; c < n; c++) {
    if (canFill[c] === 0 && canEmpty[c] === 0) return null;
    if (canFill[c] === 1 && canEmpty[c] === 0 && out[c] !== FILLED) {
      out[c] = FILLED;
      changed = true;
    } else if (canFill[c] === 0 && canEmpty[c] === 1 && out[c] !== EMPTY) {
      out[c] = EMPTY;
      changed = true;
    }
  }
  return { cells: out, changed };
}

// ------------------------------------------------------- placement lists ---

/**
 * Enumerate the placements of a line's clue that agree with its known cells,
 * stopping after `cap` placements. Each placement is an Int8Array of EMPTY /
 * FILLED over the whole line. The count is exact when fewer than cap are
 * found; otherwise the list just proves there are at least cap.
 */
function enumPlacements(clue, cells, cap) {
  const n = cells.length;
  const k = clue.length;
  const out = [];
  const cur = new Int8Array(n).fill(EMPTY);
  const restMin = new Int32Array(k + 1);
  for (let j = k - 1; j >= 0; j--) restMin[j] = restMin[j + 1] + clue[j] + 1;
  function rec(j, pos) {
    if (out.length >= cap) return;
    if (j === k) {
      for (let c = pos; c < n; c++) if (cells[c] === FILLED) return;
      out.push(cur.slice());
      return;
    }
    const L = clue[j];
    const minRest = restMin[j] - 1; // blocks j.. plus separators between them
    for (let s = pos; s + minRest <= n; s++) {
      let ok = true;
      for (let c = pos; c < s; c++) {
        if (cells[c] === FILLED) { ok = false; break; }
      }
      if (!ok) break; // a filled cell before s blocks every later start too
      for (let c = s; c < s + L; c++) {
        if (cells[c] === EMPTY) { ok = false; break; }
      }
      if (!ok) continue;
      if (s + L < n && cells[s + L] === FILLED) continue; // separator must be empty
      for (let c = s; c < s + L; c++) cur[c] = FILLED;
      rec(j + 1, s + L + 1);
      for (let c = s; c < s + L; c++) cur[c] = EMPTY;
      if (out.length >= cap) return;
    }
  }
  rec(0, 0);
  return out;
}

// ------------------------------------------------------------ propagation ---

/**
 * Line-solve every row and column to a fixed point. Works on a copy and
 * returns it, or null on contradiction (or when the instance's work budget
 * runs out, in which case ctx.aborted is set). Only lines touched by a
 * change are re-solved, via dirty queues. seedRows/seedCols name the lines
 * to start dirty (null starts all of them); a seeded call is only correct
 * when the grid is already at a fixed point apart from those lines, which
 * is exactly the case for a one-cell probe.
 */
function propagate(grid, w, h, rows, cols, ctx, seedRows, seedCols, changedOut) {
  const g = grid.slice();
  const rowDirty = new Uint8Array(h);
  const colDirty = new Uint8Array(w);
  const rowQ = [];
  const colQ = [];
  if (seedRows === null) {
    for (let y = 0; y < h; y++) { rowDirty[y] = 1; rowQ.push(y); }
    for (let x = 0; x < w; x++) { colDirty[x] = 1; colQ.push(x); }
  } else {
    for (const y of seedRows) if (rowDirty[y] === 0) { rowDirty[y] = 1; rowQ.push(y); }
    for (const x of seedCols) if (colDirty[x] === 0) { colDirty[x] = 1; colQ.push(x); }
  }
  const line = new Int8Array(Math.max(w, h));
  while (rowQ.length > 0 || colQ.length > 0) {
    if (work >= ctx.limit) { ctx.aborted = true; return null; }
    while (rowQ.length > 0) {
      const y = rowQ.pop();
      rowDirty[y] = 0;
      for (let x = 0; x < w; x++) line[x] = g[y * w + x];
      const r = solveLine(rows[y], line.subarray(0, w));
      if (r === null) return null;
      if (r.changed) {
        for (let x = 0; x < w; x++) {
          if (r.cells[x] !== g[y * w + x]) {
            g[y * w + x] = r.cells[x];
            if (changedOut !== undefined) changedOut.push(y * w + x);
            if (colDirty[x] === 0) { colDirty[x] = 1; colQ.push(x); }
          }
        }
      }
    }
    while (colQ.length > 0) {
      const x = colQ.pop();
      colDirty[x] = 0;
      for (let y = 0; y < h; y++) line[y] = g[y * w + x];
      const r = solveLine(cols[x], line.subarray(0, h));
      if (r === null) return null;
      if (r.changed) {
        for (let y = 0; y < h; y++) {
          if (r.cells[y] !== g[y * w + x]) {
            g[y * w + x] = r.cells[y];
            if (changedOut !== undefined) changedOut.push(y * w + x);
            if (rowDirty[y] === 0) { rowDirty[y] = 1; rowQ.push(y); }
          }
        }
      }
    }
  }
  return g;
}

// ----------------------------------------------------------------- search ---

function isSolved(grid) {
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return false;
  return true;
}

/**
 * Pick the branching line: the row or column with the fewest consistent
 * placements (more than one; propagation already settled the one-placement
 * lines). Counting stops at the current best, so lines with many placements
 * cost almost nothing to reject. A line is only picked when its placement
 * list is complete (fewer than the cap it was counted with); a capped list
 * would miss placements and prune real solutions. Returns null when every
 * line still has many placements, and the caller then branches on one cell.
 */
function chooseBranchLine(grid, w, h, rows, cols) {
  const line = new Int8Array(Math.max(w, h));
  let best = null;
  let bestCount = 33;
  for (let y = 0; y < h; y++) {
    let unknowns = 0;
    for (let x = 0; x < w; x++) if (grid[y * w + x] === UNKNOWN) unknowns++;
    if (unknowns === 0) continue;
    for (let x = 0; x < w; x++) line[x] = grid[y * w + x];
    const placements = enumPlacements(rows[y], line.subarray(0, w), bestCount);
    if (placements.length < bestCount) {
      bestCount = placements.length;
      best = { isRow: true, index: y, placements };
      if (bestCount <= 2) return best;
    }
  }
  for (let x = 0; x < w; x++) {
    let unknowns = 0;
    for (let y = 0; y < h; y++) if (grid[y * w + x] === UNKNOWN) unknowns++;
    if (unknowns === 0) continue;
    for (let y = 0; y < h; y++) line[y] = grid[y * w + x];
    const placements = enumPlacements(cols[x], line.subarray(0, h), bestCount);
    if (placements.length < bestCount) {
      bestCount = placements.length;
      best = { isRow: false, index: x, placements };
      if (bestCount <= 2) return best;
    }
  }
  return best;
}

function countUnknown(g) {
  let n = 0;
  for (let i = 0; i < g.length; i++) if (g[i] === UNKNOWN) n++;
  return n;
}

/**
 * One probing pass over a propagated grid: for every unknown cell, try both
 * values with propagation.
 * - A value that contradicts forces the other one, and the other trial's
 *   whole propagated grid is adopted at once: every cell it forced is a
 *   sound consequence of the value now established.
 * - A trial that solves the puzzle is returned immediately.
 * - Otherwise the cells both trials agree on are forced.
 * Returns the new grid, or null on contradiction (or when the work budget
 * runs out). The caller repeats passes until one moves nothing.
 */
function probePass(g, w, h, rows, cols, ctx) {
  let cur = g;
  const unknowns = countUnknown(cur);
  for (let i = 0; i < cur.length; i++) {
    if (cur[i] !== UNKNOWN) continue;
    if (work >= ctx.limit) { ctx.aborted = true; return null; }
    const y = (i / w) | 0;
    const x = i % w;
    const ch1 = [];
    const t1 = cur.slice();
    t1[i] = FILLED;
    const r1 = propagate(t1, w, h, rows, cols, ctx, [y], [x], ch1);
    if (ctx.aborted) return null;
    if (r1 !== null && unknowns - 1 - ch1.length === 0) return r1;
    const ch2 = [];
    const t2 = cur.slice();
    t2[i] = EMPTY;
    const r2 = propagate(t2, w, h, rows, cols, ctx, [y], [x], ch2);
    if (ctx.aborted) return null;
    if (r2 !== null && unknowns - 1 - ch2.length === 0) return r2;
    if (r1 === null && r2 === null) return null;
    if (r1 === null) { cur = r2; continue; } // FILLED contradicts: adopt the EMPTY trial wholesale
    if (r2 === null) { cur = r1; continue; } // EMPTY contradicts: adopt the FILLED trial wholesale
    // A cell forced to the same value in both children is forced here.
    // Only cells either propagation changed can qualify, so intersect
    // the two changed lists instead of scanning the whole grid.
    const small = ch1.length <= ch2.length ? ch1 : ch2;
    const big = ch1.length <= ch2.length ? ch2 : ch1;
    const bigSet = new Set(big);
    const g2 = cur.slice();
    const dirtyRows = new Set();
    const dirtyCols = new Set();
    let changed = false;
    for (const j of small) {
      if (bigSet.has(j) && r1[j] !== UNKNOWN && r1[j] === r2[j] && g2[j] === UNKNOWN) {
        g2[j] = r1[j];
        dirtyRows.add((j / w) | 0);
        dirtyCols.add(j % w);
        changed = true;
      }
    }
    if (changed) {
      cur = propagate(g2, w, h, rows, cols, ctx, dirtyRows, dirtyCols);
      if (cur === null || ctx.aborted) return cur;
    }
  }
  return cur;
}

/**
 * Propagate a node, then probe to a fixed point: repeat probing passes
 * until one forces nothing. Probing runs at every node, as in the classic
 * line-solving/probing/backtracking solvers: a probe that cracks a node
 * saves a whole subtree of branching.
 * Returns the strengthened grid, or null.
 */
function solveNode(grid, w, h, rows, cols, ctx, depth) {
  let g = propagate(grid, w, h, rows, cols, ctx, null, null);
  if (g === null || ctx.aborted) return null;
  while (!isSolved(g)) {
    const before = countUnknown(g);
    g = probePass(g, w, h, rows, cols, ctx);
    if (g === null || ctx.aborted) return null;
    if (countUnknown(g) === before) break;
  }
  return g;
}
function pickCell(grid, w, h) {
  let best = -1;
  let bestCount = Infinity;
  for (let y = 0; y < h; y++) {
    let cnt = 0;
    let first = -1;
    for (let x = 0; x < w; x++) {
      if (grid[y * w + x] === UNKNOWN) { cnt++; if (first < 0) first = y * w + x; }
    }
    if (cnt > 0 && cnt < bestCount) { bestCount = cnt; best = first; }
  }
  for (let x = 0; x < w; x++) {
    let cnt = 0;
    let first = -1;
    for (let y = 0; y < h; y++) {
      if (grid[y * w + x] === UNKNOWN) { cnt++; if (first < 0) first = y * w + x; }
    }
    if (cnt > 0 && cnt < bestCount) { bestCount = cnt; best = first; }
  }
  return best;
}

/**
 * Depth-first search: propagate, then branch on a whole line's placements
 * when some line has few, else on one cell of the most constrained line.
 */
function dfs(grid, w, h, rows, cols, ctx, depth) {
  const g = solveNode(grid, w, h, rows, cols, ctx, depth);
  if (g === null || ctx.aborted) return null;
  if (isSolved(g)) return g;
  const branch = chooseBranchLine(g, w, h, rows, cols);
  if (branch !== null) {
    for (const p of branch.placements) {
      const g2 = g.slice();
      if (branch.isRow) {
        for (let x = 0; x < w; x++) g2[branch.index * w + x] = p[x];
      } else {
        for (let y = 0; y < h; y++) g2[y * w + branch.index] = p[y];
      }
      const r = dfs(g2, w, h, rows, cols, ctx, depth + 1);
      if (r !== null) return r;
      if (ctx.aborted) return null;
    }
    return null;
  }
  const cell = pickCell(g, w, h);
  if (cell < 0) return null;
  for (let t = 0; t < 2; t++) {
    const v = t === 0 ? FILLED : EMPTY;
    const g2 = g.slice();
    g2[cell] = v;
    const r = dfs(g2, w, h, rows, cols, ctx, depth + 1);
    if (r !== null) return r;
    if (ctx.aborted) return null;
  }
  return null;
}

// ------------------------------------------------------------------- main ---

const INPUT = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

for (const id of readdirSync(INPUT).sort()) {
  const puzzle = parsePuzzle(readFileSync(join(INPUT, id, 'puzzle.txt'), 'utf8'));
  const { w, h } = puzzle;
  const start = new Int8Array(w * h).fill(UNKNOWN);
  const cap = instanceWorkLimit(w, h);
  const ctx = { limit: work + cap, aborted: false };
  const solved = dfs(start, w, h, puzzle.rows, puzzle.cols, ctx, 0);
  let grid = solved;
  if (grid === null) {
    // Unsolved within budget (or contradictory, which a generated puzzle
    // never is): fall back to a short propagation-only partial grid so the
    // instance is still answered in the stated format. The budget here is
    // deliberately tiny -- the search already spent this instance's share.
    const partial = propagate(start, w, h, puzzle.rows, puzzle.cols,
      { limit: work + 10000, aborted: false }, null, null);
    grid = partial !== null ? partial : start;
  }
  mkdirSync(join(OUTPUT, id), { recursive: true });
  writeFileSync(join(OUTPUT, id, 'solution.txt'), gridText(w, h, grid));
}
