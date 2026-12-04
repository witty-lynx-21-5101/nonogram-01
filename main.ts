// main.ts — Nonogram solver for make.fun nonogram-solver-01-run-20261202.
//
// Original implementation, written from scratch for this competition:
//   1. exact line solving (forward/backward DP over block placements) to a
//      fixed point, with dirty-line propagation;
//   2. full two-way probing: every unknown cell is tried filled and empty,
//      contradictions rule a value out, and cells both trials agree on are set;
//   3. deterministic depth-first search, branching on whole lines;
//   4. large puzzles (over 50 a side): belief-propagation decimation
//      (high-confidence fixes only, exact propagation after every batch)
//      with an exact probe/DFS tail — see solveLarge below. at each
//      node the line with the fewest consistent placements (counted by a
//      capped DP) is tried placement by placement, falling back to a single
//      cell of the most constrained line when every line has too many.
//
// All budgets are counted in line solves, never wall clock, and no randomness
// or clock is read anywhere, so two executions write identical bytes.
// Plain JavaScript (no TypeScript syntax), Node builtins only.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// ---------------------------------------------------------------------------
// Line solver: forward/backward DP over block placements.
//
// solveLine(line, clue, out, S) writes into out[] the value every placement
// consistent with the line agrees on (FILLED / EMPTY / UNKNOWN), or returns
// false when no placement fits (contradiction). line/out are Int8Array views
// of length L; clue is an array of block lengths (empty array = blank line).
// ---------------------------------------------------------------------------

function makeScratch(maxLen, maxBlocks, W, H) {
  const L = maxLen + 1;
  return {
    fwd: new Uint8Array((maxBlocks + 1) * L),
    bwd: new Uint8Array((maxBlocks + 1) * L),
    preF: new Int32Array(L),
    preE: new Int32Array(L),
    diff: new Int32Array(L),
    rowCells: new Int8Array(W),
    rowOut: new Int8Array(W),
    colCells: new Int8Array(H),
    colOut: new Int8Array(H),
    cnt: new Int32Array((maxBlocks + 1) * (maxLen + 1)),
    lineBuf: new Int8Array(maxLen),
  };
}

function solveLine(line, clue, out, S) {
  const L = line.length;
  const k = clue.length;
  const W = L + 1;
  const { fwd, bwd, preF, preE, diff } = S;

  preF[0] = 0;
  preE[0] = 0;
  for (let i = 0; i < L; i++) {
    preF[i + 1] = preF[i] + (line[i] === FILLED ? 1 : 0);
    preE[i + 1] = preE[i] + (line[i] === EMPTY ? 1 : 0);
  }

  // fwd[j*W+i]: the first j blocks fit inside cells [0, i).
  for (let i = 0; i <= L; i++) fwd[i] = preF[i] === 0 ? 1 : 0;
  for (let j = 1; j <= k; j++) fwd[j * W] = 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W;
    const prev = (j - 1) * W;
    for (let i = 1; i <= L; i++) {
      let ok = 0;
      if (line[i - 1] !== FILLED && fwd[base + i - 1]) {
        ok = 1;
      } else {
        const s = i - len;
        if (s >= 0 && preE[i] - preE[s] === 0) {
          if (j === 1) {
            if (fwd[s]) ok = 1;
          } else if (s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1]) {
            ok = 1;
          }
        }
      }
      fwd[base + i] = ok;
    }
  }
  if (!fwd[k * W + L]) return false;

  // bwd[j*W+i]: blocks j..k-1 fit inside cells [i, L).
  for (let j = 0; j < k; j++) bwd[j * W + L] = 0;
  for (let i = 0; i <= L; i++) bwd[k * W + i] = preF[L] - preF[i] === 0 ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W;
    const next = (j + 1) * W;
    for (let i = L - 1; i >= 0; i--) {
      let ok = 0;
      if (line[i] !== FILLED && bwd[base + i + 1]) {
        ok = 1;
      } else {
        const e = i + len;
        if (e <= L && preE[e] - preE[i] === 0) {
          if (j === k - 1) {
            if (bwd[k * W + e]) ok = 1;
          } else if (e < L && line[e] !== FILLED && bwd[next + e + 1]) {
            ok = 1;
          }
        }
      }
      bwd[base + i] = ok;
    }
  }

  // Mark every cell covered by at least one feasible block placement.
  for (let i = 0; i <= L; i++) diff[i] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (preE[s + len] - preE[s] !== 0) continue;
      const left =
        j === 0
          ? fwd[s] === 1
          : s >= 1 && line[s - 1] !== FILLED && fwd[j * W + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right =
        j === k - 1
          ? bwd[k * W + e] === 1
          : e < L && line[e] !== FILLED && bwd[(j + 1) * W + e + 1] === 1;
      if (!right) continue;
      diff[s]++;
      diff[e]--;
    }
  }

  let run = 0;
  for (let c = 0; c < L; c++) {
    run += diff[c];
    const canFill = run > 0;
    let canEmpty = 0;
    if (line[c] !== FILLED) {
      for (let j = 0; j <= k; j++) {
        if (fwd[j * W + c] === 1 && bwd[j * W + c + 1] === 1) {
          canEmpty = 1;
          break;
        }
      }
    }
    if (!canFill && !canEmpty) return false;
    out[c] = canFill && canEmpty ? UNKNOWN : canFill ? FILLED : EMPTY;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Grid helpers
// ---------------------------------------------------------------------------

function lineClueOf(cells) {
  const out = [];
  let run = 0;
  for (let i = 0; i < cells.length; i++) {
    if (cells[i] === FILLED) run++;
    else if (run > 0) {
      out.push(run);
      run = 0;
    }
  }
  if (run > 0) out.push(run);
  return out;
}

function sameClue(a, b) {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

function verifyGrid(P, grid) {
  const W = P.width;
  const H = P.height;
  const buf = new Int8Array(Math.max(W, H));
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) buf[x] = grid[y * W + x];
    if (!sameClue(lineClueOf(buf.subarray(0, W)), P.rows[y])) return false;
  }
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) buf[y] = grid[y * W + x];
    if (!sameClue(lineClueOf(buf.subarray(0, H)), P.cols[x])) return false;
  }
  return true;
}

function readPuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  return {
    width,
    height,
    rows: lines.slice(1, 1 + height).map(clue),
    cols: lines.slice(1 + height, 1 + height + width).map(clue),
  };
}

function gridText(P, grid) {
  const W = P.width;
  const lines = [];
  for (let y = 0; y < P.height; y++) {
    let s = '';
    for (let x = 0; x < W; x++) s += grid[y * W + x] === FILLED ? '#' : '.';
    lines.push(s);
  }
  return lines.join('\n') + '\n';
}

// ---------------------------------------------------------------------------
// Propagation to a fixed point, with dirty rows/columns.
// Returns 'solved' | 'stuck' | 'contradiction' | 'over' (work budget spent).
// work is {n} counting line solves; limit is the cap in the same units.
// ---------------------------------------------------------------------------

function propagate(P, grid, S, work, limit, dirtyR, dirtyC) {
  const W = P.width;
  const H = P.height;
  const { rowCells, rowOut, colCells, colOut } = S;
  for (;;) {
    let changed = false;
    for (let y = 0; y < H; y++) {
      if (!dirtyR[y]) continue;
      dirtyR[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) {
        rowCells[x] = grid[y * W + x];
        if (rowCells[x] === UNKNOWN) unknown++;
      }
      if (unknown === 0) {
        // A line filled by crossing deductions may already break its clue:
        // catch that contradiction now instead of searching under it.
        if (!sameClue(lineClueOf(rowCells.subarray(0, W)), P.rows[y])) {
          return 'contradiction';
        }
        continue;
      }
      if (++work.n > limit) return 'over';
      if (!solveLine(rowCells.subarray(0, W), P.rows[y], rowOut, S)) {
        return 'contradiction';
      }
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowCells[x]) {
          grid[y * W + x] = rowOut[x];
          dirtyC[x] = 1;
          changed = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!dirtyC[x]) continue;
      dirtyC[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) {
        colCells[y] = grid[y * W + x];
        if (colCells[y] === UNKNOWN) unknown++;
      }
      if (unknown === 0) {
        if (!sameClue(lineClueOf(colCells.subarray(0, H)), P.cols[x])) {
          return 'contradiction';
        }
        continue;
      }
      if (++work.n > limit) return 'over';
      if (!solveLine(colCells.subarray(0, H), P.cols[x], colOut, S)) {
        return 'contradiction';
      }
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colCells[y]) {
          grid[y * W + x] = colOut[y];
          dirtyR[y] = 1;
          changed = true;
        }
      }
    }
    if (!changed) break;
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return verifyGrid(P, grid) ? 'solved' : 'contradiction';
}

// Propagate after setting one cell: only its row and column start dirty.
function propagateDirty(P, grid, S, work, limit, cell) {
  const dr = new Uint8Array(P.height);
  const dc = new Uint8Array(P.width);
  dr[(cell / P.width) | 0] = 1;
  dc[cell % P.width] = 1;
  return propagate(P, grid, S, work, limit, dr, dc);
}

// One trial: copy the grid, set cell to value, propagate from that cell.
function trial(P, grid, cell, value, S, work, limit) {
  const g = grid.slice();
  g[cell] = value;
  const status = propagateDirty(P, g, S, work, limit, cell);
  return { status, grid: g };
}

// ---------------------------------------------------------------------------
// Probing: try every unknown cell both ways. A value that contradicts is
// ruled out; cells both trials agree on are set. Repeats until a full pass
// moves nothing. Returns 'solved' | 'stuck' | 'contradiction' | 'over'.
// ---------------------------------------------------------------------------

function probePass(P, grid, S, work, limit) {
  const W = P.width;
  const H = P.height;
  const rowU = new Int32Array(H);
  const colU = new Int32Array(W);
  const cells = [];
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] === UNKNOWN) {
      cells.push(i);
      rowU[(i / W) | 0]++;
      colU[i % W]++;
    }
  }
  if (cells.length === 0) return { status: 'stuck', moved: false };
  // Most constrained cells first (fewest unknowns on either of their lines).
  cells.sort((a, b) => {
    const ma = Math.min(rowU[(a / W) | 0], colU[a % W]);
    const mb = Math.min(rowU[(b / W) | 0], colU[b % W]);
    return ma - mb || a - b;
  });
  let moved = false;
  for (const cell of cells) {
    if (grid[cell] !== UNKNOWN) continue;
    if (work.n > limit) return { status: 'over', moved };
    const a = trial(P, grid, cell, FILLED, S, work, limit);
    if (a.status === 'solved') {
      grid.set(a.grid);
      return { status: 'solved', moved: true };
    }
    if (a.status === 'over') return { status: 'over', moved };
    const b = trial(P, grid, cell, EMPTY, S, work, limit);
    if (b.status === 'solved') {
      grid.set(b.grid);
      return { status: 'solved', moved: true };
    }
    if (b.status === 'over') return { status: 'over', moved };
    if (a.status === 'contradiction' && b.status === 'contradiction') {
      return { status: 'contradiction', moved };
    }
    if (a.status === 'contradiction') {
      grid.set(b.grid);
      moved = true;
      continue;
    }
    if (b.status === 'contradiction') {
      grid.set(a.grid);
      moved = true;
      continue;
    }
    // Both stuck: keep what the two trials agree on.
    const changed = [];
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
        grid[i] = a.grid[i];
        changed.push(i);
      }
    }
    if (changed.length > 0) {
      moved = true;
      const dr = new Uint8Array(H);
      const dc = new Uint8Array(W);
      for (const i of changed) {
        dr[(i / W) | 0] = 1;
        dc[i % W] = 1;
      }
      const st = propagate(P, grid, S, work, limit, dr, dc);
      if (st === 'solved') return { status: 'solved', moved: true };
      if (st === 'contradiction') return { status: 'contradiction', moved };
      if (st === 'over') return { status: 'over', moved };
    }
  }
  return { status: 'stuck', moved };
}

function probe(P, grid, S, work, limit) {
  for (;;) {
    const r = probePass(P, grid, S, work, limit);
    if (r.status !== 'stuck') return r.status;
    if (!r.moved) return 'stuck';
  }
}

// ---------------------------------------------------------------------------
// Placement counting and enumeration for one line.
//
// countPlacements(line, clue, cap, S) fills S.cnt with a suffix DP: cnt[j][i]
// is the number of ways to place blocks j..k-1 in cells [i, L), capped at
// cap+1, and returns cnt[0][0]. enumPlacements reuses that table to list
// the placements (at most cap), each an Int8Array of FILLED/EMPTY.
// ---------------------------------------------------------------------------

function countPlacements(line, clue, cap, S) {
  const L = line.length;
  const k = clue.length;
  const W = L + 1;
  const cnt = S.cnt;
  const { preF, preE } = S;
  preF[0] = 0;
  preE[0] = 0;
  for (let i = 0; i < L; i++) {
    preF[i + 1] = preF[i] + (line[i] === FILLED ? 1 : 0);
    preE[i + 1] = preE[i] + (line[i] === EMPTY ? 1 : 0);
  }
  const cap1 = cap + 1;
  for (let i = 0; i <= L; i++) cnt[k * W + i] = preF[L] - preF[i] === 0 ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W;
    const next = (j + 1) * W;
    cnt[base + L] = 0;
    for (let i = L - 1; i >= 0; i--) {
      let n = line[i] !== FILLED ? cnt[base + i + 1] : 0;
      const e = i + len;
      if (e <= L && preE[e] - preE[i] === 0) {
        const rest =
          j === k - 1
            ? cnt[k * W + e]
            : e < L && line[e] !== FILLED
              ? cnt[next + e + 1]
              : 0;
        n += rest;
        if (n > cap1) n = cap1;
      }
      cnt[base + i] = n;
    }
  }
  return cnt[0];
}

function enumPlacements(line, clue, cap, S, list) {
  const L = line.length;
  const k = clue.length;
  const W = L + 1;
  const cnt = S.cnt;
  const cur = new Int8Array(L).fill(EMPTY);
  const rec = (j, i) => {
    if (list.length >= cap) return;
    if (j === k) {
      for (let t = i; t < L; t++) if (line[t] === FILLED) return;
      list.push(cur.slice());
      return;
    }
    if (i < L && line[i] !== FILLED && cnt[j * W + i + 1] > 0) {
      rec(j, i + 1);
      if (list.length >= cap) return;
    }
    const len = clue[j];
    const e = i + len;
    if (e <= L) {
      let ok = true;
      for (let t = i; t < e; t++) {
        if (line[t] === EMPTY) {
          ok = false;
          break;
        }
      }
      if (ok) {
        const rest =
          j === k - 1
            ? cnt[k * W + e]
            : e < L && line[e] !== FILLED
              ? cnt[(j + 1) * W + e + 1]
              : 0;
        if (rest > 0) {
          for (let t = i; t < e; t++) cur[t] = FILLED;
          rec(j + 1, j === k - 1 ? e : e + 1);
          for (let t = i; t < e; t++) cur[t] = EMPTY;
        }
      }
    }
  };
  rec(0, 0);
}

function gatherLine(P, grid, S, isRow, idx) {
  const W = P.width;
  const buf = S.lineBuf;
  if (isRow) {
    for (let x = 0; x < W; x++) buf[x] = grid[idx * W + x];
    return { cells: buf.subarray(0, W), clue: P.rows[idx] };
  }
  for (let y = 0; y < P.height; y++) buf[y] = grid[y * W + idx];
  return { cells: buf.subarray(0, P.height), clue: P.cols[idx] };
}

function firstUnknownCell(P, grid, isRow, idx) {
  const W = P.width;
  if (isRow) {
    for (let x = 0; x < W; x++) if (grid[idx * W + x] === UNKNOWN) return idx * W + x;
    return -1;
  }
  for (let y = 0; y < P.height; y++) {
    if (grid[y * W + idx] === UNKNOWN) return y * W + idx;
  }
  return -1;
}

// ---------------------------------------------------------------------------
// Depth-first search (iterative, explicit stack) branching on whole lines.
//
// At each node, pick the line with the fewest consistent placements (counted
// with a cap); branching over a line's placements settles the whole line at
// once. If every line has too many placements, fall back to branching on a
// single cell of the line with the fewest unknowns, FILLED first.
// ---------------------------------------------------------------------------

const PLACE_CAP = 128;

function pickBranch(P, grid, S) {
  const W = P.width;
  const H = P.height;
  const rowU = new Int32Array(H);
  const colU = new Int32Array(W);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] === UNKNOWN) {
        rowU[y]++;
        colU[x]++;
      }
    }
  }
  let fbCell = -1;
  let fbCount = Infinity;
  let best = null;
  let bestCount = Infinity;
  const consider = (isRow, idx, u) => {
    if (u === 0) return;
    if (u < fbCount) {
      fbCount = u;
      fbCell = firstUnknownCell(P, grid, isRow, idx);
    }
    if (u > 24) return;
    const { cells, clue } = gatherLine(P, grid, S, isRow, idx);
    // countPlacements caps at PLACE_CAP+1: a count of PLACE_CAP+1 means the
    // true count is at least that, so the line must NOT be branched on by
    // enumeration (it would miss placements and make the search incomplete).
    const n = countPlacements(cells, clue, PLACE_CAP, S);
    if (n >= 2 && n <= PLACE_CAP && n < bestCount) {
      bestCount = n;
      best = { isRow, idx };
    }
  };
  for (let y = 0; y < H; y++) consider(true, y, rowU[y]);
  for (let x = 0; x < W; x++) consider(false, x, colU[x]);
  if (best) {
    const { cells, clue } = gatherLine(P, grid, S, best.isRow, best.idx);
    countPlacements(cells, clue, PLACE_CAP, S);
    const placements = [];
    enumPlacements(cells, clue, PLACE_CAP, S, placements);
    if (placements.length >= 2) {
      return { kind: 'line', isRow: best.isRow, idx: best.idx, placements };
    }
  }
  if (fbCell >= 0) return { kind: 'cell', cell: fbCell };
  return null;
}

// Write a placement into the grid; returns the changed cell indices.
function applyPlacement(P, grid, isRow, idx, placement) {
  const W = P.width;
  const changed = [];
  if (isRow) {
    for (let x = 0; x < W; x++) {
      const cell = idx * W + x;
      if (grid[cell] !== placement[x]) {
        grid[cell] = placement[x];
        changed.push(cell);
      }
    }
  } else {
    for (let y = 0; y < P.height; y++) {
      const cell = y * W + idx;
      if (grid[cell] !== placement[y]) {
        grid[cell] = placement[y];
        changed.push(cell);
      }
    }
  }
  return changed;
}

function dirtyFor(P, changed, isRow, idx) {
  const dr = new Uint8Array(P.height);
  const dc = new Uint8Array(P.width);
  if (isRow) dr[idx] = 1;
  else dc[idx] = 1;
  for (const c of changed) {
    dr[(c / P.width) | 0] = 1;
    dc[c % P.width] = 1;
  }
  return { dr, dc };
}

function search(P, startGrid, S, work, limit) {
  let grid = startGrid;
  let hasUnknown = false;
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] === UNKNOWN) {
      hasUnknown = true;
      break;
    }
  }
  if (!hasUnknown) return verifyGrid(P, grid) ? grid : null;

  const stack = [];
  let dr = new Uint8Array(P.height).fill(1);
  let dc = new Uint8Array(P.width).fill(1);
  for (;;) {
    const st = propagate(P, grid, S, work, limit, dr, dc);
    if (st === 'solved') return grid;
    if (st === 'over') return null;
    if (st === 'contradiction') {
      let advanced = false;
      while (stack.length > 0) {
        const fr = stack[stack.length - 1];
        fr.next++;
        if (fr.next < fr.options) {
          grid = fr.grid.slice();
          if (fr.kind === 'cell') {
            grid[fr.cell] = EMPTY;
            dr = new Uint8Array(P.height);
            dc = new Uint8Array(P.width);
            dr[(fr.cell / P.width) | 0] = 1;
            dc[fr.cell % P.width] = 1;
          } else {
            const changed = applyPlacement(P, grid, fr.isRow, fr.idx, fr.placements[fr.next]);
            ({ dr, dc } = dirtyFor(P, changed, fr.isRow, fr.idx));
          }
          advanced = true;
          break;
        }
        stack.pop();
      }
      if (!advanced) return null;
      continue;
    }
    // Stuck: branch.
    const br = pickBranch(P, grid, S);
    if (!br) return verifyGrid(P, grid) ? grid : null;
    if (br.kind === 'cell') {
      stack.push({ kind: 'cell', grid: grid.slice(), cell: br.cell, options: 2, next: 0 });
      grid[br.cell] = FILLED;
      dr = new Uint8Array(P.height);
      dc = new Uint8Array(P.width);
      dr[(br.cell / P.width) | 0] = 1;
      dc[br.cell % P.width] = 1;
    } else {
      stack.push({
        kind: 'line',
        grid: grid.slice(),
        isRow: br.isRow,
        idx: br.idx,
        placements: br.placements,
        options: br.placements.length,
        next: 0,
      });
      const changed = applyPlacement(P, grid, br.isRow, br.idx, br.placements[0]);
      ({ dr, dc } = dirtyFor(P, changed, br.isRow, br.idx));
    }
  }
}

// ---------------------------------------------------------------------------
// Fallback completion: if the budgets run out, fill the grid row by row with
// the first placement consistent with the known cells (bounded search), so
// the answer is always in the stated format. Unknowns left over become '.'.
// ---------------------------------------------------------------------------

function firstPlacement(line, clue, out, steps) {
  const L = line.length;
  const k = clue.length;
  const pos = new Int8Array(L);
  const rec = (j, start) => {
    if (++steps.n > 200000) return false;
    if (j === k) {
      for (let i = start; i < L; i++) if (line[i] === FILLED) return false;
      out.set(pos);
      return true;
    }
    const len = clue[j];
    let rest = 0;
    for (let t = j; t < k; t++) rest += clue[t] + (t > j ? 1 : 0);
    for (let s = start; s + rest <= L; s++) {
      let ok = true;
      for (let i = start; i < s; i++) {
        if (line[i] === FILLED) {
          ok = false;
          break;
        }
      }
      if (!ok) continue;
      for (let i = s; i < s + len; i++) {
        if (line[i] === EMPTY) {
          ok = false;
          break;
        }
      }
      if (!ok) continue;
      if (j < k - 1 && line[s + len] === FILLED) continue;
      for (let i = s; i < s + len; i++) pos[i] = FILLED;
      if (rec(j + 1, s + len + 1)) return true;
      for (let i = s; i < s + len; i++) pos[i] = EMPTY;
    }
    return false;
  };
  return rec(0, 0);
}

function completeGrid(P, grid) {
  const W = P.width;
  const out = new Int8Array(W);
  const steps = { n: 0 };
  for (let y = 0; y < P.height; y++) {
    const row = grid.subarray(y * W, (y + 1) * W);
    if (firstPlacement(row, P.rows[y], out, steps)) {
      for (let x = 0; x < W; x++) grid[y * W + x] = out[x];
    } else {
      for (let x = 0; x < W; x++) {
        if (grid[y * W + x] === UNKNOWN) grid[y * W + x] = EMPTY;
      }
    }
  }
}

// ---- Belief propagation + decimation for large puzzles (60-70 a side) ----
// Factor graph: each cell has exactly two factors (its row automaton, its
// column automaton). Messages are factor->cell distributions from scaled
// forward-backward DP over the run-length automaton. Decimation fixes only
// high-confidence cells (belief <= 0.01 or >= 0.99); after every batch the
// exact propagator checks the partial grid, so a wrong fix is caught as
// soon as it becomes detectable. When no cell is confident any more, the
// exact probe+DFS tail finishes the puzzle. Fully deterministic: no clock,
// no randomness anywhere in this path (ties break by cell index).

function bpBuildAuto(clue) {
  const k = clue.length;
  const base = new Int32Array(k + 1);
  for (let j = 0; j < k; j++) base[j + 1] = base[j] + clue[j] + 1;
  const nS = base[k] + 1;
  const tF = new Int32Array(nS).fill(-1), tE = new Int32Array(nS).fill(-1);
  const accept = new Uint8Array(nS);
  const stateOf = (j, r) => (j < k ? base[j] + r : base[k]);
  for (let j = 0; j <= k; j++) {
    const rMax = j < k ? clue[j] : 0;
    for (let r = 0; r <= rMax; r++) {
      const s = stateOf(j, r);
      if (r === 0) tE[s] = s; else if (r === clue[j]) tE[s] = stateOf(j + 1, 0);
      if (r === 0) { if (j < k) tF[s] = stateOf(j, 1); }
      else if (r < clue[j]) tF[s] = stateOf(j, r + 1);
    }
  }
  accept[base[k]] = 1;
  if (k > 0) accept[stateOf(k - 1, clue[k - 1])] = 1;
  return { k, nS, tF, tE, accept };
}

function bpFactorMessages(auto, L, w0, w1, msg1, alpha, beta) {
  const S = auto.nS;
  const { tF, tE, accept } = auto;
  alpha.fill(0); beta.fill(0);
  alpha[0] = 1;
  for (let i = 0; i < L; i++) {
    const row = i * S, nxt = (i + 1) * S;
    let sum = 0;
    for (let s = 0; s < S; s++) {
      const c = alpha[row + s]; if (c === 0) continue;
      const nsE = tE[s]; if (nsE >= 0) { const v = c * w0[i]; alpha[nxt + nsE] += v; sum += v; }
      const nsF = tF[s]; if (nsF >= 0) { const v = c * w1[i]; alpha[nxt + nsF] += v; sum += v; }
    }
    if (sum === 0) return 0;
    const inv = 1 / sum;
    for (let s = 0; s < S; s++) alpha[nxt + s] *= inv;
  }
  let total = 0;
  for (let s = 0; s < S; s++) if (accept[s]) total += alpha[L * S + s];
  if (total === 0) return 0;
  for (let s = 0; s < S; s++) beta[L * S + s] = accept[s] ? 1 : 0;
  for (let i = L - 1; i >= 0; i--) {
    const row = i * S, nxt = (i + 1) * S;
    let sum = 0;
    for (let s = 0; s < S; s++) {
      let v = 0;
      const nsE = tE[s]; if (nsE >= 0) v += w0[i] * beta[nxt + nsE];
      const nsF = tF[s]; if (nsF >= 0) v += w1[i] * beta[nxt + nsF];
      beta[row + s] = v; sum += v;
    }
    if (sum === 0) return 0;
    const inv = 1 / sum;
    for (let s = 0; s < S; s++) beta[row + s] *= inv;
  }
  for (let i = 0; i < L; i++) {
    const row = i * S, nxt = (i + 1) * S;
    let m0 = 0, m1 = 0;
    for (let s = 0; s < S; s++) {
      const c = alpha[row + s]; if (c === 0) continue;
      const nsE = tE[s]; if (nsE >= 0) m0 += c * beta[nxt + nsE];
      const nsF = tF[s]; if (nsF >= 0) m1 += c * beta[nxt + nsF];
    }
    const tot = m0 + m1;
    msg1[i] = tot === 0 ? 0.5 : m1 / tot;
  }
  return total;
}

const bpClampLO = (p) => { const q = Math.min(Math.max(p, 1e-9), 1 - 1e-9); return Math.log(q / (1 - q)); };
const bpSig = (lo) => { if (lo > 30) return 1 - 1e-13; if (lo < -30) return 1e-13; return 1 / (1 + Math.exp(-lo)); };

class BP {
  constructor(P) {
    this.P = P;
    this.W = P.width; this.H = P.height;
    this.rowAutos = P.rows.map(bpBuildAuto);
    this.colAutos = P.cols.map(bpBuildAuto);
    this.fixed = new Int8Array(this.W * this.H).fill(-1);
    this.rowMsg = new Float64Array(this.W * this.H).fill(0.5);
    this.colMsg = new Float64Array(this.W * this.H).fill(0.5);
    const maxS = Math.max(...this.rowAutos.map(a => a.nS), ...this.colAutos.map(a => a.nS));
    const maxL = Math.max(this.W, this.H);
    this.alpha = new Float64Array((maxL + 1) * maxS);
    this.beta = new Float64Array((maxL + 1) * maxS);
    this.w0 = new Float64Array(maxL); this.w1 = new Float64Array(maxL);
    this.msg = new Float64Array(maxL);
  }
  run(maxIter = 80, tol = 1e-3, damp = 0.3) {
    const { W, H } = this;
    let maxChange = Infinity, iters = 0;
    for (let it = 0; it < maxIter; it++) {
      maxChange = 0; iters = it + 1;
      for (let y = 0; y < H; y++) {
        const auto = this.rowAutos[y];
        for (let x = 0; x < W; x++) {
          const f = this.fixed[y * W + x];
          if (f === 0) { this.w0[x] = 1; this.w1[x] = 0; }
          else if (f === 1) { this.w0[x] = 0; this.w1[x] = 1; }
          else { const c = this.colMsg[y * W + x]; this.w0[x] = 1 - c; this.w1[x] = c; }
        }
        const tot = bpFactorMessages(auto, W, this.w0, this.w1, this.msg, this.alpha, this.beta);
        if (tot === 0) return { ok: false, iters, maxChange: Infinity };
        for (let x = 0; x < W; x++) {
          const idx = y * W + x;
          if (this.fixed[idx] >= 0) { this.rowMsg[idx] = this.fixed[idx] === 1 ? 1 - 1e-12 : 1e-12; continue; }
          const p = bpSig((1 - damp) * bpClampLO(this.msg[x]) + damp * bpClampLO(this.rowMsg[idx]));
          maxChange = Math.max(maxChange, Math.abs(p - this.rowMsg[idx]));
          this.rowMsg[idx] = p;
        }
      }
      for (let x = 0; x < W; x++) {
        const auto = this.colAutos[x];
        for (let y = 0; y < H; y++) {
          const f = this.fixed[y * W + x];
          if (f === 0) { this.w0[y] = 1; this.w1[y] = 0; }
          else if (f === 1) { this.w0[y] = 0; this.w1[y] = 1; }
          else { const r = this.rowMsg[y * W + x]; this.w0[y] = 1 - r; this.w1[y] = r; }
        }
        const tot = bpFactorMessages(auto, H, this.w0, this.w1, this.msg, this.alpha, this.beta);
        if (tot === 0) return { ok: false, iters, maxChange: Infinity };
        for (let y = 0; y < H; y++) {
          const idx = y * W + x;
          if (this.fixed[idx] >= 0) { this.colMsg[idx] = this.fixed[idx] === 1 ? 1 - 1e-12 : 1e-12; continue; }
          const p = bpSig((1 - damp) * bpClampLO(this.msg[y]) + damp * bpClampLO(this.colMsg[idx]));
          maxChange = Math.max(maxChange, Math.abs(p - this.colMsg[idx]));
          this.colMsg[idx] = p;
        }
      }
      if (maxChange < tol) break;
    }
    return { ok: true, iters, maxChange };
  }
  beliefs() {
    const b = new Float64Array(this.W * this.H);
    for (let i = 0; i < b.length; i++) {
      if (this.fixed[i] >= 0) { b[i] = this.fixed[i]; continue; }
      const r = this.rowMsg[i], c = this.colMsg[i];
      const p1 = r * c, p0 = (1 - r) * (1 - c);
      b[i] = p1 + p0 === 0 ? 0.5 : p1 / (p1 + p0);
    }
    return b;
  }
}

// Hybrid large-puzzle solver: BP decimation (high-confidence fixes only,
// exact propagation after every batch) + exact probe/DFS tail.
// Returns a solved grid, or null. Budgets are counted in work (BP iterations
// and line solves), never wall clock, so two runs agree byte for byte.
const BP_CONF = 0.49; // fix only beliefs <= 0.01 or >= 0.99
const BP_BATCH = 200;
const BP_ROUNDS = 120;

function solveLarge(P, G) {
  const W = P.width, H = P.height;
  let maxBlocks = 0;
  for (const c of P.rows) maxBlocks = Math.max(maxBlocks, c.length);
  for (const c of P.cols) maxBlocks = Math.max(maxBlocks, c.length);
  const S = makeScratch(Math.max(W, H), maxBlocks, W, H);
  const work = { n: 0 };
  const tailLimit = 150000; // line solves for the exact tail phase
  const grid = new Int8Array(W * H); // UNKNOWN / FILLED / EMPTY
  const bp = new BP(P);
  const syncGridFromBP = () => {
    for (let i = 0; i < grid.length; i++) {
      if (bp.fixed[i] >= 0) grid[i] = bp.fixed[i] === 1 ? FILLED : EMPTY;
    }
  };
  const syncBPFromGrid = () => {
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] !== UNKNOWN) bp.fixed[i] = grid[i] === FILLED ? 1 : 0;
    }
  };
  const allDirty = () => ({ dr: new Uint8Array(H).fill(1), dc: new Uint8Array(W).fill(1) });

  for (let round = 0; round < BP_ROUNDS && G.bp < BP_GLOBAL_CAP; round++) {
    const r = bp.run(80, 1e-3, 0.3);
    G.bp += r.iters;
    if (!r.ok) return null;
    syncGridFromBP();
    // Exact propagation check on the partial grid (sound: catches a wrong
    // fix as soon as the fixed cells make some line impossible).
    let { dr, dc } = allDirty();
    let st = propagate(P, grid, S, work, tailLimit, dr, dc);
    if (st === 'solved') { G.n += work.n; return { grid, solved: true, work: work.n }; }
    if (st === 'contradiction' || st === 'over') return null;
    syncBPFromGrid();
    const b = bp.beliefs();
    const cands = [];
    for (let i = 0; i < b.length; i++) {
      if (bp.fixed[i] < 0 && Math.abs(b[i] - 0.5) >= BP_CONF) cands.push([Math.abs(b[i] - 0.5), i, b[i]]);
    }
    if (cands.length === 0) break; // no confident cell left: exact tail
    cands.sort((a, c) => c[0] - a[0] || a[1] - c[1]);
    const take = Math.min(BP_BATCH, cands.length);
    for (let i = 0; i < take; i++) bp.fixed[cands[i][1]] = cands[i][2] > 0.5 ? 1 : 0;
  }
  // Exact tail: probe, then DFS, on the partial grid.
  syncGridFromBP();
  let { dr, dc } = allDirty();
  let st = propagate(P, grid, S, work, tailLimit, dr, dc);
  if (st === 'solved') { G.n += work.n; return { grid, solved: true, work: work.n }; }
  if (st !== 'contradiction' && work.n < tailLimit) {
    const probeLimit = Math.min(tailLimit, work.n + 60000);
    st = probe(P, grid, S, work, probeLimit);
    if (st === 'solved') { G.n += work.n; return { grid, solved: true, work: work.n }; }
  }
  if (st !== 'contradiction' && work.n < tailLimit) {
    const found = search(P, grid, S, work, tailLimit);
    if (found) { G.n += work.n; return { grid: found, solved: true, work: work.n }; }
  }
  G.n += work.n;
  return null;
}

// ---------------------------------------------------------------------------
// Per-puzzle driver: propagate, probe, search, then always emit a grid.
// Budgets (in line solves) grow with puzzle size; the whole set stays far
// inside the 60 s wall on one CPU.
// ---------------------------------------------------------------------------

function solvePuzzle(P, G) {
  const W = P.width;
  const H = P.height;
  const maxLen = Math.max(W, H);
  let maxBlocks = 0;
  for (const c of P.rows) maxBlocks = Math.max(maxBlocks, c.length);
  for (const c of P.cols) maxBlocks = Math.max(maxBlocks, c.length);
  const S = makeScratch(maxLen, maxBlocks, W, H);
  const grid = new Int8Array(W * H);
  const work = { n: 0 };
  const maxSide = Math.max(W, H);
  if (maxSide > 50) {
    const r = solveLarge(P, G);
    if (r) return r;
    completeGrid(P, grid);
    return { grid, solved: false, work: 0 };
  }
  // Per-puzzle caps (line solves). Small/medium puzzles solve well inside
  // these; the big ones cannot be cracked by propagation+search at all, so
  // they get a small cap instead of burning the wall. A global cap bounds
  // the whole set: the graded run must stay far inside 60 s.
  const totalLimit =
    maxSide <= 30 ? 150000 : maxSide <= 50 ? 150000 : 20000;
  const probeCap = maxSide <= 30 ? 50000 : maxSide <= 50 ? 120000 : 10000;
  const overGlobal = () => G.n + work.n > GLOBAL_CAP;

  const dirtyR = new Uint8Array(H).fill(1);
  const dirtyC = new Uint8Array(W).fill(1);
  let st = propagate(P, grid, S, work, totalLimit, dirtyR, dirtyC);
  if (st === 'solved') {
    G.n += work.n;
    return { grid, solved: true, work: work.n };
  }
  if (st !== 'contradiction' && work.n < totalLimit && !overGlobal()) {
    const probeLimit = Math.min(totalLimit, work.n + probeCap);
    st = probe(P, grid, S, work, probeLimit);
    if (st === 'solved') {
      G.n += work.n;
      return { grid, solved: true, work: work.n };
    }
  }
  if (st !== 'contradiction' && work.n < totalLimit && !overGlobal()) {
    const found = search(P, grid, S, work, totalLimit);
    if (found) {
      G.n += work.n;
      return { grid: found, solved: true, work: work.n };
    }
  }
  completeGrid(P, grid);
  G.n += work.n;
  return { grid, solved: false, work: work.n };
}

// Global work cap (line solves) across the whole set.
const GLOBAL_CAP = 450000;
const BP_GLOBAL_CAP = 4000; // BP iterations across the whole set (deterministic)

// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------

const G = { n: 0, bp: 0 };
for (const id of readdirSync(INPUT_DIR).sort()) {
  try {
    const text = readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8');
    const P = readPuzzle(text);
    const { grid, solved, work } = solvePuzzle(P, G);
    mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
    writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), gridText(P, grid));
    console.error(`${id}: ${P.width}x${P.height} ${solved ? 'SOLVED' : 'unsolved'} work=${work}`);
  } catch (e) {
    console.error(`${id}: ERROR ${e.message}`);
  }
}
