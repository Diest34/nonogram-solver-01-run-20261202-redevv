// Nonogram solver for make.fun "Build the best nonogram solver, 2 December 2026".
//
// One program answers a whole set (10 puzzles) in a single run:
//   node main.ts            (reads MAKEFUN_INPUT_DIR, writes MAKEFUN_OUTPUT_DIR;
//                            defaults /input and /output, as the harness runs it)
//
// Method (written from scratch for this bounty; no dependency, no network):
//   1. Exact line solving: for every row and column, a forward/backward dynamic
//      program over the block clues finds the cells every consistent placement
//      agrees on. Lines are re-solved from a dirty queue until a fixed point,
//      with per-line unknown counts maintained so settled lines cost nothing.
//   2. Belief propagation: each line's placements are counted exactly by a
//      DP, giving every cell a fill probability; a cell's row and column
//      probabilities combine (product of odds) into one belief. Cells whose
//      belief is near-certain are fixed and propagation repeats; the most
//      extreme remaining cell is the search's branch, most-likely value
//      first. (Single-round beliefs only: iterated belief passing
//      over-counts the evidence on these puzzles and fixes wrong cells.)
//   3. Probing: when few cells are left, lines with few consistent
//      placements are tried placement by placement, and unknown cells on
//      the most constrained lines are tried both ways; contradictions rule
//      values out, and cells all trials agree on are kept.
//   4. Depth-first search: branch on a line with very few consistent
//      placements (2..8), trying each placement in turn; otherwise branch
//      on the belief propagation's most extreme cell. Any grid satisfying
//      every clue counts, so the search stops at the first full solution.
//   5. Determinism: the search is budgeted by WORK (line solves counted),
//      never by the wall clock, so two runs on the same set write the same
//      bytes. If a puzzle's work budget runs out, its best partial grid is
//      written (unknown cells empty) so the set is still fully answered.
//
// Plain JavaScript in a .ts file (no TypeScript-only syntax), so Node 22 runs
// it as `node main.ts` with nothing installed.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';

export const UNKNOWN = 0;
export const FILLED = 1;
export const EMPTY = 2;

// Diagnostic counters (no effect on solving; read by local tests only).
export const STATS = { nodes: 0, probes: 0, branches: 0, enumerates: 0, bpRounds: 0, maxDepth: 0 };

// ---------------------------------------------------------------------------
// Scratch buffers (allocated once per puzzle, reused in the hot loop)
// ---------------------------------------------------------------------------

export function makeScratch(maxLen, maxBlocks) {
  return {
    pf: new Int32Array(maxLen + 1),
    pe: new Int32Array(maxLen + 1),
    fwd: new Uint8Array((maxBlocks + 1) * (maxLen + 1)),
    bwd: new Uint8Array((maxBlocks + 1) * (maxLen + 2)),
    canE: new Uint8Array(maxLen),
    fm: new Int32Array(maxLen + 1),
    cnt: new Int32Array((maxBlocks + 1) * (maxLen + 1)),
    rowU: new Int32Array(maxLen + 1),
    colU: new Int32Array(maxLen + 1),
    fF: new Float64Array((maxBlocks + 1) * (maxLen + 1)),
    fB: new Float64Array((maxBlocks + 1) * (maxLen + 2)),
    fDiff: new Float64Array(maxLen + 1),
  };
}

// Per-puzzle propagation working state (reused across propagate calls).
export function makePropScratch(W, H) {
  return {
    rowDirty: new Uint8Array(H),
    colDirty: new Uint8Array(W),
    rowQ: new Int32Array(H),
    colQ: new Int32Array(W),
    rowBuf: new Int8Array(W),
    rowOut: new Int8Array(W),
    colBuf: new Int8Array(H),
    colOut: new Int8Array(H),
    rowCnt: new Int32Array(H),
    colCnt: new Int32Array(W),
    rowP: new Float64Array(W * H),
    colP: new Float64Array(W * H),
  };
}

// ---------------------------------------------------------------------------
// Exact line solver
// ---------------------------------------------------------------------------

// Forward/backward feasibility tables for one line. fwd[j*(L+1)+i] is 1 when
// blocks 0..j-1 fit inside cells [0, i); bwd[j*(L+2)+i] is 1 when blocks
// j..k-1 fit inside cells [i, L). Returns false when no placement fits.
function lineTables(line, clue, sc) {
  const L = line.length;
  const k = clue.length;
  const { pf, pe, fwd, bwd } = sc;
  for (let i = 0; i < L; i++) {
    pf[i + 1] = pf[i] + (line[i] === FILLED ? 1 : 0);
    pe[i + 1] = pe[i] + (line[i] === EMPTY ? 1 : 0);
  }
  const noF = (a, b) => pf[b] - pf[a] === 0;
  const noE = (a, b) => pe[b] - pe[a] === 0;
  const W1 = L + 1;
  for (let i = 0; i <= L; i++) fwd[i] = noF(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    fwd[base] = 0; // no block fits in zero cells (else a stale value leaks in)
    for (let i = 1; i <= L; i++) {
      let ok = fwd[base + i - 1] === 1 && line[i - 1] !== FILLED;
      if (!ok) {
        const s = i - len;
        if (s >= 0 && noE(s, i)) {
          if (j === 1) ok = fwd[s] === 1;
          else ok = s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
        }
      }
      fwd[base + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;
  const W2 = L + 2;
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noF(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    bwd[base + L] = 0; // no block fits in an empty suffix (else stale)
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[base + i + 1] === 1;
      if (!ok) {
        const e = i + len;
        if (e <= L && noE(i, e)) {
          if (j === k - 1) ok = bwd[k * W2 + e] === 1;
          else ok = e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
        }
      }
      bwd[base + i] = ok ? 1 : 0;
    }
  }
  return true;
}

// Solve one line exactly: `line` (UNKNOWN/FILLED/EMPTY cells) against `clue`
// (block lengths). Writes every forced cell into `out` (UNKNOWN where the
// placements disagree). Returns false when no placement fits the line.
export function solveLine(line, clue, out, sc) {
  const L = line.length;
  const k = clue.length;
  if (!lineTables(line, clue, sc)) return false;
  const { pf, pe, fwd, bwd, canE, fm } = sc;
  const noE = (a, b) => pe[b] - pe[a] === 0;
  const W1 = L + 1;
  const W2 = L + 2;
  // A cell can be empty when some split of the blocks leaves it out.
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) {
      canE[c] = 0;
      continue;
    }
    let v = 0;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
        v = 1;
        break;
      }
    }
    canE[c] = v;
  }
  // A cell can be filled when some feasible block placement covers it
  // (difference array over all feasible placements).
  fm.fill(0);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noE(s, s + len)) continue;
      const left =
        j === 0
          ? fwd[s] === 1
          : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right =
        j === k - 1
          ? bwd[k * W2 + e] === 1
          : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      fm[s]++;
      fm[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fm[c];
    const f = run > 0;
    const e = canE[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

// Count the line's consistent placements, capped at `cap` (returns cap+1
// when there are more). Exact, O(blocks * length), never enumerates.
export function countLine(line, clue, cap, sc) {
  const L = line.length;
  const k = clue.length;
  const { pf, pe, cnt } = sc;
  for (let i = 0; i < L; i++) {
    pf[i + 1] = pf[i] + (line[i] === FILLED ? 1 : 0);
    pe[i + 1] = pe[i] + (line[i] === EMPTY ? 1 : 0);
  }
  const noF = (a, b) => pf[b] - pf[a] === 0;
  const noE = (a, b) => pe[b] - pe[a] === 0;
  const W1 = L + 1;
  const lim = cap + 1;
  for (let i = 0; i <= L; i++) cnt[i] = noF(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    cnt[base] = 0; // no block fits in zero cells (else a stale value leaks in)
    for (let i = 1; i <= L; i++) {
      let v = line[i - 1] !== FILLED ? cnt[base + i - 1] : 0;
      const s = i - len;
      if (s >= 0 && noE(s, i)) {
        if (j === 1) v += cnt[s];
        else if (s >= 1 && line[s - 1] !== FILLED) v += cnt[prev + s - 1];
      }
      cnt[base + i] = v > lim ? lim : v;
    }
  }
  return cnt[k * W1 + L];
}

// Per-cell fill probabilities for one line under a uniform random
// consistent placement: P(cell filled) = placements covering it / all
// placements. Counting DP in doubles (ratios only; exactness unneeded).
// Writes into outP (length L). Returns false when no placement fits.
export function lineMarginals(line, clue, sc, outP) {
  const L = line.length;
  const k = clue.length;
  const { pf, pe, fF, fB, fDiff } = sc;
  for (let i = 0; i < L; i++) {
    pf[i + 1] = pf[i] + (line[i] === FILLED ? 1 : 0);
    pe[i + 1] = pe[i] + (line[i] === EMPTY ? 1 : 0);
  }
  const noF = (a, b) => pf[b] - pf[a] === 0;
  const noE = (a, b) => pe[b] - pe[a] === 0;
  const W1 = L + 1;
  const W2 = L + 2;
  for (let i = 0; i <= L; i++) fF[i] = noF(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    fF[base] = 0;
    for (let i = 1; i <= L; i++) {
      let v = line[i - 1] !== FILLED ? fF[base + i - 1] : 0;
      const s = i - len;
      if (s >= 0 && noE(s, i)) {
        if (j === 1) v += fF[s];
        else if (s >= 1 && line[s - 1] !== FILLED) v += fF[prev + s - 1];
      }
      fF[base + i] = v;
    }
  }
  const total = fF[k * W1 + L];
  if (total === 0) return false;
  for (let i = 0; i <= L; i++) fB[k * W2 + i] = noF(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    fB[base + L] = 0;
    for (let i = L - 1; i >= 0; i--) {
      let v = line[i] !== FILLED ? fB[base + i + 1] : 0;
      const e = i + len;
      if (e <= L && noE(i, e)) {
        if (j === k - 1) v += fB[k * W2 + e];
        else if (e < L && line[e] !== FILLED) v += fB[next + e + 1];
      }
      fB[base + i] = v;
    }
  }
  fDiff.fill(0);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noE(s, s + len)) continue;
      const e = s + len;
      let pre;
      if (j === 0) pre = noF(0, s) ? 1 : 0;
      else pre = s >= 1 && line[s - 1] !== FILLED ? fF[j * W1 + s - 1] : 0;
      if (!pre) continue;
      let suf;
      if (j === k - 1) suf = noF(e, L) ? 1 : 0;
      else suf = e < L && line[e] !== FILLED ? fB[(j + 1) * W2 + e + 1] : 0;
      if (!suf) continue;
      const w = pre * suf;
      fDiff[s] += w;
      fDiff[e] -= w;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fDiff[c];
    outP[c] = run / total;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Puzzle helpers
// ---------------------------------------------------------------------------

export function readPuzzle(text) {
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

export function lineClue(cells) {
  const out = [];
  let run = 0;
  for (const c of cells) {
    if (c === FILLED) run++;
    else if (run > 0) {
      out.push(run);
      run = 0;
    }
  }
  if (run > 0) out.push(run);
  return out;
}

const sameClue = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);

export function verify(p, grid) {
  const { width: W, height: H } = p;
  for (let y = 0; y < H; y++) {
    if (!sameClue(lineClue(grid.subarray(y * W, (y + 1) * W)), p.rows[y])) return false;
  }
  for (let x = 0; x < W; x++) {
    const col = new Int8Array(H);
    for (let y = 0; y < H; y++) col[y] = grid[y * W + x];
    if (!sameClue(lineClue(col), p.cols[x])) return false;
  }
  return true;
}

export function gridText(p, grid) {
  const { width: W, height: H } = p;
  const rows = [];
  for (let y = 0; y < H; y++) {
    let s = '';
    for (let x = 0; x < W; x++) s += grid[y * W + x] === FILLED ? '#' : '.';
    rows.push(s);
  }
  return rows.join('\n') + '\n';
}

// Unknown-cell counts per row/column (recomputed from the grid).
function countUnknowns(p, grid, rowU, colU) {
  const { width: W, height: H } = p;
  rowU.fill(0);
  colU.fill(0);
  let total = 0;
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] === UNKNOWN) {
        rowU[y]++;
        colU[x]++;
        total++;
      }
    }
  }
  return total;
}

// ---------------------------------------------------------------------------
// Propagation (line solving to a fixed point, dirty-queue driven)
// ---------------------------------------------------------------------------

// st: { work, limit } — work counts line solves; limit is the hard work cap
// for the current puzzle. ps is reused working state. Returns 'solved' |
// 'stuck' | 'contradiction' | 'exhausted'. `initRows`/`initCols` name the
// dirty lines (null = all lines).
export function propagate(p, grid, sc, ps, st, initRows, initCols) {
  const { width: W, height: H } = p;
  const { rowDirty, colDirty, rowQ, colQ, rowBuf, rowOut, colBuf, colOut, rowCnt, colCnt } = ps;
  rowDirty.fill(0);
  colDirty.fill(0);
  countUnknowns(p, grid, rowCnt, colCnt);
  let rq = 0;
  let cq = 0;
  const pushRow = (y) => {
    if (!rowDirty[y]) {
      rowDirty[y] = 1;
      rowQ[rq++] = y;
    }
  };
  const pushCol = (x) => {
    if (!colDirty[x]) {
      colDirty[x] = 1;
      colQ[cq++] = x;
    }
  };
  if (initRows === null) {
    for (let y = 0; y < H; y++) pushRow(y);
  } else {
    for (const y of initRows) pushRow(y);
  }
  if (initCols === null) {
    for (let x = 0; x < W; x++) pushCol(x);
  } else {
    for (const x of initCols) pushCol(x);
  }
  while (rq > 0 || cq > 0) {
    while (rq > 0) {
      const y = rowQ[--rq];
      rowDirty[y] = 0;
      if (rowCnt[y] === 0) continue;
      for (let x = 0; x < W; x++) rowBuf[x] = grid[y * W + x];
      if (++st.work > st.limit) return 'exhausted';
      if (!solveLine(rowBuf, p.rows[y], rowOut, sc)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) {
          grid[y * W + x] = rowOut[x];
          rowCnt[y]--;
          colCnt[x]--;
          pushCol(x);
        }
      }
    }
    while (cq > 0) {
      const x = colQ[--cq];
      colDirty[x] = 0;
      if (colCnt[x] === 0) continue;
      for (let y = 0; y < H; y++) colBuf[y] = grid[y * W + x];
      if (++st.work > st.limit) return 'exhausted';
      if (!solveLine(colBuf, p.cols[x], colOut, sc)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) {
          grid[y * W + x] = colOut[y];
          rowCnt[y]--;
          colCnt[x]--;
          pushRow(y);
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return verify(p, grid) ? 'solved' : 'contradiction';
}

// ---------------------------------------------------------------------------
// Placement enumeration for one line (bounded; used for probing/branching)
// ---------------------------------------------------------------------------

// Enumerate the line's consistent placements (each a full Int8Array line),
// stopping once more than `cap` are found. Only call on a line already
// counted to have at most `cap` placements; the feasibility tables prune
// every dead partial placement, so the walk stays proportional to the
// placements found. Returns { list, capped }.
export function enumerateLine(line, clue, cap, sc) {
  STATS.enumerates++;
  const L = line.length;
  const k = clue.length;
  const list = [];
  let capped = false;
  if (!lineTables(line, clue, sc)) return { list, capped: false };
  const { pf, pe, fwd, bwd } = sc;
  const noF = (a, b) => pf[b] - pf[a] === 0;
  const noE = (a, b) => pe[b] - pe[a] === 0;
  const W1 = L + 1;
  const W2 = L + 2;
  // minLen[j]: cells needed from block j on (blocks + separators).
  const minLen = new Int32Array(k + 1);
  for (let j = k - 1; j >= 0; j--) {
    minLen[j] = minLen[j + 1] + clue[j] + (j + 1 < k ? 1 : 0);
  }
  const placed = [];
  const rec = (j, pos) => {
    if (capped) return;
    if (list.length > cap) {
      capped = true;
      return;
    }
    if (j === k) {
      for (let i = pos; i < L; i++) if (line[i] === FILLED) return;
      const arr = new Int8Array(L).fill(EMPTY);
      for (const [s, len] of placed) for (let i = s; i < s + len; i++) arr[i] = FILLED;
      // Belt and braces: the placement must agree with every known cell.
      for (let i = 0; i < L; i++) {
        if (line[i] !== UNKNOWN && line[i] !== arr[i]) return;
      }
      list.push(arr);
      return;
    }
    const len = clue[j];
    const last = L - minLen[j + 1] - len;
    for (let s = pos; s <= last; s++) {
      // Gap cells before the block must be empty-able.
      let ok = true;
      for (let i = pos; i < s; i++) {
        if (line[i] === FILLED) {
          ok = false;
          break;
        }
      }
      if (!ok) break;
      if (s > 0 && line[s - 1] === FILLED) continue; // separator must be empty
      if (!noE(s, s + len)) continue;
      // Feasibility prune: earlier blocks must fit before s (with the
      // separator cell empty), later blocks after the block ends.
      const e = s + len;
      const prefixOk =
        j === 0
          ? noF(0, s) && (s === 0 || line[s - 1] !== FILLED)
          : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
      if (!prefixOk) continue;
      const suffixOk =
        j === k - 1
          ? noF(e, L) && (e === L || line[e] !== FILLED)
          : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!suffixOk) continue;
      placed.push([s, len]);
      rec(j + 1, e + 1);
      placed.pop();
      if (capped) return;
    }
  };
  rec(0, 0);
  return { list, capped };
}

// ---------------------------------------------------------------------------
// Probing
// ---------------------------------------------------------------------------

// Try every placement of one line on copies; drop placements that contradict
// and keep the cells every surviving placement agrees on. `lines` are
// [isRow, idx, arrs] triples already counted small. Bounded by `budget`
// extra work. Returns 'solved' | 'stuck' | 'contradiction' | 'exhausted'.
export function lineProbe(p, grid, sc, ps, st, budget, maxArr) {
  const { width: W, height: H } = p;
  const startWork = st.work;
  const lineBuf = new Int8Array(Math.max(W, H));
  const rowU = sc.rowU;
  const colU = sc.colU;
  countUnknowns(p, grid, rowU, colU);
  const order = [];
  for (let y = 0; y < H; y++) if (rowU[y] > 0) order.push([rowU[y], true, y]);
  for (let x = 0; x < W; x++) if (colU[x] > 0) order.push([colU[x], false, x]);
  order.sort((a, b) => a[0] - b[0] || (a[1] === b[1] ? a[2] - b[2] : a[1] ? -1 : 1));
  for (const [, isRow, idx] of order) {
    if (st.work - startWork > budget) return 'stuck';
    const L = isRow ? W : H;
    for (let i = 0; i < L; i++) {
      lineBuf[i] = isRow ? grid[idx * W + i] : grid[i * W + idx];
    }
    const clue = isRow ? p.rows[idx] : p.cols[idx];
    // countLine returns maxArr+1 when the true count exceeds maxArr: only
    // probe a line whose count is exact (n <= maxArr).
    const n = countLine(lineBuf.subarray(0, L), clue, maxArr, sc);
    if (n < 2 || n > maxArr) continue;
    const { list: arrs, capped } = enumerateLine(lineBuf.subarray(0, L), clue, maxArr, sc);
    if (capped || arrs.length < 2) continue;
    // Trial each placement.
    const survivors = [];
    for (const arr of arrs) {
      const g = grid.slice();
      const changedCols = [];
      const changedRows = [];
      if (isRow) {
        for (let i = 0; i < L; i++) {
          if (g[idx * W + i] !== arr[i]) {
            g[idx * W + i] = arr[i];
            changedCols.push(i);
          }
        }
        const r = propagate(p, g, sc, ps, st, [], changedCols);
        if (r === 'solved') {
          grid.set(g);
          return 'solved';
        }
        if (r === 'exhausted') return 'exhausted';
        if (r !== 'contradiction') survivors.push(g);
      } else {
        for (let i = 0; i < L; i++) {
          if (g[i * W + idx] !== arr[i]) {
            g[i * W + idx] = arr[i];
            changedRows.push(i);
          }
        }
        const r = propagate(p, g, sc, ps, st, changedRows, []);
        if (r === 'solved') {
          grid.set(g);
          return 'solved';
        }
        if (r === 'exhausted') return 'exhausted';
        if (r !== 'contradiction') survivors.push(g);
      }
    }
    if (survivors.length === 0) return 'contradiction';
    if (survivors.length === 1) {
      grid.set(survivors[0]);
      const r = propagate(p, grid, sc, ps, st, null, null);
      if (r !== 'stuck') return r;
      countUnknowns(p, grid, rowU, colU);
      continue;
    }
    // Keep the cells every surviving placement agrees on.
    let changed = false;
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] !== UNKNOWN) continue;
      const v = survivors[0][i];
      if (v !== UNKNOWN && survivors.every((g) => g[i] === v)) {
        grid[i] = v;
        changed = true;
      }
    }
    if (changed) {
      const r = propagate(p, grid, sc, ps, st, null, null);
      if (r !== 'stuck') return r;
      countUnknowns(p, grid, rowU, colU);
    }
  }
  return 'stuck';
}

// Try unknown cells both ways on copies; rule out contradictions and keep
// the cells both trials agree on. Only the most constrained cells are
// tried (at most `maxCells`), in passes until a pass moves nothing.
// Bounded by `budget` extra work.
// Returns 'solved' | 'stuck' | 'contradiction' | 'exhausted'.
export function probe(p, grid, sc, ps, st, budget, maxCells, maxPasses = 0) {
  STATS.probes++;
  const { width: W, height: H } = p;
  const startWork = st.work;
  const rowU = sc.rowU;
  const colU = sc.colU;
  // maxPasses 0 = repeat until a pass moves nothing (bounded by the budget).
  for (let pass = 0; maxPasses === 0 || pass < maxPasses; pass++) {
    if (st.work - startWork > budget) return 'stuck';
    countUnknowns(p, grid, rowU, colU);
    const cells = [];
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] === UNKNOWN) cells.push(i);
    }
    if (cells.length === 0) return 'stuck';
    cells.sort((a, b) => {
      const ka = rowU[(a / W) | 0] + colU[a % W];
      const kb = rowU[(b / W) | 0] + colU[b % W];
      return ka - kb || a - b;
    });
    let moved = false;
    const tried = cells.slice(0, maxCells);
    for (const cell of tried) {
      if (grid[cell] !== UNKNOWN) continue;
      if (st.work - startWork > budget) return 'stuck';
      const y = (cell / W) | 0;
      const x = cell % W;
      const gF = grid.slice();
      gF[cell] = FILLED;
      const rF = propagate(p, gF, sc, ps, st, [y], [x]);
      if (rF === 'solved') {
        grid.set(gF);
        return 'solved';
      }
      if (rF === 'exhausted') return 'exhausted';
      const gE = grid.slice();
      gE[cell] = EMPTY;
      const rE = propagate(p, gE, sc, ps, st, [y], [x]);
      if (rE === 'solved') {
        grid.set(gE);
        return 'solved';
      }
      if (rE === 'exhausted') return 'exhausted';
      if (rF === 'contradiction' && rE === 'contradiction') return 'contradiction';
      if (rF === 'contradiction') {
        grid.set(gE);
        moved = true;
        const r = propagate(p, grid, sc, ps, st, null, null);
        if (r !== 'stuck') return r;
      } else if (rE === 'contradiction') {
        grid.set(gF);
        moved = true;
        const r = propagate(p, grid, sc, ps, st, null, null);
        if (r !== 'stuck') return r;
      } else {
        let changed = false;
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && gF[i] !== UNKNOWN && gF[i] === gE[i]) {
            grid[i] = gF[i];
            changed = true;
          }
        }
        if (changed) {
          moved = true;
          const r = propagate(p, grid, sc, ps, st, null, null);
          if (r !== 'stuck') return r;
        }
      }
    }
    if (!moved) break;
  }
  return 'stuck';
}

// Belief-propagation decimation: combine each cell's row and column fill
// marginals into one belief (product of odds), fix every cell whose belief
// is past `thresh` (near-certain), propagate, and repeat. Returns
// { status, cell, belief }: `cell`/`belief` name the most extreme still-
// unknown cell of the last marginal pass (the next branch), or -1/0.5.
// A marginal round costs roughly a hundred line solves; charge it to the
// work budget so the wall budget stays honest.
const BP_CHARGE = 100;
const BP_THRESH = 0.9999;
function bpDecimate(p, grid, sc, ps, st, maxRounds) {
  const { width: W, height: H } = p;
  const { rowP, colP } = ps;
  const lineBuf = new Int8Array(Math.max(W, H));
  const margBuf = new Float64Array(Math.max(W, H));
  let bestCell = -1;
  let bestBelief = 0.5;
  for (let round = 0; round < maxRounds; round++) {
    STATS.bpRounds++;
    const r = propagate(p, grid, sc, ps, st, null, null);
    if (r !== 'stuck') return { status: r, cell: bestCell, belief: bestBelief };
    st.work += BP_CHARGE;
    if (st.work > st.limit) return { status: 'exhausted', cell: bestCell, belief: bestBelief };
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) lineBuf[x] = grid[y * W + x];
      if (!lineMarginals(lineBuf.subarray(0, W), p.rows[y], sc, margBuf)) {
        return { status: 'contradiction', cell: bestCell, belief: bestBelief };
      }
      for (let x = 0; x < W; x++) rowP[y * W + x] = margBuf[x];
    }
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) lineBuf[y] = grid[y * W + x];
      if (!lineMarginals(lineBuf.subarray(0, H), p.cols[x], sc, margBuf)) {
        return { status: 'contradiction', cell: bestCell, belief: bestBelief };
      }
      for (let y = 0; y < H; y++) colP[y * W + x] = margBuf[y];
    }
    let fixed = 0;
    bestCell = -1;
    bestBelief = 0.5;
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] !== UNKNOWN) continue;
      const rp = rowP[i];
      const cp = colP[i];
      let b;
      if (rp <= 0 || cp <= 0) b = 0;
      else if (rp >= 1 || cp >= 1) b = 1;
      else {
        const odds = (rp / (1 - rp)) * (cp / (1 - cp));
        b = odds / (1 + odds);
      }
      if (Math.abs(b - 0.5) > Math.abs(bestBelief - 0.5)) {
        bestCell = i;
        bestBelief = b;
      }
      if (b >= BP_THRESH) {
        grid[i] = FILLED;
        fixed++;
      } else if (b <= 1 - BP_THRESH) {
        grid[i] = EMPTY;
        fixed++;
      }
    }
    if (fixed === 0) return { status: 'stuck', cell: bestCell, belief: bestBelief };
  }
  return { status: 'stuck', cell: bestCell, belief: bestBelief };
}

// ---------------------------------------------------------------------------
// Search
// ---------------------------------------------------------------------------

const LINE_PROBE_ARR = 16; // line-probe lines with at most this many placements

// Pick the next branch for a stuck grid: { kind: 'line', isRow, idx, arrs }
// or { kind: 'cell', cell, first } (first = value to try first). A line with
// very few placements branches first; otherwise the belief propagation's
// most extreme cell, most-likely value first; the old most-constrained-cell
// rule is the fallback when no belief is available.
function pickBranch(p, grid, sc, bpCell, bpBelief) {
  STATS.branches++;
  const { width: W, height: H } = p;
  const rowU = sc.rowU;
  const colU = sc.colU;
  countUnknowns(p, grid, rowU, colU);
  const lineBuf = new Int8Array(Math.max(W, H));
  const order = [];
  for (let y = 0; y < H; y++) if (rowU[y] > 0) order.push([rowU[y], true, y]);
  for (let x = 0; x < W; x++) if (colU[x] > 0) order.push([colU[x], false, x]);
  order.sort((a, b) => a[0] - b[0] || (a[1] === b[1] ? a[2] - b[2] : a[1] ? -1 : 1));
  for (const [, isRow, idx] of order.slice(0, 16)) {
    const L = isRow ? W : H;
    for (let i = 0; i < L; i++) {
      lineBuf[i] = isRow ? grid[idx * W + i] : grid[i * W + idx];
    }
    const clue = isRow ? p.rows[idx] : p.cols[idx];
    // Only branch on a line whose count is exact and tiny; a capped count
    // would branch on an incomplete placement list and prune solutions.
    const n = countLine(lineBuf.subarray(0, L), clue, 8, sc);
    if (n >= 2 && n <= 8) {
      const { list: arrs, capped } = enumerateLine(lineBuf.subarray(0, L), clue, 8, sc);
      if (!capped && arrs.length >= 2) return { kind: 'line', isRow, idx, arrs };
    }
  }
  if (bpCell >= 0) {
    return {
      kind: 'cell',
      cell: bpCell,
      first: bpBelief >= 0.5 ? FILLED : EMPTY,
    };
  }
  // No small line, no belief: branch on one cell of the most constrained line.
  let cell = -1;
  let bestKey = Infinity;
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] !== UNKNOWN) continue;
      const k2 = rowU[y] + colU[x];
      if (k2 < bestKey || (k2 === bestKey && (cell < 0 || y * W + x < cell))) {
        bestKey = k2;
        cell = y * W + x;
      }
    }
  }
  // Order values by the row's placement fill fraction (majority first),
  // counted exactly: fill fraction = 1 - (placements with the cell empty).
  let first = FILLED;
  const cy = (cell / W) | 0;
  const cx = cell % W;
  for (let i = 0; i < W; i++) lineBuf[i] = grid[cy * W + i];
  const total = countLine(lineBuf.subarray(0, W), p.rows[cy], 1 << 30, sc);
  if (total > 0 && total <= 1 << 20) {
    const save = lineBuf[cx];
    lineBuf[cx] = EMPTY;
    const emptyCount = countLine(lineBuf.subarray(0, W), p.rows[cy], 1 << 30, sc);
    lineBuf[cx] = save;
    first = emptyCount * 2 <= total ? FILLED : EMPTY;
  } else {
    const density = p.rows[cy].reduce((a, b) => a + b, 0) / W;
    first = density >= 0.45 ? FILLED : EMPTY;
  }
  return { kind: 'cell', cell, first };
}

// Settle one search node: propagate, decimate by belief, then probe, until
// solved, contradicted, exhausted or stuck. Returns { status, cell, belief }:
// the most extreme unknown cell for the next branch. The root node gets the
// full probe (every unknown cell, until a fixpoint) — that probe is what
// cracks the medium puzzles — while deeper nodes get a bounded one, so the
// budget goes to branching instead of re-probing.
function settle(p, grid, sc, ps, st, depth) {
  let r = propagate(p, grid, sc, ps, st, null, null);
  if (r !== 'stuck') return { status: r, cell: -1, belief: 0.5 };
  const bp = bpDecimate(p, grid, sc, ps, st, depth === 0 ? 30 : 6);
  if (bp.status !== 'stuck') return bp;
  if (depth === 0) {
    r = lineProbe(p, grid, sc, ps, st, 20000, LINE_PROBE_ARR);
    if (r !== 'stuck') return { status: r, cell: bp.cell, belief: bp.belief };
    r = probe(p, grid, sc, ps, st, 150000, Infinity, 0);
    if (r !== 'stuck') return { status: r, cell: bp.cell, belief: bp.belief };
  } else {
    const unknown = countUnknowns(p, grid, sc.rowU, sc.colU);
    if (unknown <= 800) {
      r = lineProbe(p, grid, sc, ps, st, 1500, LINE_PROBE_ARR);
      if (r !== 'stuck') return { status: r, cell: bp.cell, belief: bp.belief };
      r = probe(p, grid, sc, ps, st, 6000, 60, 2);
      if (r !== 'stuck') return { status: r, cell: bp.cell, belief: bp.belief };
    }
  }
  return bp;
}

// Iterative depth-first search. Returns a solved grid, or null when the work
// budget ran out (caller writes the partial grid) or the tree is exhausted.
function search(p, grid, sc, ps, st, maxNodes) {
  const { width: W } = p;
  let nodes = 0;
  const stack = [{ grid, depth: 0, cands: null, i: 0 }];
  while (stack.length > 0) {
    const node = stack[stack.length - 1];
    if (node.cands === null) {
      if (++nodes > maxNodes) return null;
      STATS.nodes = nodes;
      if (node.depth > STATS.maxDepth) STATS.maxDepth = node.depth;
      const s = settle(p, node.grid, sc, ps, st, node.depth);
      if (s.status === 'solved') return node.grid;
      if (s.status === 'contradiction') {
        stack.pop();
        continue;
      }
      if (s.status === 'exhausted') return null;
      let unknown = 0;
      for (let i = 0; i < node.grid.length; i++) {
        if (node.grid[i] === UNKNOWN) unknown++;
      }
      if (unknown === 0) {
        if (verify(p, node.grid)) return node.grid;
        stack.pop();
        continue;
      }
      const b = pickBranch(p, node.grid, sc, s.cell, s.belief);
      if (b.kind === 'line') {
        node.cands = b.arrs.map((arr) => ({ line: true, isRow: b.isRow, idx: b.idx, arr }));
      } else {
        const other = b.first === FILLED ? EMPTY : FILLED;
        node.cands = [
          { line: false, cell: b.cell, val: b.first },
          { line: false, cell: b.cell, val: other },
        ];
      }
      node.i = 0;
    }
    if (node.i < node.cands.length) {
      const cand = node.cands[node.i++];
      const child = node.grid.slice();
      if (cand.line) {
        const L = cand.isRow ? W : p.height;
        for (let i = 0; i < L; i++) {
          if (cand.isRow) child[cand.idx * W + i] = cand.arr[i];
          else child[i * W + cand.idx] = cand.arr[i];
        }
      } else {
        child[cand.cell] = cand.val;
      }
      stack.push({ grid: child, depth: node.depth + 1, cands: null, i: 0 });
    } else {
      stack.pop();
    }
  }
  return null;
}

// Solve one puzzle within `workCap` line solves. Returns { grid, solved, work }.
export function solvePuzzle(p, workCap) {
  const { width: W, height: H } = p;
  const maxLen = Math.max(W, H);
  let maxBlocks = 0;
  for (const c of [...p.rows, ...p.cols]) maxBlocks = Math.max(maxBlocks, c.length);
  const sc = makeScratch(maxLen, maxBlocks);
  const ps = makePropScratch(W, H);
  const st = { work: 0, limit: workCap };
  const grid = new Int8Array(W * H);
  const solved = search(p, grid, sc, ps, st, 200000);
  if (solved) return { grid: solved, solved: true, work: st.work };
  // Fallback: the settled partial grid (unknowns written as empty by the
  // caller through gridText) — still a fully formatted answer.
  return { grid, solved: false, work: st.work };
}

// ---------------------------------------------------------------------------
// Whole-set driver
// ---------------------------------------------------------------------------

// Work budget per puzzle, by cell count; the whole set shares one global cap
// so a fast puzzle leaves its share to the harder ones. One line solve costs
// ~50us on this class of machine, so the global cap keeps the set inside
// the 60-second wall with margin.
const GLOBAL_WORK_CAP = 600000;
function perPuzzleCap(p) {
  return Math.min(200000, Math.max(40000, 40 * p.width * p.height));
}

export function main() {
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(I).sort();
  let remaining = GLOBAL_WORK_CAP;
  for (const id of ids) {
    const p = readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
    const cap = Math.min(perPuzzleCap(p), remaining);
    const { grid, solved, work } = solvePuzzle(p, cap);
    remaining = Math.max(0, remaining - work);
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), gridText(p, grid));
    console.error(`${id} ${p.width}x${p.height} ${solved ? 'solved' : 'partial'} work=${work}`);
  }
}

const isMain =
  process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href;
if (isMain) main();
