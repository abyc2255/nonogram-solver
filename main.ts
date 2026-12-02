// Nonogram solver v2: exact line solving (forward/backward DP over block
// placements) propagated to a fixed point, then deterministic depth-first search
// branching on whole lines: the line with the fewest consistent placements is
// tried placement by placement (cells only as a fallback). Placement counts are
// capped, all scratch arrays are reused, and the search budget is a fixed node
// count per puzzle, so two runs write identical bytes. No clock, no randomness,
// no environment-based variation; Node 22 builtins only.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = -1;
const EMPTY = 0;
const FILLED = 1;

// Cap for placement counts (anything above is "many"); keeps the arithmetic
// exact for the small counts that drive branching and bounded everywhere else.
const COUNT_CAP = 1000000;
// Most placements a line may have to be branched on as a whole; above this the
// search falls back to branching on one cell of that line.
const PLACEMENT_CAP = 64;

interface Scratch {
  fwd: Uint8Array;
  bwd: Uint8Array;
  cf: Float64Array;
  cb: Float64Array;
  forced: Int8Array;
  fill: Float64Array;
  diff: Float64Array;
  line: Int8Array;
  emptyPrefix: Int32Array;
  // Dimensions the scratch arrays were sized for.
  n: number;
  k: number;
}

function makeScratch(maxN: number, maxK: number): Scratch {
  const cells = (maxN + 1) * (maxK + 1);
  return {
    fwd: new Uint8Array(cells),
    bwd: new Uint8Array(cells),
    cf: new Float64Array(cells),
    cb: new Float64Array(cells),
    forced: new Int8Array(maxN),
    fill: new Float64Array(maxN),
    diff: new Float64Array(maxN + 1),
    line: new Int8Array(maxN),
    emptyPrefix: new Int32Array(maxN + 1),
    n: maxN,
    k: maxK,
  };
}

interface LineResult {
  // Forced values for the line, or null when no placement is consistent.
  forced: Int8Array | null;
  // Number of consistent placements, capped at COUNT_CAP (0 when !wantCounts).
  placements: number;
  // Per-cell fill counts, capped (null when !wantCounts).
  fillCount: Float64Array | null;
}

// Exact line solve. `wantCounts` adds the placement count and per-cell fill
// counts (needed only when choosing a branch); propagation uses forced only.
function solveLine(clue: number[], known: Int8Array, n: number, wantCounts: boolean, s: Scratch): LineResult {
  const k = clue.length;
  const stride = k + 1;
  const fwd = s.fwd;
  const bwd = s.bwd;
  fwd.fill(0, 0, (n + 1) * stride);
  bwd.fill(0, 0, (n + 1) * stride);
  const emptyPrefix = s.emptyPrefix;
  for (let i = 0; i < n; i++) emptyPrefix[i + 1] = emptyPrefix[i] + (known[i] === EMPTY ? 1 : 0);
  const blockFits = (st: number, len: number): boolean =>
    emptyPrefix[st + len] - emptyPrefix[st] === 0;
  // Index just past a block starting at st with length len (-1: ends the line).
  const after = (st: number, len: number): number => (st + len === n ? -1 : st + len + 1);

  // fwd[i][j]: the first j blocks fit in cells [0, i).
  fwd[0] = 1;
  for (let i = 0; i <= n; i++) {
    for (let j = 0; j <= k; j++) {
      if (!fwd[i * stride + j]) continue;
      if (i < n && known[i] !== FILLED) fwd[(i + 1) * stride + j] = 1;
      if (j < k) {
        const len = clue[j]!;
        if (i + len <= n && blockFits(i, len)) {
          const nx = after(i, len);
          if (nx === -1) {
            if (j + 1 === k) fwd[n * stride + (j + 1)] = 1;
          } else if (known[i + len] !== FILLED) {
            fwd[nx * stride + (j + 1)] = 1;
          }
        }
      }
    }
  }
  if (!fwd[n * stride + k]) return { forced: null, placements: 0, fillCount: null };

  // bwd[i][j]: blocks j..k-1 fit in cells [i, n).
  bwd[n * stride + k] = 1;
  for (let i = n; i >= 0; i--) {
    for (let j = k; j >= 0; j--) {
      if (i === n && j === k) continue;
      let ok = 0;
      if (i < n && known[i] !== FILLED && bwd[(i + 1) * stride + j]) ok = 1;
      if (j < k && !ok) {
        const len = clue[j]!;
        if (i + len <= n && blockFits(i, len)) {
          const nx = after(i, len);
          if (nx === -1) {
            if (j + 1 === k) ok = 1;
          } else if (known[i + len] !== FILLED && bwd[nx * stride + (j + 1)]) {
            ok = 1;
          }
        }
      }
      bwd[i * stride + j] = ok;
    }
  }

  let placements = 0;
  let fillCount: Float64Array | null = null;
  const cf = s.cf;
  const cb = s.cb;
  if (wantCounts) {
    cf.fill(0, 0, (n + 1) * stride);
    cb.fill(0, 0, (n + 1) * stride);
    cf[0] = 1;
    for (let i = 0; i <= n; i++) {
      for (let j = 0; j <= k; j++) {
        const v = cf[i * stride + j];
        if (v === 0) continue;
        if (i < n && known[i] !== FILLED) {
          const t = (i + 1) * stride + j;
          cf[t] = Math.min(COUNT_CAP, cf[t] + v);
        }
        if (j < k) {
          const len = clue[j]!;
          if (i + len <= n && blockFits(i, len)) {
            const nx = after(i, len);
            if (nx === -1) {
              if (j + 1 === k) {
                const t = n * stride + (j + 1);
                cf[t] = Math.min(COUNT_CAP, cf[t] + v);
              }
            } else if (known[i + len] !== FILLED) {
              const t = nx * stride + (j + 1);
              cf[t] = Math.min(COUNT_CAP, cf[t] + v);
            }
          }
        }
      }
    }
    cb[n * stride + k] = 1;
    for (let i = n; i >= 0; i--) {
      for (let j = k; j >= 0; j--) {
        if (i === n && j === k) continue;
        let v = 0;
        if (i < n && known[i] !== FILLED) v += cb[(i + 1) * stride + j];
        if (j < k) {
          const len = clue[j]!;
          if (i + len <= n && blockFits(i, len)) {
            const nx = after(i, len);
            if (nx === -1) {
              if (j + 1 === k) v += 1;
            } else if (known[i + len] !== FILLED) {
              v += cb[nx * stride + (j + 1)];
            }
          }
        }
        cb[i * stride + j] = Math.min(COUNT_CAP, v);
      }
    }
  }

  // Per-cell fill counts from the valid starts of each block (diff array):
  // a start s of block b is valid when the blocks before it fit in [0, s),
  // the block itself fits, and the blocks after it fit past its separator.
  const diff = s.diff;
  diff.fill(0, 0, n + 1);
  for (let b = 0; b < k; b++) {
    const len = clue[b]!;
    for (let st = 0; st + len <= n; st++) {
      if (!fwd[st * stride + b] || !blockFits(st, len)) continue;
      const nx = after(st, len);
      let ways = 0;
      if (nx === -1) {
        if (b + 1 === k) ways = wantCounts ? cf[st * stride + b] : 1;
      } else if (known[st + len] !== FILLED) {
        ways = wantCounts
          ? Math.min(COUNT_CAP, cf[st * stride + b] * cb[nx * stride + (b + 1)])
          : bwd[nx * stride + (b + 1)];
      }
      if (ways > 0) {
        diff[st] += ways;
        diff[st + len] -= ways;
      }
    }
  }
  fillCount = s.fill;
  let run = 0;
  for (let p = 0; p < n; p++) {
    run += diff[p];
    fillCount[p] = wantCounts ? Math.min(COUNT_CAP, run) : run > 0 ? 1 : 0;
  }
  if (wantCounts) placements = cf[n * stride + k];

  const forced = s.forced;
  for (let p = 0; p < n; p++) {
    if (known[p] !== UNKNOWN) {
      forced[p] = known[p];
      continue;
    }
    const canFill = fillCount![p]! > 0;
    let canEmpty = false;
    if (known[p] !== FILLED) {
      for (let j = 0; j <= k; j++) {
        // First j blocks before p: either fully inside [0, p), or the j-th
        // block ends exactly at p-1 with p itself as its separator.
        let before = fwd[p * stride + j] === 1;
        if (!before && j >= 1) {
          const len = clue[j - 1]!;
          const st = p - len;
          before = st >= 0 && blockFits(st, len) && fwd[st * stride + (j - 1)] === 1;
        }
        if (before && bwd[(p + 1) * stride + j]) {
          canEmpty = true;
          break;
        }
      }
    }
    if (!canFill && !canEmpty) return { forced: null, placements: 0, fillCount: null };
    if (canFill && !canEmpty) forced[p] = FILLED;
    else if (!canFill && canEmpty) forced[p] = EMPTY;
    else forced[p] = UNKNOWN;
  }
  return { forced, placements, fillCount };
}

// Number of consistent placements of one line (counting DP only, capped).
function countPlacements(clue: number[], known: Int8Array, n: number, s: Scratch): number {
  const k = clue.length;
  const stride = k + 1;
  const cf = s.cf;
  cf.fill(0, 0, (n + 1) * stride);
  const emptyPrefix = s.emptyPrefix;
  for (let i = 0; i < n; i++) emptyPrefix[i + 1] = emptyPrefix[i] + (known[i] === EMPTY ? 1 : 0);
  cf[0] = 1;
  for (let i = 0; i <= n; i++) {
    for (let j = 0; j <= k; j++) {
      const v = cf[i * stride + j];
      if (v === 0) continue;
      if (i < n && known[i] !== FILLED) {
        const t = (i + 1) * stride + j;
        cf[t] = Math.min(COUNT_CAP, cf[t] + v);
      }
      if (j < k) {
        const len = clue[j]!;
        if (i + len <= n && emptyPrefix[i + len] - emptyPrefix[i] === 0) {
          const nx = i + len === n ? -1 : i + len + 1;
          if (nx === -1) {
            if (j + 1 === k) {
              const t = n * stride + (j + 1);
              cf[t] = Math.min(COUNT_CAP, cf[t] + v);
            }
          } else if (known[i + len] !== FILLED) {
            const t = nx * stride + (j + 1);
            cf[t] = Math.min(COUNT_CAP, cf[t] + v);
          }
        }
      }
    }
  }
  return cf[n * stride + k];
}

// All placements of one line consistent with its known cells, in
// lexicographic order of block starts; null when there are more than cap.
function enumeratePlacements(clue: number[], known: Int8Array, n: number, cap: number): Int8Array[] | null {
  const k = clue.length;
  const out: Int8Array[] = [];
  const cur = new Int8Array(n).fill(EMPTY);
  // Minimum length the blocks from b onward need, separators included.
  const minLen = new Int32Array(k + 1);
  for (let b = k - 1; b >= 0; b--) minLen[b] = minLen[b + 1] + clue[b]! + (b + 1 < k ? 1 : 0);
  const place = (b: number, pos: number): boolean => {
    if (out.length > cap) return false;
    if (b === k) {
      for (let p = pos; p < n; p++) if (known[p] === FILLED) return true;
      out.push(cur.slice());
      return out.length <= cap;
    }
    const len = clue[b]!;
    for (let st = pos; st + minLen[b]! <= n; st++) {
      let ok = true;
      for (let p = pos; p < st; p++) {
        if (known[p] === FILLED) {
          ok = false;
          break;
        }
      }
      if (!ok) break;
      for (let p = st; p < st + len; p++) {
        if (known[p] === EMPTY) {
          ok = false;
          break;
        }
      }
      if (!ok) continue;
      if (st + len < n && known[st + len] === FILLED) continue;
      for (let p = st; p < st + len; p++) cur[p] = FILLED;
      if (!place(b + 1, st + len + 1)) return false;
      for (let p = st; p < st + len; p++) cur[p] = EMPTY;
    }
    return true;
  };
  place(0, 0);
  return out.length > cap ? null : out;
}

interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.split(' ').map(Number);
  const clue = (l: string): number[] => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + height!).map(clue);
  const cols = lines.slice(1 + height!, 1 + height! + width!).map(clue);
  return { width: width!, height: height!, rows, cols };
}

class Solver {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
  nodes: number;
  budget: number;
  scratch: Scratch;
  // Reused propagation work queues (propagate never re-enters itself).
  // Waves: each line is solved at most once per wave; a line whose cells
  // change after it was solved waits for the next wave. This reaches the
  // same fixed point as a FIFO queue with far fewer redundant line solves.
  waveCur: number[];
  waveNext: number[];
  waveMark: Uint8Array;
  // Deterministic work counter for probing (cell tests, not wall time).
  probeTests: number;

  constructor(p: Puzzle, budget: number) {
    this.width = p.width;
    this.height = p.height;
    this.rows = p.rows;
    this.cols = p.cols;
    this.nodes = 0;
    this.budget = budget;
    let maxK = 0;
    for (const c of p.rows) maxK = Math.max(maxK, c.length);
    for (const c of p.cols) maxK = Math.max(maxK, c.length);
    this.scratch = makeScratch(Math.max(p.width, p.height), maxK);
    this.waveCur = [];
    this.waveNext = [];
    this.waveMark = new Uint8Array(p.height + p.width);
    this.probeTests = 0;
  }

  // Propagate line solving to a fixed point. `seeds` are line indices to start
  // from (row r = r, column c = height + c); null means all lines.
  // Returns false on contradiction.
  propagate(grid: Int8Array, seeds: number[] | null): boolean {
    const { width, height } = this;
    const totalLines = height + width;
    const mark = this.waveMark;
    mark.fill(0);
    const cur = this.waveCur;
    const next = this.waveNext;
    cur.length = 0;
    next.length = 0;
    const push = (line: number): void => {
      if (mark[line] === 0) {
        mark[line] = 1;
        cur.push(line);
      }
    };
    if (seeds === null) {
      for (let l = 0; l < totalLines; l++) push(l);
    } else {
      for (const l of seeds) push(l);
    }
    const s = this.scratch;
    // mark: 0 idle, 1 pending in cur wave, 2 solved in cur wave, 3 in next wave.
    while (cur.length > 0) {
      for (let ci = 0; ci < cur.length; ci++) {
        const line = cur[ci]!;
        mark[line] = 2;
        const isRow = line < height;
        const idx = isRow ? line : line - height;
        const n = isRow ? width : height;
        const clue = isRow ? this.rows[idx]! : this.cols[idx]!;
        const buf = s.line;
        let unknown = 0;
        for (let p = 0; p < n; p++) {
          buf[p] = isRow ? grid[idx * width + p]! : grid[p * width + idx]!;
          if (buf[p] === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        const res = solveLine(clue, buf.subarray(0, n), n, false, s);
        if (res.forced === null) return false;
        const forced = res.forced;
        for (let p = 0; p < n; p++) {
          const v = forced[p]!;
          if (v === UNKNOWN) continue;
          const cell = isRow ? idx * width + p : p * width + idx;
          if (grid[cell] === UNKNOWN) {
            grid[cell] = v;
            const perp = isRow ? height + p : p;
            if (mark[perp] === 0 || mark[perp] === 2) {
              mark[perp] = 3;
              next.push(perp);
            }
          } else if (grid[cell] !== v) {
            return false;
          }
        }
      }
      for (const l of cur) if (mark[l] === 2) mark[l] = 0;
      cur.length = 0;
      for (const l of next) {
        mark[l] = 1;
        cur.push(l);
      }
      next.length = 0;
    }
    return true;
  }

  countUnknown(grid: Int8Array): number {
    let u = 0;
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) u++;
    return u;
  }

  // The unknown line with the fewest consistent placements (> 1), or -1 when
  // no line has unknowns left. The count may exceed PLACEMENT_CAP; the caller
  // then falls back to branching on one cell of that line.
  pickLine(grid: Int8Array): { line: number; placements: number } {
    const { width, height } = this;
    const s = this.scratch;
    let bestLine = -1;
    let bestCount = Infinity;
    const buf = s.line;
    for (let r = 0; r < height; r++) {
      let unknown = 0;
      for (let p = 0; p < width; p++) {
        buf[p] = grid[r * width + p]!;
        if (buf[p] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      const c = countPlacements(this.rows[r]!, buf.subarray(0, width), width, s);
      if (c > 1 && c < bestCount) {
        bestCount = c;
        bestLine = r;
        if (bestCount === 2) return { line: bestLine, placements: bestCount };
      }
    }
    for (let cIdx = 0; cIdx < width; cIdx++) {
      let unknown = 0;
      for (let p = 0; p < height; p++) {
        buf[p] = grid[p * width + cIdx]!;
        if (buf[p] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      const c = countPlacements(this.cols[cIdx]!, buf.subarray(0, height), height, s);
      if (c > 1 && c < bestCount) {
        bestCount = c;
        bestLine = height + cIdx;
      }
    }
    return { line: bestLine, placements: bestCount };
  }

  // Fallback: branch on one cell of the given line, the most balanced unknown
  // cell by fill counts. Returns [cell, tryFilledFirst] or null.
  pickCell(grid: Int8Array, line: number): [number, boolean] | null {
    const { width, height } = this;
    const s = this.scratch;
    const isRow = line < height;
    const idx = isRow ? line : line - height;
    const n = isRow ? width : height;
    const clue = isRow ? this.rows[idx]! : this.cols[idx]!;
    const buf = s.line;
    for (let p = 0; p < n; p++) {
      buf[p] = isRow ? grid[idx * width + p]! : grid[p * width + idx]!;
    }
    const res = solveLine(clue, buf.subarray(0, n), n, true, s);
    if (res.forced === null || res.fillCount === null) return null;
    const fill = res.fillCount;
    const total = res.placements;
    let bestCell = -1;
    let bestBalance = -1;
    let tryFilled = true;
    for (let p = 0; p < n; p++) {
      const cell = isRow ? idx * width + p : p * width + idx;
      if (grid[cell] !== UNKNOWN) continue;
      const f = fill[p]!;
      const balance = Math.min(f, total - f);
      if (balance > bestBalance) {
        bestBalance = balance;
        bestCell = cell;
        tryFilled = f * 2 >= total;
      }
    }
    if (bestCell < 0) return null;
    return [bestCell, tryFilled];
  }

  // Probing: take the line with the fewest consistent placements, try each
  // placement with full propagation, and keep what every surviving placement
  // agrees on. One surviving placement settles the whole grid state for that
  // branch. Returns false on contradiction. Deterministic: fixed order, fixed
  // round cap, no clock.
  probe(grid: Int8Array): boolean {
    const { width, height } = this;
    const s = this.scratch;
    for (let round = 0; round < 8; round++) {
      const { line, placements } = this.pickLine(grid);
      if (line < 0) return true;
      if (placements > 16) return true;
      const isRow = line < height;
      const idx = isRow ? line : line - height;
      const n = isRow ? width : height;
      const clue = isRow ? this.rows[idx]! : this.cols[idx]!;
      const buf = s.line;
      for (let p = 0; p < n; p++) {
        buf[p] = isRow ? grid[idx * width + p]! : grid[p * width + idx]!;
      }
      const options = enumeratePlacements(clue, buf.subarray(0, n), n, 16);
      if (options === null || options.length <= 1) return true;
      const perp: number[] = [];
      for (let p = 0; p < n; p++) perp.push(isRow ? height + p : p);
      const survivors: Int8Array[] = [];
      for (const opt of options) {
        const g2 = grid.slice();
        for (let p = 0; p < n; p++) {
          const cell = isRow ? idx * width + p : p * width + idx;
          g2[cell] = opt[p]!;
        }
        if (this.propagate(g2, perp)) survivors.push(g2);
      }
      if (survivors.length === 0) return false;
      if (survivors.length === 1) {
        grid.set(survivors[0]!);
        continue;
      }
      // Intersect: fix every cell all survivors agree on.
      let changed = false;
      const seeds: number[] = [];
      const seedSeen = new Uint8Array(height + width);
      const addSeed = (cell: number): void => {
        const r = Math.floor(cell / width);
        const c = cell % width;
        if (!seedSeen[r]) {
          seedSeen[r] = 1;
          seeds.push(r);
        }
        if (!seedSeen[height + c]) {
          seedSeen[height + c] = 1;
          seeds.push(height + c);
        }
      };
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] !== UNKNOWN) continue;
        const v = survivors[0]![i]!;
        if (v === UNKNOWN) continue;
        let all = true;
        for (let q = 1; q < survivors.length; q++) {
          if (survivors[q]![i] !== v) {
            all = false;
            break;
          }
        }
        if (all) {
          grid[i] = v;
          changed = true;
          addSeed(i);
        }
      }
      if (!changed) return true;
      if (!this.propagate(grid, seeds)) return false;
    }
    return true;
  }

  // Full cell probing: for every unknown cell, try both values with seeded
  // propagation; a value that contradicts is ruled out and the cell is fixed
  // to the other. Repeats until a round fixes nothing. Bounded by maxTests
  // (deterministic cell tests); returns false on contradiction.
  probeAll(grid: Int8Array, maxTests: number): boolean {
    const { width, height } = this;
    for (let round = 0; round < 15; round++) {
      let fixed = 0;
      for (let cell = 0; cell < grid.length; cell++) {
        if (grid[cell] !== UNKNOWN) continue;
        if (this.probeTests >= maxTests) return true;
        const r = Math.floor(cell / width);
        const c = cell % width;
        let filledOk = true;
        this.probeTests++;
        {
          const g2 = grid.slice();
          g2[cell] = FILLED;
          if (!this.propagate(g2, [r, height + c])) filledOk = false;
        }
        if (!filledOk) {
          grid[cell] = EMPTY;
          fixed++;
          continue;
        }
        let emptyOk = true;
        this.probeTests++;
        {
          const g2 = grid.slice();
          g2[cell] = EMPTY;
          if (!this.propagate(g2, [r, height + c])) emptyOk = false;
        }
        if (!filledOk && !emptyOk) return false;
        if (!emptyOk) {
          grid[cell] = FILLED;
          fixed++;
        }
      }
      if (fixed === 0) return true;
      if (!this.propagate(grid, null)) return false;
    }
  }

  // Depth-first search from a fixed-point grid. Returns a solved grid or null
  // when the budget is spent or the subtree is exhausted.
  dfs(grid: Int8Array, seeds: number[] | null): Int8Array | null {
    if (this.nodes >= this.budget) return null;
    this.nodes++;
    if (!this.propagate(grid, seeds)) return null;
    if (this.countUnknown(grid) === 0) return grid;
    if (!this.probe(grid)) return null;
    if (this.countUnknown(grid) === 0) return grid;
    const { line, placements } = this.pickLine(grid);
    if (line < 0) return null;
    const { width, height } = this;
    const isRow = line < height;
    const idx = isRow ? line : line - height;
    const n = isRow ? width : height;
    const clue = isRow ? this.rows[idx]! : this.cols[idx]!;
    const s = this.scratch;
    const buf = s.line;
    for (let p = 0; p < n; p++) {
      buf[p] = isRow ? grid[idx * width + p]! : grid[p * width + idx]!;
    }
    // Whole-line branching when the line has few placements.
    if (placements <= PLACEMENT_CAP) {
      const options = enumeratePlacements(clue, buf.subarray(0, n), n, PLACEMENT_CAP);
      if (options !== null && options.length > 1) {
        const perp: number[] = [];
        for (let p = 0; p < n; p++) perp.push(isRow ? height + p : p);
        for (const opt of options) {
          if (this.nodes >= this.budget) return null;
          const next = grid.slice();
          for (let p = 0; p < n; p++) {
            const cell = isRow ? idx * width + p : p * width + idx;
            next[cell] = opt[p]!;
          }
          const solved = this.dfs(next, perp);
          if (solved !== null) return solved;
        }
        return null;
      }
    }
    // Fallback: branch on a single cell of this line.
    const cellBranch = this.pickCell(grid, line);
    if (cellBranch === null) return null;
    const [cell, tryFilled] = cellBranch;
    const r = Math.floor(cell / width);
    const c = cell % width;
    const first = tryFilled ? FILLED : EMPTY;
    const second = tryFilled ? EMPTY : FILLED;
    for (const v of [first, second]) {
      if (this.nodes >= this.budget) return null;
      const next = grid.slice();
      next[cell] = v;
      const solved = this.dfs(next, [r, height + c]);
      if (solved !== null) return solved;
    }
    return null;
  }

  solve(): Int8Array {
    const grid = new Int8Array(this.width * this.height).fill(UNKNOWN);
    if (!this.propagate(grid, null)) return grid;
    if (this.countUnknown(grid) > 0) {
      if (!this.probeAll(grid, probeBudgetFor(this.width, this.height))) return grid;
      if (!this.propagate(grid, null)) return grid;
      if (this.countUnknown(grid) === 0) return grid;
    }
    const solved = this.dfs(grid, null);
    return solved ?? grid;
  }
}

function probeBudgetFor(width: number, height: number): number {
  const area = width * height;
  // Deterministic cell-test budget for root probing, by puzzle size.
  // Large puzzles barely respond to probing (a round fixes ~0 cells), so
  // their budget is small: probing there only burns wall time.
  if (area <= 900) return 20000;
  if (area <= 2500) return 80000;
  return 12000;
}

function budgetFor(p: Puzzle): number {
  const area = p.width * p.height;
  // Work-based node budget: small puzzles need few nodes, big ones get more.
  // Kept small for the largest tier: plain DFS cannot crack those (their line
  // placements number in the thousands and probing stalls), so a large budget
  // there only burns wall time; the local-search phase handles them instead.
  if (area <= 900) return 5000;
  if (area <= 2500) return 20000;
  return 200;
}

function gridText(grid: Int8Array, width: number, height: number): string {
  const out: string[] = [];
  for (let y = 0; y < height; y++) {
    let row = '';
    for (let x = 0; x < width; x++) row += grid[y * width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const puzzle = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const solver = new Solver(puzzle, budgetFor(puzzle));
  const grid = solver.solve();
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(grid, puzzle.width, puzzle.height));
}
