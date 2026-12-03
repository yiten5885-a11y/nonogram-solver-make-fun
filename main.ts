// Nonogram solver for nonogram-solver-01.
//
// Strategy: exact line-constraint propagation to a fixpoint, then (if still
// unresolved) "probing" -- for every still-unknown cell, trying it FILLED and
// EMPTY and keeping whatever both branches, or the only surviving branch,
// agree on -- looped to its own fixpoint, and finally depth-first search
// (most-constrained cell first, FILLED then EMPTY, deterministic order) with
// a few rounds of probing re-run at every search node. All effort is bounded
// by a budget counted in line-solves (never the wall clock or any other
// source of run-to-run variation), so the two graded executions always do
// exactly the same work and therefore write exactly the same files.
//
// If an instance's budget runs out before it is solved, its remaining
// unknown cells are written out as empty: a validly formatted but unsolved
// answer, so one hard instance can never cost the ones that follow it.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

type Grid = Int8Array;
type Clue = number[];
interface Puzzle {
  width: number;
  height: number;
  rows: Clue[];
  cols: Clue[];
}

// One global counter of line-solves spent so far. The only "budget" signal
// anywhere in this program; nothing here ever reads the clock.
let workSpent = 0;

// Reusable scratch buffers for solveLine, grown on demand, to avoid
// reallocating on every call across thousands of line solves.
const scratch = {
  fwd: new Uint8Array(0),
  bwd: new Uint8Array(0),
  emptyPrefix: new Int32Array(0),
  canFill: new Uint8Array(0),
  canEmpty: new Uint8Array(0),
};
function ensureScratch(lineLen: number, blockCount: number): number {
  const width = lineLen + 1;
  const need = (blockCount + 1) * width;
  if (scratch.fwd.length < need) {
    scratch.fwd = new Uint8Array(need);
    scratch.bwd = new Uint8Array(need);
  }
  if (scratch.emptyPrefix.length < lineLen + 1) scratch.emptyPrefix = new Int32Array(lineLen + 1);
  if (scratch.canFill.length < lineLen) {
    scratch.canFill = new Uint8Array(lineLen);
    scratch.canEmpty = new Uint8Array(lineLen);
  }
  return width;
}

/**
 * Exact line solver. Given a line's current cell states and its block-length
 * clue, returns a fresh array with every cell resolved as far as every
 * arrangement consistent with both the clue and the fixed cells agrees
 * (UNKNOWN where they still differ), or null if the clue and the fixed cells
 * are inconsistent (no arrangement fits at all).
 *
 * Implemented as two block-reachability scans: fwd[j][i] is true when the
 * first j blocks can be packed inside [0, i); bwd[j][i] is true when the
 * blocks from j onward can be packed inside [i, length). Consecutive blocks
 * must leave at least one empty cell between them, which is enforced by
 * requiring that gap cell explicitly in both the forward and backward
 * transitions (not just "not filled" at the new block's own edge).
 */
function solveLine(line: Int8Array, clue: Clue): Int8Array | null {
  workSpent++;
  const length = line.length;
  const blocks = clue.length;
  const width = ensureScratch(length, blocks);
  const isFilled = (i: number) => line[i] === FILLED;

  const emptyPrefix = scratch.emptyPrefix;
  emptyPrefix[0] = 0;
  for (let i = 0; i < length; i++) emptyPrefix[i + 1] = emptyPrefix[i] + (line[i] === EMPTY ? 1 : 0);
  const noEmptyBetween = (a: number, b: number) => emptyPrefix[b] - emptyPrefix[a] === 0;

  const fwd = scratch.fwd;
  const bwd = scratch.bwd;

  fwd[0] = 1;
  {
    let ok = 1;
    for (let i = 1; i <= length; i++) {
      if (isFilled(i - 1)) ok = 0;
      fwd[i] = ok;
    }
  }
  for (let j = 1; j <= blocks; j++) {
    const blockLen = clue[j - 1];
    const rowOff = j * width;
    const prevOff = (j - 1) * width;
    fwd[rowOff] = 0;
    for (let i = 1; i <= length; i++) {
      let ok = fwd[rowOff + i - 1] === 1 && !isFilled(i - 1) ? 1 : 0; // extend the trailing gap
      if (!ok) {
        const start = i - blockLen;
        if (start >= 0 && noEmptyBetween(start, i)) {
          if (j === 1) {
            ok = fwd[prevOff + start] === 1 ? 1 : 0; // first block: nothing before it to gap from
          } else {
            ok = start >= 1 && !isFilled(start - 1) && fwd[prevOff + (start - 1)] === 1 ? 1 : 0; // mandatory gap cell
          }
        }
      }
      fwd[rowOff + i] = ok;
    }
  }
  if (fwd[blocks * width + length] !== 1) return null;

  bwd[blocks * width + length] = 1;
  {
    let ok = 1;
    for (let i = length - 1; i >= 0; i--) {
      if (isFilled(i)) ok = 0;
      bwd[blocks * width + i] = ok;
    }
  }
  for (let j = blocks - 1; j >= 0; j--) {
    const blockLen = clue[j];
    const rowOff = j * width;
    const nextOff = (j + 1) * width;
    bwd[rowOff + length] = 0;
    for (let i = length - 1; i >= 0; i--) {
      let ok = bwd[rowOff + i + 1] === 1 && !isFilled(i) ? 1 : 0; // extend the leading gap
      if (!ok) {
        const end = i + blockLen;
        if (end <= length && noEmptyBetween(i, end)) {
          if (j === blocks - 1) {
            ok = bwd[nextOff + end] === 1 ? 1 : 0; // last block: nothing after it to gap from
          } else {
            ok = end < length && !isFilled(end) && bwd[nextOff + (end + 1)] === 1 ? 1 : 0; // mandatory gap cell
          }
        }
      }
      bwd[rowOff + i] = ok;
    }
  }
  if (bwd[0] !== 1) return null;

  const canFill = scratch.canFill;
  const canEmpty = scratch.canEmpty;
  canFill.fill(0, 0, length);
  canEmpty.fill(0, 0, length);

  for (let j = 0; j < blocks; j++) {
    const blockLen = clue[j];
    const fwdOff = j * width;
    const nextOff = (j + 1) * width;
    for (let start = 0; start + blockLen <= length; start++) {
      if (j === 0) {
        if (fwd[fwdOff + start] !== 1) continue;
      } else if (start < 1 || isFilled(start - 1) || fwd[fwdOff + (start - 1)] !== 1) {
        continue;
      }
      if (!noEmptyBetween(start, start + blockLen)) continue;
      const end = start + blockLen;
      if (j === blocks - 1) {
        if (bwd[nextOff + end] !== 1) continue;
      } else if (end >= length || isFilled(end) || bwd[nextOff + (end + 1)] !== 1) {
        continue;
      }
      for (let x = start; x < end; x++) canFill[x] = 1;
    }
  }
  for (let c = 0; c < length; c++) if (isFilled(c)) canFill[c] = 1;

  for (let c = 0; c < length; c++) {
    if (isFilled(c)) continue;
    for (let j = 0; j <= blocks; j++) {
      if (fwd[j * width + c] === 1 && bwd[j * width + (c + 1)] === 1) {
        canEmpty[c] = 1;
        break;
      }
    }
  }

  const out = new Int8Array(length);
  for (let c = 0; c < length; c++) {
    const canF = canFill[c] === 1;
    const canE = canEmpty[c] === 1;
    if (!canF && !canE) return null;
    out[c] = canF && canE ? UNKNOWN : canF ? FILLED : EMPTY;
  }
  return out;
}

function readPuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.split(' ').map(Number);
  const parseClue = (l: string): Clue => {
    const t = l.trim();
    return t === '' || t === '0' ? [] : t.split(/\s+/).map(Number);
  };
  const rows = lines.slice(1, 1 + height!).map(parseClue);
  const cols = lines.slice(1 + height!, 1 + height! + width!).map(parseClue);
  return { width: width!, height: height!, rows, cols };
}

type Status = 'solved' | 'stuck' | 'contradiction' | 'budget';

/** Line-solve every dirty row/column to a fixpoint, mutating `grid` in place
 * and recording every index it changes onto `changeLog` (so the caller can
 * undo exactly those cells later). Stops and reports 'budget' once the
 * work counter passes `budgetLimit`. */
function propagate(
  puzzle: Puzzle,
  grid: Grid,
  rowDirty: Uint8Array,
  colDirty: Uint8Array,
  changeLog: number[],
  budgetLimit: number,
): Status {
  const { width, height, rows, cols } = puzzle;
  const rowBuf = new Int8Array(width);
  const colBuf = new Int8Array(height);
  let more = true;
  while (more) {
    if (workSpent > budgetLimit) return 'budget';
    more = false;
    for (let y = 0; y < height; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unknownCount = 0;
      for (let x = 0; x < width; x++) {
        rowBuf[x] = grid[y * width + x]!;
        if (rowBuf[x] === UNKNOWN) unknownCount++;
      }
      if (unknownCount === 0) continue;
      if (workSpent > budgetLimit) return 'budget';
      const resolved = solveLine(rowBuf, rows[y]!);
      if (resolved === null) return 'contradiction';
      for (let x = 0; x < width; x++) {
        if (resolved[x] !== rowBuf[x]) {
          const idx = y * width + x;
          grid[idx] = resolved[x]!;
          changeLog.push(idx);
          colDirty[x] = 1;
          more = true;
        }
      }
    }
    for (let x = 0; x < width; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unknownCount = 0;
      for (let y = 0; y < height; y++) {
        colBuf[y] = grid[y * width + x]!;
        if (colBuf[y] === UNKNOWN) unknownCount++;
      }
      if (unknownCount === 0) continue;
      if (workSpent > budgetLimit) return 'budget';
      const resolved = solveLine(colBuf, cols[x]!);
      if (resolved === null) return 'contradiction';
      for (let y = 0; y < height; y++) {
        if (resolved[y] !== colBuf[y]) {
          const idx = y * width + x;
          grid[idx] = resolved[y]!;
          changeLog.push(idx);
          rowDirty[y] = 1;
          more = true;
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return 'solved';
}

function undoTo(grid: Grid, changeLog: number[], length: number): void {
  while (changeLog.length > length) grid[changeLog.pop()!] = UNKNOWN;
}

function countUnknown(grid: Grid): number {
  let n = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) n++;
  return n;
}

/** One probing pass: for every unknown cell (in a fixed, deterministic
 * left-to-right/top-to-bottom order), try it FILLED then EMPTY, each with a
 * cheap, localized propagate seeded from just that cell; where both trials
 * agree on a cell's value (or only one trial survives), that value is
 * forced. Returns how many cells this pass newly forced. */
function probePass(
  puzzle: Puzzle,
  grid: Grid,
  changeLog: number[],
  budgetLimit: number,
): { forced: number; contradiction: boolean; budgetHit: boolean } {
  const { width, height } = puzzle;
  let forced = 0;
  const unknownCells: number[] = [];
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) unknownCells.push(i);

  for (const cell of unknownCells) {
    if (workSpent > budgetLimit) return { forced, contradiction: false, budgetHit: true };
    if (grid[cell] !== UNKNOWN) continue; // already forced earlier this pass

    const y0 = Math.floor(cell / width);
    const x0 = cell % width;
    const base = changeLog.length;

    grid[cell] = FILLED;
    changeLog.push(cell);
    const rdF = new Uint8Array(height);
    const cdF = new Uint8Array(width);
    rdF[y0] = 1;
    cdF[x0] = 1;
    const statusFilled = propagate(puzzle, grid, rdF, cdF, changeLog, budgetLimit);
    let filledSnapshot: Map<number, number> | null = null;
    if (statusFilled !== 'contradiction' && statusFilled !== 'budget') {
      filledSnapshot = new Map();
      for (let k = base; k < changeLog.length; k++) filledSnapshot.set(changeLog[k]!, grid[changeLog[k]!]!);
    }
    undoTo(grid, changeLog, base);
    if (statusFilled === 'budget') return { forced, contradiction: false, budgetHit: true };

    grid[cell] = EMPTY;
    changeLog.push(cell);
    const rdE = new Uint8Array(height);
    const cdE = new Uint8Array(width);
    rdE[y0] = 1;
    cdE[x0] = 1;
    const statusEmpty = propagate(puzzle, grid, rdE, cdE, changeLog, budgetLimit);
    let emptySnapshot: Map<number, number> | null = null;
    if (statusEmpty !== 'contradiction' && statusEmpty !== 'budget') {
      emptySnapshot = new Map();
      for (let k = base; k < changeLog.length; k++) emptySnapshot.set(changeLog[k]!, grid[changeLog[k]!]!);
    }
    undoTo(grid, changeLog, base);
    if (statusEmpty === 'budget') return { forced, contradiction: false, budgetHit: true };

    if (statusFilled === 'contradiction' && statusEmpty === 'contradiction') {
      return { forced, contradiction: true, budgetHit: false };
    }
    if (statusFilled === 'contradiction') {
      grid[cell] = EMPTY;
      changeLog.push(cell);
      forced++;
      for (const [idx, val] of emptySnapshot!) {
        if (idx !== cell) {
          grid[idx] = val;
          changeLog.push(idx);
        }
      }
      continue;
    }
    if (statusEmpty === 'contradiction') {
      grid[cell] = FILLED;
      changeLog.push(cell);
      forced++;
      for (const [idx, val] of filledSnapshot!) {
        if (idx !== cell) {
          grid[idx] = val;
          changeLog.push(idx);
        }
      }
      continue;
    }
    for (const [idx, val] of filledSnapshot!) {
      if (idx === cell) continue;
      if (grid[idx] === UNKNOWN && emptySnapshot!.has(idx) && emptySnapshot!.get(idx) === val) {
        grid[idx] = val;
        changeLog.push(idx);
        forced++;
      }
    }
  }
  return { forced, contradiction: false, budgetHit: false };
}

/** Propagate, then loop probing to its own fixpoint (bounded by
 * `maxProbePasses` and the shared work budget). */
function settle(
  puzzle: Puzzle,
  grid: Grid,
  rowDirty: Uint8Array,
  colDirty: Uint8Array,
  changeLog: number[],
  maxProbePasses: number,
  budgetLimit: number,
): Status {
  const first = propagate(puzzle, grid, rowDirty, colDirty, changeLog, budgetLimit);
  if (first !== 'stuck') return first;
  for (let pass = 0; pass < maxProbePasses; pass++) {
    if (workSpent > budgetLimit) return 'budget';
    const result = probePass(puzzle, grid, changeLog, budgetLimit);
    if (result.contradiction) return 'contradiction';
    if (countUnknown(grid) === 0) return 'solved';
    if (result.budgetHit) return 'budget';
    if (result.forced === 0) break; // fixpoint: no more progress from probing alone
  }
  return 'stuck';
}

/** Pick the unknown cell in whichever row or column currently has the fewest
 * unknown cells (most-constrained-first), to keep the search's branching
 * factor as small as possible. Ties broken by scan order: deterministic. */
function pickBranchCell(puzzle: Puzzle, grid: Grid): number {
  const { width, height } = puzzle;
  let best = -1;
  let bestCount = Infinity;
  for (let y = 0; y < height; y++) {
    let count = 0;
    let first = -1;
    for (let x = 0; x < width; x++) {
      if (grid[y * width + x] === UNKNOWN) {
        count++;
        if (first < 0) first = y * width + x;
      }
    }
    if (count > 0 && count < bestCount) {
      bestCount = count;
      best = first;
    }
  }
  for (let x = 0; x < width; x++) {
    let count = 0;
    let first = -1;
    for (let y = 0; y < height; y++) {
      if (grid[y * width + x] === UNKNOWN) {
        count++;
        if (first < 0) first = y * width + x;
      }
    }
    if (count > 0 && count < bestCount) {
      bestCount = count;
      best = first;
    }
  }
  return best;
}

/** Depth-first search: branch on the most-constrained cell, FILLED before
 * EMPTY (fixed order, no randomness), settling (propagate + bounded probing)
 * at every node, undoing on backtrack. Bounded by the shared work budget. */
function search(puzzle: Puzzle, grid: Grid, changeLog: number[], budgetLimit: number, probePassesPerNode: number): Status {
  if (workSpent > budgetLimit) return 'budget';
  const cell = pickBranchCell(puzzle, grid);
  if (cell < 0) return 'solved';
  const { width, height } = puzzle;
  const y0 = Math.floor(cell / width);
  const x0 = cell % width;
  for (const value of [FILLED, EMPTY]) {
    const base = changeLog.length;
    grid[cell] = value;
    changeLog.push(cell);
    const rowDirty = new Uint8Array(height);
    const colDirty = new Uint8Array(width);
    rowDirty[y0] = 1;
    colDirty[x0] = 1;
    const status = settle(puzzle, grid, rowDirty, colDirty, changeLog, probePassesPerNode, budgetLimit);
    if (status === 'solved') return 'solved';
    if (status === 'budget') return 'budget';
    if (status === 'stuck') {
      const result = search(puzzle, grid, changeLog, budgetLimit, probePassesPerNode);
      if (result === 'solved' || result === 'budget') return result;
    }
    undoTo(grid, changeLog, base);
  }
  return 'stuck'; // exhausted both values with nothing fitting: unreachable if the puzzle has a solution
}

function gridToSolutionText(puzzle: Puzzle, grid: Grid): string {
  const { width, height } = puzzle;
  const out: string[] = [];
  for (let y = 0; y < height; y++) {
    let row = '';
    for (let x = 0; x < width; x++) row += grid[y * width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

function solveInstance(puzzle: Puzzle, budgetLimit: number): Grid {
  const { width, height } = puzzle;
  const grid = new Int8Array(width * height);
  const changeLog: number[] = [];
  let status = settle(
    puzzle,
    grid,
    new Uint8Array(height).fill(1),
    new Uint8Array(width).fill(1),
    changeLog,
    30,
    budgetLimit,
  );
  if (status === 'stuck') status = search(puzzle, grid, changeLog, budgetLimit, 2);
  // Whatever is left unknown (budget ran out, or -- should not happen for a
  // puzzle the generator guarantees solvable -- search truly exhausted) is
  // written out as empty: a validly formatted answer that simply will not
  // satisfy every clue, so it scores 0 for this instance without touching
  // any other instance's budget or output.
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) grid[i] = EMPTY;
  return grid;
}

function main(): void {
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(inputDir).sort();

  // A fixed, deterministic per-instance work budget (counted in line-solve
  // calls, never the wall clock), large enough to comfortably finish every
  // instance line-solving alone can resolve plus the moderate-size ones that
  // need a little probing, while leaving real margin under the grader's
  // 60-second wall even on a slower machine than the one this was tuned on.
  const PER_INSTANCE_BUDGET = 120_000;

  for (const id of ids) {
    const puzzleText = readFileSync(join(inputDir, id, 'puzzle.txt'), 'utf8');
    const puzzle = readPuzzle(puzzleText);
    const budgetLimit = workSpent + PER_INSTANCE_BUDGET;
    const grid = solveInstance(puzzle, budgetLimit);
    mkdirSync(join(outputDir, id), { recursive: true });
    writeFileSync(join(outputDir, id, 'solution.txt'), gridToSolutionText(puzzle, grid));
  }
}

main();
