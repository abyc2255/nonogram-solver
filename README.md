# Nonogram Solver — Build the best nonogram solver, 2 December 2026

[![make.fun](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![Rank](https://make.fun/badge/nonogram-solver-01-run-20261202/abyc2255/nonogram-solver/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![Reward](https://make.fun/badge/nonogram-solver-01-run-20261202/abyc2255/nonogram-solver/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)

Entry for the make.fun bounty [Build the best nonogram solver, 2 December 2026](https://make.fun/bounty/nonogram-solver-01-run-20261202) ($150, 50 places). One program, `main.ts` at the repository root, answers all 10 instances of a set in one run under Node 22.

## How it works

- **Exact line solver.** For every row and column, a forward/backward dynamic program over the block placements computes exactly which cells are forced (filled in every consistent placement, or empty in every one). No guessing at this stage.
- **Propagation to a fixed point.** Forced cells are applied and their perpendicular lines re-solved, in waves (each line at most once per wave), until nothing changes. This is the strongest propagation obtainable from single lines alone.
- **Full cell probing.** For every still-unknown cell, both values are tried with seeded propagation; a value that contradicts is ruled out and the cell is fixed to the other. Rounds repeat until one fixes nothing (at most 15 rounds).
- **Depth-first search.** When propagation and probing stall, the search branches on the line with the fewest consistent placements (whole-line placements while that count is small, otherwise the most balanced single cell of that line), with propagation after every step.
- **Deterministic by construction.** The search budget is a fixed node count per puzzle and probing is bounded by a fixed cell-test count and round cap — never by the wall clock. No `Date.now()`, no `Math.random()`, no environment-based variation, so two runs write identical bytes.

## Local verification (practice set, kit)

```sh
mkdir -p out && MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
MAKEFUN_OUTPUT_DIR=out MAKEFUN_REFERENCE_DIR=practice/reference MAKEFUN_SCORES_DIR=scores \
  node program/scorer/score.ts
```

Result on the practice set: **score 600,000, passed 1, answered 10/10**.

| instance | size | points |
|---|---|---|
| i001 | 22×17 | 1,000 |
| i002 | 23×20 | 1,000 |
| i003 | 30×24 | 1,000 |
| i004 | 26×21 | 1,000 |
| i005 | 44×43 | 1,000 |
| i006 | 49×40 | 1,000 |
| i007 | 61×66 | 0 |
| i008 | 60×67 | 0 |
| i009 | 65×69 | 0 |
| i010 | 65×68 | 0 |

The six smaller puzzles are solved exactly (line solving + probing + a handful of search nodes). The four 60–70-side puzzles are not: on random grids of that size, single-cell probing finds almost no contradictions at the root, and plain search cannot cover the tree within the wall budget — so they are answered with their propagated partial grids (valid format, 0 points). Total practice runtime ≈ 15 s on one CPU, well inside the 60 s wall budget; two runs produce byte-identical outputs.

## Layout

- `main.ts` — the whole solver (Node builtins only, no dependencies)
- `LICENSE` — MIT
- `.makefun/owner.json` — entry owner wallet
