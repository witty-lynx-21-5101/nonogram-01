# Nonogram Solver

Original nonogram solver for make.fun's "Build the best nonogram solver,
2 December 2026" bounty (nonogram-solver-01-run-20261202).

## How it works

`main.ts` (plain JavaScript, Node builtins only) reads
`/input/i001..i010/puzzle.txt` and writes `/output/<id>/solution.txt`:

1. **Exact line solving** — a forward/backward dynamic program over block
   placements settles every cell all placements of a line agree on, propagated
   to a fixed point with dirty rows/columns.
2. **Full probing** — every unknown cell is tried filled and empty; a value
   that contradicts is ruled out, and cells both trials agree on are set.
   Passes repeat until nothing moves.
3. **Deterministic depth-first search** — branches on the first unknown cell
   of the line with the fewest unknowns, filled first, with an explicit stack.
4. **Belief propagation + decimation (puzzles over 50 a side)** — sum-product
   messages on the row/column automaton factor graph (damping 0.3); only
   high-confidence cells (belief ≤ 0.01 or ≥ 0.99, at most 200 a batch) are
   fixed, each batch re-checked by exact propagation, and the remaining tail
   is finished by probing + DFS. Puzzles of 50 a side or smaller use the
   exact solver above unchanged.

All budgets are counted in line solves, never wall clock, and no randomness
or clock is read, so two runs write identical bytes.

## Local test

```sh
mkdir -p out
MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

Practice set: 9/10 solved, 900,000 points (only i008 unsolved); a freshly
drawn random set scored 800,000 (8/10). House baseline line-guess 1.0.0
scores 200,000 on the practice set. Timings: ~10 s on the practice set,
~22 s worst case on a fresh set, against a 60 s wall budget (see the kit's
scorer).
