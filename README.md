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

All budgets are counted in line solves, never wall clock, and no randomness
or clock is read, so two runs write identical bytes.

## Local test

```sh
mkdir -p out
MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

Practice set: 10/10 solved, 1,000,000 points (see the kit's scorer).
