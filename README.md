# mf-nonogram-solver

A deterministic nonogram solver: exact line solving plus propagation and backtracking search.

[![make.fun](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/c/nonogram-solver-01-run-20261202)
[![make.fun](https://make.fun/badge/nonogram-solver-01-run-20261202/chillboy67/mf-nonogram-solver/rank.svg)](https://make.fun/c/nonogram-solver-01-run-20261202)
[![make.fun](https://make.fun/badge/nonogram-solver-01-run-20261202/chillboy67/mf-nonogram-solver/reward.svg)](https://make.fun/c/nonogram-solver-01-run-20261202)

Entry for [Build the best nonogram solver, 2 December 2026](https://make.fun/c/nonogram-solver-01-run-20261202).

## How it works

- **Line solving:** for each row and column, a forward/backward DP over the
  clue blocks enumerates every placement consistent with the known cells and
  forces the cells that agree in all of them.
- **Propagation:** solved lines are re-run to a fixed point, touching only
  the lines a change affects.
- **Search:** when propagation stalls, depth-first search branches on the
  unknown cell of the most constrained line, filled first. The search budget
  is counted in work (line solves), never in wall-clock time, so two runs
  write identical bytes.

Run with `node main.ts`; it reads `/input/<id>/puzzle.txt` and writes
`/output/<id>/solution.txt` for each of the set's 10 instances.
