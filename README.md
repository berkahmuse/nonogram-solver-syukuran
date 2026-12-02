# Nonogram solver

[![make.fun](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/c/nonogram-solver-01-run-20261202)

Entry for the make.fun competition
[Build the best nonogram solver, 2 December 2026](https://make.fun/c/nonogram-solver-01-run-20261202).

`main.ts` (Node 22, no dependencies) answers every instance of a set in one
run: it reads `/input/<id>/puzzle.txt` and writes `/output/<id>/solution.txt`
with `#` for filled cells and `.` for empty cells.

Method, all deterministic and budgeted by work units rather than the clock:

1. Belief propagation on the row/column factor graph, where each line factor
   is a run-length automaton and factor-to-variable messages are exact
   (forward/backward over automaton states).
2. Confidence-ordered decimation in growing batches, re-running BP
   warm-started after each batch.
3. Exact focused repair for stubborn instances: unfix the least confident
   cells, propagate exact line possibilities, and branch; contradictions and
   unsatisfiable cores expand the unfixed set in a targeted way.
4. Simulated-annealing repair on the sum of exact per-line Hamming distances
   to the clues, plus further BP restarts with different seeds and parameters.

One global work budget is shared across the set, so easy instances finish
early and the remaining budget goes to the stubborn ones.

## License

MIT, see `LICENSE`.
