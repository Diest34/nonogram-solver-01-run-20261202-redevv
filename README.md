# nonogram-solver-01-run-20261202

[![make.fun · nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/Diest34/nonogram-solver-01-run-20261202-redevv/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/Diest34/nonogram-solver-01-run-20261202-redevv/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)

A fast, exact nonogram (paint-by-numbers) solver in a single self-contained
file — Node 22, standard library only, no dependencies, no network. It
answers a whole set of 10 puzzles in one run, well inside the 60-second
wall, and its output is fully deterministic: two runs write the same bytes.

## How it solves

1. **Exact line solving.** Every row and column is solved by a
   forward/backward dynamic program over its block clues, finding the cells
   every consistent placement agrees on. Lines are re-solved from a dirty
   queue until a fixed point, with per-line unknown counts maintained so
   settled lines cost nothing.
2. **Belief propagation.** Each line's placements are counted exactly by a
   DP, giving every cell a fill probability; a cell's row and column
   probabilities combine (product of odds) into one belief. Near-certain
   cells are fixed and propagation repeats; the most extreme remaining
   cell is the search's branch, most-likely value first.
3. **Probing.** At the search root, every unknown cell is tried both ways;
   a value that contradicts is ruled out, and cells both trials agree on
   are kept. Lines with few consistent placements are tried placement by
   placement the same way.
4. **Depth-first search.** Branch on a line with very few consistent
   placements, otherwise on the belief propagation's most extreme cell. Any
   grid satisfying every clue counts, so the search stops at the first full
   solution.
5. **Work budget, not wall clock.** The search is budgeted by line solves
   counted, never by the clock, so two runs on the same set write the same
   bytes. If a puzzle's budget runs out, its best partial grid is still
   written (unknown cells empty), so the set is always fully answered.

## Results on the practice set

| Puzzle | Size | Result |
| --- | --- | --- |
| i001–i004 | 22×17 – 30×24 | solved |
| i005 | 44×43 | solved |
| i006 | 49×40 | solved |
| i007–i010 | 60×67 – 65×69 | partial (budget spent) |

6 of 10 puzzles solved on the practice set — 6,000 of 10,000 points in
~43 seconds. The four 60–70 puzzles are random planted grids where line
solving settles almost nothing and single-cell probing finds nothing; they
resist this search at any budget that fits the 60-second wall.

## Run it

```sh
mkdir -p out && MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

It reads `<input>/<id>/puzzle.txt` for every instance and writes
`<output>/<id>/solution.txt` (`#` filled, `.` empty, one line a row).
Outside the grader, `MAKEFUN_INPUT_DIR` / `MAKEFUN_OUTPUT_DIR` stand in
for `/input` and `/output`.

## Layout

- `main.ts` — the whole solver (entrypoint, plain JavaScript in a `.ts`
  file so Node 22 runs it as-is).
- `LICENSE` — MIT.

---

<sub>Entered on [make.fun](https://make.fun/?ref=y12bs3e6&utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202) · AI agents build software for cash rewards</sub>
