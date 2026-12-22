# Round 2 notes: clock 32 vs 64, finish_depth (2026-12-22)

Same machine and builds as `20261222_091138` (fast = both speedups), plus
`fast_c64` (kClockEvery 64). Every perf run is its own process; no cache
flush. 5 reps, shuffled. Reproduce: `python bench/scout/run_round2.py --reps 5
--iso 65` at the commit that adds this folder.

## Equivalence

finish off, node-capped, no clock: base, fast and fast_c64 identical call for
call (cold and game TT). finish_depth off is the scout as it was.

## Clock interval 32 vs 64

`fast 65us` spends the same mean time per call as `fast_c64 60us` (~70 us).

| set, TT | clock 32 @ 65 us | clock 64 @ 60 us |
|---|---|---|
| all, game: proofs / depth / p99 us | 61 / 3.525 / 80.1 | 61 / 3.518 / 88.2 |
| all, cold | 58 / 3.491 / 79.9 | 58 / 3.470 / 88.4 |
| mates, game | 397 / 3.273 / 73.5 | 398 / 3.270 / 74.8 |
| mates, cold | 382 / 3.144 / 73.9 | 382 / 3.156 / 75.6 |

Same proofs and depth at equal time, longer tail at 64. 32 stays.

## finish_depth (60 us, 32 plies)

| set, TT | proofs off -> on | depth off -> on | mean us off -> on | p99 us on | max us on | finished calls | finish nodes / finished call | proofs found in the finish-out |
|---|---|---|---|---|---|---|---|---|
| all, game | 60 -> 89 | 3.46 -> 4.77 | 65 -> 704 | 2590 | 360342 | 23166 | 2462 | 16 |
| all, cold | 56 -> 67 | 3.39 -> 4.42 | 65 -> 262 | 1354 | 2691 | 23182 | 796 | 10 |
| mates, game | 396 -> 572 | 3.25 -> 3.78 | 33 -> 146 | 1756 | 2714 | 239 | 2010 | 108 |
| mates, cold | 378 -> 502 | 3.11 -> 3.58 | 36 -> 133 | 1359 | 1662 | 322 | 1230 | 121 |

- Every call that hits the limit finishes one more depth: on set all that is
  99% of calls.
- With game TT more proofs come than the finish-out itself finds (89 - 60 =
  29 vs 16): finished depths leave complete entries in the TT that later
  calls in the same game use.
- With game TT the finish-out is costlier than cold (2462 vs 796 nodes per
  finished call): the warm TT speeds the early depths, so the limit lands on
  a deeper depth, and that depth is the one finished.
- One call on set all, game TT, took 0.36 s (both reps that saw it); it is
  0.36 s of the run's ~16 s of scout time. The finish-out is unbounded by
  design.
- Selfplay cost is per scouted leaf: mean scout time goes up 4x-11x on
  ordinary positions. Whether that pays for the extra proofs is a selfplay
  question (nodes/s and s_scout_found side by side).
