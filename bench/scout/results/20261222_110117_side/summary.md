# One-sided scout 20261222_110117

- gate (side 0 == recorded two-sided, sp13, 2000 nodes, cold): identical (ae5e8d9ed4369730), 13.3 s
- truth (two-sided, no clock, 20k nodes): 703 mate positions, 369 STM mates (+1), 334 STM mated (-1), 0 unproven
- perf: 16 runs x 3 reps in 6.5 s; cells are medians
- soundness: sign_bad + plies_bad over every run = 0

### Mate set: proofs and mean us per call, by true class

| time | tt | class | calls | proofs 2-sided | proofs right | proofs wrong | us 2-sided | us right | us wrong |
|---|---|---|---|---|---|---|---|---|---|
| 60 | cold | +1 STM mates | 369 | 196 | 197 | 0 | 36.5 | 36.0 | 62.0 |
| 60 | cold | -1 STM mated | 334 | 183 | 185 | 0 | 37.1 | 36.4 | 62.6 |
| 60 | game | +1 STM mates | 369 | 210 | 213 | 0 | 31.3 | 30.8 | 59.8 |
| 60 | game | -1 STM mated | 334 | 186 | 187 | 0 | 34.9 | 34.1 | 62.2 |
| 100 | cold | +1 STM mates | 369 | 216 | 219 | 0 | 54.2 | 53.9 | 98.3 |
| 100 | cold | -1 STM mated | 334 | 191 | 195 | 0 | 54.6 | 53.5 | 99.1 |
| 100 | game | +1 STM mates | 369 | 240 | 244 | 0 | 43.7 | 42.4 | 95.7 |
| 100 | game | -1 STM mated | 334 | 194 | 200 | 0 | 51.2 | 49.9 | 98.6 |

### Mate set: wrong-sign sensitivity (exact mix of right and wrong runs)

| time | tt | 2-sided proofs | proofs @1% | proofs @2% | proofs @5% | proofs @10% | break-even wrong rate | 2-sided us | us @1% | us @2% | us @5% | us @10% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 60 | cold | 379 | 378.2 | 374.4 | 362.9 | 343.8 | 0.8% | 36.7 | 36.4 | 36.7 | 37.5 | 38.8 |
| 60 | game | 396 | 396.0 | 392.0 | 380.0 | 360.0 | 1.0% | 33.0 | 32.6 | 32.9 | 33.8 | 35.2 |
| 100 | cold | 407 | 408.9 | 404.7 | 392.3 | 371.7 | 1.5% | 54.4 | 54.2 | 54.6 | 56.0 | 58.2 |
| 100 | game | 434 | 439.6 | 435.1 | 421.8 | 399.6 | 2.3% | 47.2 | 46.5 | 47.0 | 48.5 | 51.1 |

### sp13 every 8th position (mostly no mate): random sign stands in for mch

| time | side | calls | proofs | mean us | p99 us | nodes/us | mean depth |
|---|---|---|---|---|---|---|---|
| 60 | 2-sided | 2916 | 8 | 65.4 | 74.4 | 3.263 | 3.369 |
| 60 | one-sided, random | 2916 | 4 | 65.4 | 74.3 | 3.283 | 3.410 |
| 100 | 2-sided | 2916 | 9 | 105.3 | 114.3 | 3.395 | 3.898 |
| 100 | one-sided, random | 2916 | 5 | 105.3 | 114.5 | 3.455 | 3.629 |

mean depth: one-sided searches step 2 plies per iteration, so its depth is not comparable to two-sided. Raw lines: raw.txt.
