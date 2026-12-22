# Mate scout speedup: notes for review (2026-12-22)

Machine: i7-9700K (8 cores, 12 MB L3), Windows 10, MSVC Release, /arch:AVX2.
Selfplay and val_test were stopped for every run (only an idle Spyder kernel
was up). The bench pins itself to core 2 at high priority.

## What changed (working tree on pyfastchess `6593d7c`)

- `src/fast_checks.hpp` (new)
  - `CheckInfo`: per attack node, the checking squares per piece type and the
    discovered-check blockers with their rays; `gives_check` is a couple of
    ANDs for normal moves. Promotion, en passant and castling go to
    `chess::Board::givesCheck`.
  - `is_checkmated`: leaf mate test. In check, then king moves first, then
    the other pieces. The draw rules are applied in the order
    `terminal_or_legal_moves` uses: fifty-move only loses to mate;
    insufficient material before mate; repetition checked only once there
    are no legal moves.
- `src/scout.cpp`: `attack` uses `CheckInfo` for move ordering and the
  last-ply check filter; `defend` at a leaf uses `is_checkmated`.
- Bench scaffolding, to be removed before merge: `SCOUT_REF_LEAF`,
  `SCOUT_REF_CHECK` (fall back to the old code) and `SCOUT_CLOCK_EVERY`
  (kClockEvery override) in `scout.cpp` / `scout.hpp`.
- Nothing else in the extension includes `fast_checks.hpp` or uses
  kClockEvery; MCTS, caches and the binding are untouched.

## Receipts

| claim | file | script |
|---|---|---|
| fast tests equal the slow ones | `verify.txt` | `iso_time.sh` (tail) |
| scout output identical to base | `summary.md` Equivalence, `check/*.txt` | `run_bench.py` |
| throughput | `summary.md` Throughput, `raw.txt` | `run_bench.py` |
| live 60 us results | `summary.md` Live, `raw.txt` | `run_bench.py` |
| equal-time clock test | `iso_time.txt` | `iso_time.sh` |

Reproduce, from the pyfastchess root:

    python bench/scout/run_bench.py --reps 5      # builds base from 6593d7c
    bash bench/scout/iso_time.sh <results_dir> 3

Position sets:
- `bench/data/sp13_positions.txt`: existing file, 200 games, 23,325 positions.
- `bench/data/run91_positions.txt`: 1000 games from `game_index_run91.json`,
  seed 91, 119,307 positions (`make_mate_positions.py --index`).
- `bench/data/run91_mate_positions.txt`: the 703 of those where the base
  build proves a mate under a 20k node cap, no clock. Picked by base only.

## Exactness

- verify: 0 mismatches. 88.0M moves checked against `givesCheck`; 7.6M
  positions checked against `terminal_or_legal_moves` mate (42,446 mates,
  incl. fifty-move mates and fifty-move non-mates).
- Equivalence: node-capped, no clock, 4 settings (2k/20k nodes x cold/game
  TT). result, plies, move, nodes and depth of every call are byte-identical
  across base, ref (toggles off), leaf, check and fast. Same tree, same
  answers; only time differs.

## Throughput (same trees, 2k node cap, every 4th sp13 position, 5 reps)

| variant | speed vs base, range over 4 TT/flush conditions |
|---|---|
| leaf only | 1.025x - 1.032x |
| check only | 1.244x - 1.264x |
| both (fast) | 1.284x - 1.314x |

## Live settings (60 us, 32 plies, no node cap; medians of 5)

| set | TT | base proofs | fast proofs | base depth | fast depth | base mean us | fast mean us |
|---|---|---|---|---|---|---|---|
| sp13 all | game | 59 | 60 | 3.190 | 3.462 | 66.6 | 65.1 |
| sp13 all | cold | 56 | 56 | 3.134 | 3.411 | 66.6 | 65.2 |
| run91 mates | game | 379 | 394 | 3.117 | 3.242 | 34.3 | 32.6 |
| run91 mates | cold | 369 | 379 | 2.987 | 3.115 | 38.3 | 36.3 |

Flush (cold CPU caches) rows are in `summary.md`; same direction
(mates: 368 -> 378 game, 353 -> 367 cold).

## Clock interval (kClockEvery 32 / 128 / 512)

At 60 us the coarser clocks run longer per call: on sp13 the mean call is
65 / 81 / 149 us. A 512 interval is about 150 us of nodes before the first
clock read, so it acts as a node floor. More proofs follow from the extra
time. Equal time, sp13 set, medians of 3 (`iso_time.txt`):

| TT | clock 32 @ 76 us | clock 128 @ 60 us | clock 32 @ 144 us | clock 512 @ 60 us |
|---|---|---|---|---|
| game: proofs / mean us | 63 / 80.9 | 62 / 80.6 | 73 / 148.4 | 64 / 148.0 |
| cold: proofs / mean us | 59 / 81.0 | 58 / 81.0 | 64 / 148.5 | 60 / 147.1 |

At equal mean time the coarse clock finds no more mates (fewer at 512), and
its p99 is longer (115 vs 90 us; 237 vs 158 us). On the mate set the calls
stop early on proofs, so mean times there don't line up and that set is not
an equal-time comparison.

## Limits of this test

- Positions are game-line positions, not MCTS leaves, and the scout's
  `scout_mch_gate` is not applied. Selfplay leaves are what count; a
  selfplay A/B (s_scout_found, s_scout_depth, nodes/s) is the final check.
- Single machine, single thread. Selfplay runs several workers at once,
  which shares L3 and memory bandwidth; the flush runs only approximate that.
