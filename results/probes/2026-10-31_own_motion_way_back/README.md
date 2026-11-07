# F-25: a second way back for our own motion, 2026-10-31

Abdullah: "Give our own motion a second way back." Probe only, no SLAM. No change to `src/`.

## The rule

Our own motion corrects itself from a trusted floor or ceiling, or from a calm picture: at most 10 percent of the tested corners disagree with its own guess. On KITTI's road the floor is never trusted, so once the guess is off by enough that still corners look moving, no picture is calm and nothing brings it back (`../2026-10-31_kitti_own_speed/`). A calm fit can also be refused when our own motion is too sure of its speed (the lock-out at 12 to 14 s).

`way_back.py` adds, after `LOCK_OUT_PAIRS` (10) pairs in a row with no correction:
- if no fit is offered, fit the pair with a wide prior (nothing flagged by the guess, only the fit's own pruning) and use it if the picture is calm around that fit: at most 10 percent of the tested corners disagree with it (`CALM_FLAGGED_SHARE`);
- whether that fit or one offered, widen the speed uncertainty first, as fix B does (there only with a trusted floor), so the correction gets through.

Everything else is `src`'s `OwnMotion.after_test` line for line (diffed against it); `patch()` puts the class where `chained_own_motion` builds our own motion.

## Scripts

Run in the container from this folder with `PYTHONPATH=~/src`.

- `way_back_kitti.py <with|without> <out csv>`: our masks over the whole of KITTI drive 01, as `region_gate.py --test window --motion own` makes them, and our own motion per pair against the true motion. `kitti_without.csv` equals S3 after D-45 (12.64 percent hidden, all 1,097 pictures within 0.05 points); `kitti_with.csv` equals it in every row up to the first way back. `kitti_summary.py` (bench image): `kitti_summary.log`.
- `region_score_way_back.py --only <recording...> --motion own`: `src/region_score.py` with the way back, into `region_score_way_back/`.

## KITTI drive 01

| Our own motion, 5-picture test | Without | With the way back |
|---|---|---|
| Hidden per picture, whole drive | 12.64% | 8.92% |
| Pictures over a fifth hidden | 124 | 17 |
| 11.7 to 23.0 s / 23.1 to 34.4 s hidden | 28.1 / 26.7% | 11.0 / 6.5% |
| 34.5 s to the end, hidden per tenth | 4.0 to 12.7% | 3.8 to 12.7% |
| Error per pair: median, worst 5 percent | 4.6 cm, 25.1 cm | 3.9 cm, 9.7 cm |
| Corrections taken | 635 | 777 |

The way back was taken 8 times: at 12.34, 14.10, 20.53, 51.62, 56.29, 74.22 and 82.09 s a calm fit it had been refusing, at 54.63 s a fit of its own (the gap at 50 to 56 s where a 2 cm floor lost the motion).

## VIODE and EuRoC (`region_score_way_back/`, `viode_euroc_compare.log`)

Against the D-45 run of 2026-10-30, both branches on:

| Our 5-picture test, our own motion: without -> with | Car corners left in crowded pictures | Still world hidden | Pictures over a fifth |
|---|---|---|---|
| Parking lot mid | 22.4 -> 22.4% | 3.2 -> 3.2% | 52 -> 52 |
| City high | 32.4 -> 79.6% | 10.6 -> 14.0% | 242 -> 225 |
| EuRoC | | 3.4 -> 3.8% (worst picture 37.6 -> 85.9) | 59 -> 68 |

`way_back_pairs.py <without|both|offered> <recording> <out csv>` steps our own motion through one recording and logs its error per pair and each use of the way back; `pairs_summary.py`: `city_high_pairs.log`.

| City high, error per pair, median | Without | Both branches | Offered-fit branch only |
|---|---|---|---|
| 0 to 24.9 s | 0.18 to 3.43 cm | 0.18 to 2.94 | 0.18 to 2.94 |
| 24.9 to 33.1 s | 7.51 | 24.79 | 8.61 |
| 33.1 to 58.0 s | 0.46 to 5.34 | 0.44 to 5.62 | 30.04 to 46.17 |
| 58.0 to 66.3 s | 22.34 | 1.00 | 55.13 |

Both branches: 20 uses, 15 of them its own fit, 12 between 25.18 and 34.37 s, while a dump truck fills the view (F-24's moment, 31.02 to 31.12 s). Offered-fit branch only: 4 uses, the last at 32.02 s, after which it does not recover.

## Reading

- On KITTI the way back does what it should: the lock-out ends, the bridge's hiding falls from 27 to 28 percent to 6.5 to 11, and nothing else on the drive gets worse.
- On city high it latches onto the dump truck. With one vehicle filling the view, most corners do agree with one motion: the vehicle's. Nothing in the pictures tells it apart from the world, so "calm around its own fit" is not safe there. Taking only the refused calm fits is worse, not safer: by 32 s the guess already follows the truck, so the fit it releases is the truck's too.
- Parking lot mid is unchanged (no use of the way back changed its masks); EuRoC is slightly worse, not looked at.
- Not a fix as it is. It needs a guard that the pictures alone cannot give, from the IMU or from how the scene is laid out; none is tested here.

## Guarded with the IMU (Abdullah: "Guard the way back with the IMU")

`way_back_pairs.py both` on four recordings with the speed change each correction makes (`jump_m_s`); `jumps.py`: `jumps.log`. Ordinary corrections change the speed by 0.01 to 0.05 m/s at the median, 0.12 at most in 95 percent. The way back's uses:
- KITTI: the uses that helped changed it by 0.63 to 2.09 m/s; its own fit at 54.63 s by 3.24 and it hurt (error per pair 2.3 to 31.7 cm, repaired by the next use).
- City high: the first latch onto the truck, at 25.18 s, by 7.60 m/s; later uses mixed, harmful ones as small as 0.27 to 1.18.
- EuRoC: five uses, 0.10 to 0.27 m/s, all helped. Parking lot mid: none.

So no bound sorts every use, but 2.5 m/s (chosen from these numbers) would stop the two first big mistakes and keep every KITTI use that helped. `way_back.py`'s guard undoes a way back that would change the speed by more than that and counts it as refused. Runs: `way_back_kitti.py guard:2.5` (`kitti_guard2.5.csv`), `region_score_way_back.py guard:2.5` (`region_score_way_back_guard2.5/`), `way_back_pairs.py guard:2.5 viode_city_day_high` (`city_high_guard2.5.csv`); `guard_compare.log`, `city_high_guard_pairs.log`.

| Our 5-picture test, our own motion | Now | Way back | Guard 2.5 m/s |
|---|---|---|---|
| KITTI: hidden, over a fifth | 12.6%, 124 | 8.9%, 17 | 8.9%, 17 |
| Parking lot mid | 22.4% car corners left, 3.2% hidden, 52 | the same | the same |
| City high: car corners left | 32.4% | 79.6% | 34.9% |
| City high: still world hidden, over a fifth | 10.6%, 242 | 14.0%, 225 | 40.3%, 714 |
| EuRoC: hidden, over a fifth | 3.4%, 59 | 3.8%, 68 | 3.8%, 68 |

City high with the guard: uses at 26.13 s (own fit, 2.47 m/s) and 32.02 s (refused fit, 2.44) slip under the bound and pull it toward the truck; once off, the corrections that would bring it back need big changes and the guard refuses them (627 by the end). Its error per pair stays at 19 to 30 cm from 33 s, against 0.6 to 3.4 cm now.

**Reading:** a fixed bound on the speed change cannot guard it. A latch can come in steps under the bound, and the bound then blocks the large correction that recovery needs. Over one pair, the IMU cannot tell "my speed is 2 m/s off" from "a vehicle filling the view moves 2 m/s against me". Not a fix.

## Guarded by depth spread (Abdullah: "Go 1"), rule set before the run

A vehicle filling the view puts the corners that agree with one motion at about one distance; a road or a hall spreads them from near to far. Guard: the way back (either branch) is used only if the corners agreeing with its fit have their 80th percentile depth at least twice their 20th (`DEPTH_SPREAD` 2). A refused calm fit that fails goes to src's ordinary check unwidened; a fit of its own that fails is dropped. No speed bound.

Stop rule, set before the run: against the current method (D-45 runs of 2026-10-30, S3 after D-45 for KITTI), a recording is worse if car corners left in crowded pictures rise by more than 1 point, still world hidden by more than 0.5 points, or pictures over a fifth hidden by more than 10 percent. If any of the four recordings is worse, F-25 is recorded as open and we move on.

Runs: `way_back_kitti.py spread:2` (`kitti_spread2.csv`), `region_score_way_back.py spread:2` (`region_score_way_back_spread2/`); `spread_compare.log`.

| Our 5-picture test, our own motion | Now | Way back | Depth-spread guard | Stop rule |
|---|---|---|---|---|
| Parking lot mid: car corners left, still hidden, over a fifth | 22.4%, 3.2%, 52 | the same | the same | not worse |
| City high: car corners left | 32.4% | 79.6% | 78.5% | worse |
| City high: still world hidden, over a fifth | 10.6%, 242 | 14.0%, 225 | 23.7%, 374 | worse |
| EuRoC: still hidden, over a fifth | 3.4%, 59 | 3.8%, 68 | 3.8%, 68 | worse (over a fifth, +15 percent) |
| KITTI: hidden, over a fifth | 12.6%, 124 | 8.9%, 17 | 8.9%, 17 | not worse |

**Reading:** the latch onto city high's truck passes the depth test, so the corners agreeing with it do spread in depth; why was not looked at, by the stop rule. The rule is met: F-25 stays open. What this probe leaves: the way back fixes KITTI drive 01 (8.9 percent hidden, 17 pictures over a fifth) and no tested guard makes it safe on city high.
