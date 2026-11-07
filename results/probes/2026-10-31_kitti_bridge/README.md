# F-25: which calls make our masks cover the road on drive 01's bridge, 2026-10-31

Abdullah: "Probe the bridge. Single pictures at 21 to 28 s, true motion, no SLAM. Find which calls cover the road: the rails, the spread to neighbouring pixels (F-21's rule), or the oncoming car." No change to `src/`.

`bridge.py` runs the 5-picture test with the true camera motion on every picture from 21 to 29 s (77 pictures) and repeats `src`'s region decision with bookkeeping, asserted equal to it in every picture. Each hidden pixel is sorted by the step that hid it: a piece mostly called moving (each pixel takes its nearest corner's call, no reach limit), a mixed piece (a call reaches 20 px, D-45), the fill where stereo gives no depth (20 px), or the 15 px growth; it keeps the corner whose call hid it. Pixels and corners are sorted by height above the road, a plane fitted to the stereo points (camera 1.52 to 1.67 m above it; KITTI gives 1.65): road within 0.25 m, raised 0.25 to 2 m (rails, barrier, cars), high, and below the road (the land beside the bridge). Output: `bridge_21_29.csv`, `bridge.log`, `sheets/bridge_<seconds>s.jpg` (calls, height, hidden by step, the masked picture).

`compare.py` sets each second beside the masks S5 used (our own motion, S3 after D-45, `../2026-10-30_f21_after_port/s3_share/pictures.csv`): `compare.log`. `own_motion.py` reads our own motion per second from the D-44 port check's pair table (`../2026-10-30_kitti_f23/port_reach50/pairs_to_120s.csv`, the motion S5 used; D-45 changed only the region rule): `own_motion.log`; `speed_trust.py` sets its speed error beside the uncertainty it claims, from the same table: `speed_trust.log`. `sheets/true_vs_own_023.9s.jpg` shows both masks at 23.9 s.

Run in the container from this folder: `PYTHONPATH=~/src python3 bridge.py 21 29 21.5 23.9 26 28`; the other three with any Python 3, paths as arguments.

## Results

| Bridge, 21 to 28 s, 77 pictures | Hidden per picture | Pictures over a fifth hidden |
|---|---|---|
| True motion | 13.1 percent | 3 |
| Our own motion (the masks S5 used) | 37.9 percent | 70 |

With the true motion, per second:

| Second | Hidden, true / own | Road hidden (true) | by most-moving piece | by 20 px reach | by no-depth fill | by growth |
|---|---|---|---|---|---|---|
| 21 | 11.8 / 32.7 | 11.0 | 0.3 | 4.2 | 0.1 | 6.4 |
| 22 | 18.8 / 35.8 | 23.2 | 0.7 | 9.2 | 0.3 | 13.0 |
| 23 | 15.9 / 38.9 | 19.6 | 1.9 | 7.0 | 0.3 | 10.3 |
| 24 | 12.6 / 44.3 | 17.6 | 0.8 | 7.4 | 0.2 | 9.2 |
| 25 | 10.6 / 31.2 | 9.6 | 0.4 | 2.8 | 0.1 | 6.3 |
| 26 | 14.6 / 42.3 | 15.4 | 0.5 | 5.1 | 0.2 | 9.5 |
| 27 | 10.2 / 41.6 | 12.4 | 0.0 | 4.0 | 0.2 | 8.1 |
| 28 | 10.6 / 35.4 | 10.7 | 0.0 | 3.2 | 0.2 | 7.2 |

Calls per picture with the true motion: 626 corners tested, 105 called moving (53 raised, 27 at road height, 20 high), 91 moving after the vote.

Our own motion over the same stretch (`own_motion.log`): about 1.5 m/s fast (27.5 against 26.0 m/s on the bridge). Its error per picture pair grows from 9 cm at 10 s to 18 to 26 cm on the bridge and 33 cm at 33 s. The test calls 15 to 18 percent of tested corners moving per pair at 22 to 24 s, against 1 to 2 percent at 12 to 13 s. No picture from 22 to 30 s is calm and the floor is not trusted, so nothing refreshes it; three refreshes at 21 s cut the error by a quarter and leave the speed high; one at 33 s brings it to 6 cm.

## Reading

- **The heavy cover is our own motion, not the rails or the spread rules.** On the same pictures with the same rule, the true motion hides 13 percent and our own motion 38. With the true motion the road ahead stays in view (`sheets/true_vs_own_023.9s.jpg`).
- With the true motion, what does cover the road (10 to 23 percent of it) comes from calls on the guardrails: rail posts and their feet at road height (`bridge_23.95s.jpg`, `bridge_27.99s.jpg`), a few lane dashes, a sign. The 20 px reach makes each call a disc and the 15 px growth adds a ring, which spills from the rails onto the road edges. The most-moving-piece rule adds at most 1.9 percent of the road, the no-depth fill under 0.3.
- The oncoming car hardly counts: at 21.5 s it carries no tested corner (it passes too fast for its corners to be followed through 5 pictures, as does a car at the right edge), at 23.9 s a few moving calls, at 26 and 28 s there is no car. Not counted by number: the height sort cannot tell a car from a rail.
- **Why our own motion goes wrong: it is too sure of its speed.** It refreshes from a floor fit (not trusted here) or from a calm picture, one where at most 10 percent of the tested corners are called moving (`CALM_FLAGGED_SHARE`), and only if the fit's shift agrees with its own guess within the 99 percent cut-off, judged by how sure it is of its speed (`refresh_speed`). From 8 to 20 s its speed is 0.7 to 1.9 m/s fast while it claims to be within 0.1 to 0.6 m/s (`speed_sigma_m_s`), three to seven times its own uncertainty. So at 12 to 14 s, with 8 to 10 calm pictures a second, it refuses every fit they offer (17 to 34 refusals in a row); from 15 s the error makes the near still corners look moving and no picture is calm. A floor fit at 21.25 s gets through, cuts the error by a quarter and leaves the speed 1.3 m/s fast. On the bridge the near rails and road on both sides are the corners such an error moves most. It is already 0.6 to 0.9 m/s fast at 5 to 7 s while claiming 0.05 (`speed_trust.log`); where that starts is not measured.
- Not explained: after 28 s the error keeps growing (to 33 cm) while the hidden share falls to 11 to 13 percent, so the error alone does not set the share; how much near structure the scene holds may (not measured).
