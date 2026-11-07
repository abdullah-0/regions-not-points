# F5-T1-S6: our method on drive 0047, no SLAM, scored on the boxes, 2026-11-01

Abdullah: run our method on the drive without SLAM, look at the stage sheets at a few moments, then score it picture by picture. No change to our method or to `src/`'s scoring.

Answer key (D-48, Abdullah's choice): a moving vehicle is its labelled rectangle from `label_02/0020.txt`, drawn on the colour camera, moved into the grey left camera by the colour camera's offset at the box's depth (45.38 px m over z). Moving is D-47's rule, computed by the box probe's own code (`../2026-10-31_kitti_s6_boxes/boxes.py`): over 1 m/s in the world over the second around the picture. Scored at 1 m/s, with 0.5 and 2 m/s beside it. Still boxes are still world. DontCare rectangles and boxes seen in one picture only are left out of the still world and of the corner counts.

1. `key_check.py`: the key drawn on the grey picture at the five moments (`key_check/`). The rectangles land on the vehicles; at 22 s the left lane standing in the jam is still; at 82 s the car ahead waiting at the light with us is still.
2. `s6.py`: mirrors `src/region_score.py --motion own` with the box key. Our own camera motion over the whole drive, stage sheets at 3, 8, 22, 48 and 82 s in `pictures/` (key at 1 m/s). Output `pictures_<cut>_m_s.csv`, `summary.csv`, `worst.csv`, log `s6.log`.
3. `s6_true.py`: the same five moments with the true camera motion, sheets in `pictures_true_motion/`, rows in `moments_true_motion.csv`, log `s6_true.log`.

Run in the container from this folder: `PYTHONPATH=~/src python3 key_check.py`, `PYTHONPATH=~/src python3 s6.py .`, `PYTHONPATH=~/src python3 s6_true.py .`

The measures are VIODE's. Numbers here are not pixel-exact: each rectangle holds some background, so they compare methods on the same key, not with VIODE.

## Whole drive, our own motion (833 pictures, 497 s), key at 1 m/s

| Method | Still world hidden, average | Pictures over a fifth | Moving vehicles hidden, average | Corners left on moving vehicles, crowded pictures (418) |
|---|---|---|---|---|
| None | | | | 64.7 % |
| Dynam-SLAM's test | 4.8 % | 1 | 34.1 % | 51.8 % |
| Ours, 1 pair | 58.6 % | 587 | 69.8 % | 52.1 % |
| Ours, 5 pictures | 65.8 % | 657 | 78.1 % | 44.2 % |

At 0.5 and 2 m/s the still-world numbers barely move (ours with 5 pictures 66.1 and 65.9 percent); `summary.csv` has all three cuts.

Over time, 5 pictures, still world hidden per 4 s: 6 to 9 percent from 0 to 16 s (the crawl inside moving traffic), 20 percent at 16 to 20 s, then 56 to 94 percent to the end, from when the car speeds up to 20 to 53 km/h.

## The five moments, still world hidden (moving vehicles hidden), 5 pictures

| Moment | True motion | Our own motion |
|---|---|---|
| 3 s, crawling in the moving stream | 3.3 % (81.0) | 9.9 % (74.0) |
| 8 s, the same | 4.7 % (74.6) | 6.5 % (33.5) |
| 22 s, beside the standing left lane | 7.8 % (71.2) | 61.1 % (100) |
| 48 s, under a bridge, left lane moving | 5.3 % (64.5) | 88.2 % (78.1) |
| 82 s, stopped at the light | 3.4 % (100) | 78.5 % (100) |

## Reading (F-26 in `failures/failures.toml`)

- With the true motion our method does what it should on this drive: it hides 3 to 8 percent of the still world and two thirds or more of the moving vehicles at every moment.
- With our own motion it fails from about 20 s. At 48 s only 335 of 2,000 corners are followed through the 5 pictures (952 with the true motion), and the test calls the bridge, far trees and the gantry moving. The fault is our own motion, as on drive 01's bridge (F-25); how it goes wrong here was not measured.
- Dynam-SLAM's test with the same wrong motion hides little, since it hides only patches around its calls. Ours spreads calls over depth pieces (D-45), and on this drive one piece often covers most of the picture.
- At 22 s the standing left lane (0.4 to 0.7 m/s, still by the key) is called moving with our own motion (917 moving calls, 660 still). With the true motion parts of it are still called moving (the white van at the left edge), but the test gives 366 moving and 1,216 still, so the hiding stays in patches (7.8 percent).
