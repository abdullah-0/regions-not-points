# F5-T1-S3: our method as frozen on KITTI drive 01, 2026-10-23

No SLAM, no change to our method. Drive 01 has no labels, so every hidden pixel is counted as still world, moving cars included.

1. `strip.py`: the left picture every 5 s (`strip.jpg`), to choose the moments.
2. `s3.py`: mirrors `src/region_score.py --motion own` with a KITTI case: our own camera motion over the whole drive, stage sheets at 10, 20, 35, 50 and 100 s in `pictures/`. Output `pictures.csv`, `summary.csv`, `worst.csv`, log `s3.log` (594 s).
3. `s3_true.py`: the same five moments with the true camera motion, sheets in `pictures_true_motion/`, rows in `moments_true_motion.csv`.

One display fix in `src/region_sheet.py` was needed first: the close-up panel was 442 px high and KITTI's pictures are 376 px; the close-up now shrinks to fit (scale 27 on KITTI, 34 as before on VIODE and EuRoC).

## Whole drive, our own motion (1,097 pictures)

| Method | Hidden, average | Worst | Pictures over 20 % |
|---|---|---|---|
| Dynam-SLAM's test | 12.2 % | 23.1 % | 76 |
| Ours, 1 pair | 56.2 % | 91.3 % | 1,067 |
| Ours, 5 pictures | 62.3 % | 95.7 % | 1,078 |

## The five moments, hidden share of the picture

| Moment | Dynam-SLAM's test, true / own motion | Ours 5 pictures, true motion | Ours 5 pictures, own motion |
|---|---|---|---|
| 10 s, under a bridge, no traffic | 3.7 / 15.4 % | 25.9 % | 92.6 % |
| 20 s, a van and a silver car overtaking close | 6.7 / 7.2 % | 37.9 % | 54.3 % |
| 35 s, empty highway | 7.5 / 8.3 % | 38.0 % | 57.4 % |
| 50 s, a car ahead | 8.8 / 10.5 % | 51.5 % | 62.4 % |
| 100 s, a curve, no traffic | 6.8 / 20.0 % | 40.2 % | 69.5 % |

## Reading (F-21, F-22, F-23 in `failures/failures.toml`)

- The test finds real moving cars: at 20 s with the true motion it calls the van and the silver car moving.
- F-21, the largest: the depth pieces do not separate road, cars, trees and rails on KITTI. At 20 s one piece covers nearly the whole picture; at 35 s the road and the left rail are one piece. The road has few corners of its own, so each pixel of it takes the call of a far corner, and a few calls hide wide wedges of road.
- F-22: with the true motion, false calls sit on the near guardrails and a road marking at 35 s (141 of 805 tested corners). These are the nearest things and slide fastest; over 5 pictures the tracks are hundreds of pixels long on a repeating pattern. Not yet measured whether the follower lands on the wrong post.
- F-23: our own motion adds 10 to 67 points of hidden share over the true motion. Cause not measured. Candidates: it starts from rest while the car does 9.8 m/s, and outdoors there is no ceiling (F-16, F-18).
- The silver car at 20 s is nearer than the 64 px stereo search reaches on KITTI (about 6.1 m), so much of it has no depth and is only partly hidden.
