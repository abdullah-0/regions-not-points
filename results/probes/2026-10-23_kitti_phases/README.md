# One picture after each step of our method, KITTI drive 01, 2026-10-23

Abdullah: "I need a picture after each phase." `phases.py` runs our method as it is in `src/` (with fix 1a, no share rule), our own camera motion from the start of the drive, and draws one full-size picture after each step at the asked moment. Changes nothing in `src/`.

Run in the container: `PYTHONPATH=~/src:~/results/probes/2026-10-23_kitti_s3 python3 phases.py <seconds>` (about 5 minutes to reach 50 s). Output in `<seconds>s/`: `0_camera_motion.jpg` to `8_grow_and_blur.jpg`, and `all_steps.jpg`.

| Step | Picture |
|---|---|
| 0 Camera motion | where each corner should land if it stood still (yellow), the road layer our own motion carries (green) |
| 1 Corners | found in the oldest of the 5 pictures |
| 2 Followed | through all 5 pictures |
| 3 Depth | pink: nearer than the 64 px search reaches, counted as no depth (fix 1a) |
| 4 Test | a line from where each corner is to where a still point would be; red moving, teal still, white no depth |
| 5 Pieces | the depth pieces, depth jumps in white |
| 6 Vote | the calls after the 7-neighbour vote |
| 7 Spread | orange from moving corners, purple the no-depth fill |
| 8 Grow and blur | the picture ORB-SLAM3 is given |

## 50 s (picture at 49.96 s)

Our own motion over the 5 pictures: 6.07 m and 0.36°; true: 10.37 m and 0.28°. The road layer it carries covers 0.00 percent of the picture, so nothing keeps the motion true here. The test calls 1,015 corners moving and 5 still; 62.4 percent of the picture is hidden. At this moment the first fault is step 0 (F-23); the later steps pass it on.
