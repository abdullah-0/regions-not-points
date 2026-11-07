# F6-T5: the paper's figures, 2026-11-02

`figures.py` draws the three figures of `paper/main.tex` from real frames with the method's own code (no change to `src/`). Output in `out/`, copied to `paper/figures/`.

Run in the container from this folder: `PYTHONPATH=~/src python3 figures.py out` (about 2 minutes, most of it our own motion stepping through KITTI drive 0047 up to 48 s).

1. `fig1_refill.jpg`: VIODE parking lot mid at 44.0 s, true motion. The picture ORB-SLAM3 is given and the ORB corners found in it; orange on the moving car, green elsewhere. Corners on the car: no mask 836 of 1,199; Dynam-SLAM's test 668 of 1,002; ours (5 pictures) 21 of 99.
2. `fig2_pipeline.jpg`: the same picture through each stage: picture, disparity, depth pieces, the test's calls (804 corners tested, 609 called moving), the calls after the vote (614), the mask.
3. `fig3_kitti.jpg`: KITTI drive 0047 at 48 s. Our mask from our own motion hides 86.8 percent of the picture; from the true motion, 17.5 percent.
