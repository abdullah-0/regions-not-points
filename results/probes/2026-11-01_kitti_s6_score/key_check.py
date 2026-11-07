"""D-48's answer key on the grey left picture at s6.py's moments: moving rectangles at 1 m/s (orange), left out (grey).

Run in the container from this folder: PYTHONPATH=~/src python3 key_check.py
"""

from pathlib import Path

import cv2
import numpy as np

from motion_gate.stereo import LEFT_CAMERA
from region_score import nearest_index
from s6 import CASE, MOMENTS_S, MOVING_CUTS_M_S, SHEET_CUT_M_S, BoxKey

MOVING_COLOUR, LEFT_OUT_COLOUR = (0, 140, 255), (160, 160, 160)

if __name__ == "__main__":
    out_folder = Path("key_check")
    out_folder.mkdir(exist_ok=True)
    stamps = CASE.recording.image_timestamps_ns()
    first = cv2.imread(str(CASE.recording.image_file(LEFT_CAMERA, stamps[0])), cv2.IMREAD_GRAYSCALE)
    key = BoxKey(first.shape)
    print(f"colour camera offset {key.colour_offset_px_m:.2f} px m")
    for at_s in MOMENTS_S:
        frame = nearest_index(stamps, at_s)
        picture = cv2.cvtColor(cv2.imread(str(CASE.recording.image_file(LEFT_CAMERA, stamps[frame])), cv2.IMREAD_GRAYSCALE), cv2.COLOR_GRAY2BGR)
        shares = []
        for cut in MOVING_CUTS_M_S:
            moving, left_out = key.masks(frame, cut)
            shares.append(f"{cut:g} m/s: {moving.mean() * 100:.1f}%")
            if cut == SHEET_CUT_M_S:
                for mask, colour in ((left_out, LEFT_OUT_COLOUR), (moving, MOVING_COLOUR)):
                    outline, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    cv2.drawContours(picture, outline, -1, colour, 2, cv2.LINE_AA)
                left_out_share = left_out.mean() * 100
        caption = f"picture {frame}, {at_s:g} s. Moving at 1 m/s (orange), left out (grey). Moving share " + ", ".join(shares)
        band = np.full((34, picture.shape[1], 3), 255, np.uint8)
        cv2.putText(band, caption, (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.imwrite(str(out_folder / f"key_{frame:03d}.jpg"), np.vstack([band, picture]), [cv2.IMWRITE_JPEG_QUALITY, 90])
        print(f"{at_s:5.1f} s, picture {frame}: moving {', '.join(shares)}; left out {left_out_share:.1f}%")
