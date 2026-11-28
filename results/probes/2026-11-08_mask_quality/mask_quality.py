# Mask quality per recording (D-62), from region_score.py --motion own of 2026-11-08 (frozen code), every left image.
# Pixel counts pooled over the recording: recall = moving pixels hidden / moving pixels; still hidden = still pixels
# hidden / still pixels; precision = moving pixels hidden / all pixels hidden. The scorer's still pixels exclude the
# moving pixels grown by the hiding margin, so precision here is approximate (still pixels taken as all others).
import csv
import sys
from pathlib import Path

WIDTH, HEIGHT = 752, 480
pictures = Path(sys.argv[1])
masks = {"their_gate": "Dynam-SLAM's test", "ours": "ours, one pair", "ours_window": "ours, five images"}
totals = {}
with open(pictures, newline="") as rows:
    for row in csv.DictReader(rows):
        recording = row["recording"]
        if recording.startswith("euroc"):
            size = 752 * 480
        else:
            size = WIDTH * HEIGHT
        moving = float(row["car_pixels_percent"] or 0) / 100 * size
        still = size - moving
        for mask in masks:
            moving_hidden = float(row[f"{mask}_car_hidden_percent"] or 0) / 100 * moving
            still_hidden = float(row[f"{mask}_still_hidden_percent"] or 0) / 100 * still
            t = totals.setdefault((recording, mask), [0.0, 0.0, 0.0, 0.0])
            t[0] += moving; t[1] += moving_hidden; t[2] += still; t[3] += still_hidden
out = []
print(f"{'recording':24s} {'mask':18s} {'recall':>7s} {'missed':>7s} {'still hid':>9s} {'precision':>9s}")
for (recording, mask), (moving, moving_hidden, still, still_hidden) in totals.items():
    recall = moving_hidden / moving * 100 if moving else None
    precision = moving_hidden / (moving_hidden + still_hidden) * 100 if moving_hidden + still_hidden else None
    fmt = lambda v: "" if v is None else f"{v:.1f}"
    print(f"{recording:24s} {masks[mask]:18s} {fmt(recall):>7s} {fmt(None if recall is None else 100 - recall):>7s} {still_hidden / still * 100:9.1f} {fmt(precision):>9s}")
    out.append({"recording": recording, "mask": masks[mask], "moving_hidden_percent": fmt(recall),
                "moving_missed_percent": fmt(None if recall is None else 100 - recall),
                "still_hidden_percent": f"{still_hidden / still * 100:.1f}", "precision_percent": fmt(precision)})
with open(Path(__file__).parent / "mask_quality.csv", "w", newline="") as table:
    writer = csv.DictWriter(table, fieldnames=list(out[0]))
    writer.writeheader()
    writer.writerows(out)
