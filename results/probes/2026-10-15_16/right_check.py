# Scratch check of stage 6: the area in the right picture. Uses the repo functions only.
import base64, json, sys
import cv2, numpy as np
sys.path.insert(0, "/home/ubuntu/src")
from corners import corner_detector
from experiment import VIODE_SETTINGS, viode_recording
from motion_gate.camera_motion import TrueMotion, true_path
from motion_gate.gating import CHOSEN_HIDING, area_in_right
from motion_gate.labels import moving_labels
from motion_gate.point_test import point_motions
from motion_gate.stereo import LEFT_CAMERA, RIGHT_CAMERA, stereo_frame, stereo_rig
from ours.regions import moving_area
rec = viode_recording("parking_lot", "mid"); st = rec.image_timestamps_ns()
rig = stereo_rig(VIODE_SETTINGS); det = corner_detector(VIODE_SETTINGS)
motion = TrueMotion(true_path(rec), rig.camera_in_body); labels = moving_labels(rec)
out = []
for t in (8.0, 43.99, 49.24):
    k = min(range(1, len(st)), key=lambda i: abs(st[i] - st[0] - t * 1e9))
    a, b = stereo_frame(rig, rec, st[k - 1]), stereo_frame(rig, rec, st[k])
    area = moving_area(b, point_motions(rig, det, motion.pair_motion(a.stamp_ns, b.stamp_ns), a, b))
    right = area_in_right(area, b.disparity_px)
    left_pic = cv2.imread(str(rec.image_file(LEFT_CAMERA, st[k]))); right_pic = cv2.imread(str(rec.image_file(RIGHT_CAMERA, st[k])))
    car_r = labels.mask(RIGHT_CAMERA, st[k]); car_l = labels.mask(LEFT_CAMERA, st[k])
    grown_l, grown_r = CHOSEN_HIDING.hidden_area(area), CHOSEN_HIDING.hidden_area(right)
    def cover(grown, car): return (grown & car).sum() / max(1, car.sum()) * 100
    print(f"{t}s: car pixels hidden, left {cover(grown_l, car_l):.1f}%, right {cover(grown_r, car_r):.1f}% | area left {grown_l.mean()*100:.1f}%, right {grown_r.mean()*100:.1f}% of the picture", file=sys.stderr)
    panels = []
    for pic, grown, car in ((left_pic, grown_l, car_l), (right_pic, grown_r, car_r)):
        shown = pic.copy(); shown[grown] = (0.45 * shown[grown] + 0.55 * np.array([42, 138, 255])).astype(np.uint8)
        cv2.drawContours(shown, cv2.findContours(car.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], -1, (255, 255, 255), 2)
        panels += [shown, CHOSEN_HIDING.hide(pic, area if pic is left_pic else right)]
    grid = np.vstack([np.hstack(panels[:2]), np.hstack(panels[2:])])
    out.append(base64.b64encode(cv2.imencode(".jpg", cv2.resize(grid, None, fx=0.6, fy=0.6), [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()).decode())
json.dump(out, sys.stdout)
