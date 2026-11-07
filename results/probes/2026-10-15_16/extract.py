# Runs inside the uav container, fed on stdin. Prints one JSON document to stdout.
import base64, json, sys
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, "/home/ubuntu/src")
from corners import corner_detector
from experiment import VIODE_SETTINGS, viode_recording
from motion_gate.camera_motion import TrueMotion, true_path
from motion_gate.gating import CHOSEN_HIDING
from motion_gate.labels import moving_labels
from motion_gate.point_test import GATE_CONFIDENCE, CUT_OFFS, point_motions
from motion_gate.stereo import LEFT_CAMERA, stereo_frame, stereo_rig

KEPT = Path("/home/ubuntu/results/point_gate_true_motion/2026-10-15_051238/runs/_recordings/viode_parking_lot_mid")
rec = viode_recording("parking_lot", "mid")
stamps = rec.image_timestamps_ns()
t0 = stamps[0]
rig = stereo_rig(VIODE_SETTINGS)
detector = corner_detector(VIODE_SETTINGS)
motion = TrueMotion(true_path(rec), rig.camera_in_body)
labels = moving_labels(rec)

def b64(ext, img, *params):
    ok, buf = cv2.imencode(ext, img, list(params))
    return base64.b64encode(buf.tobytes()).decode()

def dots(grey, mask):
    kp = detector.detect(grey)
    out = []
    for k in kp:
        x, y = int(round(k.pt[0])), int(round(k.pt[1]))
        x, y = min(x, 751), min(y, 479)
        out += [x, y, int(mask[y, x])]
    return out

def polygons(mask):
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    return [cv2.approxPolyDP(c, 1.0, True).reshape(-1).tolist() for c in cs if len(c) >= 3]

wanted = [43.0 + 0.2 * i for i in range(10)]
frames = []
for want in wanted:
    k = min(range(1, len(stamps)), key=lambda i: abs((stamps[i] - t0) / 1e9 - want))
    first_ns, second_ns = stamps[k - 1], stamps[k]
    first = stereo_frame(rig, rec, first_ns)
    second = stereo_frame(rig, rec, second_ns)
    m = point_motions(rig, detector, motion.pair_motion(first_ns, second_ns), first, second)
    flagged = m.flagged(GATE_CONFIDENCE)
    tested = m.tested
    mask = labels.mask(LEFT_CAMERA, second_ns)
    raw = cv2.imread(str(rec.image_file(LEFT_CAMERA, second_ns)))
    seg = cv2.imread(str(rec.label_file(LEFT_CAMERA, second_ns)))

    # Test marks at each tracked point's place in picture k.
    test = []
    for i, (x, y) in enumerate(m.second_px):
        xi, yi = min(int(round(x)), 751), min(int(round(y)), 479)
        state = 1 if flagged[i] else (0 if tested[i] else 2)
        score = float(m.mahalanobis_squared[i]) if tested[i] else -1
        depth = float(m.second_position_m[i, 2])
        test += [xi, yi, state, int(mask[yi, xi]), int(min(score, 99999) * 10) if score >= 0 else -1,
                 int(depth * 10) if np.isfinite(depth) else -1]

    # Their gate: a disc around each flagged point, filled as in the experiment.
    point_mask = np.zeros(mask.shape, bool)
    for x, y in np.rint(m.second_px[flagged]).astype(int):
        point_mask[min(y, 479), min(x, 751)] = True
    point_gated = CHOSEN_HIDING.hide(raw, point_mask)
    kept_file = KEPT / "mav0" / "cam0" / "data" / f"{second_ns}.png"
    kept = cv2.imread(str(kept_file))
    same_as_run = None if kept is None else int(np.abs(kept.astype(int) - point_gated.astype(int)).max())

    ceiling = CHOSEN_HIDING.hide(raw, mask)

    disp = second.disparity_px.astype(float)
    depth_img = np.zeros(disp.shape, np.uint8)
    good = disp > 0
    near = np.clip(disp / 40.0, 0, 1)  # 40 px of disparity is about 0.5 m away
    depth_img[good] = (40 + 215 * np.sqrt(near[good])).astype(np.uint8)

    grey = lambda p: cv2.cvtColor(p, cv2.COLOR_BGR2GRAY)
    frames.append({
        "t": round((second_ns - t0) / 1e9, 2),
        "stamp": str(second_ns),
        "same_as_run_max_px_diff": same_as_run,
        "img": {
            "raw": b64(".jpg", raw, cv2.IMWRITE_JPEG_QUALITY, 80),
            "seg": b64(".png", seg),
            "depth": b64(".jpg", depth_img, cv2.IMWRITE_JPEG_QUALITY, 80),
            "point": b64(".jpg", point_gated, cv2.IMWRITE_JPEG_QUALITY, 80),
            "ceiling": b64(".jpg", ceiling, cv2.IMWRITE_JPEG_QUALITY, 80),
        },
        "mask": polygons(mask),
        "mask_share": round(float(mask.mean()), 3),
        "corners_raw": dots(grey(raw), mask),
        "corners_point": dots(grey(point_gated), mask),
        "corners_ceiling": dots(grey(ceiling), mask),
        "test": test,
    })
    print(f"{want:.1f}s -> frame {k}, t={frames[-1]['t']}, flagged {int(flagged.sum())}/{int(tested.sum())} tested, "
          f"kept-file diff {same_as_run}", file=sys.stderr)

json.dump({"cut_off": CUT_OFFS[GATE_CONFIDENCE], "frames": frames}, sys.stdout)
