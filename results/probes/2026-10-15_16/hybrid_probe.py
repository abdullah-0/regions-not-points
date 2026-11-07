# Scratch probe, not part of the repo. Runs inside the uav container, fed on stdin.
import base64, json, sys
import cv2, numpy as np
sys.path.insert(0, "/home/ubuntu/src")
from corners import corner_detector
from experiment import VIODE_SETTINGS, viode_recording
from motion_gate.camera_motion import TrueMotion, true_path
from motion_gate.gating import CHOSEN_HIDING
from motion_gate.labels import moving_labels
from motion_gate.point_test import GATE_CONFIDENCE, point_motions
from motion_gate.stereo import LEFT_CAMERA, stereo_frame, stereo_rig

rec = viode_recording("parking_lot", "mid"); st = rec.image_timestamps_ns(); t0 = st[0]
rig = stereo_rig(VIODE_SETTINGS); det = corner_detector(VIODE_SETTINGS)
motion = TrueMotion(true_path(rec), rig.camera_in_body); labels = moving_labels(rec)
JUMP_PX, JUMP_SHARE, MIN_FLAGGED, MOVING_SHARE = 1.0, 0.10, 3, 0.5
NEIGHBOUR_PX, CELL_PX, NO_DEPTH_PX = 25, 40, 20
from scipy.spatial import cKDTree

def pieces(disp):
    valid = disp > 0
    edge = ~valid
    for axis in (0, 1):
        a = disp; b = np.roll(disp, -1, axis=axis)
        jump = np.abs(a - b) > np.maximum(JUMP_PX, JUMP_SHARE * np.maximum(a, b))
        edge |= jump
    n, lab = cv2.connectedComponents((~edge).astype(np.uint8), connectivity=4)
    return n, lab

def at(arr, px):
    c, r = np.rint(px).astype(int).T
    return arr[np.clip(r, 0, 479), np.clip(c, 0, 751)]

out = []
frames = [int(np.argmin([abs((s - t0) / 1e9 - 8.0) for s in st]))] + list(range(860, 897, 4))
for k in frames:
    a, b = st[k - 1], st[k]
    fa, fb = stereo_frame(rig, rec, a), stereo_frame(rig, rec, b)
    m = point_motions(rig, det, motion.pair_motion(a, b), fa, fb)
    flagged, tested = m.flagged(GATE_CONFIDENCE), m.tested
    n, lab = pieces(fb.disparity_px)
    pid = at(lab, m.second_px)
    # Neighbour vote among tested corners in the same depth piece.
    idx = np.flatnonzero(tested & (pid > 0))
    xy, call, piece = m.second_px[idx], flagged[idx], pid[idx]
    tree = cKDTree(xy)
    cleaned = np.zeros(len(idx), bool)
    for i, near in enumerate(tree.query_ball_point(xy, NEIGHBOUR_PX)):
        near = [j for j in near if piece[j] == piece[i]]
        cleaned[i] = np.mean(call[near]) >= MOVING_SHARE
    # Each pixel takes the cleaned call of its nearest tested corner in the same piece.
    region = np.zeros(lab.shape, bool)
    for p in np.unique(piece):
        sel = piece == p
        if not cleaned[sel].any(): continue
        if cleaned[sel].sum() >= MIN_FLAGGED and cleaned[sel].mean() >= MOVING_SHARE:
            region |= lab == p
            continue
        rows, cols = np.nonzero(lab == p)
        d, j = cKDTree(xy[sel]).query(np.column_stack([cols, rows]), distance_upper_bound=CELL_PX)
        hit = np.isfinite(d)
        mark = np.zeros(len(rows), bool); mark[hit] = cleaned[sel][j[hit]]
        region[rows[mark], cols[mark]] = True
    # Pixels with no depth: hidden when a corner called moving is near.
    if cleaned.any():
        nd_r, nd_c = np.nonzero(lab == 0)
        d, _ = cKDTree(xy[cleaned]).query(np.column_stack([nd_c, nd_r]), distance_upper_bound=NO_DEPTH_PX)
        region[nd_r[np.isfinite(d)], nd_c[np.isfinite(d)]] = True
    moving_pieces = [int(p) for p in np.unique(piece[cleaned])]
    mask = labels.mask(LEFT_CAMERA, b)
    band = CHOSEN_HIDING.hidden_area(mask) & ~mask
    hidden = CHOSEN_HIDING.hidden_area(region)
    raw = cv2.imread(str(rec.image_file(LEFT_CAMERA, b)))
    gated = CHOSEN_HIDING.hide(raw, region)
    pts = np.zeros(mask.shape, bool)
    for x, y in np.rint(m.second_px[flagged]).astype(int): pts[min(y, 479), min(x, 751)] = True
    point_gated = CHOSEN_HIDING.hide(raw, pts)
    def car_corners(pic):
        kp = det.detect(cv2.cvtColor(pic, cv2.COLOR_BGR2GRAY))
        if not kp: return 0, 0
        return int(at(mask, cv2.KeyPoint_convert(kp)).sum()), len(kp)
    still = ~mask & ~band
    row = dict(t=round((b - t0) / 1e9, 2), pieces=int(n - 1), moving_pieces=len(moving_pieces),
               car_px_hidden=round(float((hidden & mask).sum() / max(1, mask.sum())), 3),
               still_px_hidden=round(float((hidden & still).sum() / max(1, still.sum())), 3),
               corners_raw=car_corners(raw), corners_point=car_corners(point_gated), corners_region=car_corners(gated))
    print(row, file=sys.stderr)
    if k in (frames[0], 880):
        vis = raw.copy()
        colours = np.random.default_rng(1).integers(40, 255, (n, 3)).astype(np.uint8); colours[0] = 0
        piece_img = colours[lab]
        tint = vis.copy(); tint[region] = (0.45 * tint[region] + 0.55 * np.array([40, 140, 255])).astype(np.uint8)
        cv2.drawContours(tint, cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], -1, (255, 255, 255), 2)
        grid = np.vstack([np.hstack([raw, piece_img]), np.hstack([tint, gated])])
        out.append({"t": row["t"], "jpg": base64.b64encode(cv2.imencode(".jpg", cv2.resize(grid, (1128, 720)))[1].tobytes()).decode()})
json.dump(out, sys.stdout)
