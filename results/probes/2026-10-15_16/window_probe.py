# Scratch probe, not part of the repo. Runs inside the uav container, fed on stdin.
import base64, json, sys
import cv2, numpy as np
sys.path.insert(0, "/home/ubuntu/src")
from corners import corner_detector
from experiment import VIODE_SETTINGS, viode_recording
from motion_gate.camera_motion import TrueMotion, true_path
from motion_gate.labels import moving_labels
from motion_gate.point_test import positions, PIXEL_SIGMA_PX, ROUND_TRIP_LIMIT_PX, TRACKING_WINDOW_PX, TRACKING_LEVELS
from motion_gate.stereo import LEFT_CAMERA, RIGHT_CAMERA, stereo_frame, stereo_rig, grey_picture

WINDOW = 5
CUT = {"3d": 11.34, "px": 9.21, "px2": 13.28}
rig = stereo_rig(VIODE_SETTINGS); det = corner_detector(VIODE_SETTINGS)
f, cx, cy, b = rig.focal_x_px, rig.centre_x_px, rig.centre_y_px, rig.baseline_m

def track(a, bimg, pts):
    w = (TRACKING_WINDOW_PX, TRACKING_WINDOW_PX)
    fwd, ok1, _ = cv2.calcOpticalFlowPyrLK(a, bimg, pts, None, winSize=w, maxLevel=TRACKING_LEVELS)
    back, ok2, _ = cv2.calcOpticalFlowPyrLK(bimg, a, fwd, None, winSize=w, maxLevel=TRACKING_LEVELS)
    h, wd = a.shape
    good = (ok1[:, 0] == 1) & (ok2[:, 0] == 1) & (np.linalg.norm(back - pts, axis=1) < ROUND_TRIP_LIMIT_PX)
    good &= (fwd[:, 0] >= 0) & (fwd[:, 1] >= 0) & (fwd[:, 0] <= wd - 1) & (fwd[:, 1] <= h - 1)
    return fwd, good

def chain(pictures, start_px):
    tracks = [start_px.astype(np.float32)]; alive = np.ones(len(start_px), bool)
    for a, bimg in zip(pictures[:-1], pictures[1:]):
        nxt, good = track(a, bimg, tracks[-1]); alive &= good; tracks.append(nxt)
    return np.stack(tracks), alive  # (steps+1, n, 2)

def project(P, shift_x=0.0):
    X = P[:, 0] - shift_x
    return np.column_stack([f * X / P[:, 2] + cx, f * P[:, 1] / P[:, 2] + cy])

def moved(T, P):
    return P @ T[:3, :3].T + T[:3, 3]

def pixel_score(T, P, cov, observed, steps, shift_x=0.0):
    pred = project(moved(T, P), shift_x)
    sz = np.sqrt(cov[:, 2, 2])
    farther = P * ((P[:, 2] + sz) / P[:, 2])[:, None]
    depth_px = np.linalg.norm(project(moved(T, farther), shift_x) - pred, axis=1)
    var = PIXEL_SIGMA_PX ** 2 * (steps + 1) + depth_px ** 2
    return np.sum((observed - pred) ** 2, axis=1) / var, pred

def score_3d(T, P1, C1, P2, C2):
    gap = P2 - moved(T, P1)
    R = T[:3, :3]
    cov = C2 + R @ C1 @ R.T
    return np.einsum("ni,ni->n", gap, np.linalg.solve(cov, gap[..., None])[..., 0])

def at(arr, px):
    c, r = np.rint(px).astype(int).T
    return arr[np.clip(r, 0, arr.shape[0] - 1), np.clip(c, 0, arr.shape[1] - 1)]

def probe(level, at_s, keep_sheet=False):
    rec = viode_recording("parking_lot", level); st = rec.image_timestamps_ns()
    motion = TrueMotion(true_path(rec), rig.camera_in_body)
    labels = moving_labels(rec) if level != "none" else None
    k = min(range(WINDOW, len(st)), key=lambda i: abs(st[i] - st[0] - at_s * 1e9))
    stamps = st[k - WINDOW + 1:k + 1]
    frames = [stereo_frame(rig, rec, s) for s in stamps]
    lefts = [fr.left for fr in frames]
    rights = [grey_picture(rec, RIGHT_CAMERA, s) for s in stamps]
    kps = det.detect(lefts[0]); start = cv2.KeyPoint_convert(kps)
    d0 = at(frames[0].disparity_px, start); ok_d = d0 > 0
    start = start[ok_d]; d0 = d0[ok_d]
    right_start = start.copy(); right_start[:, 0] -= d0
    lt, la = chain(lefts, start); rt, ra = chain(rights, right_start)
    alive = la & ra
    lt[:, ~alive] = lt[0, ~alive]
    rt[:, ~alive] = np.clip(rt[0, ~alive], 0, 751)
    # depths at the first, second-to-last, and last picture of the window
    P0, C0 = positions(rig, lt[0], frames[0].disparity_px)
    Pm, Cm = positions(rig, lt[-2], frames[-2].disparity_px)
    Pk, Ck = positions(rig, lt[-1], frames[-1].disparity_px)
    T_win = motion.first_to_second(stamps[0], stamps[-1]); T_one = motion.first_to_second(stamps[-2], stamps[-1])
    with_depth = alive & np.isfinite(P0[:, 2]) & np.isfinite(Pm[:, 2]) & np.isfinite(Pk[:, 2])
    s = {}
    s["3d_1"] = score_3d(T_one, Pm, Cm, Pk, Ck)
    s["3d_5"] = score_3d(T_win, P0, C0, Pk, Ck)
    s["px_1"], _ = pixel_score(T_one, Pm, Cm, lt[-1], 1)
    s["px_5"], pred_l = pixel_score(T_win, P0, C0, lt[-1], WINDOW - 1)
    sr, pred_r = pixel_score(T_win, P0, C0, rt[-1], WINDOW - 1, shift_x=b)
    s["px2_5"] = s["px_5"] + sr
    calls = {name: (v > CUT[name.split("_")[0]]) for name, v in s.items()}
    if labels is not None:
        car = at(labels.mask(LEFT_CAMERA, stamps[0]), lt[0]) & at(labels.mask(LEFT_CAMERA, stamps[-1]), lt[-1])
        still = ~at(labels.mask(LEFT_CAMERA, stamps[0]), lt[0]) & ~at(labels.mask(LEFT_CAMERA, stamps[-1]), lt[-1])
    else:
        car = np.zeros(len(lt[0]), bool); still = np.ones(len(lt[0]), bool)
    depth = P0[:, 2]
    rows = []
    for group, sel in (("car", car), ("still", still)):
        for band, (lo, hi) in (("<1.5m", (0, 1.5)), ("1.5-3m", (1.5, 3)), (">3m", (3, 1e9))):
            m = with_depth & sel & (depth >= lo) & (depth < hi)
            rows.append({"level": level, "t": round((stamps[-1] - st[0]) / 1e9, 2), "group": group, "band": band, "n": int(m.sum()),
                         **{name: int((c & m).sum()) for name, c in calls.items()}})
    sheet = None
    if keep_sheet:
        sheet = make_sheet(rec, stamps, lt, rt, with_depth, calls, car, pred_l, depth, P0, T_win, motion)
    return rows, sheet, {"tracked": int(alive.sum()), "started": len(start), "with_depth": int(with_depth.sum())}

RED, TEAL, YEL, WHITE, BG = (70, 70, 255), (194, 224, 47), (0, 220, 255), (255, 255, 255), (22, 18, 14)
def cap(img, title, detail):
    strip = np.full((56, img.shape[1], 3), BG, np.uint8)
    cv2.putText(strip, title, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (235, 235, 235), 2, cv2.LINE_AA)
    cv2.putText(strip, detail, (12, 47), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (175, 175, 175), 1, cv2.LINE_AA)
    return np.vstack([strip, img])

def make_sheet(rec, stamps, lt, rt, ok, calls, car, pred_l, depth, P0, T_win, motion):
    lpic = cv2.imread(str(rec.image_file(LEFT_CAMERA, stamps[-1]))); rpic = cv2.imread(str(rec.image_file(RIGHT_CAMERA, stamps[-1])))
    def calls_panel(pic, name):
        p = pic.copy()
        for i in np.flatnonzero(ok):
            x, y = np.rint(lt[-1][i]).astype(int)
            if calls[name][i]: cv2.circle(p, (x, y), 4, RED, 2, cv2.LINE_AA)
            else: cv2.circle(p, (x, y), 2, TEAL, -1, cv2.LINE_AA)
        n = int((calls[name] & ok & car).sum()); nc = int((ok & car).sum())
        fa = int((calls[name] & ok & ~car).sum())
        return p, f"{n} of {nc} car corners called moving (red); {fa} other corners called moving"
    tracks = lpic.copy()
    for i in np.flatnonzero(ok):
        pts = np.rint(lt[:, i]).astype(int)
        cv2.polylines(tracks, [pts.reshape(-1, 1, 2)], False, YEL, 1, cv2.LINE_AA)
    rtracks = rpic.copy()
    for i in np.flatnonzero(ok):
        pts = np.rint(rt[:, i]).astype(int)
        cv2.polylines(rtracks, [pts.reshape(-1, 1, 2)], False, YEL, 1, cv2.LINE_AA)
    # close-up of one seat corner: car, 2-3 m, called still by the 1-pair 3D test, moving by the pixel test
    pick = np.flatnonzero(ok & car & (depth > 2) & (depth < 3.2) & ~calls["3d_1"] & calls["px_5"])
    close = np.full_like(lpic, BG)
    detail = "no seat corner found"
    if len(pick):
        i = pick[np.argmax(np.abs(lt[-1][pick, 0] - rig.centre_x_px))]
        steps_pred = [project(moved(motion.first_to_second(stamps[0], s), P0[i:i + 1]))[0] for s in stamps]
        x0, y0 = lt[-1][i]; S = 6; R = 50
        crop = cv2.getRectSubPix(lpic, (2 * R, 2 * R), (float(x0), float(y0)))
        big = cv2.resize(crop, None, fx=S * 0.8, fy=S * 0.8, interpolation=cv2.INTER_CUBIC)
        oy, ox = (close.shape[0] - big.shape[0]) // 2, 20
        close[oy:oy + big.shape[0], ox:ox + big.shape[1]] = big
        def to_close(p): return (int(ox + (p[0] - x0 + R) * S * 0.8), int(oy + (p[1] - y0 + R) * S * 0.8))
        for j in range(len(stamps)):
            cv2.circle(close, to_close(lt[j][i]), 6, YEL, -1, cv2.LINE_AA)
            cv2.drawMarker(close, to_close(steps_pred[j]), WHITE, cv2.MARKER_CROSS, 18, 2)
        for j in range(len(stamps) - 1):
            cv2.line(close, to_close(lt[j][i]), to_close(lt[j + 1][i]), YEL, 2, cv2.LINE_AA)
            cv2.line(close, to_close(steps_pred[j]), to_close(steps_pred[j + 1]), WHITE, 1, cv2.LINE_AA)
        drift = np.linalg.norm(lt[-1][i] - steps_pred[-1])
        tx = ox + big.shape[1] + 20
        for r, (t, c) in enumerate([("one seat corner,", (235, 235, 235)), (f"{depth[i]:.1f} m away", (235, 235, 235)), ("yellow: where it is", YEL), ("in each picture", YEL),
                                    ("white: where a still", WHITE), ("point would be", WHITE), ("gap after 5 pictures:", (235, 235, 235)), (f"{drift:.1f} px", (235, 235, 235))]):
            cv2.putText(close, t, (tx, 80 + 34 * r), cv2.FONT_HERSHEY_SIMPLEX, 0.52, c, 1, cv2.LINE_AA)
        detail = "a corner the 1-pair test calls still"
    p1, d1 = calls_panel(lpic, "3d_1"); p2, d2 = calls_panel(lpic, "px_5"); p3, d3 = calls_panel(lpic, "px2_5")
    panels = [cap(tracks, "1  Left camera: corners followed over 5 pictures", "0.2 s, the drone moves about 36 cm"),
              cap(rtracks, "2  Right camera: the same corners, followed on their own", "a second, separate single-camera feed"),
              cap(close, "3  One seat corner up close", detail),
              cap(p1, "4  Today's test: 3D, 1 pair (0.05 s)", d1),
              cap(p2, "5  Pixel test, left camera, 5 pictures", d2),
              cap(p3, "6  Pixel test, both cameras, 5 pictures", d3)]
    return np.vstack([np.hstack(panels[:3]), np.hstack(panels[3:])])

_scores = {}
def calls_score(i): return _scores.get(i, "")

all_rows, info = [], []
times = [8.0] + [43.0 + 0.2 * i for i in range(10)]
sheet_b64 = None
for level in ("mid", "none"):
    for t in times:
        keep = level == "mid" and abs(t - 44.0) < 1e-6
        rows, sheet, inf = probe(level, t, keep)
        all_rows += rows; info.append({"level": level, "t": t, **inf})
        if sheet is not None:
            sheet_b64 = base64.b64encode(cv2.imencode(".jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()).decode()
json.dump({"rows": all_rows, "info": info, "sheet": sheet_b64}, sys.stdout)
