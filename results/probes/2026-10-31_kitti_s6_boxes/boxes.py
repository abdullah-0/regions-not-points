"""S6, drive 2011_10_03_drive_0047 (KITTI tracking 0020): the tracking release's 3D boxes on the raw pictures.

With no frame numbers: checks the GPS records against the tracking release and prints each second's own speed and box
counts. With frame numbers: draws every box on the left picture, orange if it is moving in that picture, blue if still,
grey if seen in one picture only. Moving (D-47): faster than MOVING_M_S in the world over the second around the picture.
"""
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from kitti import calibration, imu_in_camera, stamps_ns

DAY = Path.home() / "datasets/kitti/raw/2011_10_03"
SYNC = DAY / "2011_10_03_drive_0047_sync"
TRACKING = Path.home() / "datasets/kitti/tracking/training"
SEQUENCE = "0020"
MOVING_M_S = 1.0
WINDOW = 5
BORDER_M_S = (0.6, 1.5)
EARTH_RADIUS_M = 6378137.0
EDGES = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
MOVING_COLOUR, STILL_COLOUR, UNMEASURED_COLOUR = (0, 140, 255), (255, 160, 0), (160, 160, 160)


def raw_oxts():
    return np.array([np.loadtxt(SYNC / "oxts/data" / f"{n:010d}.txt") for n in range(len(list((SYNC / "oxts/data").iterdir())))])


def imu_poses(oxts):
    scale = np.cos(np.radians(oxts[0, 0]))
    poses = []
    for lat, lon, alt, roll, pitch, yaw in oxts[:, :6]:
        cx, sx, cy, sy, cz, sz = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw)
        pose = np.eye(4)
        pose[:3, :3] = (
            np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
            @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
            @ np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
        )
        pose[:3, 3] = [
            scale * np.radians(lon) * EARTH_RADIUS_M,
            scale * EARTH_RADIUS_M * np.log(np.tan(np.radians(90 + lat) / 2)),
            alt,
        ]
        poses.append(pose)
    return poses


def boxes():
    rows = defaultdict(list)
    for line in (TRACKING / "label_02" / f"{SEQUENCE}.txt").read_text().splitlines():
        p = line.split()
        if p[2] != "DontCare":
            rows[int(p[0])].append((int(p[1]), p[2], *map(float, p[10:17])))
    return rows


def corners(h, w, l, x, y, z, turn):
    box = np.array([[l, l, -l, -l, l, l, -l, -l], [0, 0, 0, 0, -2 * h, -2 * h, -2 * h, -2 * h], [w, -w, -w, w, w, -w, -w, w]]) / 2
    c, s = np.cos(turn), np.sin(turn)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]) @ box + np.array([[x], [y], [z]])


def box_speeds(frames, poses, seconds):
    camera_to_imu = np.linalg.inv(imu_in_camera(DAY))
    where = defaultdict(dict)
    for frame, rows in frames.items():
        for track, _, h, _, _, x, y, z, _ in rows:
            where[track][frame] = (poses[frame] @ camera_to_imu @ [x, y - h / 2, z, 1.0])[:3]
    speeds = {}
    for track, seen in where.items():
        for frame in seen:
            near = [f for f in seen if abs(f - frame) <= WINDOW]
            first, last = min(near), max(near)
            if last > first:
                speeds[track, frame] = np.linalg.norm(seen[last] - seen[first]) / (seconds[last] - seconds[first])
    return speeds


def survey(oxts, frames, speeds):
    tracking = np.loadtxt(TRACKING / "oxts" / f"{SEQUENCE}.txt")
    print(f"GPS records: raw {len(oxts)}, tracking {len(tracking)}, largest difference {np.abs(oxts - tracking).max():.3g}")
    labels = [speeds.get((r[0], f)) for f, rows in frames.items() for r in rows]
    measured = np.array([v for v in labels if v is not None])
    print(f"box-pictures: {len(labels)}, moving {np.sum(measured > MOVING_M_S)}, still {np.sum(measured <= MOVING_M_S)}, "
          f"seen in one picture only {labels.count(None)}; within {BORDER_M_S[0]} to {BORDER_M_S[1]} m/s of the cut: "
          f"{np.sum((measured > BORDER_M_S[0]) & (measured < BORDER_M_S[1]))}")
    print("still boxes' speed, m/s: median", f"{np.median(measured[measured <= MOVING_M_S]):.2f}",
          "95th percentile", f"{np.percentile(measured[measured <= MOVING_M_S], 95):.2f}")
    own = np.hypot(oxts[:, 8], oxts[:, 9]) * 3.6
    print("second  speed km/h  moving boxes  still boxes  (mean per picture)")
    for second in range(0, len(oxts), 10):
        span = range(second, min(second + 10, len(oxts)))
        n_moving = np.mean([sum(speeds.get((r[0], f), 0) > MOVING_M_S for r in frames.get(f, [])) for f in span])
        n_still = np.mean([sum(speeds.get((r[0], f), np.inf) <= MOVING_M_S for r in frames.get(f, [])) for f in span])
        print(f"{second // 10:6d}  {own[span.start]:10.0f}  {n_moving:12.1f}  {n_still:11.1f}")
    border = defaultdict(int)
    for (track, frame), v in speeds.items():
        if BORDER_M_S[0] < v < BORDER_M_S[1]:
            border[frame] += 1
    print("pictures with most boxes near the cut:", sorted(border, key=lambda f: -border[f])[:5])


def draw(frame, frames, speeds, projection, speed):
    picture = cv2.cvtColor(cv2.imread(str(SYNC / "image_00/data" / f"{frame:010d}.png"), cv2.IMREAD_GRAYSCALE), cv2.COLOR_GRAY2BGR)
    for track, kind, h, w, l, x, y, z, turn in frames.get(frame, []):
        points = corners(h, w, l, x, y, z, turn)
        if (points[2] < 0.5).any():
            continue
        pixels = projection @ np.vstack([points, np.ones(8)])
        pixels = (pixels[:2] / pixels[2]).T.astype(int)
        box_speed = speeds.get((track, frame))
        colour = UNMEASURED_COLOUR if box_speed is None else MOVING_COLOUR if box_speed > MOVING_M_S else STILL_COLOUR
        for a, b in EDGES:
            cv2.line(picture, tuple(pixels[a]), tuple(pixels[b]), colour, 2, cv2.LINE_AA)
        label = f"{kind} {track}" + ("" if box_speed is None else f" {box_speed:.1f} m/s")
        top = tuple(pixels[4:].min(axis=0) - [0, 6])
        cv2.putText(picture, label, top, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(picture, label, top, cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 1, cv2.LINE_AA)
    caption = f"drive 0047, picture {frame}, {frame / 10:.1f} s, own speed {speed[frame]:.0f} km/h. Orange: over {MOVING_M_S:.0f} m/s. Blue: still."
    band = np.full((34, picture.shape[1], 3), 255, np.uint8)
    cv2.putText(band, caption, (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
    out = Path("sheets") / f"boxes_{frame:03d}.jpg"
    cv2.imwrite(str(out), np.vstack([band, picture]), [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(out, f"{len(frames.get(frame, []))} boxes")


if __name__ == "__main__":
    oxts = raw_oxts()
    frames = boxes()
    seconds = np.array(stamps_ns(SYNC / "image_00" / "timestamps.txt")) / 1e9
    speeds = box_speeds(frames, imu_poses(oxts), seconds)
    if len(sys.argv) == 1:
        survey(oxts, frames, speeds)
    projection = calibration(DAY / "calib_cam_to_cam.txt")["P_rect_00"].reshape(3, 4)
    speed = np.hypot(oxts[:, 8], oxts[:, 9]) * 3.6
    for frame in map(int, sys.argv[1:]):
        draw(frame, frames, speeds, projection, speed)
