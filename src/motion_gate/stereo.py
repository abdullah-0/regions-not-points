from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

LEFT_CAMERA, RIGHT_CAMERA = 0, 1
DISPARITY_RANGE_PX = 64
MATCH_BLOCK_PX = 5
SUBPIXEL_STEPS = 16


@dataclass(frozen=True)
class StereoFrame:
    stamp_ns: int
    left: np.ndarray
    disparity_px: np.ndarray


@dataclass(frozen=True)
class StereoRig:
    focal_x_px: float
    focal_y_px: float
    centre_x_px: float
    centre_y_px: float
    baseline_m: float
    camera_in_body: np.ndarray
    straightening_maps: dict | None
    matcher: cv2.StereoSGBM

    def straightened(self, picture, camera):
        if self.straightening_maps is None:
            return picture
        map_x, map_y = self.straightening_maps[camera]
        return cv2.remap(picture, map_x, map_y, cv2.INTER_LINEAR)

    def disparity_px(self, left, right):
        return self.matcher.compute(left, right).astype(np.float32) / SUBPIXEL_STEPS


def setting(settings, name):
    node = settings.getNode(name)
    if node.empty():
        raise SystemExit(f"Settings file has no {name}")
    return node.mat().astype(float) if node.isMap() else node.real()


def camera_numbers(settings, number):
    def value(name):
        return setting(settings, f"Camera{number}.{name}")

    matrix = np.array([[value("fx"), 0.0, value("cx")], [0.0, value("fy"), value("cy")], [0.0, 0.0, 1.0]])
    distortion = np.array([value("k1"), value("k2"), value("p1"), value("p2")])
    return matrix, distortion


def disparity_matcher():
    return cv2.StereoSGBM_create(
        minDisparity=0,
        numDisparities=DISPARITY_RANGE_PX,
        blockSize=MATCH_BLOCK_PX,
        P1=8 * MATCH_BLOCK_PX**2,
        P2=32 * MATCH_BLOCK_PX**2,
        disp12MaxDiff=1,
        uniquenessRatio=10,
        speckleWindowSize=100,
        speckleRange=2,
    )


def stereo_rig(settings_file):
    settings = cv2.FileStorage(str(settings_file), cv2.FILE_STORAGE_READ)
    if not settings.isOpened():
        raise SystemExit(f"Cannot read settings file: {settings_file}")
    left_matrix, left_distortion = camera_numbers(settings, 1)
    right_matrix, right_distortion = camera_numbers(settings, 2)
    size = (int(setting(settings, "Camera.width")), int(setting(settings, "Camera.height")))
    left_in_right = np.linalg.inv(setting(settings, "Stereo.T_c1_c2"))
    left_turn, right_turn, left_projection, right_projection, *_ = cv2.stereoRectify(
        left_matrix,
        left_distortion,
        right_matrix,
        right_distortion,
        size,
        left_in_right[:3, :3],
        left_in_right[:3, 3],
        flags=cv2.CALIB_ZERO_DISPARITY,
        alpha=0,
    )
    already_straight = (
        not left_distortion.any()
        and not right_distortion.any()
        and np.allclose(left_turn, np.eye(3))
        and np.allclose(right_turn, np.eye(3))
        and np.allclose(left_projection[:, :3], left_matrix)
        and np.allclose(right_projection[:, :3], right_matrix)
    )
    straightening_maps = None
    if not already_straight:
        straightening_maps = {
            LEFT_CAMERA: cv2.initUndistortRectifyMap(
                left_matrix, left_distortion, left_turn, left_projection, size, cv2.CV_32FC1
            ),
            RIGHT_CAMERA: cv2.initUndistortRectifyMap(
                right_matrix, right_distortion, right_turn, right_projection, size, cv2.CV_32FC1
            ),
        }
    straight_left_in_left = np.eye(4)
    straight_left_in_left[:3, :3] = left_turn.T
    return StereoRig(
        focal_x_px=left_projection[0, 0],
        focal_y_px=left_projection[1, 1],
        centre_x_px=left_projection[0, 2],
        centre_y_px=left_projection[1, 2],
        baseline_m=-right_projection[0, 3] / right_projection[0, 0],
        camera_in_body=setting(settings, "IMU.T_b_c1") @ straight_left_in_left,
        straightening_maps=straightening_maps,
        matcher=disparity_matcher(),
    )


def grey_picture(recording, camera, stamp_ns):
    picture_file = recording.image_file(camera, stamp_ns)
    picture = cv2.imread(str(picture_file), cv2.IMREAD_GRAYSCALE)
    if picture is None:
        raise SystemExit(f"No picture: {picture_file}")
    return picture


def stereo_frame(rig, recording, stamp_ns):
    left = rig.straightened(grey_picture(recording, LEFT_CAMERA, stamp_ns), LEFT_CAMERA)
    right = rig.straightened(grey_picture(recording, RIGHT_CAMERA, stamp_ns), RIGHT_CAMERA)
    return StereoFrame(stamp_ns, left, rig.disparity_px(left, right))


def stereo_windows(rig, recording, stamps, size, covers):
    frames = deque(maxlen=size)
    for stamp_ns in stamps:
        if not covers(stamp_ns):
            frames.clear()
            continue
        frames.append(stereo_frame(rig, recording, stamp_ns))
        if len(frames) == size:
            yield list(frames)
