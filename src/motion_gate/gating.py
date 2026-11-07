from dataclasses import dataclass

import cv2
import numpy as np

CAMERAS = (0, 1)
GREY = 128
BLUR_SIGMA_PX = 15
LINKED_FILES = ("cam0/data.csv", "cam1/data.csv", "imu0/data.csv", "state_groundtruth_estimate0/data.csv")


def grown(mask, pixels):
    if not pixels:
        return mask
    brush = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pixels + 1, 2 * pixels + 1))
    return cv2.dilate(mask.astype(np.uint8), brush).astype(bool)


def grey_fill(picture, hidden):
    gated = picture.copy()
    gated[hidden] = GREY
    return gated


def blur_fill(picture, hidden):
    gated = picture.copy()
    gated[hidden] = cv2.GaussianBlur(picture, (0, 0), BLUR_SIGMA_PX)[hidden]
    return gated


FILLS = {"grey": grey_fill, "blur": blur_fill}


@dataclass(frozen=True)
class Hiding:
    fill: str
    grown_px: int

    @property
    def name(self):
        return f"{self.fill}_grown_{self.grown_px}"

    def hidden_area(self, mask):
        return grown(mask, self.grown_px)

    def hide(self, picture, mask):
        return FILLS[self.fill](picture, self.hidden_area(mask))


CHOSEN_HIDING = Hiding("blur", 15)


@dataclass(frozen=True)
class AreaMasks:
    shape: tuple
    packed: dict

    def mask(self, camera, stamp_ns):
        packed = self.packed.get((camera, stamp_ns))
        if packed is None:
            return np.zeros(self.shape, dtype=bool)
        return np.unpackbits(packed, count=self.shape[0] * self.shape[1]).reshape(self.shape).astype(bool)


def filled_disparity(disparity_px):
    missing = disparity_px <= 0
    if not missing.any() or missing.all():
        return np.where(missing, 0, disparity_px)
    _, labels = cv2.distanceTransformWithLabels(
        missing.astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
    )
    disparity_of_label = np.zeros(labels.max() + 1, dtype=disparity_px.dtype)
    disparity_of_label[labels[~missing]] = disparity_px[~missing]
    filled = disparity_px.copy()
    filled[missing] = disparity_of_label[labels[missing]]
    return filled


def area_in_right(area, disparity_px):
    rows, columns = np.nonzero(area)
    shifted = np.rint(columns - filled_disparity(disparity_px)[rows, columns]).astype(int)
    on_picture = (shifted >= 0) & (shifted < area.shape[1])
    right = np.zeros_like(area)
    right[rows[on_picture], shifted[on_picture]] = True
    return right


def write_gated_recording(recording, masks, hiding, gated):
    stamps = recording.image_timestamps_ns()
    for camera in CAMERAS:
        gated.image_file(camera, stamps[0]).parent.mkdir(parents=True)
    for linked in LINKED_FILES:
        link = gated.sensors_folder / linked
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(recording.sensors_folder / linked)
    for stamp in stamps:
        for camera in CAMERAS:
            picture = cv2.imread(str(recording.image_file(camera, stamp)))
            cv2.imwrite(str(gated.image_file(camera, stamp)), hiding.hide(picture, masks.mask(camera, stamp)))
    return gated
