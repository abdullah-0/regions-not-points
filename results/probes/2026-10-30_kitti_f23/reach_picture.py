"""What the fallback reach (FALLBACK_REACH_PX, 30 or 50) does, on one real pair of pictures.

For each corner of the first picture: where it would land in the second if it stood still (its depth and the true
motion), whether the seeded search finds it there, and, for a corner it loses, whether the old search gets a second
try (a still point there moves no more than the reach) and what the test then calls it. Checked against src's
`followed` at both reaches. Changes nothing in src/.
Run in the container: PYTHONPATH=~/src:. python3 reach_picture.py count|draw kitti <seconds...> | viode <recording> <seconds...>
"""

import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

import motion_gate.point_test as point_test
from baseline_viode import CASES
from corners import corner_detector
from experiment import selected_cases
from motion_gate.camera_motion import TrueMotion, true_path
from motion_gate.labels import moving_labels
from motion_gate.point_test import (
    GATE_CONFIDENCE,
    SEEDED_TRACKING_LEVELS,
    TRACKING_LEVELS,
    inside,
    landing_px,
    round_trip,
    tested_motions,
)
from motion_gate.stereo import LEFT_CAMERA, stereo_frame, stereo_rig
from own_motion_pairs import RECORDING, SETTINGS
from recording import NANOSECONDS_PER_SECOND

REACHES_PX = (30.0, 50.0)
GREEN, YELLOW, RED = (0, 200, 0), (0, 220, 255), (0, 0, 255)
GREY, WHITE, BLUE, MAGENTA = (160, 160, 160), (255, 255, 255), (255, 140, 0), (255, 0, 255)
CLOSE_UP_PX = 60
CLOSE_UP_SCALE = 3


@dataclass
class Story:
    corners_px: np.ndarray
    still_px: np.ndarray
    move_px: np.ndarray
    found: np.ndarray
    seeded_px: np.ndarray
    old_px: np.ndarray
    old_found: np.ndarray
    on_car: np.ndarray
    kept: dict
    moving: dict


def band_colour(move_px):
    return GREEN if move_px <= REACHES_PX[0] else YELLOW if move_px <= REACHES_PX[1] else RED


def reach_story(rig, detector, pair, first, second, car):
    corners_px = cv2.KeyPoint_convert(detector.detect(first.left)).astype(np.float32)
    still_px = landing_px(rig, pair.first_to_second, first.disparity_px, corners_px)
    move_px = np.linalg.norm(still_px - corners_px, axis=1)
    seeded_px, found = round_trip(first.left, second.left, corners_px, still_px, SEEDED_TRACKING_LEVELS)
    found &= inside(still_px, second.left)
    old_px, old_found = round_trip(first.left, second.left, corners_px, None, TRACKING_LEVELS)
    columns, rows = np.rint(corners_px).astype(int).T
    on_car = car[rows, columns]
    kept, moving = {}, {}
    for reach in REACHES_PX:
        retried = ~found & (move_px <= reach) & old_found
        kept[reach] = found | retried
        second_px = np.where(retried[:, None], old_px, seeded_px)
        point_test.FALLBACK_REACH_PX = reach
        src_px, src_kept = point_test.followed(first.left, second.left, corners_px, still_px)
        assert np.array_equal(src_kept, kept[reach]) and np.allclose(src_px[src_kept], second_px[kept[reach]])
        motions = tested_motions(rig, pair, first, second, corners_px[kept[reach]], second_px[kept[reach]])
        moving[reach] = np.zeros(len(corners_px), dtype=bool)
        moving[reach][np.flatnonzero(kept[reach])] = motions.flagged(GATE_CONFIDENCE)
    return Story(corners_px, still_px, move_px, found, seeded_px, old_px, old_found, on_car, kept, moving)


def counts(story):
    lost = ~story.found
    band = (story.move_px > REACHES_PX[0]) & (story.move_px <= REACHES_PX[1])
    tried = lost & band & story.old_found
    line = (
        f"corners {len(story.corners_px)}, on cars {story.on_car.sum()}; seeded found {story.found.sum()}, lost {lost.sum()} "
        f"(still move under 30 px {(lost & (story.move_px <= 30)).sum()}, 30 to 50 {(lost & band).sum()}, over 50 "
        f"{(lost & (story.move_px > 50)).sum()}); 30 to 50 band, old search found {tried.sum()}, called moving "
        f"{(tried & story.moving[50.0]).sum()}, of those on cars {(tried & story.moving[50.0] & story.on_car).sum()}"
    )
    for reach in REACHES_PX:
        moving = story.moving[reach]
        line += f"; {reach:.0f} px: moving {moving.sum()} (on cars {(moving & story.on_car).sum()}, still {(moving & ~story.on_car).sum()})"
    return line


def wrapped(words, width):
    lines = []
    for text in words:
        line = ""
        for word in text.split():
            longer = f"{line} {word}".strip()
            if line and cv2.getTextSize(longer, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0][0] > width - 12:
                lines.append(line)
                line = word
            else:
                line = longer
        lines.append(line)
    return lines


def captioned(picture, words):
    words = wrapped(words, picture.shape[1])
    bar = np.zeros((22 * len(words) + 6, picture.shape[1], 3), dtype=np.uint8)
    for row, text in enumerate(words):
        cv2.putText(bar, text, (6, 18 + 22 * row), cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 1, cv2.LINE_AA)
    return np.vstack([bar, picture])


def point(at):
    return tuple(np.rint(at).astype(int))


def car_outline(picture, car):
    contours, _ = cv2.findContours(car.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(picture, contours, -1, MAGENTA, 1)


def panels(story, first, second, car, title, has_labels):
    colour = cv2.cvtColor(second.left, cv2.COLOR_GRAY2BGR)
    first_colour = cv2.cvtColor(first.left, cv2.COLOR_GRAY2BGR)
    shown = story.still_px[:, 0] > -1000

    one = first_colour.copy()
    car_outline(one, car)
    for at in story.corners_px:
        cv2.circle(one, point(at), 2, BLUE, -1)
    key = " Pink line: the moving cars' outline, from the answer key." if has_labels else " No answer key here."
    one = captioned(one, [f"{title}. 1. Picture 1: its corners (blue).{key}"])

    two = colour.copy()
    for start, still, move in zip(story.corners_px[shown], story.still_px[shown], story.move_px[shown]):
        cv2.line(two, point(start), point(still), band_colour(move), 1)
        cv2.circle(two, point(still), 2, band_colour(move), -1)
    two = captioned(two, [
        "2. Picture 2: each line runs from where a corner was to where it would be if it stood still.",
        "Green: it would move up to 30 px. Yellow: 30 to 50 px. Red: more than 50 px. Near things move far.",
    ])

    three = colour.copy()
    car_outline(three, car)
    for at in story.seeded_px[story.found]:
        cv2.circle(three, point(at), 2, GREY, -1)
    for still, move in zip(story.still_px[~story.found & shown], story.move_px[~story.found & shown]):
        cv2.circle(three, point(still), 5, band_colour(move), 2)
    three = captioned(three, [
        "3. The new search looks only where a still point would be. Grey: found there.",
        "Rings: lost there (it moved some other way, or the match failed), coloured as in 2.",
    ])

    four = colour.copy()
    car_outline(four, car)
    tried = ~story.found & (story.move_px <= REACHES_PX[1]) & story.old_found
    for index in np.flatnonzero(tried):
        ring = band_colour(story.move_px[index])
        cv2.line(four, point(story.still_px[index]), point(story.old_px[index]), ring, 1)
        cv2.circle(four, point(story.old_px[index]), 6, RED if story.moving[REACHES_PX[1]][index] else WHITE, 2)
        cv2.circle(four, point(story.old_px[index]), 2, ring, -1)
    four = captioned(four, [
        "4. Second try with the old search, for lost corners only. At 50 px green and yellow get it; at 30 px only green.",
        "Dot: where the old search found it. Red ring: the test then calls it moving. White ring: still.",
    ])
    return np.vstack([one, two, three, four])


def close_up(story, first, second, car, index, title):
    centre = point(story.corners_px[index])
    crops = []
    for picture, number in ((first.left, 1), (second.left, 2)):
        padded = cv2.copyMakeBorder(picture, CLOSE_UP_PX, CLOSE_UP_PX, CLOSE_UP_PX, CLOSE_UP_PX, cv2.BORDER_CONSTANT)
        crop = padded[centre[1]:centre[1] + 2 * CLOSE_UP_PX + 1, centre[0]:centre[0] + 2 * CLOSE_UP_PX + 1]
        crop = cv2.cvtColor(cv2.resize(crop, None, fx=CLOSE_UP_SCALE, fy=CLOSE_UP_SCALE, interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
        crops.append((crop, number))

    def here(at):
        return point((np.asarray(at) - np.asarray(centre) + CLOSE_UP_PX + 0.5) * CLOSE_UP_SCALE)

    first_crop, _ = crops[0]
    cv2.circle(first_crop, here(story.corners_px[index]), 5, BLUE, -1)
    second_crop, _ = crops[1]
    start = here(story.corners_px[index])
    cv2.circle(second_crop, start, round(REACHES_PX[0] * CLOSE_UP_SCALE), GREEN, 2)
    cv2.circle(second_crop, start, round(REACHES_PX[1] * CLOSE_UP_SCALE), YELLOW, 2)
    cv2.drawMarker(second_crop, start, BLUE, cv2.MARKER_CROSS, 14, 2)
    cv2.circle(second_crop, here(story.still_px[index]), 6, band_colour(story.move_px[index]), -1)
    called = story.moving[REACHES_PX[1]][index]
    cv2.circle(second_crop, here(story.old_px[index]), 9, RED if called else WHITE, 2)
    gap = np.full((first_crop.shape[0], 8, 3), 255, dtype=np.uint8)
    row = np.hstack([first_crop, gap, second_crop])
    where = "on a moving car" if story.on_car[index] else "on something still"
    return captioned(row, [
        title,
        f"One corner {where}, 3 times larger. Left: picture 1. Right: picture 2.",
        "Blue cross: where it was. Rings: 30 px (green), 50 px (yellow).",
        f"Filled dot: where it would be if still, {story.move_px[index]:.0f} px away.",
        "The new search lost it there. Between the rings, so:",
        "at 50 px it gets a second try with the old search,",
        "at 30 px it is dropped and the test never sees it.",
        f"{'Red' if called else 'White'} ring: the old search's answer. The test: {'moving' if called else 'still'}.",
    ])


def pair_at(rig, recording, truth, at_s):
    stamps = [stamp for stamp in recording.image_timestamps_ns() if truth.covers(stamp)]
    index = int(np.argmin([abs((stamp - stamps[0]) / NANOSECONDS_PER_SECOND - at_s) for stamp in stamps]))
    return stereo_frame(rig, recording, stamps[index - 1]), stereo_frame(rig, recording, stamps[index])


def main():
    action, source = sys.argv[1], sys.argv[2]
    if source == "kitti":
        recording, settings, labels, times = RECORDING, SETTINGS, None, sys.argv[3:]
    else:
        case = selected_cases(CASES, [sys.argv[3]])[0]
        recording, settings, labels, times = case.recording, case.settings_file, moving_labels(case.recording), sys.argv[4:]
    rig = stereo_rig(settings)
    detector = corner_detector(settings)
    truth = TrueMotion(true_path(recording), rig.camera_in_body)
    for at_s in map(float, times):
        first, second = pair_at(rig, recording, truth, at_s)
        car = np.zeros(first.left.shape, dtype=bool) if labels is None else labels.mask(LEFT_CAMERA, first.stamp_ns)
        story = reach_story(rig, detector, truth.pair_motion(first.stamp_ns, second.stamp_ns), first, second, car)
        print(f"{recording.name} {at_s:6.2f} s: {counts(story)}", flush=True)
        if action != "draw":
            continue
        title = f"{recording.name}, {at_s:.2f} s, true motion"
        stem = f"reach_{recording.name}_{at_s:06.2f}s"
        cv2.imwrite(f"{stem}.jpg", panels(story, first, second, car, title, labels is not None), [cv2.IMWRITE_JPEG_QUALITY, 90])
        band = ~story.found & (story.move_px > REACHES_PX[0]) & (story.move_px <= REACHES_PX[1]) & story.old_found
        wanted = band & story.moving[REACHES_PX[1]] & (story.on_car if labels is not None else True)
        if wanted.any():
            index = int(np.flatnonzero(wanted)[np.argmax(story.move_px[wanted])])
            cv2.imwrite(f"{stem}_close.jpg", close_up(story, first, second, car, index, title), [cv2.IMWRITE_JPEG_QUALITY, 90])
        print(f"    wrote {stem}.jpg" + (f" and {stem}_close.jpg" if wanted.any() else ""))


if __name__ == "__main__":
    main()
