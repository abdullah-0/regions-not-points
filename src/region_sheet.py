import cv2
import numpy as np

from motion_gate.gating import CHOSEN_HIDING
from motion_gate.point_test import GATE_CONFIDENCE
from ours.regions import depth_jumps

COLUMNS = 3
CAPTION_PX = 56
FONT = cv2.FONT_HERSHEY_SIMPLEX
INK = (235, 235, 235)
MUTED = (175, 175, 175)
BACKGROUND = (22, 18, 14)
FOUND = (0, 220, 255)
MOVING = (70, 70, 255)
STILL = (194, 224, 47)
UNTESTED = (255, 255, 255)
ON_CAR = (42, 138, 255)
NEAREST_MOVING = (42, 138, 255)
FILL = (200, 80, 160)
BRIGHTER = (0, 220, 255)
DARKER = (255, 150, 40)
SIMILAR = (120, 120, 120)
OUTLINE = (255, 255, 255)
FAST_RING = (
    (0, -3), (1, -3), (2, -2), (3, -1), (3, 0), (3, 1), (2, 2), (1, 3),
    (0, 3), (-1, 3), (-2, 2), (-3, 1), (-3, 0), (-3, -1), (-2, -2), (-1, -3),
)
FAST_ARC = 9
CLOSE_UP_RADIUS = 6
CLOSE_UP_SCALE = 34
NEAR_DISPARITY_PX = 40
DIM = 0.45


def pixel(point_px):
    x, y = np.rint(point_px).astype(int)
    return int(x), int(y)


def dimmed(picture):
    return (picture * DIM).astype(np.uint8)


def shaded(picture, area, colour, strength=0.55):
    out = picture.copy()
    out[area] = ((1 - strength) * out[area] + strength * np.array(colour)).astype(np.uint8)
    return out


def dots(panel, points_px, colour, radius=3):
    for point in points_px:
        cv2.circle(panel, pixel(point), radius, colour, -1, cv2.LINE_AA)


def rings(panel, points_px, colour, radius=4, width=1):
    for point in points_px:
        cv2.circle(panel, pixel(point), radius, colour, width, cv2.LINE_AA)


def depth_picture(disparity_px):
    near = np.clip(disparity_px / NEAR_DISPARITY_PX, 0, 1)
    grey = np.where(disparity_px > 0, 40 + 215 * np.sqrt(near), 0).astype(np.uint8)
    return cv2.cvtColor(grey, cv2.COLOR_GRAY2BGR)


def ring_states(grey, x, y, threshold):
    centre = int(grey[y, x])
    values = np.array([int(grey[y + dy, x + dx]) for dx, dy in FAST_RING])
    states = np.where(values > centre + threshold, 1, np.where(values < centre - threshold, -1, 0))
    return centre, values, states


def longest_run(states, state):
    run = longest = 0
    for value in np.concatenate([states, states]):
        run = run + 1 if value == state else 0
        longest = max(longest, run)
    return min(longest, len(states))


def corner_to_show(corners, grey, threshold):
    height, width = grey.shape
    passing = []
    for corner in corners:
        x, y = pixel(corner.pt)
        inside = CLOSE_UP_RADIUS <= x < width - CLOSE_UP_RADIUS and CLOSE_UP_RADIUS <= y < height - CLOSE_UP_RADIUS
        if corner.octave != 0 or not inside:
            continue
        states = ring_states(grey, x, y, threshold)[2]
        if max(longest_run(states, 1), longest_run(states, -1)) >= FAST_ARC:
            passing.append((corner.response, x, y))
    return max(passing)[1:] if passing else None


def close_up(grey, corner, threshold, shape):
    panel = np.full((*shape, 3), BACKGROUND, dtype=np.uint8)
    if corner is None:
        cv2.putText(panel, "No full-size corner to show", (20, 60), FONT, 0.7, INK, 2, cv2.LINE_AA)
        return panel
    x, y = corner
    radius = CLOSE_UP_RADIUS
    # KITTI's pictures are 376 px high, too short for the full close-up.
    scale = min(CLOSE_UP_SCALE, (shape[0] - 16) // (2 * radius + 1))
    crop = cv2.cvtColor(grey[y - radius:y + radius + 1, x - radius:x + radius + 1], cv2.COLOR_GRAY2BGR)
    big = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    top, left = (shape[0] - big.shape[0]) // 2, 16
    panel[top:top + big.shape[0], left:left + big.shape[1]] = big

    def square(dx, dy, colour, width):
        corner_x, corner_y = left + (radius + dx) * scale, top + (radius + dy) * scale
        cv2.rectangle(panel, (corner_x + 1, corner_y + 1), (corner_x + scale - 2, corner_y + scale - 2), colour, width)

    def label(dx, dy, text):
        cv2.putText(panel, text, (left + (radius + dx) * scale + 4, top + (radius + dy) * scale + 21), FONT, 0.38, INK, 1, cv2.LINE_AA)

    centre, values, states = ring_states(grey, x, y, threshold)
    colours = {1: BRIGHTER, -1: DARKER, 0: SIMILAR}
    for (dx, dy), value, state in zip(FAST_RING, values, states):
        square(dx, dy, colours[state], 3)
        label(dx, dy, str(value))
    square(0, 0, MOVING, 3)
    label(0, 0, str(centre))

    brighter, darker = int((states == 1).sum()), int((states == -1).sum())
    run = max(longest_run(states, 1), longest_run(states, -1))
    text_left = left + big.shape[1] + 18
    lines = [
        (f"pixel ({x}, {y})", INK),
        (f"brightness {centre} (red square)", INK),
        ("16 pixels on a ring:", INK),
        (f"{brighter} brighter than {centre + threshold}", BRIGHTER),
        (f"{darker} darker than {centre - threshold}", DARKER),
        (f"{16 - brighter - darker} within {threshold}", SIMILAR),
        (f"longest unbroken run: {run}", INK),
        (f"{FAST_ARC} or more in a run:", INK),
        ("it is a corner", INK),
    ]
    for row, (text, colour) in enumerate(lines):
        cv2.putText(panel, text, (text_left, 70 + row * 34), FONT, 0.52, colour, 1, cv2.LINE_AA)
    return panel


def captioned(panel, title, detail):
    strip = np.full((CAPTION_PX, panel.shape[1], 3), BACKGROUND, dtype=np.uint8)
    cv2.putText(strip, title, (12, 24), FONT, 0.7, INK, 2, cv2.LINE_AA)
    cv2.putText(strip, detail, (12, 47), FONT, 0.52, MUTED, 1, cv2.LINE_AA)
    return np.vstack([strip, panel])


def found_corners(detector, picture):
    corners = detector.detect(cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY) if picture.ndim == 3 else picture)
    return corners, cv2.KeyPoint_convert(corners) if corners else np.empty((0, 2), dtype=np.float32)


def car_outline(panel, car):
    outline, _ = cv2.findContours(car.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(panel, outline, -1, OUTLINE, 2, cv2.LINE_AA)


def stage_sheet(
    first_picture, picture, first, second, motions, decision, car, detector, hidden_percent,
    first_title="Previous picture: corners found",
    followed_words="found again here, and back to within 1 px",
    test_title="Their test on each corner",
):
    threshold = detector.getFastThreshold()
    found, found_px = found_corners(detector, first.left)
    shown = corner_to_show(found, first.left, threshold)
    hidden_picture = CHOSEN_HIDING.hide(picture, decision.area)
    _, again_px = found_corners(detector, hidden_picture)
    again_on_car = car[tuple(np.rint(again_px[:, ::-1]).astype(int).T)] if len(again_px) else np.zeros(0, dtype=bool)

    corners_found = first_picture.copy()
    dots(corners_found, found_px, FOUND, 2)
    if shown is not None:
        cv2.circle(corners_found, shown, 16, OUTLINE, 2, cv2.LINE_AA)

    followed = picture.copy()
    for start, end in zip(motions.first_px, motions.second_px):
        cv2.line(followed, pixel(start), pixel(end), FOUND, 1, cv2.LINE_AA)
    dots(followed, motions.second_px, FOUND, 2)

    flagged = motions.flagged(GATE_CONFIDENCE)
    tested = motions.tested
    test = picture.copy()
    dots(test, motions.second_px[tested & ~flagged], STILL, 2)
    rings(test, motions.second_px[tested & flagged], MOVING, 4, 2)
    rings(test, motions.second_px[~tested], UNTESTED, 3)

    jumps = dimmed(depth_picture(second.disparity_px))
    jumps[depth_jumps(second.disparity_px)] = FOUND

    colours = np.random.default_rng(0).integers(40, 256, (decision.pieces.max() + 1, 3), dtype=np.uint8)
    colours[0] = 0
    pieces = colours[decision.pieces]

    vote = dimmed(picture)
    dots(vote, decision.points_px[~decision.voted_calls], STILL, 2)
    dots(vote, decision.points_px[decision.voted_calls], MOVING, 2)
    to_moving = decision.voted_calls & ~decision.test_calls
    to_still = decision.test_calls & ~decision.voted_calls
    rings(vote, decision.points_px[to_moving], FOUND, 7, 2)
    rings(vote, decision.points_px[to_still], OUTLINE, 7, 2)

    chosen = shaded(shaded(dimmed(picture), decision.nearest_moving, NEAREST_MOVING, 0.7), decision.no_piece_fill, FILL, 0.7)
    dots(chosen, decision.points_px[~decision.voted_calls], STILL, 2)
    dots(chosen, decision.points_px[decision.voted_calls], MOVING, 2)

    grown = shaded(picture, CHOSEN_HIDING.hidden_area(decision.area), ON_CAR)
    car_outline(grown, car)

    final = hidden_picture.copy()
    dots(final, again_px[~again_on_car], STILL, 3)
    dots(final, again_px[again_on_car], ON_CAR, 3)

    car_hidden, still_hidden = hidden_percent
    panels = [
        captioned(corners_found, f"1  {first_title}", f"{len(found)} corners (yellow): the FAST test at 8 picture sizes, strongest kept"),
        captioned(close_up(first.left, shown, threshold, first.left.shape), "2  One corner up close: the FAST test", f"circled in 1. Ring pixels must differ from the centre by more than {threshold}"),
        captioned(followed, "3  This picture: corners followed", f"{len(motions.second_px)} of {len(found)} {followed_words}"),
        captioned(depth_picture(second.disparity_px), "4  Depth from the two cameras", "brighter is nearer, black: no match found"),
        captioned(test, f"5  {test_title}", f"{int((tested & flagged).sum())} moving (red), {int((tested & ~flagged).sum())} still (teal), {int((~tested).sum())} no depth (white)"),
        captioned(jumps, "6  Depth jumps (yellow)", "neighbours differ by more than 1 px of disparity, or 10%"),
        captioned(pieces, "7  Depth pieces", f"{decision.pieces.max()} pieces, cut at the jumps and at missing depth"),
        captioned(vote, "8  Vote of the 7 nearest corners in the piece", f"{int(to_moving.sum())} still to moving (yellow ring), {int(to_still.sum())} moving to still (white ring)"),
        captioned(chosen, "9  Piece decision", "each pixel takes its nearest corner's call in its piece, within 20 px unless most of the piece is moving (orange), no-depth fill (purple)"),
        captioned(grown, "10 Grown by 15 px, true car outline in white", f"car pixels hidden {car_hidden}%, still pixels hidden {still_hidden}%"),
        captioned(hidden_picture, "11 The picture ORB-SLAM3 is given", "blurred over the area of 10"),
        captioned(final, "12 Corners found again", f"{int(again_on_car.sum())} of {len(again_px)} on the moving car (orange), the rest still (teal)"),
    ]
    return np.vstack([np.hstack(panels[start:start + COLUMNS]) for start in range(0, len(panels), COLUMNS)])
