from dataclasses import dataclass, replace

import cv2
import numpy as np
from scipy.spatial import cKDTree

from motion_gate.point_test import GATE_CONFIDENCE
from motion_gate.stereo import DISPARITY_RANGE_PX

DEPTH_JUMP_PX = 1.0
DEPTH_JUMP_SHARE = 0.10
NEIGHBOURS = 7
NO_PIECE_PX = 20
MOVING_SHARE = 0.5
MIXED_PIECE_REACH_PX = 20
NO_PIECE = 0
# The last disparity of the search is where the matcher stops for a surface nearer than it reaches, not a distance (D-37).
CLAMPED_PX = DISPARITY_RANGE_PX - 1


@dataclass(frozen=True)
class RegionDecision:
    pieces: np.ndarray
    points_px: np.ndarray
    test_calls: np.ndarray
    voted_calls: np.ndarray
    nearest_moving: np.ndarray
    no_piece_fill: np.ndarray

    @property
    def area(self):
        return self.nearest_moving | self.no_piece_fill


def without_clamp(frame):
    disparity_px = frame.disparity_px.copy()
    disparity_px[disparity_px >= CLAMPED_PX] = -1.0
    return replace(frame, disparity_px=disparity_px)


def depth_jumps(disparity_px):
    def jump(here, next_to):
        return np.abs(here - next_to) > np.maximum(DEPTH_JUMP_PX, DEPTH_JUMP_SHARE * np.maximum(here, next_to))

    jumps = np.zeros(disparity_px.shape, dtype=bool)
    jumps[:, :-1] |= jump(disparity_px[:, :-1], disparity_px[:, 1:])
    jumps[:-1, :] |= jump(disparity_px[:-1, :], disparity_px[1:, :])
    return jumps


def depth_pieces(disparity_px):
    inside_a_piece = (disparity_px > 0) & ~depth_jumps(disparity_px)
    _, pieces = cv2.connectedComponents(inside_a_piece.astype(np.uint8), connectivity=4)
    return pieces


def piece_at(pieces, points_px):
    columns, rows = np.rint(points_px).astype(int).T
    return pieces[rows, columns]


def neighbour_calls(points_px, piece_of_point, calls):
    voted = np.zeros(len(calls), dtype=bool)
    for piece in np.unique(piece_of_point):
        in_piece = np.flatnonzero(piece_of_point == piece)
        count = min(NEIGHBOURS, len(in_piece))
        _, nearest = cKDTree(points_px[in_piece]).query(points_px[in_piece], k=count)
        nearest = nearest.reshape(len(in_piece), count)
        voted[in_piece] = calls[in_piece][nearest].mean(axis=1) > MOVING_SHARE
    return voted


def nearest_call(pixels, points_px, calls, reach_px=np.inf):
    distance, nearest = cKDTree(points_px).query(pixels, distance_upper_bound=reach_px)
    reached = np.isfinite(distance)
    moving = np.zeros(len(pixels), dtype=bool)
    moving[reached] = calls[nearest[reached]]
    return moving


def pixels_of(pieces, piece):
    rows, columns = np.nonzero(pieces == piece)
    return rows, columns, np.column_stack([columns, rows])


def region_decision(second, motions):
    pieces = depth_pieces(without_clamp(second).disparity_px)
    nearest_moving, no_piece_fill = (np.zeros(pieces.shape, dtype=bool) for _ in range(2))
    usable = motions.tested & (piece_at(pieces, motions.second_px) != NO_PIECE)
    points_px = motions.second_px[usable]
    test_calls = motions.flagged(GATE_CONFIDENCE)[usable]
    if not len(points_px):
        return RegionDecision(pieces, points_px, test_calls, test_calls, nearest_moving, no_piece_fill)
    piece_of_point = piece_at(pieces, points_px)
    calls = neighbour_calls(points_px, piece_of_point, test_calls)

    for piece in np.unique(piece_of_point[calls]):
        in_piece = piece_of_point == piece
        rows, columns, pixels = pixels_of(pieces, piece)
        # A piece mostly called moving is hidden whole, as a car filling the view is; in any other piece a call reaches
        # only so far, so a few calls do not hide a road or a verge (D-45).
        reach_px = np.inf if calls[in_piece].mean() > MOVING_SHARE else MIXED_PIECE_REACH_PX
        hidden = nearest_call(pixels, points_px[in_piece], calls[in_piece], reach_px)
        nearest_moving[rows[hidden], columns[hidden]] = True

    if calls.any():
        rows, columns, pixels = pixels_of(pieces, NO_PIECE)
        hidden = nearest_call(pixels, points_px[calls], np.ones(calls.sum(), dtype=bool), NO_PIECE_PX)
        no_piece_fill[rows[hidden], columns[hidden]] = True
    return RegionDecision(pieces, points_px, test_calls, calls, nearest_moving, no_piece_fill)


def moving_area(second, motions):
    return region_decision(second, motions).area
