from dataclasses import dataclass

import cv2
import numpy as np
from scipy.spatial import cKDTree

from motion_gate.point_test import GATE_CONFIDENCE

DEPTH_JUMP_PX = 1.0
DEPTH_JUMP_SHARE = 0.10
NEIGHBOUR_PX = 25
CELL_PX = 40
NO_PIECE_PX = 20
MIN_MOVING_CORNERS = 3
MOVING_SHARE = 0.5
NO_PIECE = 0


@dataclass(frozen=True)
class RegionDecision:
    pieces: np.ndarray
    points_px: np.ndarray
    test_calls: np.ndarray
    voted_calls: np.ndarray
    whole_pieces: np.ndarray
    cells: np.ndarray
    no_piece_fill: np.ndarray

    @property
    def area(self):
        return self.whole_pieces | self.cells | self.no_piece_fill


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
    neighbours = cKDTree(points_px).query_ball_point(points_px, NEIGHBOUR_PX)
    voted = np.zeros(len(calls), dtype=bool)
    for point, near in enumerate(neighbours):
        same_piece = [other for other in near if piece_of_point[other] == piece_of_point[point]]
        voted[point] = calls[same_piece].mean() >= MOVING_SHARE
    return voted


def nearest_call(pixels, points_px, calls, reach_px):
    distance, nearest = cKDTree(points_px).query(pixels, distance_upper_bound=reach_px)
    reached = np.isfinite(distance)
    moving = np.zeros(len(pixels), dtype=bool)
    moving[reached] = calls[nearest[reached]]
    return moving


def pixels_of(pieces, piece):
    rows, columns = np.nonzero(pieces == piece)
    return rows, columns, np.column_stack([columns, rows])


def region_decision(second, motions):
    pieces = depth_pieces(second.disparity_px)
    whole_pieces, cells, no_piece_fill = (np.zeros(pieces.shape, dtype=bool) for _ in range(3))
    usable = motions.tested & (piece_at(pieces, motions.second_px) != NO_PIECE)
    points_px = motions.second_px[usable]
    test_calls = motions.flagged(GATE_CONFIDENCE)[usable]
    if not len(points_px):
        return RegionDecision(pieces, points_px, test_calls, test_calls, whole_pieces, cells, no_piece_fill)
    piece_of_point = piece_at(pieces, points_px)
    calls = neighbour_calls(points_px, piece_of_point, test_calls)

    for piece in np.unique(piece_of_point[calls]):
        in_piece = piece_of_point == piece
        piece_calls = calls[in_piece]
        rows, columns, pixels = pixels_of(pieces, piece)
        if piece_calls.sum() >= MIN_MOVING_CORNERS and piece_calls.mean() >= MOVING_SHARE:
            whole_pieces[rows, columns] = True
        else:
            hidden = nearest_call(pixels, points_px[in_piece], piece_calls, CELL_PX)
            cells[rows[hidden], columns[hidden]] = True

    if calls.any():
        rows, columns, pixels = pixels_of(pieces, NO_PIECE)
        hidden = nearest_call(pixels, points_px[calls], np.ones(calls.sum(), dtype=bool), NO_PIECE_PX)
        no_piece_fill[rows[hidden], columns[hidden]] = True
    return RegionDecision(pieces, points_px, test_calls, calls, whole_pieces, cells, no_piece_fill)


def moving_area(second, motions):
    return region_decision(second, motions).area
