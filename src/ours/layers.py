import numpy as np

MIN_DISPARITY_PX = 0.5
NEAR_M = 8.0
LAYER_BIN_M = 0.05
MIN_LAYER_HEIGHT_M = 0.2
MIN_LAYER_POINTS = 100
LAYER_PX = 1.0
LAYER_GAIN = 0.3
MIN_CORRECTION_PX = 500
FLOOR_BAND_M = 0.10
SHARP_FLOOR_M = 0.05
FLOOR, CEILING = "floor", "ceiling"


def strongest_height(heights_m, below):
    chosen = heights_m[heights_m < -MIN_LAYER_HEIGHT_M] if below else heights_m[heights_m > MIN_LAYER_HEIGHT_M]
    if len(chosen) < MIN_LAYER_POINTS:
        return None
    edges = np.arange(chosen.min(), chosen.max() + LAYER_BIN_M, LAYER_BIN_M)
    if len(edges) < 2:
        return None
    counts, edges = np.histogram(chosen, edges)
    peak = int(np.argmax(counts))
    return (edges[peak] + edges[peak + 1]) / 2


class Layers:
    def __init__(self, rig):
        self.rig = rig
        self.focal_baseline = rig.focal_x_px * rig.baseline_m
        self.up = None
        self.heights = {FLOOR: None, CEILING: None}
        self.rays = None

    @property
    def found(self):
        return self.up is not None

    def slope(self, up, shape):
        if self.rays is None:
            rows, columns = np.indices(shape)
            self.rays = (
                (columns - self.rig.centre_x_px) / self.rig.focal_x_px,
                (rows - self.rig.centre_y_px) / self.rig.focal_y_px,
            )
        ray_x, ray_y = self.rays
        return up[0] * ray_x + up[1] * ray_y + up[2]

    def expected_disparity(self, slope, height):
        with np.errstate(divide="ignore", invalid="ignore"):
            disparity = self.focal_baseline * slope / height
        return np.where(disparity > 0, disparity, np.nan)

    def near_heights(self, disparity, up):
        valid = disparity > MIN_DISPARITY_PX
        slope = self.slope(up, disparity.shape)
        heights = np.full(disparity.shape, np.nan)
        heights[valid] = self.focal_baseline / disparity[valid] * slope[valid]
        return heights, valid & (disparity > self.focal_baseline / NEAR_M)

    def search(self, disparity, up):
        heights, near = self.near_heights(disparity, up)
        for name, below in ((FLOOR, True), (CEILING, False)):
            if self.heights[name] is None:
                self.heights[name] = strongest_height(heights[near], below)
        if any(height is not None for height in self.heights.values()):
            self.up = up
            self.correct(disparity)

    def carried(self, first_to_second):
        turn, shift = first_to_second[:3, :3], first_to_second[:3, 3]
        up = turn @ self.up
        return up, {name: None if height is None else height + up @ shift for name, height in self.heights.items()}

    def carry(self, first_to_second):
        self.up, self.heights = self.carried(first_to_second)

    def masks(self, disparity, up, heights):
        valid = disparity > MIN_DISPARITY_PX
        slope = self.slope(up, disparity.shape)
        masks = {}
        for name, height in heights.items():
            masks[name] = np.zeros(disparity.shape, dtype=bool)
            if height is not None:
                masks[name] = valid & (np.abs(disparity - self.expected_disparity(slope, height)) <= LAYER_PX)
        masks[CEILING] &= ~masks[FLOOR]
        return masks

    def correct(self, disparity):
        heights, near = self.near_heights(disparity, self.up)
        for name, mask in self.masks(disparity, self.up, self.heights).items():
            seen = mask & near
            if seen.sum() >= MIN_CORRECTION_PX:
                self.heights[name] += LAYER_GAIN * (float(np.median(heights[seen])) - self.heights[name])

    def trusted_corners(self, motions, disparity, first_to_second):
        trusted = np.zeros(len(motions.first_px), dtype=bool)
        if not self.found or not motions.tested.any():
            return trusted
        up, heights = self.carried(first_to_second)
        masks = self.masks(disparity, up, heights)
        columns, rows = np.rint(motions.second_px).astype(int).T
        on_floor = motions.tested & masks[FLOOR][rows, columns]
        on_ceiling = motions.tested & masks[CEILING][rows, columns]
        if on_floor.any():
            above = motions.second_position_m[on_floor] @ up - heights[FLOOR]
            spread = np.sqrt(np.einsum("i,nij,j->n", up, motions.second_covariance[on_floor], up))
            on_floor[np.flatnonzero(on_floor)[(np.abs(above) > FLOOR_BAND_M) | (spread > SHARP_FLOOR_M)]] = False
        return on_floor | on_ceiling
