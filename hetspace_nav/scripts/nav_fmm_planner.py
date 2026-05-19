"""FMM (Fast Marching Method) path planner for HetSpace real-robot navigation.

Adapted from Co-NavGPT2/utils/fmm_planner.py and HetSpace/utils/fmm_planner.py.
Uses scikit-fmm to compute a distance field on the traversibility map, then
extracts a short-term goal (STG) a few cells ahead on the optimal path.

Usage from the orchestrator::

    from nav_fmm_planner import plan_step

    stg_wx, stg_wy, replan, stop = plan_step(
        occ_grid, resolution, origin_xy, robot_xy, goal_xy,
        robot_radius_m=0.32, step_size=5,
        unknown_is_obstacle=True)
"""
from __future__ import annotations

import math

import cv2
import numpy as np
import skfmm
import skimage.morphology
from numpy import ma


# ---------------------------------------------------------------------------
# Core FMM planner (from Co-NavGPT2/HetSpace — kept verbatim where possible)
# ---------------------------------------------------------------------------

def _get_mask(sx: float, sy: float, scale: float, step_size: int):
    """Annular mask at radius ``step_size`` centred on the sub-cell offset."""
    size = int(step_size // scale) * 2 + 1
    mask = np.zeros((size, size))
    for i in range(size):
        for j in range(size):
            d2 = ((i + 0.5) - (size // 2 + sx)) ** 2 + \
                 ((j + 0.5) - (size // 2 + sy)) ** 2
            if d2 <= step_size ** 2 and d2 > (step_size - 1) ** 2:
                mask[i, j] = 1
    mask[size // 2, size // 2] = 1
    return mask


def _get_dist(sx: float, sy: float, scale: float, step_size: int):
    """Euclidean-distance weighting within the step-size disk."""
    size = int(step_size // scale) * 2 + 1
    mask = np.zeros((size, size)) + 1e-10
    for i in range(size):
        for j in range(size):
            d2 = ((i + 0.5) - (size // 2 + sx)) ** 2 + \
                 ((j + 0.5) - (size // 2 + sy)) ** 2
            if d2 <= step_size ** 2:
                mask[i, j] = max(5, d2 ** 0.5)
    return mask


class FMMPlanner:
    """Scikit-fmm based planner on a binary traversibility grid.

    ``traversible`` is a float array where 1.0 = free, 0.0 = blocked.
    """

    def __init__(self, traversible: np.ndarray, scale: int = 1,
                 step_size: int = 5):
        self.scale = scale
        self.step_size = step_size
        if scale != 1:
            self.traversible = cv2.resize(
                traversible,
                (traversible.shape[1] // scale,
                 traversible.shape[0] // scale),
                interpolation=cv2.INTER_NEAREST)
            self.traversible = np.rint(self.traversible)
        else:
            self.traversible = traversible

        self.du = int(self.step_size / (self.scale * 1.))
        self.fmm_dist = None
        self.around = np.zeros(traversible.shape)

        # Precompute wall-proximity penalty so the planner prefers paths
        # away from obstacles even when multiple routes have similar length.
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
        trav_around = cv2.dilate(
            (1 - self.traversible * 1).astype('uint8'), kernel)
        trav_around_ma = ma.masked_values(trav_around * 1, 0)
        trav_around_ma[self.traversible == 0] = 0
        if np.any(trav_around_ma == 0):
            dd = skfmm.distance(trav_around_ma, dx=1)
            dd = np.max(dd) - dd
            dd = ma.filled(dd, 0)
            self.around = dd

    def set_goal(self, goal, auto_improve: bool = False):
        traversible_ma = ma.masked_values(self.traversible * 1, 0)
        goal_x = int(goal[0] / (self.scale * 1.))
        goal_y = int(goal[1] / (self.scale * 1.))

        if self.traversible[goal_x, goal_y] == 0. and auto_improve:
            goal_x, goal_y = self._find_nearest_goal([goal_x, goal_y])

        traversible_ma[goal_x, goal_y] = 0
        dd = skfmm.distance(traversible_ma, dx=1)
        dd = ma.filled(dd, np.max(dd) + 1)
        self.fmm_dist = dd

    def set_multi_goal(self, goal_map: np.ndarray):
        traversible_ma = ma.masked_values(self.traversible * 1, 0)
        traversible_ma[goal_map == 1] = 0
        dd = skfmm.distance(traversible_ma, dx=1)
        dd = ma.filled(dd, np.max(dd) + 1)
        self.fmm_dist = dd
        self.around[goal_map == 1] = 0

    def get_short_term_goal(self, state):
        scale = self.scale * 1.
        state = [x / scale for x in state]
        dx = state[0] - int(state[0])
        dy = state[1] - int(state[1])
        mask = _get_mask(dx, dy, scale, self.step_size)
        dist_mask = _get_dist(dx, dy, scale, self.step_size)

        state = [int(x) for x in state]
        self.fmm_dist += self.around
        dist = np.pad(self.fmm_dist, self.du, 'constant',
                      constant_values=self.fmm_dist.shape[0] ** 2)
        subset = dist[state[0]:state[0] + 2 * self.du + 1,
                      state[1]:state[1] + 2 * self.du + 1]

        dist_around = np.pad(self.around, self.du, 'constant',
                             constant_values=self.fmm_dist.shape[0] ** 2)
        subset_around = dist_around[
            state[0]:state[0] + 2 * self.du + 1,
            state[1]:state[1] + 2 * self.du + 1]

        assert subset.shape[0] == 2 * self.du + 1 and \
               subset.shape[1] == 2 * self.du + 1, \
               f"Planning error: unexpected subset shape {subset.shape}"

        subset *= mask
        subset += (1 - mask) * self.fmm_dist.shape[0] ** 2

        # Stop threshold: 0.25m expressed in grid cells at 5cm resolution
        if subset[self.du, self.du] < 0.25 * 100 / 5.:
            stop = True
        else:
            stop = False

        subset -= subset[self.du, self.du]
        ratio1 = subset / dist_mask
        subset[ratio1 < -1.5] = 1

        (stg_x, stg_y) = np.unravel_index(np.argmin(subset), subset.shape)

        if subset[stg_x, stg_y] + subset_around[self.du, self.du] > -0.0001:
            replan = True
        else:
            replan = False

        return ((stg_x + state[0] - self.du) * scale,
                (stg_y + state[1] - self.du) * scale,
                replan, stop)

    def _find_nearest_goal(self, goal):
        traversible = skimage.morphology.binary_dilation(
            np.zeros(self.traversible.shape),
            skimage.morphology.disk(2)) != True  # noqa: E712
        traversible = traversible * 1.
        planner = FMMPlanner(traversible)
        planner.set_goal(goal)

        mask = self.traversible
        dist_map = planner.fmm_dist * mask
        dist_map[dist_map == 0] = dist_map.max()
        goal = np.unravel_index(dist_map.argmin(), dist_map.shape)
        return goal


# ---------------------------------------------------------------------------
# Convenience wrapper: world-coords in, world-coords out
# ---------------------------------------------------------------------------

def plan_step(occ_grid: np.ndarray,
              resolution: float,
              origin_xy: tuple[float, float],
              robot_world_xy: tuple[float, float],
              goal_world_xy: tuple[float, float],
              robot_radius_m: float = 0.32,
              step_size: int = 5,
              unknown_is_obstacle: bool = True,
              obstacle_inflate_cells: int = 7,
              ) -> tuple[float, float, bool, bool]:
    """Plan one step using FMM.

    Returns (stg_world_x, stg_world_y, replan, stop).

    Parameters
    ----------
    occ_grid : (H, W) int8 array from ROS OccupancyGrid.
    resolution : metres per cell.
    origin_xy : world coords of grid cell (0, 0).
    robot_world_xy : (x, y) of the robot in the world frame.
    goal_world_xy : (x, y) of the navigation goal in the world frame.
    robot_radius_m : robot half-width for obstacle inflation.
    step_size : FMM short-term goal ring radius in cells.
    unknown_is_obstacle : if True, unknown (-1) cells are blocked.
    obstacle_inflate_cells : base inflation for obstacles.
    """
    H, W = occ_grid.shape

    # --- Build traversibility -----------------------------------------------
    obstacle = (occ_grid >= 99).astype(np.uint8)
    if unknown_is_obstacle:
        obstacle = obstacle | (occ_grid < 0).astype(np.uint8)

    # Inflate obstacles by robot radius
    if robot_radius_m > 0.0 and resolution > 0.0:
        radius_cells = math.ceil(robot_radius_m / resolution)
        effective_inflate = max(obstacle_inflate_cells, radius_cells)
    else:
        effective_inflate = obstacle_inflate_cells

    if effective_inflate > 0:
        k = 2 * effective_inflate + 1
        obstacle_dilated = cv2.dilate(
            obstacle, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    else:
        obstacle_dilated = obstacle.copy()

    traversible = 1.0 - obstacle_dilated.astype(np.float64)

    # --- World → grid conversion --------------------------------------------
    # OccupancyGrid convention: cell (col=x_idx, row=y_idx)
    #   x_idx = (world_x - origin_x) / resolution
    #   y_idx = (world_y - origin_y) / resolution
    # FMMPlanner uses (row, col) = (y_idx, x_idx) indexing.
    def world_to_grid(wx, wy):
        gx = int((wx - origin_xy[0]) / resolution)
        gy = int((wy - origin_xy[1]) / resolution)
        gx = max(0, min(gx, W - 1))
        gy = max(0, min(gy, H - 1))
        return gy, gx  # (row, col)

    def grid_to_world(row, col):
        wx = origin_xy[0] + col * resolution
        wy = origin_xy[1] + row * resolution
        return wx, wy

    robot_row, robot_col = world_to_grid(*robot_world_xy)
    goal_row, goal_col = world_to_grid(*goal_world_xy)

    # Force robot cell to be traversible
    traversible[robot_row, robot_col] = 1.0
    # Also clear a small patch around the robot (it's physically there)
    for dr in range(-2, 3):
        for dc in range(-2, 3):
            r, c = robot_row + dr, robot_col + dc
            if 0 <= r < H and 0 <= c < W:
                traversible[r, c] = 1.0

    # Force goal cell to be traversible (we want to plan TO it)
    traversible[goal_row, goal_col] = 1.0

    # --- Run FMM planner ----------------------------------------------------
    planner = FMMPlanner(traversible, scale=1, step_size=step_size)
    planner.set_goal([goal_row, goal_col], auto_improve=True)

    stg_row, stg_col, replan, stop = planner.get_short_term_goal(
        [robot_row, robot_col])

    stg_wx, stg_wy = grid_to_world(stg_row, stg_col)
    return stg_wx, stg_wy, replan, stop
