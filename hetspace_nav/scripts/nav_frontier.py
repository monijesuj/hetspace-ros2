"""Frontier-based exploration for HetSpace single-room object-goal nav.

Algorithm ported from Co-NavGPT2/utils/explored_map_utils.py:
  1. Build the explored mask (cells that aren't 'unknown') and the obstacle mask.
  2. Morphological close, then take the largest contour — that is the
     boundary of the explored region.
  3. Subtract the (dilated) obstacle mask from the boundary. What remains
     are *frontier pixels*: explored cells adjacent to unknown space, far
     enough from walls to be approachable.
  4. Connected components → frontier candidates with centroid + area.
  5. Rank candidates by BFS path-distance from the robot's current cell
     (so we never pick a frontier on the far side of a wall when there's
     a closer one).

Differences from the upstream Co-NavGPT2 port:
  • cv2.connectedComponentsWithStats replaces skimage.measure.regionprops
    (returns labels, area, centroid in one call — no extra dependency).
  • 4-connected BFS replaces skfmm.distance (tens of microseconds on a
    240x240 lab grid, no extra dependency).
"""
from __future__ import annotations

import collections
import math
from dataclasses import dataclass

import cv2
import numpy as np


# ROS OccupancyGrid cell values published by hetspace_mapping/semantic_mapper:
#   -1   unknown
#    0   free
#   ~50  target cell (treated as free for planning — we want to reach it)
#   100  lethal obstacle


@dataclass
class Frontier:
    grid_y: int
    grid_x: int
    world_x: float       # metres in the OccupancyGrid (= world) frame
    world_y: float
    area_cells: int
    distance_m: float    # BFS path-distance from the robot


def detect_frontiers(occ_grid: np.ndarray,
                     resolution: float,
                     origin_xy: tuple[float, float],
                     robot_world_xy: tuple[float, float],
                     min_area_cells: int = 10,
                     max_frontiers: int = 5,
                     obstacle_inflate_cells: int = 3,
                     robot_radius_m: float = 0.0,
                     ) -> list[Frontier]:
    """Find reachable frontier centroids ranked by BFS distance.

    occ_grid : (H, W) int8/int array (ROS OccupancyGrid.data reshaped to
               (info.height, info.width)).
    resolution : metres per cell (info.resolution).
    origin_xy  : world coords of cell (0, 0); ROS OccupancyGrid.info.origin.
    robot_world_xy : (x, y) of the robot in the same world frame.
    robot_radius_m : physical half-width of the robot in metres. The effective
                     obstacle inflation is max(obstacle_inflate_cells,
                     ceil(robot_radius_m / resolution)), whichever is larger.
    """
    H, W = occ_grid.shape

    # Effective inflation: the larger of the explicit cell count and the robot
    # half-width expressed in cells so the robot body clears mapped walls.
    if robot_radius_m > 0.0 and resolution > 0.0:
        radius_cells = math.ceil(robot_radius_m / resolution)
        effective_inflate = max(obstacle_inflate_cells, radius_cells)
    else:
        effective_inflate = obstacle_inflate_cells

    # --- masks --------------------------------------------------------------
    # Only cells == 100 are lethal; target-tagged cells (~50) stay traversible.
    obstacle = (occ_grid >= 99).astype(np.uint8)
    explored = (occ_grid >= 0).astype(np.uint8)        # free OR obstacle
    free = ((occ_grid >= 0) & (occ_grid < 99)).astype(np.uint8)

    # --- contour of the explored region ------------------------------------
    closed = cv2.morphologyEx(
        explored, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(
        closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return []
    edge_map = np.zeros_like(explored)
    cv2.drawContours(edge_map, [max(contours, key=cv2.contourArea)], -1, 1, 1)

    # Inflate obstacles so the planner keeps the robot body clear of walls.
    # Uses effective_inflate (derived from robot_radius_m or the explicit count).
    if effective_inflate > 0:
        k = 2 * effective_inflate + 1
        obstacle_dilated = cv2.dilate(obstacle, cv2.getStructuringElement(
            cv2.MORPH_RECT, (k, k)))
    else:
        obstacle_dilated = obstacle.copy()

    # Frontier = explored-region boundary that is NOT next to an obstacle.
    frontier_mask = ((edge_map == 1) & (obstacle_dilated == 0)).astype(np.uint8)

    # Drop the 2-cell ring around the grid border (those are map-extent
    # artefacts, not real frontiers).
    frontier_mask[:2, :] = 0
    frontier_mask[-2:, :] = 0
    frontier_mask[:, :2] = 0
    frontier_mask[:, -2:] = 0

    if frontier_mask.sum() == 0:
        return []

    # --- connected components ----------------------------------------------
    n_labels, _labels, stats, centroids = cv2.connectedComponentsWithStats(
        frontier_mask, connectivity=8)

    # --- BFS distance from the robot over traversible cells ----------------
    # traversible uses the same inflated obstacle mask so the BFS path also
    # respects the robot footprint (no paths through inflated zones).
    traversible = (free == 1) & (obstacle_dilated == 0)

    rx = int((robot_world_xy[0] - origin_xy[0]) / resolution)
    ry = int((robot_world_xy[1] - origin_xy[1]) / resolution)
    rx = max(0, min(rx, W - 1))
    ry = max(0, min(ry, H - 1))

    # If the robot's own cell isn't traversible (e.g. snapped to inflated
    # obstacle), nudge to the nearest traversible cell within a small window.
    if not traversible[ry, rx]:
        ry, rx = _nearest_traversible(traversible, ry, rx, max_radius=6)
        if ry < 0:
            return []  # robot has nowhere to plan from

    dist_cells = _bfs_distance(traversible, ry, rx)

    # --- rank candidates ----------------------------------------------------
    out: list[Frontier] = []
    for i in range(1, n_labels):  # 0 is background
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < min_area_cells:
            continue
        cx, cy = centroids[i]
        gy = max(0, min(int(round(cy)), H - 1))
        gx = max(0, min(int(round(cx)), W - 1))

        # If the centroid landed on an obstacle/unreachable cell, find a
        # nearby reachable cell within the frontier-component itself.
        if not np.isfinite(dist_cells[gy, gx]):
            gy, gx = _nearest_finite(dist_cells, gy, gx, max_radius=4)
            if gy < 0:
                continue

        d_m = float(dist_cells[gy, gx]) * resolution
        wx = origin_xy[0] + gx * resolution
        wy = origin_xy[1] + gy * resolution
        out.append(Frontier(
            grid_y=gy, grid_x=gx,
            world_x=wx, world_y=wy,
            area_cells=area, distance_m=d_m,
        ))

    out.sort(key=lambda f: f.distance_m)
    return out[:max_frontiers]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _bfs_distance(traversible: np.ndarray, sy: int, sx: int) -> np.ndarray:
    """4-connected BFS from (sy, sx); +inf for unreachable cells."""
    H, W = traversible.shape
    dist = np.full((H, W), np.inf, dtype=np.float32)
    dist[sy, sx] = 0.0
    q = collections.deque([(sy, sx)])
    while q:
        y, x = q.popleft()
        d = dist[y, x] + 1.0
        if y > 0 and traversible[y-1, x] and d < dist[y-1, x]:
            dist[y-1, x] = d; q.append((y-1, x))
        if y < H-1 and traversible[y+1, x] and d < dist[y+1, x]:
            dist[y+1, x] = d; q.append((y+1, x))
        if x > 0 and traversible[y, x-1] and d < dist[y, x-1]:
            dist[y, x-1] = d; q.append((y, x-1))
        if x < W-1 and traversible[y, x+1] and d < dist[y, x+1]:
            dist[y, x+1] = d; q.append((y, x+1))
    return dist


def _nearest_traversible(traversible: np.ndarray, y: int, x: int,
                         max_radius: int) -> tuple[int, int]:
    """Walk outward in a square until we find a True cell. (-1, -1) on miss."""
    H, W = traversible.shape
    for r in range(1, max_radius + 1):
        y0, y1 = max(0, y - r), min(H, y + r + 1)
        x0, x1 = max(0, x - r), min(W, x + r + 1)
        local = traversible[y0:y1, x0:x1]
        if local.any():
            iy, ix = np.argwhere(local)[0]
            return y0 + int(iy), x0 + int(ix)
    return -1, -1


def _nearest_finite(dist: np.ndarray, y: int, x: int,
                    max_radius: int) -> tuple[int, int]:
    """Find a finite-distance cell near (y, x). (-1, -1) on miss."""
    H, W = dist.shape
    for r in range(1, max_radius + 1):
        y0, y1 = max(0, y - r), min(H, y + r + 1)
        x0, x1 = max(0, x - r), min(W, x + r + 1)
        local = dist[y0:y1, x0:x1]
        finite = np.isfinite(local)
        if finite.any():
            sub = np.where(finite, local, np.inf)
            iy, ix = np.unravel_index(int(np.argmin(sub)), sub.shape)
            return y0 + int(iy), x0 + int(ix)
    return -1, -1
