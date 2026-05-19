#!/usr/bin/env python3
"""Single-agent occupancy + semantic grid mapper.

Subscribes to synced RGB+Depth+CameraInfo from a D455 via realsense-ros,
looks up the world->camera_optical TF (Vicon or RTAB-Map), runs YOLO-World
for open-vocab detections and MobileSAM for masks, then updates a
17-channel top-down grid: channel 0 occupancy (log-odds), channels 1..N
one-hot semantic hits.

Publishes:
    /map/occupancy         nav_msgs/OccupancyGrid
    /map/semantic_id       sensor_msgs/Image (mono8, argmax of semantic channels; 0=unknown)
    /map/semantic_vis      sensor_msgs/Image (rgb8, colored for RViz)
    /map/semantic_cloud    sensor_msgs/PointCloud2 (colored 3D overlay)
    /map/targets           visualization_msgs/MarkerArray
                           — one CYLINDER + ARROW + TEXT per tracked object
                             instance; namespace encodes category, id is stable
                             across frames.
    /map/target_poses      geometry_msgs/PoseArray
                           — approach poses (where the robot should stand,
                             oriented toward the object) for NavigateToPose.
"""
from __future__ import annotations

import os
import time
from typing import Optional

import cv2
import numpy as np
import rclpy
import tf2_ros
import yaml
from cv_bridge import CvBridge
from geometry_msgs.msg import Pose, PoseArray, TransformStamped
from nav_msgs.msg import OccupancyGrid
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo, Image, PointCloud2, PointField
from sensor_msgs_py import point_cloud2
from visualization_msgs.msg import Marker, MarkerArray
import message_filters

SENSOR_QOS = QoSProfile(depth=5)
SENSOR_QOS.reliability = ReliabilityPolicy.BEST_EFFORT


def quat_to_rotmat(x: float, y: float, z: float, w: float) -> np.ndarray:
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array([
        [1 - 2 * (yy + zz), 2 * (xy - wz),     2 * (xz + wy)],
        [2 * (xy + wz),     1 - 2 * (xx + zz), 2 * (yz - wx)],
        [2 * (xz - wy),     2 * (yz + wx),     1 - 2 * (xx + yy)],
    ], dtype=np.float64)


def transform_to_matrix(t: TransformStamped) -> np.ndarray:
    tr = t.transform.translation
    q = t.transform.rotation
    M = np.eye(4, dtype=np.float64)
    M[:3, :3] = quat_to_rotmat(q.x, q.y, q.z, q.w)
    M[:3, 3] = [tr.x, tr.y, tr.z]
    return M


class SemanticMapper(Node):
    def __init__(self):
        super().__init__('semantic_mapper')

        # --- parameters -----------------------------------------------------
        self.declare_parameters(namespace='', parameters=[
            ('world_frame', 'map'),
            ('camera_optical_frame', 'camera_color_optical_frame'),
            ('rgb_topic', '/camera/color/image_raw'),
            ('depth_topic', '/camera/aligned_depth_to_color/image_raw'),
            ('info_topic', '/camera/color/camera_info'),
            ('sync_slop', 0.05),
            ('map_size_m', 12.0),
            ('resolution_m', 0.05),
            ('map_origin_xy', [-6.0, -6.0]),
            ('update_hz', 2.0),
            ('depth_scale', 0.001),
            ('depth_min_m', 0.3),
            ('depth_max_m', 6.0),
            ('depth_downsample', 2),
            ('yolo_conf', 0.5),
            ('yolo_iou', 0.5),
            ('min_mask_area_px', 100),
            # log-odds: tuned for proper raycast (less aggressive than original)
            ('l_occ', 0.7),
            ('l_free', -0.20),
            ('l_min', -2.0),
            ('l_max', 3.5),
            ('obstacle_threshold', 1.2),
            # obstacle height gate (meters, in world frame)
            ('obstacle_z_min', 0.15),
            ('obstacle_z_max', 1.5),
            # TF lookup: use latest-available (True) vs stamp-matched (False)
            ('use_latest_tf', True),
            ('tf_timeout', 0.2),
            ('yolo_weights', ''),
            ('mobilesam_weights', ''),
            ('device', 'cuda:0'),
            ('half_precision', True),
            ('categories_yaml', ''),
            ('log_detections', False),
            # --- semantic anti-bloom + target/obstacle split --------------
            # Erode SAM masks by N pixels before projection (removes soft-
            # boundary bleed where depth is from the background).
            ('mask_erosion_px', 3),
            # Reject in-mask pixels whose depth deviates >X m from the mask
            # median depth (catches depth discontinuities at silhouette).
            ('mask_depth_tolerance_m', 0.25),
            # Cell becomes a "target" only after this many hits across frames
            # (temporal consensus — filters single-frame false positives).
            ('target_min_hits', 3),
            # OccupancyGrid cost stamped into target cells. Pick a value your
            # costmap treats as navigable-but-preferred-avoid (50 works with
            # Nav2 default lethal=99).
            ('target_cost_value', 50),
            # RGB colors for the tri-layer visualization.
            ('color_free',     [210, 210, 210]),
            ('color_obstacle', [40,  40,  40]),
            ('color_unknown',  [120, 120, 120]),
            # --- object-instance / object-nav params ----------------------
            # Min footprint of a target blob (m^2). Rejects lone speckles.
            ('min_target_area_m2', 0.03),
            # Approach-pose annulus around an object centroid (meters):
            # robot should stand at least _min, at most _max away.
            ('approach_min_dist_m', 0.6),
            ('approach_max_dist_m', 1.5),
            # Two detections of the same category within this distance are
            # considered the same physical instance (track continuity).
            ('instance_match_dist_m', 0.5),
            # EMA factor for smoothing tracked centroid (1.0 = no smoothing).
            ('instance_ema', 0.4),
            # Drop a track after this many ticks without a matching detection.
            ('instance_ttl_ticks', 10),
        ])
        g = self.get_parameter
        self.world_frame = g('world_frame').value
        self.cam_frame = g('camera_optical_frame').value
        self.res = float(g('resolution_m').value)
        self.size_m = float(g('map_size_m').value)
        self.origin = np.array(g('map_origin_xy').value, dtype=np.float64)
        self.grid_n = int(round(self.size_m / self.res))
        self.depth_scale = float(g('depth_scale').value)
        self.d_min = float(g('depth_min_m').value)
        self.d_max = float(g('depth_max_m').value)
        self.ds = int(g('depth_downsample').value)
        self.yolo_conf = float(g('yolo_conf').value)
        self.yolo_iou = float(g('yolo_iou').value)
        self.min_mask_px = int(g('min_mask_area_px').value)
        self.l_occ = float(g('l_occ').value)
        self.l_free = float(g('l_free').value)
        self.l_min = float(g('l_min').value)
        self.l_max = float(g('l_max').value)
        self.obs_thr = float(g('obstacle_threshold').value)
        self.obs_z_min = float(g('obstacle_z_min').value)
        self.obs_z_max = float(g('obstacle_z_max').value)
        self.use_latest_tf = bool(g('use_latest_tf').value)
        self.tf_timeout = float(g('tf_timeout').value)
        self.device = g('device').value
        self.half = bool(g('half_precision').value)
        self.log_detections = bool(g('log_detections').value)

        # --- anti-bloom + target params ------------------------------------
        self.erode_px = int(g('mask_erosion_px').value)
        self.mask_depth_tol = float(g('mask_depth_tolerance_m').value)
        self.target_min_hits = int(g('target_min_hits').value)
        self.target_cost = int(g('target_cost_value').value)
        self.color_free = np.array(g('color_free').value, dtype=np.uint8)
        self.color_obstacle = np.array(g('color_obstacle').value, dtype=np.uint8)
        self.color_unknown = np.array(g('color_unknown').value, dtype=np.uint8)

        # Structuring element built once; odd kernel size for symmetric erosion.
        if self.erode_px > 0:
            k = 2 * self.erode_px + 1
            self._erode_kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (k, k))
        else:
            self._erode_kernel = None

        # Object-instance / approach params
        self.min_target_area_m2 = float(g('min_target_area_m2').value)
        self.approach_min_m = float(g('approach_min_dist_m').value)
        self.approach_max_m = float(g('approach_max_dist_m').value)
        self.instance_match_dist_m = float(g('instance_match_dist_m').value)
        self.instance_ema = float(g('instance_ema').value)
        self.instance_ttl = int(g('instance_ttl_ticks').value)

        # Track bookkeeping: id -> {category_id, centroid_world(x,y),
        # area_m2, last_seen_tick, approach_pose(x,y,yaw) or None}
        self.tracks: dict = {}
        self.next_iid = 1
        self.tick_count = 0

        # --- categories -----------------------------------------------------
        cats_yaml = g('categories_yaml').value
        if cats_yaml and os.path.isfile(cats_yaml):
            with open(cats_yaml) as f:
                self.categories = yaml.safe_load(f)['categories']
        else:
            self.categories = [
                'chair', 'couch', 'bed', 'tv', 'refrigerator', 'microwave',
                'sink', 'toilet', 'dining table', 'potted plant', 'laptop',
                'book', 'bottle', 'cup', 'backpack', 'person',
            ]
        self.num_cats = len(self.categories)
        self.get_logger().info(f'Mapping {self.num_cats} categories: {self.categories}')

        # --- map tensors ----------------------------------------------------
        self.occ = np.zeros((self.grid_n, self.grid_n), dtype=np.float32)
        self.sem = np.zeros((self.num_cats, self.grid_n, self.grid_n), dtype=np.uint16)

        # --- models ---------------------------------------------------------
        self._load_models(g('yolo_weights').value, g('mobilesam_weights').value)

        # --- I/O ------------------------------------------------------------
        self.bridge = CvBridge()
        self.tf_buffer = tf2_ros.Buffer(cache_time=rclpy.duration.Duration(seconds=30.0))
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        self.rgb_sub = message_filters.Subscriber(
            self, Image, g('rgb_topic').value, qos_profile=SENSOR_QOS)
        self.depth_sub = message_filters.Subscriber(
            self, Image, g('depth_topic').value, qos_profile=SENSOR_QOS)
        self.info_sub = message_filters.Subscriber(
            self, CameraInfo, g('info_topic').value, qos_profile=SENSOR_QOS)
        self.sync = message_filters.ApproximateTimeSynchronizer(
            [self.rgb_sub, self.depth_sub, self.info_sub],
            queue_size=10,
            slop=float(g('sync_slop').value),
        )
        self.sync.registerCallback(self._rgbd_cb)

        self.occ_pub = self.create_publisher(OccupancyGrid, '/map/occupancy', 1)
        self.sem_pub = self.create_publisher(Image, '/map/semantic_id', 1)
        self.sem_vis_pub = self.create_publisher(Image, '/map/semantic_vis', 1)
        self.sem_pc_pub = self.create_publisher(PointCloud2, '/map/semantic_cloud', 1)
        # Per-instance target outputs for object-goal navigation.
        self.targets_pub = self.create_publisher(MarkerArray, '/map/targets', 1)
        self.target_poses_pub = self.create_publisher(PoseArray, '/map/target_poses', 1)

        # deterministic color lookup: index 0 = unknown (black), 1..N = categories
        np.random.seed(42)
        self.colors = np.random.randint(50, 255, size=(self.num_cats + 1, 3), dtype=np.uint8)
        self.colors[0] = [0, 0, 0]

        self._latest = None  # (rgb, depth, K, stamp)
        self.create_timer(1.0 / float(g('update_hz').value), self._tick)

        self.get_logger().info(
            f'SemanticMapper ready — {self.grid_n}x{self.grid_n} @ {self.res}m '
            f'({self.size_m}m x {self.size_m}m), device={self.device}, '
            f'use_latest_tf={self.use_latest_tf}'
        )

    # --------------------------- model loading -----------------------------
    def _load_models(self, yolo_path: str, sam_path: str):
        try:
            from ultralytics import YOLOWorld, SAM
        except ImportError as e:
            self.get_logger().fatal(f'ultralytics not installed: {e}')
            raise
        self.get_logger().info(f'Loading YOLO-World: {yolo_path}')
        self.yolo = YOLOWorld(yolo_path)
        self.yolo.set_classes(self.categories)
        self.get_logger().info(f'Loading MobileSAM: {sam_path}')
        self.sam = SAM(sam_path)
        self._warmup()

    def _warmup(self):
        dummy = np.zeros((480, 640, 3), dtype=np.uint8)
        _ = self.yolo.predict(dummy, conf=self.yolo_conf, iou=self.yolo_iou, verbose=False)
        self.get_logger().info('Model warmup complete.')

    # --------------------------- callbacks ---------------------------------
    def _rgbd_cb(self, rgb_msg: Image, depth_msg: Image, info_msg: CameraInfo):
        rgb = self.bridge.imgmsg_to_cv2(rgb_msg, desired_encoding='bgr8')
        depth = self.bridge.imgmsg_to_cv2(depth_msg, desired_encoding='passthrough')
        K = np.array(info_msg.k, dtype=np.float64).reshape(3, 3)
        self._latest = (rgb, depth, K, depth_msg.header.stamp)

    def _tick(self):
        if self._latest is None:
            return
        rgb, depth, K, stamp = self._latest

        # --- TF lookup: latest-available by default (avoids interpolation ghosts) ---
        try:
            if self.use_latest_tf:
                t = self.tf_buffer.lookup_transform(
                    self.world_frame, self.cam_frame,
                    rclpy.time.Time(),  # Time(0) = latest available
                    timeout=rclpy.duration.Duration(seconds=self.tf_timeout))
            else:
                t = self.tf_buffer.lookup_transform(
                    self.world_frame, self.cam_frame, stamp,
                    timeout=rclpy.duration.Duration(seconds=self.tf_timeout))
        except tf2_ros.TransformException as e:
            self.get_logger().warn(
                f'TF lookup failed: {e}', throttle_duration_sec=2.0)
            return
        T_wc = transform_to_matrix(t)

        t0 = time.time()
        boxes, cls_ids, confs = self._detect(rgb)
        masks = self._segment(rgb, boxes) if len(boxes) else None

        # align mask resolution to depth if SAM returns a different size
        if masks is not None:
            masks = self._align_masks(masks, depth.shape[:2])

        self._integrate(depth, K, T_wc, masks, cls_ids)
        self._publish(stamp)

        dt_ms = 1e3 * (time.time() - t0)
        if self.log_detections and len(boxes) > 0:
            det_str = ', '.join(
                f'{self.categories[c]}:{conf:.2f}'
                for c, conf in zip(cls_ids, confs)
                if 0 <= c < self.num_cats
            )
            self.get_logger().info(f'tick {len(boxes)} det [{det_str}] dt={dt_ms:.0f}ms')
        else:
            self.get_logger().info(
                f'tick {len(boxes)} det, dt={dt_ms:.0f}ms',
                throttle_duration_sec=2.0,
            )

    # --------------------------- perception --------------------------------
    def _detect(self, rgb_bgr: np.ndarray):
        res = self.yolo.predict(
            rgb_bgr, conf=self.yolo_conf, iou=self.yolo_iou,
            device=self.device, half=self.half, verbose=False,
        )[0]
        if res.boxes is None or len(res.boxes) == 0:
            return (np.zeros((0, 4), dtype=np.float32),
                    np.zeros((0,), dtype=np.int64),
                    np.zeros((0,), dtype=np.float32))
        xyxy = res.boxes.xyxy.cpu().numpy().astype(np.float32)
        cls = res.boxes.cls.cpu().numpy().astype(np.int64)
        conf = res.boxes.conf.cpu().numpy().astype(np.float32)
        return xyxy, cls, conf

    def _segment(self, rgb_bgr: np.ndarray, boxes_xyxy: np.ndarray) -> Optional[np.ndarray]:
        if len(boxes_xyxy) == 0:
            return None
        res = self.sam.predict(
            rgb_bgr, bboxes=boxes_xyxy, device=self.device, verbose=False,
        )[0]
        if res.masks is None:
            return None
        return res.masks.data.cpu().numpy().astype(bool)  # (N, H, W)

    def _align_masks(self, masks: np.ndarray, target_hw: tuple) -> np.ndarray:
        """Resize masks to match depth image resolution (nearest neighbor)."""
        H_tgt, W_tgt = target_hw
        if masks.shape[1] == H_tgt and masks.shape[2] == W_tgt:
            return masks
        resized = np.stack([
            cv2.resize(m.astype(np.uint8), (W_tgt, H_tgt),
                       interpolation=cv2.INTER_NEAREST).astype(bool)
            for m in masks
        ])
        return resized

    # --------------------------- grid update -------------------------------
    def _integrate(self, depth, K, T_wc, masks, cls_ids):
        # --- downsample depth ---
        if self.ds > 1:
            depth_ds = depth[::self.ds, ::self.ds]
            K_ds = K.copy()
            K_ds[0, 0] /= self.ds; K_ds[1, 1] /= self.ds
            K_ds[0, 2] /= self.ds; K_ds[1, 2] /= self.ds
        else:
            depth_ds = depth
            K_ds = K

        H, W = depth_ds.shape
        z = depth_ds.astype(np.float32) * self.depth_scale
        valid = (z > self.d_min) & (z < self.d_max)
        if not valid.any():
            return

        fx, fy, cx, cy = K_ds[0, 0], K_ds[1, 1], K_ds[0, 2], K_ds[1, 2]
        vs, us = np.where(valid)
        zc = z[vs, us]
        xc = (us - cx) * zc / fx
        yc = (vs - cy) * zc / fy
        pts_c = np.stack([xc, yc, zc, np.ones_like(zc)], axis=0)
        pts_w = (T_wc @ pts_c)[:3].T  # (N, 3)

        # --- camera origin in grid (float) ---
        cam_w = T_wc[:3, 3]
        cam_gx = (cam_w[0] - self.origin[0]) / self.res
        cam_gy = (cam_w[1] - self.origin[1]) / self.res

        # --- hit endpoints in grid coords (float, for raycast) ---
        hit_gx_f = (pts_w[:, 0] - self.origin[0]) / self.res
        hit_gy_f = (pts_w[:, 1] - self.origin[1]) / self.res
        z_w = pts_w[:, 2]

        # height gate for obstacle classification (floor & ceiling excluded)
        is_obs_height = (z_w > self.obs_z_min) & (z_w < self.obs_z_max)

        # --- vectorized raycast: sample S points along each ray ---
        dx = hit_gx_f - cam_gx
        dy = hit_gy_f - cam_gy
        ray_len = np.maximum(np.abs(dx), np.abs(dy))  # Chebyshev distance in cells
        if ray_len.size == 0 or not np.isfinite(ray_len).any():
            return
        S = int(np.ceil(np.nanmax(ray_len))) + 1
        S = max(2, min(S, int(self.size_m / self.res)))

        # t in [0, 1), EXCLUDING the endpoint so we don't mark hits as free
        t = np.linspace(0.0, 1.0, S, endpoint=False, dtype=np.float32)  # (S,)
        sample_x = cam_gx + np.outer(dx, t)  # (N, S)
        sample_y = cam_gy + np.outer(dy, t)

        sx = np.floor(sample_x).astype(np.int32).ravel()
        sy = np.floor(sample_y).astype(np.int32).ravel()
        in_grid = (sx >= 0) & (sx < self.grid_n) & (sy >= 0) & (sy < self.grid_n)
        sx = sx[in_grid]; sy = sy[in_grid]

        # deduplicate free-space cells so one tick adds at most 1 free vote per cell
        if sx.size > 0:
            flat = sy.astype(np.int64) * self.grid_n + sx.astype(np.int64)
            uniq = np.unique(flat)
            uy, ux = np.divmod(uniq, self.grid_n)
            self.occ[uy, ux] = np.clip(
                self.occ[uy, ux] + self.l_free, self.l_min, self.l_max)

        # --- occupancy hits: only height-gated endpoints, deduplicated ---
        hit_gx = hit_gx_f.astype(np.int32)
        hit_gy = hit_gy_f.astype(np.int32)
        ok = ((hit_gx >= 0) & (hit_gx < self.grid_n) &
              (hit_gy >= 0) & (hit_gy < self.grid_n) & is_obs_height)
        if ok.any():
            obs_gx = hit_gx[ok]; obs_gy = hit_gy[ok]
            flat_hit = np.unique(
                obs_gy.astype(np.int64) * self.grid_n + obs_gx.astype(np.int64))
            hy, hx = np.divmod(flat_hit, self.grid_n)
            self.occ[hy, hx] = np.clip(
                self.occ[hy, hx] + self.l_occ, self.l_min, self.l_max)

        # --- semantic update ---------------------------------------------
        # Anti-bloom strategy (all three layers, cheap on Jetson):
        #  (1) Morphological erosion of the mask removes the 1–N pixel
        #      "soft rim" where SAM leaks onto background — that rim is the
        #      main source of bloat because its depth comes from *behind*
        #      the object.
        #  (2) Per-mask depth-median filter: reject in-mask pixels whose zc
        #      deviates >mask_depth_tol from the mask median. Catches the
        #      remaining background bleed-through (e.g. chair legs where
        #      depth jumps to the wall between the struts).
        #  (3) Temporal consensus (target_min_hits) is enforced downstream
        #      in _publish — here we just accumulate hit counts.
        if masks is None or len(cls_ids) == 0:
            return

        # downsample masks to match depth_ds
        masks_ds = masks[:, ::self.ds, ::self.ds] if self.ds > 1 else masks

        # pixels whose endpoint lands in-grid (semantics don't require height gate —
        # objects on tables/floor should still register; change to `ok` if you prefer)
        all_ok = ((hit_gx >= 0) & (hit_gx < self.grid_n) &
                  (hit_gy >= 0) & (hit_gy < self.grid_n))

        for m, c in zip(masks_ds, cls_ids):
            if c < 0 or c >= self.num_cats:
                continue
            if m.shape != depth_ds.shape:
                continue

            # (1) erode the mask — single cv2 call, ~sub-ms on Orin
            if self._erode_kernel is not None:
                m_u8 = m.astype(np.uint8)
                m_eroded = cv2.erode(
                    m_u8, self._erode_kernel, iterations=1).astype(bool)
            else:
                m_eroded = m

            if int(m_eroded.sum()) < self.min_mask_px:
                continue

            # in-mask pixels that also have valid depth (via vs/us indexing)
            in_mask = m_eroded[vs, us]
            if not np.any(in_mask):
                continue

            # (2) depth-consistency gate around mask median
            if self.mask_depth_tol > 0.0:
                median_d = float(np.median(zc[in_mask]))
                depth_consistent = np.abs(zc - median_d) <= self.mask_depth_tol
                pix = in_mask & depth_consistent & all_ok
            else:
                pix = in_mask & all_ok

            if not np.any(pix):
                continue

            sel_gx = hit_gx[pix]; sel_gy = hit_gy[pix]
            sel = np.unique(
                sel_gy.astype(np.int64) * self.grid_n + sel_gx.astype(np.int64))
            sy2, sx2 = np.divmod(sel, self.grid_n)
            self.sem[c, sy2, sx2] = np.minimum(
                self.sem[c, sy2, sx2].astype(np.int32) + 1, 65535
            ).astype(np.uint16)

    # --------------------------- publish -----------------------------------
    def _publish(self, _stamp):
        # Use node clock for all stamps — avoids RViz rejecting stale depth
        # timestamps, which causes the map to appear then immediately vanish.
        now = self.get_clock().now().to_msg()

        # --- derive the three mutually exclusive cell classes --------------
        # is_free:   log-odds clearly negative
        # is_obs:    log-odds above the obstacle threshold
        # is_target: enough semantic hits accumulated across frames
        #            (temporal consensus = single-frame FPs are ignored)
        total_hits = self.sem.sum(axis=0)
        is_target = total_hits >= self.target_min_hits
        is_free = self.occ < -0.5
        is_obs = self.occ > self.obs_thr
        # Targets override hard-obstacle status so the planner can still
        # approach them. A "chair" cell stays navigable-but-costed; only
        # untagged obstacles remain lethal.
        is_static_obs = is_obs & ~is_target

        # --- occupancy grid -------------------------------------------------
        # -1 unknown, 0 free, target_cost target, 100 lethal (static obstacle)
        occ_int = np.full(self.occ.shape, -1, dtype=np.int8)
        occ_int[is_free] = 0
        occ_int[is_static_obs] = 100
        occ_int[is_target] = np.int8(self.target_cost)

        og = OccupancyGrid()
        og.header.stamp = now
        og.header.frame_id = self.world_frame
        og.info.resolution = self.res
        og.info.width = self.grid_n
        og.info.height = self.grid_n
        og.info.origin.position.x = float(self.origin[0])
        og.info.origin.position.y = float(self.origin[1])
        og.info.origin.orientation.w = 1.0
        og.data = occ_int.flatten().tolist()
        self.occ_pub.publish(og)

        # --- semantic ID image (argmax over hit counts, 0 = unknown) -------
        # Gate by target_min_hits so transient detections don't show up as IDs.
        sem_id = np.where(
            is_target,
            self.sem.argmax(axis=0).astype(np.uint8) + 1,
            0,
        ).astype(np.uint8)

        # Raw IDs for planner / goal selector
        sem_msg = self.bridge.cv2_to_imgmsg(sem_id, encoding='mono8')
        sem_msg.header.stamp = now
        sem_msg.header.frame_id = self.world_frame
        self.sem_pub.publish(sem_msg)

        # --- tri-layer RGB visualization for RViz --------------------------
        # Paint in order unknown -> free -> static-obstacle -> target so the
        # target layer wins wherever a semantic ID exists.
        sem_color = np.empty((self.grid_n, self.grid_n, 3), dtype=np.uint8)
        sem_color[...] = self.color_unknown
        sem_color[is_free] = self.color_free
        sem_color[is_static_obs] = self.color_obstacle
        if is_target.any():
            ty, tx = np.where(is_target)
            sem_color[ty, tx] = self.colors[sem_id[ty, tx]]

        vis_msg = self.bridge.cv2_to_imgmsg(sem_color, encoding='rgb8')
        vis_msg.header.stamp = now
        vis_msg.header.frame_id = self.world_frame
        self.sem_vis_pub.publish(vis_msg)

        # --- colored PointCloud for 3D RViz overlay (targets only) --------
        y_idx, x_idx = np.where(is_target)
        if len(y_idx) > 0:
            world_x = self.origin[0] + (x_idx * self.res) + (self.res / 2.0)
            world_y = self.origin[1] + (y_idx * self.res) + (self.res / 2.0)
            world_z = np.full_like(world_x, 0.05)  # hover slightly above ground

            colors_rgb = self.colors[sem_id[y_idx, x_idx]]
            r = colors_rgb[:, 0].astype(np.uint32)
            g = colors_rgb[:, 1].astype(np.uint32)
            b = colors_rgb[:, 2].astype(np.uint32)
            rgb_packed = (r << 16) | (g << 8) | b

            fields = [
                PointField(name='x', offset=0, datatype=PointField.FLOAT32, count=1),
                PointField(name='y', offset=4, datatype=PointField.FLOAT32, count=1),
                PointField(name='z', offset=8, datatype=PointField.FLOAT32, count=1),
                PointField(name='rgb', offset=12, datatype=PointField.UINT32, count=1),
            ]
            points = list(zip(world_x, world_y, world_z, rgb_packed))
            # reuse sem_msg header (already has now stamp + frame_id)
            pc_msg = point_cloud2.create_cloud(sem_msg.header, fields, points)
            self.sem_pc_pub.publish(pc_msg)

        # --- per-instance object-nav layer -------------------------------
        self.tick_count += 1
        raw = self._find_instances()
        self._update_tracks(raw, self.tick_count)
        self._publish_targets(now)

    # --------------------------- object-nav layer --------------------------
    def _find_instances(self):
        """Per-category connected-components on the consensus target map.

        Uses `self.sem[c] >= target_min_hits` (same gate `_publish` uses
        for its target visualization) so what you see in RViz matches what
        the tracker consumes. Small blobs (<min_target_area_m2) are dropped.
        """
        raw = []
        min_area_px = int(np.ceil(self.min_target_area_m2 / (self.res ** 2)))
        for c in range(self.num_cats):
            binary = (self.sem[c] >= self.target_min_hits).astype(np.uint8)
            if binary.sum() < min_area_px:
                continue
            n, _labels, stats, centroids = cv2.connectedComponentsWithStats(
                binary, connectivity=8)
            for i in range(1, n):  # skip label 0 (background)
                area_px = int(stats[i, cv2.CC_STAT_AREA])
                if area_px < min_area_px:
                    continue
                cx_f, cy_f = float(centroids[i, 0]), float(centroids[i, 1])
                world_x = float(self.origin[0] + (cx_f + 0.5) * self.res)
                world_y = float(self.origin[1] + (cy_f + 0.5) * self.res)
                raw.append({
                    'category_id': int(c),
                    'centroid_world': (world_x, world_y),
                    'area_m2': area_px * (self.res ** 2),
                })
        return raw

    def _update_tracks(self, raw_instances, tick):
        """Greedy nearest-neighbor data association within each category.

        Keeps instance IDs stable across ticks as long as the centroid
        moves <instance_match_dist_m between frames. EMA-smooths the
        centroid to damp single-tick jitter. Unmatched tracks age out
        after instance_ttl ticks (handles occlusions / bad frames).
        """
        matched_raw = set()

        # Pass 1: try to match each existing track to a raw instance.
        for tid, track in self.tracks.items():
            best_j, best_d = -1, self.instance_match_dist_m
            tcx, tcy = track['centroid_world']
            for j, r in enumerate(raw_instances):
                if j in matched_raw or r['category_id'] != track['category_id']:
                    continue
                rcx, rcy = r['centroid_world']
                d = float(np.hypot(rcx - tcx, rcy - tcy))
                if d < best_d:
                    best_d, best_j = d, j
            if best_j >= 0:
                r = raw_instances[best_j]
                a = self.instance_ema
                track['centroid_world'] = (
                    a * r['centroid_world'][0] + (1 - a) * tcx,
                    a * r['centroid_world'][1] + (1 - a) * tcy,
                )
                track['area_m2'] = r['area_m2']
                track['last_seen'] = tick
                matched_raw.add(best_j)

        # Pass 2: unmatched raw instances become new tracks.
        for j, r in enumerate(raw_instances):
            if j in matched_raw:
                continue
            self.tracks[self.next_iid] = {
                'category_id': r['category_id'],
                'centroid_world': r['centroid_world'],
                'area_m2': r['area_m2'],
                'last_seen': tick,
                'approach_pose': None,
            }
            self.next_iid += 1

        # Pass 3: drop stale tracks.
        stale = [tid for tid, tr in self.tracks.items()
                 if tick - tr['last_seen'] > self.instance_ttl]
        for tid in stale:
            del self.tracks[tid]

    def _compute_approach_pose(self, centroid_world):
        """Pick the closest free cell to the centroid inside an annulus
        [approach_min_m, approach_max_m], yaw pointing at the centroid.
        Returns (x, y, yaw) or None if no valid approach cell exists
        (e.g. object is fully encircled by obstacles / unknown space).
        """
        cx = (centroid_world[0] - self.origin[0]) / self.res - 0.5
        cy = (centroid_world[1] - self.origin[1]) / self.res - 0.5

        is_free = self.occ < -0.5
        fy, fx = np.where(is_free)
        if fy.size == 0:
            return None

        dist_m = self.res * np.hypot(fy - cy, fx - cx)
        in_band = (dist_m >= self.approach_min_m) & (dist_m <= self.approach_max_m)
        if not in_band.any():
            return None

        # Closest valid free cell to the centroid.
        masked = np.where(in_band, dist_m, np.inf)
        k = int(np.argmin(masked))
        ay, ax = int(fy[k]), int(fx[k])
        approach_x = float(self.origin[0] + (ax + 0.5) * self.res)
        approach_y = float(self.origin[1] + (ay + 0.5) * self.res)
        yaw = float(np.arctan2(
            centroid_world[1] - approach_y,
            centroid_world[0] - approach_x,
        ))
        return (approach_x, approach_y, yaw)

    def _publish_targets(self, stamp):
        """Emit MarkerArray (RViz) + PoseArray (for a goal selector).

        Instance layout in MarkerArray per track:
          - CYLINDER @ centroid : object footprint (radius from area_m2)
          - ARROW    @ approach : where to stand, yaw toward centroid
          - TEXT     @ centroid : "<category>_<iid>" for human debugging
        DELETEALL is sent first so disappearing tracks don't linger.
        """
        ma = MarkerArray()
        pa = PoseArray()
        pa.header.stamp = stamp
        pa.header.frame_id = self.world_frame

        clear = Marker()
        clear.header.frame_id = self.world_frame
        clear.header.stamp = stamp
        clear.action = Marker.DELETEALL
        ma.markers.append(clear)

        for tid, track in self.tracks.items():
            c = track['category_id']
            cat_name = self.categories[c]
            col = self.colors[c + 1]
            r, g, b = float(col[0]) / 255, float(col[1]) / 255, float(col[2]) / 255
            cx_w, cy_w = track['centroid_world']
            radius = float(np.sqrt(max(track['area_m2'], 1e-6) / np.pi))

            # Footprint cylinder.
            m_cyl = Marker()
            m_cyl.header.frame_id = self.world_frame
            m_cyl.header.stamp = stamp
            m_cyl.ns = f'target_{cat_name}'
            m_cyl.id = tid
            m_cyl.type = Marker.CYLINDER
            m_cyl.action = Marker.ADD
            m_cyl.pose.position.x = cx_w
            m_cyl.pose.position.y = cy_w
            m_cyl.pose.position.z = 0.1
            m_cyl.pose.orientation.w = 1.0
            m_cyl.scale.x = max(2 * radius, 0.1)
            m_cyl.scale.y = max(2 * radius, 0.1)
            m_cyl.scale.z = 0.05
            m_cyl.color.r, m_cyl.color.g, m_cyl.color.b = r, g, b
            m_cyl.color.a = 0.55
            ma.markers.append(m_cyl)

            # Approach arrow + queue pose for NavigateToPose consumers.
            ap = self._compute_approach_pose(track['centroid_world'])
            track['approach_pose'] = ap
            if ap is not None:
                ax_w, ay_w, yaw = ap
                qz = float(np.sin(yaw / 2.0))
                qw = float(np.cos(yaw / 2.0))

                m_arr = Marker()
                m_arr.header.frame_id = self.world_frame
                m_arr.header.stamp = stamp
                m_arr.ns = f'approach_{cat_name}'
                m_arr.id = tid
                m_arr.type = Marker.ARROW
                m_arr.action = Marker.ADD
                m_arr.pose.position.x = ax_w
                m_arr.pose.position.y = ay_w
                m_arr.pose.position.z = 0.05
                m_arr.pose.orientation.z = qz
                m_arr.pose.orientation.w = qw
                m_arr.scale.x = 0.4   # shaft length
                m_arr.scale.y = 0.06  # shaft diameter
                m_arr.scale.z = 0.1   # head diameter
                m_arr.color.r, m_arr.color.g, m_arr.color.b = r, g, b
                m_arr.color.a = 1.0
                ma.markers.append(m_arr)

                pose = Pose()
                pose.position.x = ax_w
                pose.position.y = ay_w
                pose.orientation.z = qz
                pose.orientation.w = qw
                pa.poses.append(pose)

            # Label above centroid.
            m_txt = Marker()
            m_txt.header.frame_id = self.world_frame
            m_txt.header.stamp = stamp
            m_txt.ns = f'label_{cat_name}'
            m_txt.id = tid
            m_txt.type = Marker.TEXT_VIEW_FACING
            m_txt.action = Marker.ADD
            m_txt.pose.position.x = cx_w
            m_txt.pose.position.y = cy_w
            m_txt.pose.position.z = 0.35
            m_txt.pose.orientation.w = 1.0
            m_txt.scale.z = 0.18
            m_txt.color.r = m_txt.color.g = m_txt.color.b = 1.0
            m_txt.color.a = 1.0
            m_txt.text = f'{cat_name}_{tid}'
            ma.markers.append(m_txt)

        self.targets_pub.publish(ma)
        self.target_poses_pub.publish(pa)


def main():
    rclpy.init()
    node = SemanticMapper()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        try:
            rclpy.shutdown()
        except Exception:
            pass


if __name__ == '__main__':
    main()