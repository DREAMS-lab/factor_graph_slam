#!/usr/bin/env python3
"""2D occupancy grid mapper that runs alongside the SLAM stack.

Subscribes:
  /velodyne_points       sensor_msgs/PointCloud2  (raw LiDAR)
  /trike/landmark_map    visualization_msgs/MarkerArray (cached for PNG overlay)

Publishes:
  /trike/occupancy       nav_msgs/OccupancyGrid  (consumed by RViz Map display)

For each lidar scan we look up `map → velodyne` via tf2 (which now resolves
through backend_node's SLAM-corrected `map → odom`), transform points to
world XY, and update a 2D log-odds grid:
  - hit cells get += l_occ
  - approximate ray cells get -= l_free (15-sample line)
  - clamp to ±l_clamp

On shutdown we render `occupancy_with_landmarks.png` into the most recent
maps/run_*/ directory.
"""
from __future__ import annotations

import glob
import os
from typing import Optional

import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.qos import (
    QoSProfile, ReliabilityPolicy, HistoryPolicy, qos_profile_sensor_data,
)

from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2 as pc2
from nav_msgs.msg import OccupancyGrid
from visualization_msgs.msg import MarkerArray

import tf2_ros
from tf2_ros import Buffer, TransformListener
from rclpy.duration import Duration


def _quat_to_R(q) -> np.ndarray:
    x, y, z, w = q.x, q.y, q.z, q.w
    return np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - z*w),     2*(x*z + y*w)],
        [2*(x*y + z*w),     1 - 2*(x*x + z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w),     2*(y*z + x*w),     1 - 2*(x*x + y*y)],
    ])


def _tf_to_matrix(tf) -> np.ndarray:
    M = np.eye(4)
    M[:3, :3] = _quat_to_R(tf.transform.rotation)
    M[0, 3] = tf.transform.translation.x
    M[1, 3] = tf.transform.translation.y
    M[2, 3] = tf.transform.translation.z
    return M


class OccupancyNode(Node):
    def __init__(self):
        super().__init__('occupancy_node')

        # ---- params ----
        self.declare_parameter('resolution_m', 0.25)
        # Grid auto-grows in 25 m chunks whenever a hit lands outside it,
        # so these are just the *initial* size around origin. Set as small
        # as you like — memory only goes up as area is actually explored.
        self.declare_parameter('size_x_m', 100.0)
        self.declare_parameter('size_y_m', 100.0)
        self.declare_parameter('origin_x_m', -50.0)
        self.declare_parameter('origin_y_m', -50.0)
        self.declare_parameter('grow_margin_m', 25.0)
        self.declare_parameter('publish_period_s', 2.0)
        self.declare_parameter('max_range_m', 80.0)
        self.declare_parameter('decimate', 2)
        self.declare_parameter('l_occ', 0.85)
        self.declare_parameter('l_free', 0.4)
        self.declare_parameter('l_clamp', 5.0)
        self.declare_parameter('map_frame', 'map')
        self.declare_parameter('lidar_frame', 'velodyne')

        self.res = float(self.get_parameter('resolution_m').value)
        self.sx = float(self.get_parameter('size_x_m').value)
        self.sy = float(self.get_parameter('size_y_m').value)
        self.ox = float(self.get_parameter('origin_x_m').value)
        self.oy = float(self.get_parameter('origin_y_m').value)
        self.max_r = float(self.get_parameter('max_range_m').value)
        self.decimate = int(self.get_parameter('decimate').value)
        self.l_occ = float(self.get_parameter('l_occ').value)
        self.l_free = float(self.get_parameter('l_free').value)
        self.l_clamp = float(self.get_parameter('l_clamp').value)
        self.map_frame = self.get_parameter('map_frame').value
        self.lidar_frame = self.get_parameter('lidar_frame').value
        publish_period = float(self.get_parameter('publish_period_s').value)
        self.grow_margin = float(self.get_parameter('grow_margin_m').value)

        self.gw = int(round(self.sx / self.res))
        self.gh = int(round(self.sy / self.res))
        self.log_odds = np.zeros((self.gh, self.gw), dtype=np.float32)
        self._latest_landmarks: Optional[MarkerArray] = None
        # Latest sensor Z in world frame — used to offset the published
        # OccupancyGrid so it sits flat below the trajectory in RViz.
        self._latest_sensor_z: float = 0.0

        # ---- TF ----
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        # ---- I/O ----
        be_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )
        self.create_subscription(PointCloud2, '/velodyne_points',
                                 self.on_cloud, qos_profile_sensor_data)
        self.create_subscription(MarkerArray, '/trike/landmark_map',
                                 self.on_landmarks, be_qos)
        self.pub_grid = self.create_publisher(
            OccupancyGrid, '/trike/occupancy', be_qos
        )
        self.create_timer(publish_period, self.publish_grid)

        self._scans_processed = 0
        self.get_logger().info(
            f'occupancy_node up — grid {self.gw}x{self.gh} @ {self.res} m/cell, '
            f'origin=({self.ox:.1f},{self.oy:.1f})'
        )

    # ---- grid resizing ----
    def _ensure_bounds(self, x_min: float, x_max: float,
                       y_min: float, y_max: float) -> None:
        """Expand the grid so the given world rect fits, with grow_margin."""
        cur_x_min = self.ox
        cur_y_min = self.oy
        cur_x_max = self.ox + self.gw * self.res
        cur_y_max = self.oy + self.gh * self.res
        margin = self.grow_margin
        need_x_min = min(cur_x_min, x_min - margin)
        need_y_min = min(cur_y_min, y_min - margin)
        need_x_max = max(cur_x_max, x_max + margin)
        need_y_max = max(cur_y_max, y_max + margin)
        if (need_x_min == cur_x_min and need_y_min == cur_y_min
                and need_x_max == cur_x_max and need_y_max == cur_y_max):
            return
        # Snap new origin to res-aligned coords.
        new_ox = self.res * np.floor(need_x_min / self.res)
        new_oy = self.res * np.floor(need_y_min / self.res)
        new_gw = int(np.ceil((need_x_max - new_ox) / self.res))
        new_gh = int(np.ceil((need_y_max - new_oy) / self.res))
        # Allocate larger grid and copy old data in.
        new_grid = np.zeros((new_gh, new_gw), dtype=np.float32)
        dx = int(round((cur_x_min - new_ox) / self.res))
        dy = int(round((cur_y_min - new_oy) / self.res))
        new_grid[dy:dy + self.gh, dx:dx + self.gw] = self.log_odds
        self.log_odds = new_grid
        self.ox = float(new_ox)
        self.oy = float(new_oy)
        self.gw = new_gw
        self.gh = new_gh
        self.get_logger().info(
            f'grid grew → {self.gw}x{self.gh} cells '
            f'origin=({self.ox:.1f},{self.oy:.1f})  '
            f'size=({self.gw*self.res:.0f},{self.gh*self.res:.0f}) m'
        )

    # ---- callbacks ----
    def on_landmarks(self, msg: MarkerArray):
        self._latest_landmarks = msg

    def on_cloud(self, msg: PointCloud2):
        # Look up SLAM-corrected pose at the scan time.
        try:
            tf = self.tf_buffer.lookup_transform(
                self.map_frame, msg.header.frame_id,
                msg.header.stamp,
                timeout=Duration(seconds=0.2),
            )
        except Exception:
            # Fall back to latest available — happens on warm-up.
            try:
                tf = self.tf_buffer.lookup_transform(
                    self.map_frame, msg.header.frame_id, rclpy.time.Time()
                )
            except Exception:
                return

        T = _tf_to_matrix(tf)
        sensor_x = float(T[0, 3])
        sensor_y = float(T[1, 3])
        self._latest_sensor_z = float(T[2, 3])

        # Read XYZ, drop NaN, range gate.
        s = pc2.read_points(msg, field_names=('x', 'y', 'z'), skip_nans=True)
        if s.size == 0:
            return
        xyz = np.stack([s['x'], s['y'], s['z']], axis=-1).astype(np.float64)
        if self.decimate > 1:
            xyz = xyz[::self.decimate]
        r = np.linalg.norm(xyz, axis=1)
        keep = (r > 1.0) & (r < self.max_r)
        xyz = xyz[keep]
        if xyz.shape[0] == 0:
            return

        # Transform to world.
        ones = np.ones((xyz.shape[0], 1))
        ph = np.hstack([xyz, ones])
        world = (T @ ph.T).T[:, :2]  # only XY

        # Auto-grow the grid so every hit (and the sensor itself) fits.
        self._ensure_bounds(
            min(world[:, 0].min(), sensor_x),
            max(world[:, 0].max(), sensor_x),
            min(world[:, 1].min(), sensor_y),
            max(world[:, 1].max(), sensor_y),
        )

        # Cell indices for hits.
        ix = ((world[:, 0] - self.ox) / self.res).astype(np.int32)
        iy = ((world[:, 1] - self.oy) / self.res).astype(np.int32)
        in_grid = (
            (ix >= 0) & (ix < self.gw) & (iy >= 0) & (iy < self.gh)
        )
        ix, iy = ix[in_grid], iy[in_grid]

        if ix.size == 0:
            return

        # ---- free-space update (vectorised approx Bresenham) ----
        sx = (sensor_x - self.ox) / self.res
        sy = (sensor_y - self.oy) / self.res
        n_steps = 15
        ts = np.linspace(0.05, 0.95, n_steps)
        # Lines from (sx,sy) to (ix+0.5, iy+0.5) sampled at ts.
        ex = ix.astype(np.float64) + 0.5
        ey = iy.astype(np.float64) + 0.5
        # samples shape (n_pts, n_steps)
        fxs = sx + (ex[:, None] - sx) * ts[None, :]
        fys = sy + (ey[:, None] - sy) * ts[None, :]
        fix = fxs.astype(np.int32).ravel()
        fiy = fys.astype(np.int32).ravel()
        valid = (
            (fix >= 0) & (fix < self.gw) & (fiy >= 0) & (fiy < self.gh)
        )
        np.subtract.at(self.log_odds, (fiy[valid], fix[valid]), self.l_free)

        # ---- hit update ----
        np.add.at(self.log_odds, (iy, ix), self.l_occ)

        # ---- clamp ----
        np.clip(self.log_odds, -self.l_clamp, self.l_clamp, out=self.log_odds)

        self._scans_processed += 1

    # ---- periodic publish ----
    def publish_grid(self):
        if self._scans_processed == 0:
            return
        msg = OccupancyGrid()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self.map_frame
        msg.info.resolution = self.res
        msg.info.width = self.gw
        msg.info.height = self.gh
        msg.info.origin.position.x = self.ox
        msg.info.origin.position.y = self.oy
        # Place the grid slightly below the latest sensor Z so it sits as a
        # ground plane under the trajectory in RViz instead of cutting
        # through it.
        msg.info.origin.position.z = self._latest_sensor_z - 1.0
        msg.info.origin.orientation.w = 1.0

        # log-odds → 0..100 occupancy
        occ = np.full((self.gh, self.gw), -1, dtype=np.int8)
        free = self.log_odds < -0.1
        full = self.log_odds > 0.1
        # Scale full cells from 50..100 by log-odds magnitude, cap at 100.
        scaled = np.clip(
            50 + (self.log_odds[full] / self.l_clamp) * 50, 50, 100
        ).astype(np.int8)
        occ[full] = scaled
        occ[free] = 0
        msg.data = occ.flatten().tolist()
        self.pub_grid.publish(msg)

    # ---- shutdown PNG ----
    def save_png(self):
        if self._scans_processed == 0:
            return
        try:
            import cv2
        except Exception:
            self.get_logger().warn('cv2 missing; skipping PNG dump')
            return

        runs_root = os.environ.get(
            'TRIKE_MAPS_ROOT', os.path.join(os.getcwd(), 'maps')
        )
        run_dirs = sorted(glob.glob(os.path.join(runs_root, 'run_*')))
        if not run_dirs:
            return
        out = os.path.join(run_dirs[-1], 'occupancy_with_landmarks.png')

        # Render greyscale: white=free, black=occupied, mid-grey=unknown.
        grey = np.full((self.gh, self.gw), 200, dtype=np.uint8)
        free = self.log_odds < -0.1
        full = self.log_odds > 0.1
        intensity = np.clip(
            255 - (self.log_odds[full] / self.l_clamp) * 255, 0, 200
        ).astype(np.uint8)
        grey[full] = intensity
        grey[free] = 255

        # Crop to the populated region for a tighter image.
        nz = np.argwhere(self.log_odds != 0)
        if nz.size == 0:
            return
        y0, x0 = nz.min(axis=0)
        y1, x1 = nz.max(axis=0) + 1
        pad = 30
        y0 = max(0, y0 - pad); x0 = max(0, x0 - pad)
        y1 = min(self.gh, y1 + pad); x1 = min(self.gw, x1 + pad)
        view = grey[y0:y1, x0:x1]
        bgr = cv2.cvtColor(view, cv2.COLOR_GRAY2BGR)
        # Flip Y so up=north for human reading.
        bgr = cv2.flip(bgr, 0)

        # Overlay landmarks.
        if self._latest_landmarks is not None:
            crop_h = view.shape[0]
            for m in self._latest_landmarks.markers:
                if m.ns.endswith('_label'):
                    continue
                wx = m.pose.position.x
                wy = m.pose.position.y
                gx = int((wx - self.ox) / self.res) - x0
                gy = int((wy - self.oy) / self.res) - y0
                gy = crop_h - 1 - gy  # flip
                if not (0 <= gx < view.shape[1] and 0 <= gy < view.shape[0]):
                    continue
                color = (
                    int(m.color.b * 255),
                    int(m.color.g * 255),
                    int(m.color.r * 255),
                )
                cv2.circle(bgr, (gx, gy), 4, color, -1, cv2.LINE_AA)
                cv2.putText(bgr, m.ns, (gx + 5, gy - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.35,
                            (50, 50, 50), 1, cv2.LINE_AA)

        try:
            cv2.imwrite(out, bgr)
            self.get_logger().info(f'occupancy PNG saved to {out}')
        except Exception as e:
            self.get_logger().warn(f'imwrite failed: {e}')


def main(args=None):
    rclpy.init(args=args)
    node = OccupancyNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            node.save_png()
        except Exception:
            pass
        try:
            node.destroy_node()
        except Exception:
            pass
        try:
            rclpy.shutdown()
        except Exception:
            pass


if __name__ == '__main__':
    main()
