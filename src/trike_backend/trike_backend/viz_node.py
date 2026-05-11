#!/usr/bin/env python3
"""Reliable, RViz-free 2D top-down viewer for the trike SLAM stack.

Subscribes:
- /trike/trajectory       (Path, green)
- /trike/gps_eval         (Path, red)
- /trike/lidar_odom       (Odometry, yellow trail — drift baseline)
- /trike/landmark_map     (MarkerArray, colored dots with labels)
- /velodyne_points        (PointCloud2, light grey scatter, latest scan only)

Renders a top-down (XY) plot in an OpenCV window. Auto-fits to all visible
content. No GL, no Qt — should be rock solid on any GPU.
"""
from __future__ import annotations

import glob
import math
import os
import threading

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import (
    QoSProfile, ReliabilityPolicy, HistoryPolicy, qos_profile_sensor_data,
)
from typing import Optional

from nav_msgs.msg import Path, Odometry
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2 as pc2
from visualization_msgs.msg import MarkerArray


class VizNode(Node):
    def __init__(self):
        super().__init__('viz_node')
        self.declare_parameter('window_size', 1200)
        self.declare_parameter('refresh_hz', 8.0)
        self.declare_parameter('lidar_decimate', 4)
        self.win_size = int(self.get_parameter('window_size').value)
        refresh = float(self.get_parameter('refresh_hz').value)
        self.lidar_decimate = int(self.get_parameter('lidar_decimate').value)

        self._lock = threading.Lock()
        self.traj_xy = np.zeros((0, 2))
        self.gps_xy = np.zeros((0, 2))
        self.odom_xy: list[tuple[float, float]] = []  # accumulated drift trail
        self.landmarks: dict[int, dict] = {}  # mid -> {x,y,cls,color}
        self.cloud_xy = np.zeros((0, 2))
        # Each entry: (ns, color_bgr, [(x1,y1,x2,y2), ...])
        self.edges: list[tuple[str, tuple[int, int, int], list]] = []

        be_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )

        self.create_subscription(Path, '/trike/trajectory',
                                 self.on_traj, be_qos)
        self.create_subscription(Path, '/trike/gps_eval',
                                 self.on_gps, be_qos)
        self.create_subscription(Odometry, '/trike/lidar_odom',
                                 self.on_odom, be_qos)
        self.create_subscription(MarkerArray, '/trike/landmark_map',
                                 self.on_markers, be_qos)
        self.create_subscription(PointCloud2, '/velodyne_points',
                                 self.on_cloud, qos_profile_sensor_data)

        self._window_name = 'Trike SLAM (top-down)'
        cv2.namedWindow(self._window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self._window_name, self.win_size, self.win_size)
        self._last_canvas: Optional[np.ndarray] = None

        self.create_timer(1.0 / max(refresh, 0.5), self._render)
        self.get_logger().info(
            f'viz_node up — window "{self._window_name}" '
            f'({self.win_size}x{self.win_size})'
        )

    # ---------- callbacks ----------
    def on_traj(self, msg: Path):
        xy = np.array(
            [[p.pose.position.x, p.pose.position.y] for p in msg.poses],
            dtype=np.float64,
        ) if msg.poses else np.zeros((0, 2))
        with self._lock:
            self.traj_xy = xy

    def on_gps(self, msg: Path):
        xy = np.array(
            [[p.pose.position.x, p.pose.position.y] for p in msg.poses],
            dtype=np.float64,
        ) if msg.poses else np.zeros((0, 2))
        with self._lock:
            self.gps_xy = xy

    def on_odom(self, msg: Odometry):
        with self._lock:
            self.odom_xy.append(
                (msg.pose.pose.position.x, msg.pose.pose.position.y)
            )
            if len(self.odom_xy) > 5000:
                self.odom_xy = self.odom_xy[-5000:]

    def on_markers(self, msg: MarkerArray):
        with self._lock:
            for m in msg.markers:
                # We use SPHERE markers for landmarks; ignore the TEXT_VIEW_FACING
                # twins (their ns ends with '_label').
                if m.ns.endswith('_label'):
                    continue
                self.landmarks[m.id] = {
                    'x': m.pose.position.x,
                    'y': m.pose.position.y,
                    'cls': m.ns,
                    'color': (
                        int(m.color.b * 255),
                        int(m.color.g * 255),
                        int(m.color.r * 255),
                    ),
                }

    def on_edges(self, msg: MarkerArray):
        edges = []
        for m in msg.markers:
            color_bgr = (
                int(m.color.b * 255),
                int(m.color.g * 255),
                int(m.color.r * 255),
            )
            segs = []
            pts = m.points
            for i in range(0, len(pts) - 1, 2):
                segs.append((pts[i].x, pts[i].y, pts[i+1].x, pts[i+1].y))
            edges.append((m.ns, color_bgr, segs))
        with self._lock:
            self.edges = edges

    def on_cloud(self, msg: PointCloud2):
        try:
            s = pc2.read_points(msg, field_names=('x', 'y', 'z'),
                                skip_nans=True)
            if s.size == 0:
                return
            xy = np.stack([s['x'], s['y']], axis=-1).astype(np.float64)
            if self.lidar_decimate > 1:
                xy = xy[::self.lidar_decimate]
            with self._lock:
                self.cloud_xy = xy
        except Exception:
            pass

    # ---------- render ----------
    def _render(self):
        with self._lock:
            traj = self.traj_xy.copy()
            gps = self.gps_xy.copy()
            odom = np.array(self.odom_xy, dtype=np.float64)
            cloud = self.cloud_xy.copy()
            landmarks = list(self.landmarks.values())

        canvas = np.full((self.win_size, self.win_size, 3), 30, dtype=np.uint8)

        # Determine plot bounds from all visible XY data.
        all_xy = []
        for arr in (traj, gps, odom, cloud):
            if arr.size:
                all_xy.append(arr.reshape(-1, 2))
        for L in landmarks:
            all_xy.append(np.array([[L['x'], L['y']]]))
        if not all_xy:
            cv2.putText(canvas, 'waiting for data...',
                        (40, self.win_size // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2,
                        cv2.LINE_AA)
            cv2.imshow(self._window_name, canvas)
            cv2.waitKey(1)
            return

        all_xy = np.vstack(all_xy)
        mn = all_xy.min(axis=0)
        mx = all_xy.max(axis=0)
        margin = 5.0
        mn -= margin
        mx += margin
        span = max(mx - mn)
        if span < 1e-3:
            span = 1.0
        # Square the bounds, centered on data centroid.
        c = (mn + mx) / 2.0
        half = span / 2.0
        mn = c - half
        mx = c + half

        def to_px(p):
            x, y = p
            # Map (x,y) in world → (px,py) in image. Y points up in world,
            # down in image, so flip.
            u = (x - mn[0]) / (mx[0] - mn[0]) * (self.win_size - 1)
            v = (1.0 - (y - mn[1]) / (mx[1] - mn[1])) * (self.win_size - 1)
            return int(u), int(v)

        # 1) Velodyne points (light grey)
        if cloud.size:
            for p in cloud:
                px, py = to_px(p)
                if 0 <= px < self.win_size and 0 <= py < self.win_size:
                    canvas[py, px] = (110, 110, 110)

        # 2) LiDAR-odom drift trail (yellow, thin)
        if odom.size >= 2:
            pts = np.array([to_px(p) for p in odom], dtype=np.int32)
            cv2.polylines(canvas, [pts], False, (40, 200, 220), 1, cv2.LINE_AA)

        # 3) GPS path (red)
        if gps.size >= 2:
            pts = np.array([to_px(p) for p in gps], dtype=np.int32)
            cv2.polylines(canvas, [pts], False, (40, 40, 255), 2, cv2.LINE_AA)

        # 4) SLAM trajectory (green, thicker)
        if traj.size >= 2:
            pts = np.array([to_px(p) for p in traj], dtype=np.int32)
            cv2.polylines(canvas, [pts], False, (60, 220, 60), 3, cv2.LINE_AA)
        # Current pose marker
        if traj.size:
            cur_px = to_px(traj[-1])
            cv2.circle(canvas, cur_px, 6, (60, 240, 60), -1, cv2.LINE_AA)
            cv2.circle(canvas, cur_px, 9, (255, 255, 255), 1, cv2.LINE_AA)

        # 5) Landmarks
        for L in landmarks:
            px = to_px((L['x'], L['y']))
            cv2.circle(canvas, px, 5, L['color'], -1, cv2.LINE_AA)
            cv2.putText(canvas, f"{L['cls']}",
                        (px[0] + 7, px[1] - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                        (240, 240, 240), 1, cv2.LINE_AA)

        # Legend / HUD
        hud_lines = [
            f'span: {span:.1f} m',
            f'traj poses: {len(traj)}',
            f'odom poses: {len(odom)}',
            f'gps poses : {len(gps)}',
            f'landmarks : {len(landmarks)}',
            'green=SLAM  yellow=lidar-odom (drift)  red=GPS (aligned)',
            'grey=lidar  colored dot=landmark',
        ]
        for i, s in enumerate(hud_lines):
            cv2.putText(canvas, s, (12, 22 + i * 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.50,
                        (220, 220, 220), 1, cv2.LINE_AA)

        cv2.imshow(self._window_name, canvas)
        cv2.waitKey(1)
        self._last_canvas = canvas

    def save_final_map(self) -> None:
        """Save the latest top-down canvas to the most recent backend run dir."""
        if self._last_canvas is None:
            return
        runs_root = os.environ.get(
            'TRIKE_MAPS_ROOT', os.path.join(os.getcwd(), 'maps')
        )
        run_dirs = sorted(glob.glob(os.path.join(runs_root, 'run_*')))
        if not run_dirs:
            return
        out = os.path.join(run_dirs[-1], 'final_map.png')
        try:
            cv2.imwrite(out, self._last_canvas)
            self.get_logger().info(f'final top-down saved to {out}')
        except Exception as e:
            self.get_logger().warn(f'imwrite failed: {e}')


def main(args=None):
    rclpy.init(args=args)
    node = VizNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            node.save_final_map()
        except Exception:
            pass
        try:
            cv2.destroyAllWindows()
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
