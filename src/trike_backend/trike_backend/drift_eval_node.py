"""Compare the SLAM trajectory against the GPS-eval trajectory.

Subscribes
----------
/trike/trajectory  nav_msgs/Path  (SLAM, green)
/trike/gps_eval    nav_msgs/Path  (GPS rendered into the same map frame)

Publishes
---------
/trike/drift_arrows  visualization_msgs/MarkerArray
    A LINE_LIST connecting each SLAM pose to its time-nearest GPS pose plus
    a TEXT marker at the latest SLAM pose showing the current 3D error.
/trike/drift_stats   std_msgs/Float32MultiArray
    [err_2d_now, err_z_now, err_3d_now, rmse_2d, rmse_3d, max_3d, n_pairs]

Side effects
------------
Appends one JSON object per matched pair to
    $TRIKE_MAPS_ROOT/run_*/drift.jsonl
The newest run_* directory at startup is used. If none exists a new
run_<stamp> directory is created so the node runs standalone.

All thresholds and timings are ROS parameters; nothing is hardcoded.
"""
import glob
import json
import os
import time
from typing import List, Optional, Tuple

import numpy as np
import rclpy
from geometry_msgs.msg import Point
from nav_msgs.msg import Path
from rclpy.node import Node
from std_msgs.msg import ColorRGBA, Float32MultiArray, Header
from visualization_msgs.msg import Marker, MarkerArray


def _stamp_to_sec(stamp) -> float:
    return float(stamp.sec) + float(stamp.nanosec) * 1e-9


def _pose_xyz(p) -> Tuple[float, float, float]:
    return float(p.pose.position.x), float(p.pose.position.y), float(p.pose.position.z)


def _color(err: float, scale: float) -> ColorRGBA:
    """Green for small error, red for large; saturates at `scale` metres."""
    t = max(0.0, min(1.0, err / max(scale, 1e-6)))
    return ColorRGBA(r=float(t), g=float(1.0 - t), b=0.0, a=0.8)


class DriftEval(Node):
    def __init__(self) -> None:
        super().__init__('drift_eval_node')

        self.declare_parameter('eval_period_s', 0.5)
        self.declare_parameter('match_tolerance_s', 0.10)
        self.declare_parameter('color_saturation_m', 3.0)
        self.declare_parameter('frame_id', 'map')
        self.declare_parameter('jsonl_name', 'drift.jsonl')
        self.declare_parameter(
            'map_root',
            os.environ.get('TRIKE_MAPS_ROOT', os.path.join(os.getcwd(), 'maps')),
        )

        self._slam: Optional[Path] = None
        self._gps: Optional[Path] = None

        self.create_subscription(Path, '/trike/trajectory', self._on_slam, 10)
        self.create_subscription(Path, '/trike/gps_eval', self._on_gps, 10)

        self.pub_arrows = self.create_publisher(
            MarkerArray, '/trike/drift_arrows', 10
        )
        self.pub_stats = self.create_publisher(
            Float32MultiArray, '/trike/drift_stats', 10
        )

        period = float(self.get_parameter('eval_period_s').value)
        self.create_timer(period, self._tick)

        # Running stats across the run.
        self._sum_sq_2d = 0.0
        self._sum_sq_3d = 0.0
        self._max_3d = 0.0
        self._n = 0

        # JSONL file. Use the newest run_* if backend created one, else mint one.
        map_root = str(self.get_parameter('map_root').value)
        os.makedirs(map_root, exist_ok=True)
        runs = sorted(glob.glob(os.path.join(map_root, 'run_*')))
        run_dir = runs[-1] if runs else os.path.join(
            map_root, 'run_' + time.strftime('%Y%m%d_%H%M%S')
        )
        os.makedirs(run_dir, exist_ok=True)
        jsonl_name = str(self.get_parameter('jsonl_name').value)
        self._jsonl_path = os.path.join(run_dir, jsonl_name)
        self._jsonl = open(self._jsonl_path, 'a', buffering=1)
        self.get_logger().info(f'drift log: {self._jsonl_path}')

    # ------------------------------------------------------------------ callbacks
    def _on_slam(self, msg: Path) -> None:
        self._slam = msg

    def _on_gps(self, msg: Path) -> None:
        self._gps = msg

    # ------------------------------------------------------------------ main loop
    def _tick(self) -> None:
        if self._slam is None or self._gps is None:
            return
        if not self._slam.poses or not self._gps.poses:
            return

        tol = float(self.get_parameter('match_tolerance_s').value)
        scale = float(self.get_parameter('color_saturation_m').value)
        frame = str(self.get_parameter('frame_id').value)

        gps_t = np.array([_stamp_to_sec(p.header.stamp) for p in self._gps.poses])
        gps_xyz = np.array([_pose_xyz(p) for p in self._gps.poses])

        pairs: List[Tuple[float, np.ndarray, np.ndarray, float, float, float]] = []
        for sp in self._slam.poses:
            ts = _stamp_to_sec(sp.header.stamp)
            if gps_t.size == 0:
                continue
            j = int(np.argmin(np.abs(gps_t - ts)))
            if abs(gps_t[j] - ts) > tol:
                continue
            s_xyz = np.array(_pose_xyz(sp))
            g_xyz = gps_xyz[j]
            d = s_xyz - g_xyz
            err_2d = float(np.hypot(d[0], d[1]))
            err_z = float(d[2])
            err_3d = float(np.linalg.norm(d))
            pairs.append((ts, s_xyz, g_xyz, err_2d, err_z, err_3d))

        if not pairs:
            return

        self._publish_arrows(pairs, frame, scale)
        self._publish_stats(pairs)
        self._log_pairs(pairs)

    # ------------------------------------------------------------------ outputs
    def _publish_arrows(
        self,
        pairs,
        frame: str,
        scale: float,
    ) -> None:
        now = self.get_clock().now().to_msg()
        header = Header(stamp=now, frame_id=frame)

        lines = Marker()
        lines.header = header
        lines.ns = 'drift_lines'
        lines.id = 0
        lines.type = Marker.LINE_LIST
        lines.action = Marker.ADD
        lines.scale.x = 0.05  # line width metres
        lines.pose.orientation.w = 1.0

        for _, s_xyz, g_xyz, _, _, err_3d in pairs:
            lines.points.append(Point(x=float(s_xyz[0]), y=float(s_xyz[1]), z=float(s_xyz[2])))
            lines.points.append(Point(x=float(g_xyz[0]), y=float(g_xyz[1]), z=float(g_xyz[2])))
            c = _color(err_3d, scale)
            lines.colors.append(c)
            lines.colors.append(c)

        _, s_last, _, _, _, e_last = pairs[-1]
        text = Marker()
        text.header = header
        text.ns = 'drift_text'
        text.id = 1
        text.type = Marker.TEXT_VIEW_FACING
        text.action = Marker.ADD
        text.pose.position.x = float(s_last[0])
        text.pose.position.y = float(s_last[1])
        text.pose.position.z = float(s_last[2]) + 1.0
        text.pose.orientation.w = 1.0
        text.scale.z = 0.6
        text.color = ColorRGBA(r=1.0, g=1.0, b=1.0, a=1.0)
        text.text = f'drift: {e_last:.2f} m'

        self.pub_arrows.publish(MarkerArray(markers=[lines, text]))

    def _publish_stats(self, pairs) -> None:
        for _, _, _, err_2d, _, err_3d in pairs[-len(pairs):]:
            self._sum_sq_2d += err_2d * err_2d
            self._sum_sq_3d += err_3d * err_3d
            self._max_3d = max(self._max_3d, err_3d)
            self._n += 1

        _, _, _, e2_now, ez_now, e3_now = pairs[-1]
        rmse_2d = float(np.sqrt(self._sum_sq_2d / max(1, self._n)))
        rmse_3d = float(np.sqrt(self._sum_sq_3d / max(1, self._n)))

        msg = Float32MultiArray()
        msg.data = [
            float(e2_now), float(ez_now), float(e3_now),
            rmse_2d, rmse_3d, float(self._max_3d), float(self._n),
        ]
        self.pub_stats.publish(msg)

    def _log_pairs(self, pairs) -> None:
        for ts, s_xyz, g_xyz, err_2d, err_z, err_3d in pairs:
            row = {
                'stamp': ts,
                'slam': [float(s_xyz[0]), float(s_xyz[1]), float(s_xyz[2])],
                'gps':  [float(g_xyz[0]), float(g_xyz[1]), float(g_xyz[2])],
                'err_2d': err_2d,
                'err_z': err_z,
                'err_3d': err_3d,
            }
            self._jsonl.write(json.dumps(row) + '\n')

    # ------------------------------------------------------------------ shutdown
    def destroy_node(self) -> bool:
        try:
            self._jsonl.close()
        except Exception:
            pass
        return super().destroy_node()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = DriftEval()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
