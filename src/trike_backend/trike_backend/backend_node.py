#!/usr/bin/env python3
"""GTSAM iSAM2 backend for trike multimodal SLAM.

Inputs:
  /mavros/imu/data_raw   sensor_msgs/Imu        (preintegration spine)
  /trike/lidar_odom      nav_msgs/Odometry      (KISS-ICP between-factors)
  /trike/landmarks       vision_msgs/Detection3DArray (semantic landmark obs)
  /mavros/global_position/raw/fix  sensor_msgs/NavSatFix (HELD OUT for eval only)

Outputs:
  /trike/trajectory      nav_msgs/Path
  /trike/landmark_map    visualization_msgs/MarkerArray
  /trike/gps_eval        nav_msgs/Path  (GPS converted to a local ENU and rendered
                                         purely for visual sanity-checking)

Design notes:
- A keyframe is created on each lidar_odom message. IMU samples between
  consecutive keyframes are preintegrated and fed as an ImuFactor.
- KISS-ICP odom delta is also added as a BetweenFactorPose3 (acts as a strong
  motion prior; redundant with IMU but cheap).
- Landmarks are SmartProjectionFactor-style point landmarks. We model each
  observation as a 3D position measurement of the landmark from the current
  pose, in the LiDAR frame (which equals base_link in our extrinsics for v1).
"""
from __future__ import annotations

import math
import os
import csv
import time
import shutil
from collections import deque
from typing import Optional

import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.qos import (
    QoSProfile, ReliabilityPolicy, HistoryPolicy,
    qos_profile_sensor_data,
)

from sensor_msgs.msg import Imu, NavSatFix
from nav_msgs.msg import Odometry, Path
from geometry_msgs.msg import PoseStamped, Point
from vision_msgs.msg import Detection3DArray
from visualization_msgs.msg import Marker, MarkerArray
from geometry_msgs.msg import TransformStamped
from tf2_ros import TransformBroadcaster
from std_msgs.msg import ColorRGBA

import gtsam
from .factors import (
    symbol_pose, symbol_vel, symbol_bias, symbol_landmark,
    make_imu_params, bearing_range_from_xyz,
)


def stamp_to_sec(stamp) -> float:
    return float(stamp.sec) + float(stamp.nanosec) * 1e-9


def quat_to_R(q):
    x, y, z, w = q.x, q.y, q.z, q.w
    return np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - z*w),     2*(x*z + y*w)],
        [2*(x*y + z*w),     1 - 2*(x*x + z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w),     2*(y*z + x*w),     1 - 2*(x*x + y*y)],
    ])


def odom_to_pose3(msg: Odometry) -> gtsam.Pose3:
    p = msg.pose.pose.position
    q = msg.pose.pose.orientation
    R = gtsam.Rot3.Quaternion(q.w, q.x, q.y, q.z)
    return gtsam.Pose3(R, gtsam.Point3(p.x, p.y, p.z))


_LANDMARK_COLORS = [
    (0.85, 0.10, 0.10),
    (0.10, 0.70, 0.20),
    (0.10, 0.30, 0.95),
    (0.95, 0.75, 0.05),
    (0.65, 0.10, 0.85),
    (0.10, 0.85, 0.85),
    (0.95, 0.55, 0.10),
]


def color_for_class(cls: str) -> ColorRGBA:
    h = hash(cls) % len(_LANDMARK_COLORS)
    r, g, b = _LANDMARK_COLORS[h]
    return ColorRGBA(r=float(r), g=float(g), b=float(b), a=0.85)


class BackendNode(Node):
    def __init__(self):
        super().__init__('backend_node')

        self.declare_parameter('imu_topic', '/mavros/imu/data_raw')
        self.declare_parameter('odom_topic', '/trike/lidar_odom')
        self.declare_parameter('landmark_topic', '/trike/landmarks')
        self.declare_parameter('gps_topic', '/mavros/global_position/raw/fix')
        self.declare_parameter('map_frame', 'map')
        self.declare_parameter('base_frame', 'base_link')
        self.declare_parameter('lidar_frame', 'velodyne')
        self.declare_parameter('use_landmarks', True)
        self.declare_parameter('use_imu', True)

        self.map_frame = self.get_parameter('map_frame').value
        self.base_frame = self.get_parameter('base_frame').value
        self.lidar_frame = self.get_parameter('lidar_frame').value
        self.use_landmarks = bool(self.get_parameter('use_landmarks').value)
        self.use_imu = bool(self.get_parameter('use_imu').value)

        # Sensor topics from the bag (IMU, GPS) are recorded BEST_EFFORT/VOLATILE,
        # so we must subscribe with a matching profile or no messages arrive.
        # Internal topics from our own publishers (lidar odom, landmarks) use
        # RELIABLE.
        be_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=200,
        )

        self.create_subscription(Imu, self.get_parameter('imu_topic').value,
                                 self.on_imu, qos_profile_sensor_data)
        self.create_subscription(Odometry, self.get_parameter('odom_topic').value,
                                 self.on_odom, be_qos)
        self.create_subscription(Detection3DArray,
                                 self.get_parameter('landmark_topic').value,
                                 self.on_landmarks, be_qos)
        self.create_subscription(NavSatFix,
                                 self.get_parameter('gps_topic').value,
                                 self.on_gps, qos_profile_sensor_data)

        self.pub_traj = self.create_publisher(Path, '/trike/trajectory', 10)
        self.pub_map = self.create_publisher(MarkerArray, '/trike/landmark_map', 10)
        self.pub_gps_eval = self.create_publisher(Path, '/trike/gps_eval', 10)
        self.pub_cur = self.create_publisher(Marker, '/trike/current_pose', 10)
        # Per-factor edges for live graph visualisation in the top-down viewer.
        self.pub_edges = self.create_publisher(
            MarkerArray, '/trike/factor_edges', 10
        )

        # Track each landmark's first-seen pose (for drawing edges) and a list
        # of (pose_idx, landmark_id) pairs accumulated so far. Used by both
        # the dot dump and the edge MarkerArray below. Bounded so it doesn't
        # grow unboundedly over a long mission.
        self._landmark_obs: deque = deque(maxlen=100_000)

        # Periodic Graphviz dot dump for offline factor-graph viewing.
        self.declare_parameter('dump_dot_path', '/tmp/trike_factor_graph.dot')
        self.declare_parameter('dump_dot_period_s', 10.0)
        self._dot_path = self.get_parameter('dump_dot_path').value
        dot_period = float(self.get_parameter('dump_dot_period_s').value)
        if dot_period > 0:
            self.create_timer(dot_period, self._dump_dot)

        # Persistent map output dir — every run writes here.
        # Override via ROS param `map_root` or env var TRIKE_MAPS_ROOT.
        default_maps = os.environ.get(
            'TRIKE_MAPS_ROOT', os.path.join(os.getcwd(), 'maps')
        )
        self.declare_parameter('map_root', default_maps)
        self.declare_parameter('map_save_period_s', 30.0)
        ts = time.strftime('%Y%m%d_%H%M%S')
        self._map_dir = os.path.join(
            self.get_parameter('map_root').value, f'run_{ts}'
        )
        os.makedirs(self._map_dir, exist_ok=True)
        save_period = float(self.get_parameter('map_save_period_s').value)
        if save_period > 0:
            self.create_timer(save_period, self._save_map)
        self.get_logger().info(f'map output dir: {self._map_dir}')

        # iSAM2
        params = gtsam.ISAM2Params()
        params.setRelinearizeThreshold(0.05)
        params.relinearizeSkip = 1
        self.isam = gtsam.ISAM2(params)
        self.graph = gtsam.NonlinearFactorGraph()
        self.values = gtsam.Values()

        # Dynamic map→odom broadcaster — replaces the static identity that
        # used to live in the launch file. Each iSAM2 update we recompute
        # T_map_odom = T_map_baselink * inv(T_odom_baselink) and re-publish,
        # so downstream nodes (e.g. occupancy_node) see SLAM-corrected poses.
        self.tf_bcast = TransformBroadcaster(self)
        # Last raw KISS-ICP pose received (= T_odom_baselink). Updated in on_odom.
        self._last_kissicp_pose: Optional[gtsam.Pose3] = None
        # Bag-time stamp of last odom message — used to keep dynamic TF on
        # the same clock as lidar/imu/static frames during bag playback.
        self._last_odom_stamp = None

        # State
        self.next_pose_idx = 0
        self.last_pose_idx: Optional[int] = None
        self.last_lidar_pose: Optional[gtsam.Pose3] = None
        self.last_pose_stamp: Optional[float] = None
        self.imu_buffer: deque = deque()  # (t, gtsam.Vector3 acc, gtsam.Vector3 gyro)
        self.imu_params = make_imu_params(g=9.81)
        self.bias = gtsam.imuBias.ConstantBias()
        self.preint = (
            gtsam.PreintegratedImuMeasurements(self.imu_params, self.bias)
            if self.use_imu else None
        )
        # We only build IMU factors once IMU is actually flowing — guards
        # against the QoS-mismatch case where preint stays empty and would
        # produce a degenerate ImuFactor.
        self._imu_seen = False
        # Set True once V/B keys have been inserted into the iSAM2 graph.
        self._imu_track_started = False
        # Last keyframe index where V/B were successfully inserted. We always
        # link a new ImuFactor from this index, never blindly from i_prev,
        # because IMU windows can drop occasionally (executor stalls etc.) and
        # produce a gap in the V/B chain.
        self._last_imu_kf_idx: Optional[int] = None

        # Landmark bookkeeping: track_id -> {symbol, world_xyz, class, count}
        self.landmarks: dict[int, dict] = {}
        # Monotonic landmark ID generator. World-frame data association
        # re-uses existing IDs when a detection lands within the gate of a
        # known landmark of the same class; otherwise we allocate a new one.
        self._next_landmark_id: int = 1

        # Held-out GPS in a local ENU frame anchored at the first fix
        self.gps_origin: Optional[tuple[float, float, float]] = None
        self.gps_path = Path()
        self.gps_path.header.frame_id = self.map_frame
        # Bag-time stamp for each pose index (used for GPS-SLAM alignment).
        self._pose_stamps: dict[int, float] = {}
        # Per-fix (stamp, x_enu, y_enu) for GPS, before alignment.
        self._gps_samples: list[tuple[float, float, float]] = []
        # Cached 2D rigid transform (cos, sin, tx, ty) mapping GPS-ENU → SLAM
        # frame. Recomputed every few seconds from matched-stamp pairs.
        self._gps_align: Optional[tuple[float, float, float, float]] = None

        # Trajectory cache
        self.traj_path = Path()
        self.traj_path.header.frame_id = self.map_frame

        # Periodic publish
        self.create_timer(0.5, self.publish_outputs)

        self.get_logger().info('backend_node up')
        self.get_logger().info(
            'GPS-DENIED MODE: GPS samples are stored only for visual '
            'overlay; never added to the factor graph.'
        )

    # ------------- Callbacks -------------

    def on_imu(self, msg: Imu):
        if not self.use_imu:
            return
        t = stamp_to_sec(msg.header.stamp)
        a = np.array([msg.linear_acceleration.x,
                      msg.linear_acceleration.y,
                      msg.linear_acceleration.z], dtype=np.float64)
        w = np.array([msg.angular_velocity.x,
                      msg.angular_velocity.y,
                      msg.angular_velocity.z], dtype=np.float64)
        self.imu_buffer.append((t, a, w))
        if not self._imu_seen:
            self._imu_seen = True
            self.get_logger().info('IMU stream live')
        # Keep buffer bounded
        if len(self.imu_buffer) > 50000:
            self.imu_buffer.popleft()

    def on_odom(self, msg: Odometry):
        t = stamp_to_sec(msg.header.stamp)
        T_now = odom_to_pose3(msg)
        self._last_kissicp_pose = T_now
        # Hold the lidar's bag-time stamp so we can broadcast the dynamic
        # map→odom TF with the same time domain as the lidar/imu/static
        # frames (otherwise tf2 sees a 3-day gap and drops everything).
        self._last_odom_stamp = msg.header.stamp

        if self.last_pose_idx is None:
            # First keyframe: anchor the graph
            i = self.next_pose_idx
            self.graph.add(gtsam.PriorFactorPose3(
                symbol_pose(i), T_now,
                gtsam.noiseModel.Diagonal.Sigmas(
                    np.array([1e-3, 1e-3, 1e-3, 1e-3, 1e-3, 1e-3])
                ),
            ))
            self.values.insert(symbol_pose(i), T_now)

            # Only seed velocity/bias variables if IMU is actually flowing.
            # Otherwise they would be unconstrained (no ImuFactor would ever
            # connect them) and iSAM2 would complain about a singular system.
            if self.use_imu and self._imu_seen:
                v0 = np.zeros(3)
                self.values.insert(symbol_vel(i), v0)
                self.values.insert(symbol_bias(i), self.bias)
                self.graph.add(gtsam.PriorFactorVector(
                    symbol_vel(i), v0,
                    gtsam.noiseModel.Diagonal.Sigmas(np.array([0.1, 0.1, 0.1])),
                ))
                self.graph.add(gtsam.PriorFactorConstantBias(
                    symbol_bias(i), self.bias,
                    gtsam.noiseModel.Diagonal.Sigmas(
                        np.array([0.1, 0.1, 0.1, 0.01, 0.01, 0.01])
                    ),
                ))
                self._imu_track_started = True
                self._last_imu_kf_idx = i

            self.last_pose_idx = i
            self.last_lidar_pose = T_now
            self.last_pose_stamp = t
            self.next_pose_idx = i + 1
            self._pose_stamps[i] = t
            self._update_isam()
            return

        # New keyframe
        i_prev = self.last_pose_idx
        i_new = self.next_pose_idx

        # 1) KISS-ICP between-factor
        T_prev = self.last_lidar_pose
        T_delta = T_prev.between(T_now)
        odom_sigmas = np.array([0.02, 0.02, 0.02, 0.05, 0.05, 0.05])  # rpy, xyz
        self.graph.add(gtsam.BetweenFactorPose3(
            symbol_pose(i_prev), symbol_pose(i_new), T_delta,
            gtsam.noiseModel.Diagonal.Sigmas(odom_sigmas),
        ))

        # 2) Initial guess for new pose: previous optimised + delta
        prev_est = self._current_pose(i_prev)
        guess = prev_est.compose(T_delta)
        self.values.insert(symbol_pose(i_new), guess)

        # 3) IMU preintegration — only when IMU is actually live AND some
        # samples have been integrated since the previous link. We always
        # link from self._last_imu_kf_idx (the last successfully-seeded
        # keyframe), not from i_prev — that way an empty IMU window doesn't
        # break the chain.
        if (self.use_imu and self._imu_seen
                and self.last_pose_stamp is not None):
            self._integrate_imu_to(t)
            if self.preint.deltaTij() > 1e-3:
                if not self._imu_track_started:
                    # First IMU window — seed V/B at i_prev as the anchor.
                    self.values.insert(symbol_vel(i_prev), np.zeros(3))
                    self.values.insert(symbol_bias(i_prev), self.bias)
                    self.graph.add(gtsam.PriorFactorVector(
                        symbol_vel(i_prev), np.zeros(3),
                        gtsam.noiseModel.Diagonal.Sigmas(np.array([0.1]*3)),
                    ))
                    self.graph.add(gtsam.PriorFactorConstantBias(
                        symbol_bias(i_prev), self.bias,
                        gtsam.noiseModel.Diagonal.Sigmas(
                            np.array([0.1]*3 + [0.01]*3)
                        ),
                    ))
                    self._imu_track_started = True
                    self._last_imu_kf_idx = i_prev

                anchor = self._last_imu_kf_idx
                self.values.insert(symbol_vel(i_new), np.zeros(3))
                self.values.insert(symbol_bias(i_new), self.bias)

                self.graph.add(gtsam.ImuFactor(
                    symbol_pose(anchor), symbol_vel(anchor),
                    symbol_pose(i_new),  symbol_vel(i_new),
                    symbol_bias(anchor),
                    self.preint,
                ))
                bias_sigmas = np.array([1e-3]*3 + [1e-4]*3)
                self.graph.add(gtsam.BetweenFactorConstantBias(
                    symbol_bias(anchor), symbol_bias(i_new),
                    gtsam.imuBias.ConstantBias(),
                    gtsam.noiseModel.Diagonal.Sigmas(bias_sigmas),
                ))

                self._last_imu_kf_idx = i_new
                # Reset preint only after a successful link.
                self.preint = gtsam.PreintegratedImuMeasurements(
                    self.imu_params, self.bias
                )
            # else: empty window. Don't reset preint, don't insert V/B at
            # i_new. The next keyframe with IMU data will attach itself
            # to self._last_imu_kf_idx via the accumulated preint.

        self.last_pose_idx = i_new
        self.last_lidar_pose = T_now
        self.last_pose_stamp = t
        self.next_pose_idx = i_new + 1
        self._pose_stamps[i_new] = t
        # Cap the stamp dict so it doesn't grow forever.
        if len(self._pose_stamps) > 50_000:
            old = sorted(self._pose_stamps.keys())[:1000]
            for k in old:
                self._pose_stamps.pop(k, None)

        self._update_isam()

    def on_landmarks(self, msg: Detection3DArray):
        if not self.use_landmarks or self.last_pose_idx is None:
            return
        i = self.last_pose_idx
        cur_pose = self._current_pose(i)

        new_added = False
        for d in msg.detections:
            if not d.results:
                continue
            hyp = d.results[0]
            cls = hyp.hypothesis.class_id
            p = hyp.pose.pose.position
            obs_local = np.array([p.x, p.y, p.z])  # in lidar/base frame
            obs_world = cur_pose.transformFrom(gtsam.Point3(*obs_local))

            # ---- World-frame data association ----
            # Match against existing landmarks of the same class within a
            # gate. Re-detected instances reuse the same landmark ID; only
            # truly new objects allocate a new ID.
            track_id = self._associate_landmark(
                cls, np.asarray(obs_world)
            )
            sym = symbol_landmark(track_id)

            if track_id not in self.landmarks:
                self.values.insert(sym, gtsam.Point3(*obs_world))
                self.landmarks[track_id] = {
                    'class': cls,
                    'count': 0,
                    'sym': sym,
                    'world_xyz': np.asarray(obs_world, dtype=np.float64),
                }
                new_added = True
            else:
                # Update running-mean world position as a cheap improvement
                # for the next association step (the iSAM2 estimate is the
                # ground-truth source we re-poll periodically).
                info = self.landmarks[track_id]
                n = info['count']
                info['world_xyz'] = (
                    (info['world_xyz'] * n + np.asarray(obs_world)) / (n + 1)
                )

            bearing, rng = bearing_range_from_xyz(obs_local)
            base_noise = gtsam.noiseModel.Diagonal.Sigmas(
                np.array([0.10, 0.10, 0.5])
            )
            robust = gtsam.noiseModel.Robust.Create(
                gtsam.noiseModel.mEstimator.Huber.Create(1.0), base_noise
            )
            self.graph.add(gtsam.BearingRangeFactor3D(
                symbol_pose(i), sym, bearing, float(rng), robust
            ))
            self.landmarks[track_id]['count'] += 1
            self._landmark_obs.append((i, track_id))

        if new_added or msg.detections:
            self._update_isam()

    def _associate_landmark(self, cls: str, obs_world: np.ndarray,
                            gate_m: float = 3.0) -> int:
        """Match an observation to an existing landmark of the same class
        within a 3D gate (default 3 m). Returns the matched ID, or a fresh
        one allocated from `_next_landmark_id` if no match.
        """
        gate2 = gate_m * gate_m
        best_id, best_d2 = -1, gate2
        for tid, info in self.landmarks.items():
            if info['class'] != cls:
                continue
            world_xyz = info['world_xyz']
            d2 = float(np.sum((world_xyz - obs_world) ** 2))
            if d2 < best_d2:
                best_d2 = d2
                best_id = tid
        if best_id >= 0:
            return best_id
        new_id = self._next_landmark_id
        self._next_landmark_id += 1
        return new_id

    def on_gps(self, msg: NavSatFix):
        # Held out — never added as a factor. Used only for visual eval.
        # Skip only NaN fixes (status==-1 still has valid lat/lon on most
        # mavros builds; we want every plot point we can get).
        lat, lon, alt = msg.latitude, msg.longitude, msg.altitude
        if (math.isnan(lat) or math.isnan(lon)
                or (lat == 0.0 and lon == 0.0)):
            return
        if self.gps_origin is None:
            self.gps_origin = (lat, lon, alt)
            self.get_logger().info(
                f'first GPS fix anchored at lat={lat:.6f} lon={lon:.6f}'
            )
        x, y, z = self._enu_from_lla(lat, lon, alt, *self.gps_origin)
        self._gps_samples.append((stamp_to_sec(msg.header.stamp), x, y))
        if len(self._gps_samples) > 20000:
            self._gps_samples.pop(0)

    # ------------- Helpers -------------

    def _fit_gps_alignment(self, est) -> None:
        """Fit a 2D rigid (rotation + translation) transform that maps the
        raw GPS-ENU samples onto the SLAM trajectory, by matching points at
        the closest bag-time stamps. Updates self._gps_align in place.
        """
        if len(self._gps_samples) < 30 or self.next_pose_idx < 30:
            return
        # Build (slam_xy, gps_xy) pairs by nearest-stamp matching.
        slam_pts: list[tuple[float, float]] = []
        gps_pts: list[tuple[float, float]] = []
        # Sort SLAM by stamp.
        slam_kf = sorted(self._pose_stamps.items(), key=lambda kv: kv[1])
        if not slam_kf:
            return
        slam_idx_by_stamp = np.array([s for _, s in slam_kf])
        for gstamp, gx, gy in self._gps_samples:
            j = int(np.searchsorted(slam_idx_by_stamp, gstamp))
            if j == 0 or j >= len(slam_kf):
                continue
            # Keep only tight matches (<= 0.2 s apart).
            if abs(slam_idx_by_stamp[j] - gstamp) > 0.2 \
                    and abs(slam_idx_by_stamp[j - 1] - gstamp) > 0.2:
                continue
            kf_idx = slam_kf[j][0]
            try:
                T = est.atPose3(symbol_pose(kf_idx))
            except Exception:
                continue
            t = T.translation()
            slam_pts.append((float(t[0]), float(t[1])))
            gps_pts.append((gx, gy))

        if len(slam_pts) < 20:
            return
        S = np.array(slam_pts)
        G = np.array(gps_pts)
        # Umeyama 2D, no scaling: find R, t s.t. R @ G + t ≈ S.
        muS = S.mean(axis=0)
        muG = G.mean(axis=0)
        Sc = S - muS
        Gc = G - muG
        H = Gc.T @ Sc  # 2x2 cross-cov
        U, _, Vt = np.linalg.svd(H)
        R = (Vt.T @ U.T)
        if np.linalg.det(R) < 0:
            Vt[-1, :] *= -1
            R = (Vt.T @ U.T)
        t_xy = muS - R @ muG
        cos_t = float(R[0, 0])
        sin_t = float(R[1, 0])
        self._gps_align = (cos_t, sin_t, float(t_xy[0]), float(t_xy[1]))

    def _build_aligned_gps_path(self, now) -> Path:
        """Produce a Path from raw GPS ENU samples with the current align."""
        path = Path()
        path.header.frame_id = self.map_frame
        path.header.stamp = now
        if not self._gps_samples:
            return path
        if self._gps_align is None:
            cos_t, sin_t, tx, ty = 1.0, 0.0, 0.0, 0.0
        else:
            cos_t, sin_t, tx, ty = self._gps_align
        # Decimate — too many points make rviz/cv slow.
        step = max(1, len(self._gps_samples) // 4000)
        for i in range(0, len(self._gps_samples), step):
            _, gx, gy = self._gps_samples[i]
            x = cos_t * gx - sin_t * gy + tx
            y = sin_t * gx + cos_t * gy + ty
            ps = PoseStamped()
            ps.header.frame_id = self.map_frame
            ps.header.stamp = now
            ps.pose.position.x = x
            ps.pose.position.y = y
            ps.pose.position.z = 0.0
            ps.pose.orientation.w = 1.0
            path.poses.append(ps)
        return path

    def _save_map(self):
        """Snapshot trajectory + landmarks to disk. Idempotent — overwrites
        the latest copy in self._map_dir.
        """
        if self.last_pose_idx is None:
            return
        try:
            est = self.isam.calculateEstimate()
        except Exception:
            return

        # Trajectory CSV
        traj_path = os.path.join(self._map_dir, 'trajectory.csv')
        with open(traj_path, 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['idx', 'stamp_s',
                        'x', 'y', 'z', 'qx', 'qy', 'qz', 'qw'])
            for i in range(self.next_pose_idx):
                try:
                    T = est.atPose3(symbol_pose(i))
                except Exception:
                    continue
                t = T.translation()
                q = T.rotation().toQuaternion()
                stamp = self._pose_stamps.get(i, 0.0)
                w.writerow([i, f'{stamp:.6f}',
                            f'{t[0]:.4f}', f'{t[1]:.4f}', f'{t[2]:.4f}',
                            f'{q.x():.6f}', f'{q.y():.6f}', f'{q.z():.6f}',
                            f'{q.w():.6f}'])

        # Landmarks CSV
        lm_path = os.path.join(self._map_dir, 'landmarks.csv')
        with open(lm_path, 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['id', 'class', 'x', 'y', 'z', 'n_obs'])
            for tid, info in self.landmarks.items():
                try:
                    p = est.atPoint3(info['sym'])
                except Exception:
                    p = info['world_xyz']
                w.writerow([tid, info['class'],
                            f'{float(p[0]):.4f}', f'{float(p[1]):.4f}',
                            f'{float(p[2]):.4f}', info['count']])

        # GPS samples CSV (raw + aligned)
        gps_path = os.path.join(self._map_dir, 'gps_eval.csv')
        with open(gps_path, 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['stamp_s', 'x_enu_raw', 'y_enu_raw',
                        'x_aligned', 'y_aligned'])
            cos_t, sin_t, tx, ty = (
                self._gps_align if self._gps_align else (1.0, 0.0, 0.0, 0.0)
            )
            for stamp, gx, gy in self._gps_samples:
                ax = cos_t * gx - sin_t * gy + tx
                ay = sin_t * gx + cos_t * gy + ty
                w.writerow([f'{stamp:.6f}',
                            f'{gx:.4f}', f'{gy:.4f}',
                            f'{ax:.4f}', f'{ay:.4f}'])

        # Copy the latest dot file in.
        if os.path.exists(self._dot_path):
            try:
                shutil.copy2(
                    self._dot_path,
                    os.path.join(self._map_dir, 'factor_graph.dot'),
                )
            except Exception:
                pass

        # Lightweight summary
        summary_path = os.path.join(self._map_dir, 'summary.txt')
        with open(summary_path, 'w') as f:
            f.write(f'poses    : {self.next_pose_idx}\n')
            f.write(f'landmarks: {len(self.landmarks)}\n')
            f.write(f'gps fixes: {len(self._gps_samples)}\n')
            f.write(f'imu seen : {self._imu_seen}\n')
            f.write(f'gps_align: {self._gps_align}\n')

    def destroy_node(self):
        # Final save on shutdown.
        try:
            self._save_map()
            self.get_logger().info(f'final map saved to {self._map_dir}')
        except Exception as e:
            self.get_logger().warn(f'final save failed: {e}')
        super().destroy_node()

    def _dump_dot(self):
        """Write a Graphviz .dot of the current factor graph to disk."""
        try:
            graph = self.isam.getFactorsUnsafe()
            est = self.isam.calculateEstimate()
            graph.saveGraph(self._dot_path, est)
            if not getattr(self, '_announced_dot', False):
                self.get_logger().info(
                    f'factor graph dumped to {self._dot_path} every '
                    f'{self.get_parameter("dump_dot_period_s").value}s — view with '
                    f'`xdot {self._dot_path}` or '
                    f'`dot -Tpng {self._dot_path} -o /tmp/trike_factor_graph.png`'
                )
                self._announced_dot = True
        except Exception as e:
            self.get_logger().warn(f'dot dump failed: {e}')

    @staticmethod
    def _enu_from_lla(lat, lon, alt, lat0, lon0, alt0):
        # Small-area equirectangular ENU. Good enough for visualisation.
        R = 6378137.0
        dlat = math.radians(lat - lat0)
        dlon = math.radians(lon - lon0)
        x = dlon * R * math.cos(math.radians(lat0))
        y = dlat * R
        z = alt - alt0
        return x, y, z

    def _integrate_imu_to(self, t_end: float):
        """Drain self.imu_buffer up to t_end into self.preint."""
        if self.preint is None:
            return
        prev_t = self.last_pose_stamp
        while self.imu_buffer:
            t_i, a, w = self.imu_buffer[0]
            if t_i > t_end:
                break
            dt = max(t_i - prev_t, 1e-4)
            try:
                self.preint.integrateMeasurement(a, w, dt)
            except Exception as e:
                self.get_logger().warn(f'integrateMeasurement failed: {e}')
            prev_t = t_i
            self.imu_buffer.popleft()

    def _current_pose(self, i: int) -> gtsam.Pose3:
        try:
            return self.isam.calculateEstimatePose3(symbol_pose(i))
        except Exception:
            try:
                return self.values.atPose3(symbol_pose(i))
            except Exception:
                return gtsam.Pose3()

    def _update_isam(self):
        try:
            self.isam.update(self.graph, self.values)
            # Optional second iteration for tighter convergence:
            self.isam.update()
        except Exception as e:
            self.get_logger().warn(f'iSAM2 update failed: {e}')
        finally:
            self.graph = gtsam.NonlinearFactorGraph()
            self.values = gtsam.Values()
        # Broadcast a fresh map→odom TF every keyframe so downstream lookups
        # land in the buffer.
        if (self._last_kissicp_pose is not None
                and self._last_odom_stamp is not None
                and self.last_pose_idx is not None):
            try:
                est = self.isam.calculateEstimate()
                self._broadcast_map_odom(est, self._last_odom_stamp)
            except Exception:
                pass

    def _broadcast_map_odom(self, est, stamp) -> None:
        if stamp is None or self._last_kissicp_pose is None:
            return
        T_map_b = est.atPose3(symbol_pose(self.last_pose_idx))
        T_odom_b = self._last_kissicp_pose
        T_map_odom = T_map_b.compose(T_odom_b.inverse())
        t = T_map_odom.translation()
        q = T_map_odom.rotation().toQuaternion()
        tf_msg = TransformStamped()
        tf_msg.header.stamp = stamp
        tf_msg.header.frame_id = self.map_frame
        tf_msg.child_frame_id = 'odom'
        tf_msg.transform.translation.x = float(t[0])
        tf_msg.transform.translation.y = float(t[1])
        tf_msg.transform.translation.z = float(t[2])
        tf_msg.transform.rotation.x = float(q.x())
        tf_msg.transform.rotation.y = float(q.y())
        tf_msg.transform.rotation.z = float(q.z())
        tf_msg.transform.rotation.w = float(q.w())
        self.tf_bcast.sendTransform(tf_msg)

    # ------------- Outputs -------------

    def publish_outputs(self):
        if self.last_pose_idx is None:
            return
        try:
            est = self.isam.calculateEstimate()
        except Exception as e:
            self.get_logger().warn(f'calculateEstimate failed: {e}')
            return

        try:
            self._broadcast_map_odom(est, self._last_odom_stamp)
        except Exception as e:
            self.get_logger().warn(f'map→odom TF broadcast failed: {e}')

        # Path
        now = self.get_clock().now().to_msg()
        path = Path()
        path.header.frame_id = self.map_frame
        path.header.stamp = now
        for i in range(self.next_pose_idx):
            sym = symbol_pose(i)
            try:
                T = est.atPose3(sym)
            except Exception:
                continue
            ps = PoseStamped()
            ps.header.frame_id = self.map_frame
            ps.header.stamp = now
            t = T.translation()
            r = T.rotation().toQuaternion()
            ps.pose.position.x = float(t[0])
            ps.pose.position.y = float(t[1])
            ps.pose.position.z = float(t[2])
            ps.pose.orientation.x = float(r.x())
            ps.pose.orientation.y = float(r.y())
            ps.pose.orientation.z = float(r.z())
            ps.pose.orientation.w = float(r.w())
            path.poses.append(ps)
        self.pub_traj.publish(path)
        self.traj_path = path
        # Periodic visibility log so we can confirm the graph is moving.
        if self.next_pose_idx % 20 == 0 and self.next_pose_idx > 0:
            self.get_logger().info(
                f'graph: {self.next_pose_idx} poses, '
                f'{len(self.landmarks)} landmarks'
            )

        # Landmark markers — also refresh world_xyz cache from optimised
        # estimate so the data-association KD step uses the SLAM-corrected
        # position (not just the running-mean of raw observations).
        ma = MarkerArray()
        for tid, info in self.landmarks.items():
            sym = info['sym']
            try:
                p = est.atPoint3(sym)
                info['world_xyz'] = np.array(
                    [float(p[0]), float(p[1]), float(p[2])]
                )
            except Exception:
                continue
            m = Marker()
            m.header.frame_id = self.map_frame
            m.ns = info['class']
            m.id = tid
            m.type = Marker.SPHERE
            m.action = Marker.ADD
            m.pose.position.x = float(p[0])
            m.pose.position.y = float(p[1])
            m.pose.position.z = float(p[2])
            m.pose.orientation.w = 1.0
            m.scale.x = m.scale.y = m.scale.z = 0.6
            m.color = color_for_class(info['class'])
            ma.markers.append(m)

            text = Marker()
            text.header.frame_id = self.map_frame
            text.ns = info['class'] + '_label'
            text.id = tid
            text.type = Marker.TEXT_VIEW_FACING
            text.action = Marker.ADD
            text.pose.position.x = float(p[0])
            text.pose.position.y = float(p[1])
            text.pose.position.z = float(p[2]) + 0.8
            text.pose.orientation.w = 1.0
            text.scale.z = 0.4
            text.color = ColorRGBA(r=1.0, g=1.0, b=1.0, a=1.0)
            text.text = f'{info["class"]}#{tid}'
            ma.markers.append(text)
        self.pub_map.publish(ma)

        # GPS eval — refit Procrustes (R+t) every cycle from time-matched
        # SLAM↔GPS pairs and publish the aligned path. The factor graph
        # never sees this; it's purely a visual overlay.
        try:
            self._fit_gps_alignment(est)
        except Exception as e:
            self.get_logger().warn(f'GPS alignment fit failed: {e}')
        self.gps_path = self._build_aligned_gps_path(now)
        self.pub_gps_eval.publish(self.gps_path)

        # Factor-graph edges as a MarkerArray:
        #   - Cyan thin lines: pose -> next pose (odom / IMU between-factor)
        #   - Magenta thin lines: pose -> landmark (BearingRange3D factor)
        edges = MarkerArray()
        # Pose-pose edges (one giant LINE_LIST marker)
        if len(path.poses) >= 2:
            m = Marker()
            m.header.frame_id = self.map_frame
            m.header.stamp = now
            m.ns = 'pose_pose_factors'
            m.id = 0
            m.type = Marker.LINE_LIST
            m.action = Marker.ADD
            m.scale.x = 0.04
            m.color = ColorRGBA(r=0.2, g=0.85, b=0.95, a=0.6)
            for i in range(len(path.poses) - 1):
                a = path.poses[i].pose.position
                b = path.poses[i + 1].pose.position
                m.points.append(Point(x=a.x, y=a.y, z=a.z))
                m.points.append(Point(x=b.x, y=b.y, z=b.z))
            edges.markers.append(m)
        # Pose-landmark edges
        if self._landmark_obs:
            m = Marker()
            m.header.frame_id = self.map_frame
            m.header.stamp = now
            m.ns = 'pose_landmark_factors'
            m.id = 1
            m.type = Marker.LINE_LIST
            m.action = Marker.ADD
            m.scale.x = 0.025
            m.color = ColorRGBA(r=0.95, g=0.25, b=0.85, a=0.5)
            for pose_idx, tid in self._landmark_obs:
                if pose_idx >= len(path.poses):
                    continue
                pp = path.poses[pose_idx].pose.position
                if tid not in self.landmarks:
                    continue
                try:
                    lp = est.atPoint3(self.landmarks[tid]['sym'])
                except Exception:
                    continue
                m.points.append(Point(x=pp.x, y=pp.y, z=pp.z))
                m.points.append(Point(x=float(lp[0]), y=float(lp[1]), z=float(lp[2])))
            if m.points:
                edges.markers.append(m)
        if edges.markers:
            self.pub_edges.publish(edges)

        # Current pose marker — a fat yellow arrow at the latest optimized pose.
        if path.poses:
            last = path.poses[-1].pose
            cur = Marker()
            cur.header.frame_id = self.map_frame
            cur.header.stamp = now
            cur.ns = 'current_pose'
            cur.id = 0
            cur.type = Marker.ARROW
            cur.action = Marker.ADD
            cur.pose = last
            cur.scale.x = 2.0   # length
            cur.scale.y = 0.4   # width
            cur.scale.z = 0.4   # height
            cur.color = ColorRGBA(r=1.0, g=0.95, b=0.05, a=1.0)
            self.pub_cur.publish(cur)


def main(args=None):
    rclpy.init(args=args)
    node = BackendNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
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
