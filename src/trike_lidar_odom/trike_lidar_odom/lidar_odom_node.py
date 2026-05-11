#!/usr/bin/env python3
"""LiDAR odometry via KISS-ICP.

Subscribes /velodyne_points, runs KISS-ICP, publishes /trike/lidar_odom and the
odom -> base_link TF. Covariance is a fixed conservative estimate for v1; we can
later derive it from the ICP Hessian.
"""
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy

from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2 as pc2
from nav_msgs.msg import Odometry
from geometry_msgs.msg import TransformStamped
from tf2_ros import TransformBroadcaster

from kiss_icp.kiss_icp import KissICP
from kiss_icp.config import KISSConfig


def quat_from_R(R: np.ndarray):
    # R 3x3 -> (x,y,z,w)
    t = np.trace(R)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif (R[0, 0] > R[1, 1]) and (R[0, 0] > R[2, 2]):
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    return float(x), float(y), float(z), float(w)


class LidarOdomNode(Node):
    def __init__(self):
        super().__init__('lidar_odom_node')

        self.declare_parameter('input_topic', '/velodyne_points')
        self.declare_parameter('odom_topic', '/trike/lidar_odom')
        self.declare_parameter('odom_frame', 'odom')
        self.declare_parameter('base_frame', 'base_link')
        self.declare_parameter('lidar_frame', 'velodyne')

        in_topic = self.get_parameter('input_topic').value
        out_topic = self.get_parameter('odom_topic').value
        self.odom_frame = self.get_parameter('odom_frame').value
        self.base_frame = self.get_parameter('base_frame').value
        self.lidar_frame = self.get_parameter('lidar_frame').value

        cfg = KISSConfig()
        # Deskew requires real per-point timestamps. PointCloud2 from this bag
        # does not include a 'time' field, so we run without deskew. At trike
        # speeds the residual smear is small.
        cfg.data.deskew = False
        cfg.data.max_range = 100.0
        cfg.data.min_range = 1.0
        cfg.mapping.voxel_size = 1.0
        self.icp = KissICP(config=cfg)

        sensor_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )
        self.sub = self.create_subscription(
            PointCloud2, in_topic, self.on_cloud, sensor_qos
        )
        self.pub_odom = self.create_publisher(Odometry, out_topic, 10)
        self.tf_bcast = TransformBroadcaster(self)

        self.get_logger().info(
            f'lidar_odom_node up: {in_topic} -> {out_topic} '
            f'({self.odom_frame} -> {self.base_frame})'
        )

    def on_cloud(self, msg: PointCloud2):
        # read_points returns a structured ndarray with named x/y/z fields.
        # Stack the views and cast to float64 (which KISS-ICP expects).
        s = pc2.read_points(msg, field_names=('x', 'y', 'z'), skip_nans=True)
        if s.size == 0:
            return
        pts = np.stack([s['x'], s['y'], s['z']], axis=-1).astype(np.float64)
        timestamps = np.array([], dtype=np.float64)  # deskew disabled
        try:
            self.icp.register_frame(pts, timestamps)
        except Exception as e:
            self.get_logger().warn(f'KISS-ICP register_frame failed: {e}')
            return

        T = self.icp.last_pose  # 4x4 in odom frame
        R = T[:3, :3]
        t = T[:3, 3]
        qx, qy, qz, qw = quat_from_R(R)

        # Publish Odometry
        odom = Odometry()
        odom.header.stamp = msg.header.stamp
        odom.header.frame_id = self.odom_frame
        odom.child_frame_id = self.base_frame
        odom.pose.pose.position.x = float(t[0])
        odom.pose.pose.position.y = float(t[1])
        odom.pose.pose.position.z = float(t[2])
        odom.pose.pose.orientation.x = qx
        odom.pose.pose.orientation.y = qy
        odom.pose.pose.orientation.z = qz
        odom.pose.pose.orientation.w = qw
        # Conservative pose covariance (6x6 row-major: x y z roll pitch yaw)
        cov = np.zeros(36)
        for i, v in enumerate([0.05, 0.05, 0.05, 0.02, 0.02, 0.02]):
            cov[i * 7] = v ** 2
        odom.pose.covariance = cov.tolist()
        self.pub_odom.publish(odom)

        # Broadcast TF odom -> base_link
        tf = TransformStamped()
        tf.header.stamp = msg.header.stamp
        tf.header.frame_id = self.odom_frame
        tf.child_frame_id = self.base_frame
        tf.transform.translation.x = float(t[0])
        tf.transform.translation.y = float(t[1])
        tf.transform.translation.z = float(t[2])
        tf.transform.rotation.x = qx
        tf.transform.rotation.y = qy
        tf.transform.rotation.z = qz
        tf.transform.rotation.w = qw
        self.tf_bcast.sendTransform(tf)


def main(args=None):
    rclpy.init(args=args)
    node = LidarOdomNode()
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
