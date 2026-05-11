#!/usr/bin/env python3
"""YOLO-World live semantic landmark node.

Sync /stereo/left/image_raw + camera_info + /velodyne_points (slop ~50 ms),
detect with YOLO-World using a configurable vocabulary, project the LiDAR points
into the image, take the median 3D point inside each bbox, and publish a
Detection3DArray with stable per-class track IDs.

The 3D position is in the LiDAR frame (the camera->lidar extrinsic is read from
the static TF tree).
"""
from __future__ import annotations

import threading
import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy

import cv2
from sensor_msgs.msg import Image, CameraInfo, PointCloud2
from sensor_msgs_py import point_cloud2 as pc2
from vision_msgs.msg import (
    Detection3D, Detection3DArray, ObjectHypothesisWithPose, BoundingBox3D
)
from geometry_msgs.msg import Pose, Vector3
from cv_bridge import CvBridge
import message_filters

import tf2_ros
from tf2_ros import Buffer, TransformListener


def transform_to_matrix(tf):
    t = tf.transform.translation
    q = tf.transform.rotation
    x, y, z, w = q.x, q.y, q.z, q.w
    R = np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - z*w),     2*(x*z + y*w)],
        [2*(x*y + z*w),     1 - 2*(x*x + z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w),     2*(y*z + x*w),     1 - 2*(x*x + y*y)],
    ])
    M = np.eye(4)
    M[:3, :3] = R
    M[:3, 3] = [t.x, t.y, t.z]
    return M


class TrackBank:
    """Per-class nearest-neighbor data association in 3D, gated by distance."""

    def __init__(self, gate_m: float = 2.0):
        self.gate2 = gate_m * gate_m
        self.tracks: dict[str, list[dict]] = {}  # class -> list of {id, xyz, count}
        self.next_id = 1

    def assign(self, cls: str, xyz: np.ndarray) -> int:
        bucket = self.tracks.setdefault(cls, [])
        best_idx, best_d2 = -1, self.gate2
        for i, tr in enumerate(bucket):
            d2 = float(np.sum((tr['xyz'] - xyz) ** 2))
            if d2 < best_d2:
                best_d2 = d2
                best_idx = i
        if best_idx >= 0:
            tr = bucket[best_idx]
            n = tr['count']
            tr['xyz'] = (tr['xyz'] * n + xyz) / (n + 1)
            tr['count'] = n + 1
            return tr['id']
        tid = self.next_id
        self.next_id += 1
        bucket.append({'id': tid, 'xyz': xyz.copy(), 'count': 1})
        return tid


class SemanticNode(Node):
    def __init__(self):
        super().__init__('semantic_node')

        self.declare_parameter('image_topic', '/stereo/left/image_raw')
        self.declare_parameter('camera_info_topic', '/stereo/left/camera_info')
        self.declare_parameter('lidar_topic', '/velodyne_points')
        self.declare_parameter('out_topic', '/trike/landmarks')
        self.declare_parameter('camera_frame', 'stereo_left')
        self.declare_parameter('lidar_frame', 'velodyne')
        self.declare_parameter('model', 'yolov8l-world.pt')
        self.declare_parameter('confidence', 0.10)
        self.declare_parameter('vocabulary', [
            'rock', 'boulder', 'tree', 'building', 'car', 'person', 'sign',
            'pole', 'fence', 'house', 'bench', 'bicycle', 'truck', 'lamp post',
        ])
        self.declare_parameter('association_gate_m', 2.0)
        self.declare_parameter('infer_every_n', 1)
        self.declare_parameter('show_window', True)
        self.declare_parameter('window_width', 1280)
        self.declare_parameter('imgsz', 1280)
        self.declare_parameter('half', True)
        # Drop detections whose median LiDAR point falls within this radius
        # of the trike — those are the rider, handlebars, and front frame
        # being misclassified as person/car every frame.
        self.declare_parameter('min_landmark_range_m', 2.5)
        self.declare_parameter('max_landmark_range_m', 60.0)

        img_t = self.get_parameter('image_topic').value
        cinfo_t = self.get_parameter('camera_info_topic').value
        lidar_t = self.get_parameter('lidar_topic').value
        out_t = self.get_parameter('out_topic').value
        self.cam_frame = self.get_parameter('camera_frame').value
        self.lidar_frame = self.get_parameter('lidar_frame').value
        model_path = self.get_parameter('model').value
        self.conf = float(self.get_parameter('confidence').value)
        self.vocab = list(self.get_parameter('vocabulary').value)
        self.gate_m = float(self.get_parameter('association_gate_m').value)
        self.infer_every_n = int(self.get_parameter('infer_every_n').value)
        self.show_window = bool(self.get_parameter('show_window').value)
        self.window_width = int(self.get_parameter('window_width').value)
        self.imgsz = int(self.get_parameter('imgsz').value)
        self.half = bool(self.get_parameter('half').value)
        self.min_range = float(self.get_parameter('min_landmark_range_m').value)
        self.max_range = float(self.get_parameter('max_landmark_range_m').value)
        self._window_name = 'YOLO-World (trike_semantic)'

        # Lazy-import torch/ultralytics so that ros2 can introspect the node
        # entrypoint without importing CUDA on every dry run.
        import torch
        from ultralytics import YOLOWorld  # noqa
        self._model = YOLOWorld(model_path)
        # Explicit device pick: GPU if torch can talk to the driver, else CPU.
        try:
            self._device = 'cuda' if torch.cuda.is_available() else 'cpu'
        except Exception:
            self._device = 'cpu'
        self.get_logger().info(f'YOLO running on {self._device}')
        try:
            self._model.set_classes(self.vocab)
        except Exception as e:
            self.get_logger().warn(f'YOLOWorld.set_classes failed: {e}')
        self.get_logger().info(
            f'YOLO-World loaded ({model_path}); vocab={self.vocab}'
        )

        self.bridge = CvBridge()
        self.bank = TrackBank(gate_m=self.gate_m)
        self._frame_idx = 0
        self._cam_info_K = None  # 3x3
        self._lock = threading.Lock()

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        sensor_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )

        self.sub_cinfo = self.create_subscription(
            CameraInfo, cinfo_t, self.on_camera_info, sensor_qos
        )

        sub_img = message_filters.Subscriber(self, Image, img_t, qos_profile=sensor_qos)
        sub_lidar = message_filters.Subscriber(self, PointCloud2, lidar_t, qos_profile=sensor_qos)
        self._sync = message_filters.ApproximateTimeSynchronizer(
            [sub_img, sub_lidar], queue_size=10, slop=0.10
        )
        self._sync.registerCallback(self.on_pair)

        self.pub = self.create_publisher(Detection3DArray, out_t, 10)
        self.pub_img = self.create_publisher(Image, '/trike/semantic_image', 10)
        self._frames_seen = 0
        self._dets_total = 0
        self._window_inited = False
        self.get_logger().info(
            f'semantic_node up: img={img_t} lidar={lidar_t} -> {out_t}'
        )
        if self.show_window:
            self.get_logger().info(
                f'OpenCV window enabled: "{self._window_name}" '
                f'(set show_window:=false to disable)'
            )

    def on_camera_info(self, msg: CameraInfo):
        K = np.array(msg.k, dtype=np.float64).reshape(3, 3)
        if K[0, 0] != 0.0 and K[1, 1] != 0.0:
            with self._lock:
                self._cam_info_K = K
            return
        # The bag carries CameraInfo with K=0 (and width/height=0). Try the
        # projection matrix P; if that's also empty, defer until we see an
        # actual image so we can build K from the real image size.
        P = np.array(msg.p, dtype=np.float64).reshape(3, 4)
        if P[0, 0] != 0.0 and P[1, 1] != 0.0:
            K = P[:, :3].copy()
            if not getattr(self, '_warned_intrinsics_fallback', False):
                self.get_logger().warn(
                    'CameraInfo.k was zero; using projection matrix P'
                )
                self._warned_intrinsics_fallback = True
            with self._lock:
                self._cam_info_K = K
            return
        # else: leave self._cam_info_K untouched. on_pair will build a default
        # K once we know the actual image dimensions (camera_info has w=h=0).

    def _lookup_T_cam_lidar(self, stamp) -> np.ndarray | None:
        try:
            tf = self.tf_buffer.lookup_transform(
                self.cam_frame, self.lidar_frame, rclpy.time.Time()
            )
            return transform_to_matrix(tf)
        except Exception as e:
            self.get_logger().throttle_warn = getattr(
                self.get_logger(), 'throttle_warn', self.get_logger().warn
            )
            self.get_logger().warn(f'TF {self.cam_frame}<-{self.lidar_frame} miss: {e}')
            return None

    def on_pair(self, img_msg: Image, cloud_msg: PointCloud2):
        self._frame_idx += 1
        if self._frame_idx % self.infer_every_n != 0:
            return

        T_cam_lidar = self._lookup_T_cam_lidar(img_msg.header.stamp)
        if T_cam_lidar is None:
            return

        # Decode image
        try:
            cv_img = self.bridge.imgmsg_to_cv2(img_msg, desired_encoding='bgr8')
        except Exception as e:
            self.get_logger().warn(f'cv_bridge: {e}')
            return
        H, W = cv_img.shape[:2]

        # Build a default K from the real image size if camera_info was empty.
        with self._lock:
            K = None if self._cam_info_K is None else self._cam_info_K.copy()
        if K is None or K[0, 0] <= 1.0:
            fx = fy = float(W) * 0.85  # ~85 deg HFOV machine-vision lens
            K = np.array([[fx, 0.0, W / 2.0],
                          [0.0, fy, H / 2.0],
                          [0.0, 0.0, 1.0]])
            with self._lock:
                self._cam_info_K = K
            if not getattr(self, '_warned_intrinsics_default', False):
                self.get_logger().warn(
                    f'Building default K from image size {W}x{H}: '
                    f'fx=fy={fx:.0f}, cx={W//2}, cy={H//2}'
                )
                self._warned_intrinsics_default = True

        # YOLO-World inference (FP16 on GPU when available)
        use_half = self.half and self._device == 'cuda'
        try:
            res = self._model.predict(
                cv_img, conf=self.conf, verbose=False, device=self._device,
                imgsz=self.imgsz, half=use_half,
            )[0]
        except Exception as e:
            self.get_logger().warn(f'YOLO predict: {e}')
            return

        if res.boxes is None or len(res.boxes) == 0:
            return

        boxes_xyxy = res.boxes.xyxy.cpu().numpy() if hasattr(res.boxes.xyxy, 'cpu') else np.array(res.boxes.xyxy)
        confs = res.boxes.conf.cpu().numpy() if hasattr(res.boxes.conf, 'cpu') else np.array(res.boxes.conf)
        cls_ids = res.boxes.cls.cpu().numpy().astype(int) if hasattr(res.boxes.cls, 'cpu') else np.array(res.boxes.cls).astype(int)
        names = res.names if isinstance(res.names, dict) else {i: n for i, n in enumerate(res.names)}

        # Decode LiDAR cloud
        s = pc2.read_points(cloud_msg, field_names=('x', 'y', 'z'), skip_nans=True)
        if s.size == 0:
            return
        pts = np.stack([s['x'], s['y'], s['z']], axis=-1).astype(np.float64)
        cloud_frame = cloud_msg.header.frame_id  # for diag

        # Transform points lidar -> camera
        ones = np.ones((pts.shape[0], 1))
        pts_h = np.hstack([pts, ones])
        pts_cam = (T_cam_lidar @ pts_h.T).T[:, :3]

        # Keep points in front of camera
        in_front = pts_cam[:, 2] > 0.1
        pts_cam = pts_cam[in_front]
        if pts_cam.shape[0] == 0:
            return

        # Project to image plane (pinhole, no distortion correction in v1)
        u = (K[0, 0] * pts_cam[:, 0] / pts_cam[:, 2]) + K[0, 2]
        v = (K[1, 1] * pts_cam[:, 1] / pts_cam[:, 2]) + K[1, 2]
        in_img = (u >= 0) & (u < W) & (v >= 0) & (v < H)
        u, v = u[in_img], v[in_img]
        pts_cam_in = pts_cam[in_img]
        # Also keep the original lidar-frame coords for publishing
        pts_lidar_in = pts[in_front][in_img]

        if pts_cam_in.shape[0] == 0:
            return

        out_arr = Detection3DArray()
        out_arr.header.stamp = img_msg.header.stamp
        out_arr.header.frame_id = self.lidar_frame

        # Annotated debug image — copy so we don't draw on the source.
        annotated = cv_img.copy()

        for box, c, cid in zip(boxes_xyxy, confs, cls_ids):
            x1, y1, x2, y2 = box
            mask = (u >= x1) & (u <= x2) & (v >= y1) & (v <= y2)
            xyz_lidar = (np.median(pts_lidar_in[mask], axis=0)
                         if mask.sum() >= 3 else None)
            cls_name = names.get(int(cid), str(int(cid)))
            self._det_seq = getattr(self, '_det_seq', 0) + 1

            # Range gate: drop body-mounted false positives (rider/frame
            # close-in) and far-field garbage.
            if xyz_lidar is not None:
                r = float(np.linalg.norm(xyz_lidar))
                if r < self.min_range or r > self.max_range:
                    xyz_lidar = None

            # Draw the 2D box on the debug image regardless of LiDAR fusion.
            color = (60, 255, 60) if xyz_lidar is not None else (60, 200, 255)
            ix1, iy1, ix2, iy2 = int(x1), int(y1), int(x2), int(y2)
            cv2.rectangle(annotated, (ix1, iy1), (ix2, iy2), color, 2)
            label = f'{cls_name} {c:.2f}'
            if xyz_lidar is not None:
                label += f' [{xyz_lidar[0]:.1f},{xyz_lidar[1]:.1f},{xyz_lidar[2]:.1f}]m'
            cv2.putText(annotated, label, (ix1, max(iy1 - 6, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

            if xyz_lidar is None:
                continue

            d = Detection3D()
            d.header = out_arr.header
            # Empty id signals to the backend "do data association in world
            # frame yourself; this is just a raw observation".
            d.id = ''

            hyp = ObjectHypothesisWithPose()
            hyp.hypothesis.class_id = cls_name
            hyp.hypothesis.score = float(c)
            hyp.pose.pose.position.x = float(xyz_lidar[0])
            hyp.pose.pose.position.y = float(xyz_lidar[1])
            hyp.pose.pose.position.z = float(xyz_lidar[2])
            hyp.pose.pose.orientation.w = 1.0
            d.results.append(hyp)

            bbox = BoundingBox3D()
            bbox.center.position.x = float(xyz_lidar[0])
            bbox.center.position.y = float(xyz_lidar[1])
            bbox.center.position.z = float(xyz_lidar[2])
            bbox.center.orientation.w = 1.0
            bbox.size = Vector3(x=0.5, y=0.5, z=0.5)
            d.bbox = bbox

            out_arr.detections.append(d)

        # HUD: frames seen, total detections so far
        self._frames_seen += 1
        self._dets_total += len(boxes_xyxy)
        cv2.putText(
            annotated,
            f'frames={self._frames_seen}  raw_dets_so_far={self._dets_total}',
            (8, H - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1,
            cv2.LINE_AA,
        )

        # Publish annotated image always (even when no detections), so the
        # RViz Image panel shows the live feed.
        try:
            img_out = self.bridge.cv2_to_imgmsg(annotated, encoding='bgr8')
            img_out.header = img_msg.header
            self.pub_img.publish(img_out)
        except Exception as e:
            self.get_logger().warn(f'cv_bridge publish: {e}')

        # Big standalone OpenCV window — independent of RViz zoom issues.
        if self.show_window:
            try:
                if not self._window_inited:
                    cv2.namedWindow(self._window_name, cv2.WINDOW_NORMAL)
                    aspect = H / max(W, 1)
                    cv2.resizeWindow(
                        self._window_name,
                        self.window_width,
                        max(int(self.window_width * aspect), 360),
                    )
                    self._window_inited = True
                cv2.imshow(self._window_name, annotated)
                cv2.waitKey(1)  # required for the OpenCV event loop
            except Exception as e:
                self.get_logger().warn(f'imshow failed: {e}; disabling window')
                self.show_window = False

        # Throttled detection-count log every ~5 frames.
        if self._frames_seen % 5 == 0:
            self.get_logger().info(
                f'frame {self._frames_seen}: cloud_frame={cloud_frame} '
                f'pts_total={len(pts)} pts_in_front={int(in_front.sum())} '
                f'pts_in_img={len(pts_cam_in)} '
                f'raw_dets={len(boxes_xyxy)} kept={len(out_arr.detections)} '
                f'img={W}x{H} '
                f'K=[fx={K[0,0]:.0f},fy={K[1,1]:.0f},'
                f'cx={K[0,2]:.0f},cy={K[1,2]:.0f}]'
            )

        if out_arr.detections:
            self.pub.publish(out_arr)


def main(args=None):
    rclpy.init(args=args)
    node = SemanticNode()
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
