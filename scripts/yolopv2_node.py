#!/usr/bin/env python3
"""
ROS 2 Node: YOLOPv2 GPU Panoptic Driving Perception Node

Subscribes to `/camera/image_raw` and runs YOLOPv2 (TorchScript, CUDA FP16)
asynchronously on the newest frame to publish:
  - `/perception/lane_mask`     (sensor_msgs/Image, mono8): Mask lan duong
  - `/perception/drivable_mask` (sensor_msgs/Image, mono8): Vung duong chay
  - `/perception/obstacles`     (std_msgs/String, JSON):    Vat can + khoang cach + ms
  - `/perception/vis_image`     (sensor_msgs/Image, bgr8):  Anh overlay 3 tac vu
"""

import json
import os
import threading
from typing import Dict, List, Optional, Tuple

from ament_index_python.packages import get_package_share_directory
import cv2
from cv_bridge import CvBridge
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
from std_msgs.msg import String

from my_car_simulation.yolopv2_detector import (
    OBSTACLE_CLASS_IDS,
    TORCH_AVAILABLE,
    YOLOPv2Detector,
    draw_yolopv2_overlay,
)


def project_pixel_to_ground(
    u: float,
    v: float,
    img_w: int,
    img_h: int,
    f_cam: float = 443.6,
    cam_h: float = 0.27,
    cam_pitch: float = 0.10,
) -> Optional[Tuple[float, float, float]]:
    """Project an image pixel (u, v) onto the ground plane (x_fwd, y_left, dist)."""
    ray_pitch = cam_pitch + float(np.arctan((v - (img_h / 2.0)) / f_cam))
    if ray_pitch <= 0.03:
        return None
    x_gnd = cam_h / float(np.tan(ray_pitch))
    if x_gnd < 0.30 or x_gnd > 30.0:
        return None
    y_gnd = -((u - (img_w / 2.0)) / f_cam) * float(np.sqrt(x_gnd**2 + cam_h**2))
    dist = float(np.hypot(x_gnd, y_gnd))
    return float(x_gnd), float(y_gnd), dist


class YOLOPv2PerceptionNode(Node):
    """Asynchronous GPU perception node powered by YOLOPv2."""

    def __init__(self):
        super().__init__("yolopv2_perception_node")

        self.declare_parameter("weights_path", "")
        self.declare_parameter("img_size", 640)
        self.declare_parameter("conf_thres", 0.30)
        self.declare_parameter("iou_thres", 0.45)
        self.declare_parameter("use_gpu", True)
        self.declare_parameter("use_fp16", True)
        self.declare_parameter("f_cam", 443.6)
        self.declare_parameter("cam_h", 0.27)
        self.declare_parameter("cam_pitch", 0.10)

        self.img_size = int(self.get_parameter("img_size").value)
        self.conf_thres = float(self.get_parameter("conf_thres").value)
        self.iou_thres = float(self.get_parameter("iou_thres").value)
        self.use_gpu = bool(self.get_parameter("use_gpu").value)
        self.use_fp16 = bool(self.get_parameter("use_fp16").value)
        self.f_cam = float(self.get_parameter("f_cam").value)
        self.cam_h = float(self.get_parameter("cam_h").value)
        self.cam_pitch = float(self.get_parameter("cam_pitch").value)

        self.bridge = CvBridge()
        self.detector: Optional[YOLOPv2Detector] = None
        self.init_error: Optional[str] = None
        self._init_detector()

        qos_sensor = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        self.cam_sub = self.create_subscription(
            Image, "/camera/image_raw", self.camera_callback, qos_sensor
        )

        self.lane_mask_pub = self.create_publisher(Image, "/perception/lane_mask", 10)
        self.drivable_mask_pub = self.create_publisher(Image, "/perception/drivable_mask", 10)
        self.obstacles_pub = self.create_publisher(String, "/perception/obstacles", 10)
        self.vis_pub = self.create_publisher(Image, "/perception/vis_image", 10)

        self._frame_lock = threading.Lock()
        self._frame_event = threading.Event()
        self._latest_frame: Optional[Tuple[np.ndarray, object]] = None
        self._running = True

        self._worker = threading.Thread(target=self._inference_loop, daemon=True)
        self._worker.start()

    def _resolve_weights_path(self) -> Optional[str]:
        param_path = str(self.get_parameter("weights_path").value).strip()
        candidates = []
        if param_path:
            candidates.append(param_path)

        try:
            pkg_share = get_package_share_directory("my_car_simulation")
            candidates.append(os.path.join(pkg_share, "weights", "yolopv2.pt"))
        except Exception:
            pass

        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        candidates.extend([
            os.path.join(repo_root, "weights", "yolopv2.pt"),
            os.path.expanduser("~/ros2_ws/src/my_car_simulation/weights/yolopv2.pt"),
            os.path.join(os.getcwd(), "weights", "yolopv2.pt"),
            os.path.join(os.getcwd(), "data", "weights", "yolopv2.pt"),
        ])

        for path in candidates:
            if path and os.path.isfile(path):
                return path
        return None

    def _init_detector(self) -> None:
        if not TORCH_AVAILABLE:
            self.init_error = "PyTorch chưa được cài đặt (cần torch + CUDA trên máy GPU)."
            self.get_logger().error(f"[YOLOPv2] {self.init_error}")
            return

        weights_path = self._resolve_weights_path()
        if not weights_path:
            self.init_error = (
                "Không tìm thấy weights/yolopv2.pt. Chạy script "
                "download_yolopv2_weights.sh để tải model."
            )
            self.get_logger().error(f"[YOLOPv2] {self.init_error}")
            return

        try:
            self.detector = YOLOPv2Detector(
                weights_path=weights_path,
                img_size=self.img_size,
                conf_thres=self.conf_thres,
                iou_thres=self.iou_thres,
                use_gpu=self.use_gpu,
                use_fp16=self.use_fp16,
            )
            self.get_logger().info(
                f"=> [YOLOPv2] Sẵn sàng trên {self.detector.device_str} | weights={weights_path}"
            )
        except Exception as exc:
            self.init_error = f"Lỗi khởi tạo YOLOPv2: {exc}"
            self.get_logger().error(f"[YOLOPv2] {self.init_error}")

    def camera_callback(self, msg: Image) -> None:
        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        except Exception as exc:
            self.get_logger().warn(f"[YOLOPv2] Lỗi giải mã ảnh: {exc}")
            return

        with self._frame_lock:
            self._latest_frame = (cv_image, msg.header)
        self._frame_event.set()

    def _inference_loop(self) -> None:
        while self._running and rclpy.ok():
            if not self._frame_event.wait(timeout=0.5):
                if self.detector is None and self.init_error:
                    self._publish_error_status()
                continue

            self._frame_event.clear()
            with self._frame_lock:
                item = self._latest_frame
                self._latest_frame = None

            if item is None:
                continue

            bgr_image, header = item
            if self.detector is None:
                self._publish_error_status()
                continue

            try:
                result = self.detector.infer(bgr_image)
                self._publish_results(bgr_image, header, result)
            except Exception as exc:
                self.get_logger().warn(f"[YOLOPv2] Lỗi suy luận: {exc}")

    def _publish_error_status(self) -> None:
        msg = String()
        msg.data = json.dumps({
            "status": "UNAVAILABLE",
            "error": self.init_error or "Model chưa sẵn sàng",
            "device": "NONE",
            "inference_ms": 0.0,
            "drivable_ratio": 0.0,
            "detections": [],
        })
        self.obstacles_pub.publish(msg)

    def _publish_results(self, bgr_image: np.ndarray, header, result) -> None:
        h, w = bgr_image.shape[:2]

        # 1. Publish Lane Mask & Drivable Area Mask
        lane_msg = self.bridge.cv2_to_imgmsg(result.lane_mask, encoding="mono8")
        lane_msg.header = header
        self.lane_mask_pub.publish(lane_msg)

        da_msg = self.bridge.cv2_to_imgmsg(result.drivable_mask, encoding="mono8")
        da_msg.header = header
        self.drivable_mask_pub.publish(da_msg)

        # 2. Drivable area metrics inside lower road band (0.50h -> 0.90h)
        roi_da = result.drivable_mask[int(h * 0.50):int(h * 0.90), :]
        da_pixels = cv2.findNonZero(roi_da)
        drivable_ratio = float(np.count_nonzero(roi_da)) / float(max(roi_da.size, 1))
        drivable_center_u = float(np.median(da_pixels[:, :, 0])) if da_pixels is not None and len(da_pixels) > 20 else None

        # 3. Project obstacle bounding boxes onto ground plane
        det_dicts: List[Dict] = []
        for det in result.detections:
            if det.cls_id not in OBSTACLE_CLASS_IDS:
                continue
            x1, y1, x2, y2 = det.bbox
            cx = 0.5 * (x1 + x2)
            proj = project_pixel_to_ground(
                cx, float(y2), w, h, f_cam=self.f_cam, cam_h=self.cam_h, cam_pitch=self.cam_pitch
            )
            det_entry: Dict = {
                "bbox": [int(x1), int(y1), int(x2), int(y2)],
                "conf": round(det.conf, 3),
                "cls_id": det.cls_id,
                "label": det.label,
            }
            if proj is not None:
                det_entry["x_cam"] = round(proj[0], 3)
                det_entry["y_cam"] = round(proj[1], 3)
                det_entry["dist"] = round(proj[2], 3)
            det_dicts.append(det_entry)

        obs_msg = String()
        obs_msg.data = json.dumps({
            "status": "OK",
            "device": result.device_str,
            "inference_ms": round(result.inference_ms, 2),
            "drivable_ratio": round(drivable_ratio, 4),
            "drivable_center_u": round(drivable_center_u, 1) if drivable_center_u is not None else None,
            "detections": det_dicts,
        })
        self.obstacles_pub.publish(obs_msg)

        # 4. Publish standalone YOLOPv2 debug visualization image
        vis = draw_yolopv2_overlay(bgr_image, result.drivable_mask, result.lane_mask, det_dicts)
        fps = 1000.0 / max(result.inference_ms, 0.1)
        cv2.rectangle(vis, (8, 8), (380, 36), (15, 15, 18), -1)
        cv2.putText(
            vis,
            f"YOLOPv2 | {result.inference_ms:.1f} ms ({fps:.1f} FPS) | Obs:{len(det_dicts)}",
            (14, 27),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (80, 240, 120),
            1,
            cv2.LINE_AA,
        )
        vis_msg = self.bridge.cv2_to_imgmsg(vis, encoding="bgr8")
        vis_msg.header = header
        self.vis_pub.publish(vis_msg)

    def destroy_node(self):
        self._running = False
        self._frame_event.set()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = YOLOPv2PerceptionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
