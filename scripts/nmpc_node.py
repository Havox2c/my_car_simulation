#!/usr/bin/env python3
"""
Node: High-Speed Autonomous NMPC Controller (20Hz, 3.20 m/s Highway & Cut-In)
Mô tả: Bộ điều khiển bám làn tối ưu phi tuyến NMPC tần số cao 20Hz kết hợp hợp nhất
Thị giác YOLOPv2 (Mask làn đường + Vùng đường chạy + Vật cản trên GPU) – Quán tính – LiDAR.
"""
import os
os.environ['MPLCONFIGDIR'] = '/tmp'
import csv
import json
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan, Imu, Image
from geometry_msgs.msg import Twist, TwistStamped, Point
from std_msgs.msg import Bool, Float32, String
from visualization_msgs.msg import Marker
from cv_bridge import CvBridge
import cv2
import casadi as ca
import numpy as np

from my_car_simulation.yolopv2_detector import draw_yolopv2_overlay


def euler_from_quaternion(q):
    """Chuyển đổi Quaternion sang góc Yaw (theta) quanh trục Z"""
    siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
    cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return np.arctan2(siny_cosp, cosy_cosp)


class AutonomousNMPCNode(Node):
    def __init__(self):
        super().__init__('autonomous_nmpc_node')
        qos_sensor = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=10
        )
        self.bridge = CvBridge()

        # ==================== 1. CẢM BIẾN ĐẦU VÀO ====================
        self.camera_sub = self.create_subscription(
            Image,
            '/camera/image_raw',
            self.camera_callback,
            qos_sensor
        )
        self.lane_mask_sub = self.create_subscription(
            Image,
            '/perception/lane_mask',
            self.lane_mask_callback,
            qos_sensor
        )
        self.drivable_mask_sub = self.create_subscription(
            Image,
            '/perception/drivable_mask',
            self.drivable_mask_callback,
            qos_sensor
        )
        self.yolopv2_obs_sub = self.create_subscription(
            String,
            '/perception/obstacles',
            self.yolopv2_obstacles_callback,
            10
        )
        self.imu_sub = self.create_subscription(
            Imu,
            '/imu/data',
            self.imu_callback,
            qos_sensor
        )
        self.scan_sub = self.create_subscription(
            LaserScan,
            '/scan',
            self.scan_callback,
            qos_sensor
        )
        self.odom_sub = self.create_subscription(
            Odometry,
            '/ackermann_steering_controller/odometry',
            self.odom_callback,
            qos_sensor
        )
        self.mode_sub = self.create_subscription(
            Float32,
            '/target_speed_mode',
            self.mode_callback,
            10
        )
        self.race_start_sub = self.create_subscription(
            Bool,
            '/race_start',
            self.race_start_callback,
            10
        )

        # ==================== 2. ĐẦU RA ĐIỀU KHIỂN & BÁO CÁO ====================
        self.cmd_pub_stamped = self.create_publisher(
            TwistStamped,
            '/ackermann_steering_controller/reference',
            10
        )
        self.cmd_pub_unstamped = self.create_publisher(
            Twist,
            '/ackermann_steering_controller/reference_unstamped',
            10
        )
        self.cmd_vel_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.safety_pub = self.create_publisher(String, '/safety_status', 10)
        self.trajectory_pub = self.create_publisher(Marker, '/nmpc_trajectory_line', 10)
        self.debug_img_pub = self.create_publisher(Image, '/camera/lane_debug', 10)

        # ==================== 3. THÔNG SỐ HÌNH HỌC & CẤU HÌNH TỐC ĐỘ CAO ====================
        self.LANE_RIGHT_Y = -0.25
        self.LANE_LEFT_Y = 0.25
        self.LANE_ACCEL_Y = -0.75
        self.LANE_RAMP_START_Y = -1.35
        self.ROAD_LIMIT_Y = 0.38

        # Tọa độ xuất phát thực tế tại đầu nhánh nhập làn
        self.x_init = 20.0
        self.y_init = -1.35
        self.world_x = self.x_init
        self.world_y = self.y_init
        self.y_inertial = self.y_init
        self.cam_bias = 0.0
        self.last_odom_time = None

        self.L = 0.3                  # Wheelbase (m)
        self.N = 20                   # Prediction Horizon (20 bước x 0.05s = 1.0s)
        self.dt = 0.05                # Tần số vòng lặp 20Hz cho độ trễ thấp ở tốc độ cao

        self.v_ref = 3.20             # Vận tốc hành trình cao tốc 3.20 m/s (~115 km/h quy đổi tỷ lệ 1:10)
        self.emergency_brake = False

        self.current_y_road = self.y_init
        self.target_y_road = self.y_init

        # Bộ lọc làm mượt góc lái và gia tốc
        self.smoothed_delta = 0.0
        self.max_delta_slew = 0.06    # Giới hạn tốc độ xoay vô lăng mỗi bước 50ms
        self.current_cmd_v = 0.0
        self.max_accel_step = 0.11    # Gia tốc dọc ~2.2 m/s^2

        # Trạng thái FSM
        self.fsm_state = "RAMP_STRAIGHT"
        self.cut_in_active = False
        self.safe_stop_active = False
        self.safe_stop_start_time = None
        self.safe_stop_duration = 3.0

        # LiDAR 360 độ + Ước lượng vận tốc ngang vật cản
        self.front_dist = 999.0
        self.left_dist = 999.0
        self.right_dist = 999.0
        self.rear_dist = 999.0
        self.obs_x = 20.0
        self.obs_y = 0.0
        self.prev_obs_y = None
        self.obs_vy = 0.0
        self.last_scan_time = None
        self.surrounding_safety_details = "Chưa có dữ liệu"

        self.pos_x = 0.0
        self.pos_y = 0.0
        self.current_v = 0.0
        self.imu_yaw = 0.0
        self.imu_yaw_rate = 0.0

        self.last_valid_u_yellow = 242.0
        self.yellow_seen_counter = 0
        self.lane_detected = False
        self.camera_received = False
        self.lateral_error = 0.0
        self.heading_error = 0.0

        # Trạng thái nhận thức YOLOPv2 (Mask làn đường + Vùng đường chạy + Vật cản)
        self.latest_lane_mask = None
        self.latest_drivable_mask = None
        self.yolopv2_detections = []
        self.yolopv2_status = "WAITING"
        self.yolopv2_device = "GPU"
        self.yolopv2_ms = 0.0
        self.yolopv2_drivable_ratio = 0.0
        self.vis_obs_dist = 999.0
        self.vis_obs_x = 20.0
        self.vis_obs_y = 0.0
        self.last_yolopv2_time = None

        self.latest_trajectory = []
        self.latest_cam_frame = None

        self.race_started = False
        self.start_time = None
        self.eval_csv_path = '/home/havoc/ros2_ws/src/my_car_simulation/evaluation_charts/evaluation_data.csv'
        self.init_evaluation_log()

        self.init_nmpc_solver()

        # Timer 20Hz
        self.timer = self.create_timer(self.dt, self.control_loop)
        self.get_logger().info("=> High-Speed NMPC Node [20Hz | 3.20 m/s Highway & Cut-In] đã sẵn sàng!")

    def init_evaluation_log(self):
        os.makedirs(os.path.dirname(self.eval_csv_path), exist_ok=True)
        headers = [
            'timestamp', 'pos_x', 'pos_y', 'target_y', 'lateral_error',
            'heading', 'yaw_rate', 'steering_angle', 'linear_velocity',
            'lateral_accel', 'obstacle_dist', 'fsm_state'
        ]
        with open(self.eval_csv_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(headers)

    def log_evaluation_data(self):
        if not self.race_started or self.start_time is None:
            return
        now_sec = (self.get_clock().now() - self.start_time).nanoseconds * 1e-9
        lat_accel = float(self.current_v * self.imu_yaw_rate)
        steer_deg = float(np.degrees(self.smoothed_delta))
        row = [
            f"{now_sec:.2f}",
            f"{self.world_x:.3f}",
            f"{self.current_y_road:.3f}",
            f"{self.target_y_road:.3f}",
            f"{self.lateral_error:.3f}",
            f"{self.imu_yaw:.3f}",
            f"{self.imu_yaw_rate:.3f}",
            f"{steer_deg:.2f}",
            f"{self.current_v:.3f}",
            f"{lat_accel:.3f}",
            f"{self.front_dist:.2f}",
            self.fsm_state
        ]
        try:
            with open(self.eval_csv_path, 'a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(row)
        except Exception:
            pass

    # ==================== CALLBACK CẢM BIẾN ====================
    def imu_callback(self, msg: Imu):
        self.imu_yaw = euler_from_quaternion(msg.orientation)
        self.imu_yaw_rate = msg.angular_velocity.z

    def odom_callback(self, msg: Odometry):
        self.current_v = msg.twist.twist.linear.x
        self.pos_x = msg.pose.pose.position.x
        self.pos_y = msg.pose.pose.position.y

        now_sec = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if self.last_odom_time is not None:
            dt_odom = now_sec - self.last_odom_time
            if 0.0 < dt_odom < 0.2:
                dx = self.current_v * float(np.cos(self.imu_yaw)) * dt_odom
                dy = self.current_v * float(np.sin(self.imu_yaw)) * dt_odom
                self.world_x += dx
                self.y_inertial += dy
                self.current_y_road = float(self.y_inertial + self.cam_bias)
                self.world_y = self.current_y_road
        self.last_odom_time = now_sec

    def scan_callback(self, msg: LaserScan):
        try:
            ranges = np.array(msg.ranges)
            total_beams = len(ranges)
            if total_beams == 0:
                return
            angles = msg.angle_min + np.arange(total_beams) * msg.angle_increment
            valid_mask = (~np.isinf(ranges)) & (~np.isnan(ranges)) & (ranges >= msg.range_min) & (ranges <= msg.range_max)

            now_sec = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            front_mask = valid_mask & (np.abs(angles) <= 0.65)
            if np.any(front_mask):
                front_indices = np.where(front_mask)[0]
                min_i = front_indices[np.argmin(ranges[front_indices])]
                self.front_dist = float(ranges[min_i])
                ang = angles[min_i]
                self.obs_x = float(self.front_dist * np.cos(ang))
                new_obs_y = float(self.front_dist * np.sin(ang))

                if self.prev_obs_y is not None and self.last_scan_time is not None:
                    dt_s = now_sec - self.last_scan_time
                    if 0.02 < dt_s < 0.35 and abs(new_obs_y - self.prev_obs_y) < 0.45:
                        raw_vy = (new_obs_y - self.prev_obs_y) / dt_s
                        self.obs_vy = float(0.6 * self.obs_vy + 0.4 * raw_vy)
                self.prev_obs_y = new_obs_y
                self.obs_y = new_obs_y
            else:
                self.front_dist = 999.0
                self.obs_x = 20.0
                self.obs_y = 0.0
                self.prev_obs_y = None
                self.obs_vy = 0.0
            self.last_scan_time = now_sec

            left_mask = valid_mask & (angles > 0.65) & (angles < 2.18)
            self.left_dist = float(np.min(ranges[left_mask])) if np.any(left_mask) else 999.0

            right_mask = valid_mask & (angles > -2.18) & (angles < -0.65)
            self.right_dist = float(np.min(ranges[right_mask])) if np.any(right_mask) else 999.0

            rear_mask = valid_mask & (np.abs(angles) >= 2.18)
            self.rear_dist = float(np.min(ranges[rear_mask])) if np.any(rear_mask) else 999.0
        except Exception as e:
            self.get_logger().warn(f"Lỗi xử lý LiDAR: {e}")

    def check_surrounding_safety(self):
        rear_safe = self.rear_dist >= 0.45
        left_safe = self.left_dist >= 0.35
        right_safe = self.right_dist >= 0.20
        is_safe = rear_safe and left_safe and right_safe
        details = (
            f"Sau: {self.rear_dist:.2f}m ({'OK' if rear_safe else 'GẦN'}) | "
            f"Trái: {self.left_dist:.2f}m ({'OK' if left_safe else 'CẢN'}) | "
            f"Phải: {self.right_dist:.2f}m ({'OK' if right_safe else 'HẸP'})"
        )
        self.surrounding_safety_details = details
        return is_safe, details

    def mode_callback(self, msg: Float32):
        target = msg.data
        if target < 0:
            self.emergency_brake = True
            self.v_ref = 0.0
        else:
            self.emergency_brake = False
            self.v_ref = target

    def race_start_callback(self, msg: Bool):
        self.race_started = msg.data
        if self.race_started:
            self.start_time = self.get_clock().now()
            self.safe_stop_active = False
            self.emergency_brake = False
            self.cut_in_active = False
            self.current_cmd_v = 0.60
            self.smoothed_delta = 0.0
            self.fsm_state = "RAMP_STRAIGHT"
            self.world_x = self.x_init
            self.world_y = self.y_init
            self.y_inertial = self.y_init
            self.cam_bias = 0.0
            self.target_y_road = self.y_init
            self.current_y_road = self.y_init
            self.get_logger().info("🏁 [RACE START - HIGH SPEED] Xe xuất phát hướng tới vận tốc hành trình 3.20 m/s!")
        else:
            self.fsm_state = "SAFE_STOP"
            self.current_cmd_v = 0.0
            self.smoothed_delta = 0.0
            self._publish_cmd(0.0, 0.0)
            safety_msg = String()
            safety_msg.data = "TERMINAL_STOP: Dừng xe theo lệnh"
            self.safety_pub.publish(safety_msg)

    def get_road_reference(self, wx_query: float):
        dx = 0.05

        def _y_center(x_val: float) -> float:
            if x_val < 20.0:
                return self.LANE_RAMP_START_Y
            elif x_val < 32.0:
                t_r = (32.0 - x_val) / 12.0
                return -0.75 - 0.60 * (0.5 - 0.5 * float(np.cos(t_r * np.pi)))
            elif x_val < 42.0:
                return self.LANE_ACCEL_Y
            elif x_val < 56.0:
                t_m = (x_val - 42.0) / 14.0
                t_s = t_m * t_m * (3.0 - 2.0 * t_m)
                return self.LANE_ACCEL_Y + (self.LANE_RIGHT_Y - self.LANE_ACCEL_Y) * t_s
            else:
                return self.LANE_RIGHT_Y

        y_ref = _y_center(wx_query)
        dy_dx = (_y_center(wx_query + dx) - _y_center(wx_query - dx)) / (2.0 * dx)
        theta_ref = float(np.arctan(dy_dx))
        return float(y_ref), theta_ref

    # ==================== NHẬN DIỆN LÀN ĐƯỜNG & VẬT CẢN BẰNG YOLOPv2 ====================
    def lane_mask_callback(self, msg: Image):
        try:
            lane_mask = self.bridge.imgmsg_to_cv2(msg, desired_encoding='mono8')
            self.latest_lane_mask = lane_mask
            h, w = lane_mask.shape[:2]
            roi_y_start = int(h * 0.35)
            roi_y_end = int(h * 0.90)
            roi = lane_mask[roi_y_start:roi_y_end, :]
            roi_h = roi.shape[0]
            car_center_x = w / 2.0

            l_pts = cv2.findNonZero(roi)
            y_cam_raw = None

            if l_pts is not None and len(l_pts) > 25:
                ys = l_pts[:, :, 1].flatten()
                xs = l_pts[:, :, 0].flatten()
                valid_idx = (ys >= int(roi_h * 0.25)) & (ys <= int(roi_h * 0.88))
                if np.any(valid_idx):
                    u_lane = float(np.median(xs[valid_idx]))
                else:
                    u_lane = float(np.median(xs))
                self.last_valid_u_yellow = u_lane
                self.yellow_seen_counter = 0
                self.lane_detected = True

                vs_full = ys + roi_y_start
                us_full = xs
                band = (
                    (vs_full >= int(h * 0.54)) &
                    (vs_full <= int(h * 0.86)) &
                    (us_full >= 20) &
                    (us_full <= w - 20)
                )
                if np.sum(band) >= 20:
                    f_cam = 443.6
                    cam_h = 0.27
                    cam_pitch = 0.10
                    ray_pitch = cam_pitch + np.arctan((vs_full[band] - (h / 2.0)) / f_cam)
                    valid_ray = ray_pitch > 0.04
                    if np.sum(valid_ray) >= 15:
                        x_gnd = cam_h / np.tan(ray_pitch[valid_ray])
                        in_range = (x_gnd >= 0.75) & (x_gnd <= 3.6)
                        if np.sum(in_range) >= 15:
                            u_sub = us_full[band][valid_ray][in_range]
                            x_sub = x_gnd[in_range]
                            y_gnd = -((u_sub - car_center_x) / f_cam) * np.sqrt(x_sub**2 + cam_h**2)
                            y_samples = -(x_sub * np.sin(self.imu_yaw) + y_gnd * np.cos(self.imu_yaw))

                            gated = y_samples[np.abs(y_samples - self.y_inertial) < 0.18]
                            if len(gated) >= 15:
                                y_cam_raw = float(np.median(gated))
            else:
                self.yellow_seen_counter += 1
                if self.yellow_seen_counter >= 12:
                    self.lane_detected = False

            if self.world_x >= 46.0 and y_cam_raw is not None:
                target_bias = float(np.clip(y_cam_raw - self.y_inertial, -0.12, 0.12))
                self.cam_bias = float(0.85 * self.cam_bias + 0.15 * target_bias)

            self.current_y_road = float(self.y_inertial + self.cam_bias)
            self.world_y = self.current_y_road
            self.lateral_error = float(self.current_y_road - self.target_y_road)
            self.heading_error = float(self.imu_yaw)
            self.last_yolopv2_time = self.get_clock().now()
        except Exception as e:
            self.get_logger().warn(f"Lỗi xử lý Lane Mask YOLOPv2: {e}")

    def drivable_mask_callback(self, msg: Image):
        try:
            self.latest_drivable_mask = self.bridge.imgmsg_to_cv2(msg, desired_encoding='mono8')
        except Exception as e:
            self.get_logger().warn(f"Lỗi xử lý Drivable Mask YOLOPv2: {e}")

    def yolopv2_obstacles_callback(self, msg: String):
        try:
            payload = json.loads(msg.data)
            self.yolopv2_status = str(payload.get("status", "UNKNOWN"))
            self.yolopv2_device = str(payload.get("device", "GPU"))
            self.yolopv2_ms = float(payload.get("inference_ms", 0.0))
            self.yolopv2_drivable_ratio = float(payload.get("drivable_ratio", 0.0))
            detections = payload.get("detections", [])
            self.yolopv2_detections = detections

            nearest_dist = 999.0
            nearest_x = 20.0
            nearest_y = 0.0
            for det in detections:
                x_cam = det.get("x_cam")
                y_cam = det.get("y_cam")
                dist = det.get("dist")
                if x_cam is not None and y_cam is not None and dist is not None:
                    if x_cam > 0.30 and abs(y_cam) < 0.70 and dist < nearest_dist:
                        nearest_dist = float(dist)
                        nearest_x = float(x_cam)
                        nearest_y = float(y_cam)

            self.vis_obs_dist = nearest_dist
            self.vis_obs_x = nearest_x
            self.vis_obs_y = nearest_y
            self.last_yolopv2_time = self.get_clock().now()
        except Exception as e:
            self.get_logger().warn(f"Lỗi giải mã dữ liệu YOLOPv2: {e}")

    def camera_callback(self, msg: Image):
        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            self.latest_cam_frame = cv_image
            self.current_y_road = float(self.y_inertial + self.cam_bias)
            self.world_y = self.current_y_road
            self.lateral_error = float(self.current_y_road - self.target_y_road)
            self.heading_error = float(self.imu_yaw)
            self.camera_received = True

            hud_image = self.render_hud_dashboard(cv_image, self.last_valid_u_yellow)
            debug_msg = self.bridge.cv2_to_imgmsg(hud_image, encoding="bgr8")
            self.debug_img_pub.publish(debug_msg)
        except Exception as e:
            self.get_logger().warn(f"Lỗi xử lý ảnh Camera: {e}")

    def render_hud_dashboard(self, cam_raw, u_yellow):
        canvas_w, canvas_h = 960, 540
        canvas = np.full((canvas_h, canvas_w, 3), 20, dtype=np.uint8)

        # 1. Header Bar
        cv2.rectangle(canvas, (0, 0), (canvas_w, 36), (16, 16, 18), -1)
        cv2.line(canvas, (0, 36), (canvas_w, 36), (55, 55, 60), 1)
        title_text = "BANG THONG SO XE TU HANH GAZEBO  |  CAO TOC 3.20 M/S & XE CAT NGANG"
        cv2.putText(canvas, title_text, (15, 24), cv2.FONT_HERSHEY_DUPLEX, 0.50, (240, 240, 240), 1, cv2.LINE_AA)
        ros_box_x = canvas_w - 90
        cv2.rectangle(canvas, (ros_box_x, 8), (canvas_w - 15, 28), (35, 75, 45), -1)
        cv2.putText(canvas, "20 Hz", (ros_box_x + 12, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (80, 230, 100), 1, cv2.LINE_AA)

        # 2. Khung Camera Trực Tiếp Gazebo + Overlay YOLOPv2 (Trái)
        cam_x1, cam_y1 = 12, 44
        cam_w, cam_h = 624, 482
        cam_x2, cam_y2 = cam_x1 + cam_w, cam_y1 + cam_h
        cv2.rectangle(canvas, (cam_x1 - 2, cam_y1 - 2), (cam_x2 + 2, cam_y2 + 2), (0, 140, 255), 2)
        cam_annotated = draw_yolopv2_overlay(
            cam_raw,
            self.latest_drivable_mask,
            self.latest_lane_mask,
            self.yolopv2_detections,
        )
        cam_view = cv2.resize(cam_annotated, (cam_w, cam_h))

        # Vẽ dải thảm quỹ đạo màu xanh dương Tesla (mở rộng tầm nhìn tới 5.5m)
        if len(self.latest_trajectory) > 2:
            z_height = 0.23
            pitch = 0.10
            f_cam = 440.0

            def project_pt(x, y):
                x_cam = -y
                z_cam = x
                y_cam = z_height
                y_prime = y_cam * np.cos(pitch) + z_cam * np.sin(pitch)
                z_prime = -y_cam * np.sin(pitch) + z_cam * np.cos(pitch)
                if z_prime <= 0.20:
                    return None
                u = int((cam_w / 2.0) + f_cam * (x_cam / z_prime))
                v = int((cam_h / 2.0) + f_cam * (y_prime / z_prime))
                if 0 <= u < cam_w and 0 <= v < cam_h:
                    return (u, v)
                return None

            w_half = 0.13
            dense_traj = list(self.latest_trajectory)
            if len(dense_traj) >= 2:
                last_p = dense_traj[-1]
                prev_p = dense_traj[-2]
                dx_step = last_p[0] - prev_p[0]
                dy_step = last_p[1] - prev_p[1]
                for extra_i in range(1, 12):
                    dense_traj.append((last_p[0] + extra_i * dx_step, last_p[1] + extra_i * dy_step))

            left_pts = []
            right_pts = []
            center_pts = []
            for (px, py) in dense_traj:
                if px < 0.55 or px > 5.5:
                    continue
                p_c = project_pt(px, py)
                p_l = project_pt(px, py + w_half)
                p_r = project_pt(px, py - w_half)
                if p_c and p_l and p_r:
                    center_pts.append(p_c)
                    left_pts.append(p_l)
                    right_pts.append(p_r)

            if len(left_pts) >= 2 and len(right_pts) >= 2:
                poly_pts = np.array(left_pts + right_pts[::-1], dtype=np.int32)
                overlay = cam_view.copy()
                ribbon_color = (20, 140, 255) if self.cut_in_active else (255, 175, 20)
                cv2.fillPoly(overlay, [poly_pts], ribbon_color)
                cv2.addWeighted(overlay, 0.45, cam_view, 0.55, 0, cam_view)
                cv2.polylines(cam_view, [np.array(left_pts, dtype=np.int32)], False, (255, 230, 80), 2, cv2.LINE_AA)
                cv2.polylines(cam_view, [np.array(right_pts, dtype=np.int32)], False, (255, 230, 80), 2, cv2.LINE_AA)

                num_pts = len(center_pts)
                if num_pts >= 4:
                    for ch_idx in [int(num_pts * 0.25), int(num_pts * 0.55), int(num_pts * 0.85)]:
                        if ch_idx < num_pts:
                            c_pt = center_pts[ch_idx]
                            l_pt = left_pts[ch_idx]
                            r_pt = right_pts[ch_idx]
                            tip_y = max(c_pt[1] - 8, 0)
                            tip_pt = (c_pt[0], tip_y)
                            cv2.line(cam_view, l_pt, tip_pt, (255, 245, 160), 2, cv2.LINE_AA)
                            cv2.line(cam_view, r_pt, tip_pt, (255, 245, 160), 2, cv2.LINE_AA)

        canvas[cam_y1:cam_y2, cam_x1:cam_x2] = cam_view
        yolop_label = (
            f"YOLOPv2 ({self.yolopv2_ms:.1f} ms | Vung chay: {self.yolopv2_drivable_ratio * 100:.0f}%)"
            if self.yolopv2_status == "OK"
            else f"YOLOPv2 ({self.yolopv2_status})"
        )
        cv2.putText(canvas, yolop_label, (cam_x1 + 12, cam_y1 + 22),
                    cv2.FONT_HERSHEY_DUPLEX, 0.50, (0, 215, 255), 1, cv2.LINE_AA)

        if self.front_dist < 6.5 and self.obs_x > 0.0 and (abs(self.obs_y) < 0.50 or self.cut_in_active):
            box_x1 = cam_x1 + 95
            box_y1 = cam_y1 + 56
            box_x2 = box_x1 + 370
            box_y2 = box_y1 + 36
            cv2.rectangle(canvas, (box_x1, box_y1), (box_x2, box_y2), (10, 10, 10), -1)
            cv2.rectangle(canvas, (box_x1, box_y1), (box_x2, box_y2), (0, 0, 230), 2)
            alert_txt = (
                f"!! XE CAT NGANG: {self.front_dist:.2f} m !!"
                if self.cut_in_active
                else f"!! VAT CAN PHIA TRUOC: {self.front_dist:.2f} m !!"
            )
            cv2.putText(canvas, alert_txt, (box_x1 + 14, box_y1 + 24),
                        cv2.FONT_HERSHEY_DUPLEX, 0.58, (0, 0, 255), 2, cv2.LINE_AA)

        badge_x1 = cam_x1 + 14
        badge_y1 = cam_y2 - 42
        badge_x2 = badge_x1 + 225
        badge_y2 = cam_y2 - 12
        cv2.rectangle(canvas, (badge_x1, badge_y1), (badge_x2, badge_y2), (12, 12, 12), -1)
        cv2.rectangle(canvas, (badge_x1, badge_y1), (badge_x2, badge_y2), (0, 180, 230), 2)
        cv2.putText(canvas, f"{self.current_v:.2f} m/s ({self.current_v * 3.6:.1f} km/h)",
                    (badge_x1 + 10, badge_y1 + 21), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (80, 255, 120), 2, cv2.LINE_AA)

        # 3. Right Pane: Dashboard Cards
        card_x1 = 648
        card_w = 300
        card_x2 = card_x1 + card_w

        def draw_card_frame(y1, y2):
            cv2.rectangle(canvas, (card_x1, y1), (card_x2, y2), (28, 28, 32), -1)
            cv2.rectangle(canvas, (card_x1, y1), (card_x2, y2), (70, 60, 50), 1)

        c1_y1, c1_y2 = 44, 142
        draw_card_frame(c1_y1, c1_y2)
        cv2.putText(canvas, "DONG HO VAN TOC", (card_x1 + 12, c1_y1 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (180, 180, 180), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"Muc tieu: {self.v_ref:.2f} m/s", (card_x1 + 12, c1_y1 + 34), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 180, 230), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"{self.current_v:.2f}", (card_x1 + 12, c1_y1 + 78), cv2.FONT_HERSHEY_SIMPLEX, 1.25, (0, 255, 0), 3, cv2.LINE_AA)
        bar_x = card_x1 + 12
        bar_y = c1_y1 + 86
        bar_w = card_w - 24
        bar_h = 7
        cv2.rectangle(canvas, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (50, 50, 50), -1)
        fill_ratio = float(np.clip(self.current_v / max(self.v_ref, 0.1), 0.0, 1.0))
        cv2.rectangle(canvas, (bar_x, bar_y), (bar_x + int(bar_w * fill_ratio), bar_y + bar_h), (0, 255, 0), -1)

        c2_y1, c2_y2 = 148, 230
        draw_card_frame(c2_y1, c2_y2)
        steer_deg = float(np.degrees(self.smoothed_delta))
        cv2.putText(canvas, "HE THONG LAI ACKERMANN", (card_x1 + 12, c2_y1 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (180, 180, 180), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"Goc lai: {steer_deg:+.1f} deg", (card_x1 + 12, c2_y1 + 42), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 255), 2, cv2.LINE_AA)
        sbar_x = card_x1 + 12
        sbar_y = c2_y1 + 56
        sbar_w = card_w - 24
        sbar_h = 10
        cv2.rectangle(canvas, (sbar_x, sbar_y), (sbar_x + sbar_w, sbar_y + sbar_h), (40, 40, 45), -1)
        center_x = sbar_x + sbar_w // 2
        cv2.line(canvas, (center_x, sbar_y - 2), (center_x, sbar_y + sbar_h + 2), (200, 200, 200), 2)
        steer_norm = float(np.clip(steer_deg / 45.0, -1.0, 1.0))
        target_ind_x = center_x + int(steer_norm * (sbar_w // 2))
        cv2.rectangle(canvas, (min(center_x, target_ind_x), sbar_y + 1), (max(center_x, target_ind_x), sbar_y + sbar_h - 1), (0, 200, 255), -1)

        c3_y1, c3_y2 = 236, 402
        draw_card_frame(c3_y1, c3_y2)
        cv2.putText(canvas, "RADAR MINI 2D (LIDAR)", (card_x1 + 12, c3_y1 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (180, 180, 180), 1, cv2.LINE_AA)
        radar_cx = card_x1 + card_w // 2
        radar_cy = c3_y1 + 86
        max_radar_r = 58
        cv2.circle(canvas, (radar_cx, radar_cy), int(max_radar_r * 0.33), (45, 50, 45), 1, cv2.LINE_AA)
        cv2.circle(canvas, (radar_cx, radar_cy), int(max_radar_r * 0.66), (50, 60, 50), 1, cv2.LINE_AA)
        cv2.circle(canvas, (radar_cx, radar_cy), max_radar_r, (60, 75, 60), 1, cv2.LINE_AA)
        cv2.line(canvas, (radar_cx - max_radar_r, radar_cy), (radar_cx + max_radar_r, radar_cy), (45, 55, 45), 1)
        cv2.line(canvas, (radar_cx, radar_cy - max_radar_r), (radar_cx, radar_cy + max_radar_r), (45, 55, 45), 1)
        cv2.rectangle(canvas, (radar_cx - 5, radar_cy - 10), (radar_cx + 5, radar_cy + 10), (0, 255, 0), -1)
        if self.front_dist < 7.5 and self.obs_x > 0.0:
            scale = max_radar_r / 7.5
            obs_px = radar_cx - int(self.obs_y * scale)
            obs_py = radar_cy - int(self.obs_x * scale)
            if (radar_cx - max_radar_r <= obs_px <= radar_cx + max_radar_r) and (radar_cy - max_radar_r <= obs_py <= radar_cy + max_radar_r):
                cv2.rectangle(canvas, (obs_px - 4, obs_py - 4), (obs_px + 4, obs_py + 4), (0, 0, 255), -1)
        pos_str = f"y_road: {self.current_y_road:+.2f}m | ey: {self.lateral_error:+.2f}m"
        cv2.putText(canvas, pos_str, (card_x1 + 12, c3_y2 - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 215, 255), 1, cv2.LINE_AA)

        c4_y1, c4_y2 = 408, 494
        draw_card_frame(c4_y1, c4_y2)
        cv2.putText(canvas, "TRANG THAI KICH BAN", (card_x1 + 12, c4_y1 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (180, 180, 180), 1, cv2.LINE_AA)
        badge_rect = (card_x1 + 12, c4_y1 + 30, card_w - 24, 38)
        if not self.race_started:
            badge_color = (60, 60, 60)
            badge_text = "CHO LENH KHOI DONG"
        elif self.fsm_state == "RAMP_STRAIGHT":
            badge_color = (30, 90, 200)
            badge_text = "1. BAM CONG NHANH NHAP LAN"
        elif self.fsm_state == "MERGING":
            badge_color = (200, 120, 0)
            badge_text = "2. DANH LAI NHAP LAN CHINH"
        elif self.fsm_state == "NORMAL" and self.cut_in_active:
            badge_color = (0, 85, 220)
            badge_text = "3. PHANH NHUONG XE CAT NGANG"
        elif self.fsm_state == "NORMAL":
            badge_color = (40, 160, 50)
            badge_text = "3. CAO TOC 3.20 M/S (-0.25m)"
        elif self.fsm_state == "SAFE_STOP":
            badge_color = (0, 0, 200)
            badge_text = "DUNG AN TOAN"
        else:
            badge_color = (50, 50, 50)
            badge_text = "DANG XU LY..."
        cv2.rectangle(canvas, (badge_rect[0], badge_rect[1]), (badge_rect[0] + badge_rect[2], badge_rect[1] + badge_rect[3]), badge_color, -1)
        cv2.putText(canvas, badge_text, (badge_rect[0] + 6, badge_rect[1] + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 2, cv2.LINE_AA)

        cv2.putText(canvas, "Controller v3.20 | YOLOPv2-GPU + VI-NMPC", (canvas_w - 340, canvas_h - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.40, (120, 120, 120), 1, cv2.LINE_AA)
        return canvas

    # ==================== BỘ GIẢI NMPC TỐC ĐỘ CAO (20Hz) ====================
    def init_nmpc_solver(self):
        x = ca.SX.sym('x'); y = ca.SX.sym('y'); theta = ca.SX.sym('theta'); v = ca.SX.sym('v')
        states = ca.vertcat(x, y, theta, v)
        n_states = states.numel()
        a = ca.SX.sym('a'); delta = ca.SX.sym('delta')
        controls = ca.vertcat(a, delta)
        n_controls = controls.numel()
        rhs = ca.vertcat(
            v * ca.cos(theta),
            v * ca.sin(theta),
            (v / self.L) * ca.tan(delta),
            a
        )
        f = ca.Function('f', [states, controls], [rhs])
        X = ca.SX.sym('X', n_states, self.N + 1)
        U = ca.SX.sym('U', n_controls, self.N)

        idx_y_ref = 4
        idx_th_ref = 4 + (self.N + 1)
        idx_v_ref = 4 + 2 * (self.N + 1)
        idx_obs_x = idx_v_ref + 1
        idx_obs_y = idx_v_ref + 2
        P = ca.SX.sym('P', idx_obs_y + 1)

        obj = 0
        g = [X[:, 0] - P[:4]]

        Q_y = 110.0       # Giữ chặt tâm làn ở 3.2 m/s
        Q_theta = 55.0    # Chống lắc góc hướng ở tốc độ cao
        Q_v = 4.5
        R_a = 0.4
        R_delta = 8.0
        R_ddelta = 24.0   # Khử giật vô lăng ở tốc độ cao
        W_obs = 12.0

        for k in range(self.N):
            st = X[:, k]
            con = U[:, k]
            y_ref_k = P[idx_y_ref + k]
            th_ref_k = P[idx_th_ref + k]

            obj += Q_y * (st[1] - y_ref_k)**2 + Q_theta * (st[2] - th_ref_k)**2 + Q_v * (st[3] - P[idx_v_ref])**2
            obj += R_a * (con[0])**2 + R_delta * (con[1])**2
            if k > 0:
                prev_con = U[:, k - 1]
                obj += R_ddelta * (con[1] - prev_con[1])**2

            dx = st[0] - P[idx_obs_x]
            dy = st[1] - P[idx_obs_y]
            obs_penalty = W_obs * ca.exp(-(dx**2 / 2.2 + dy**2 / 0.16))
            obj += obs_penalty

            st_next = X[:, k + 1]
            st_step = st + self.dt * f(st, con)
            g.append(st_next - st_step)

        st_N = X[:, self.N]
        obj += (2.5 * Q_y) * (st_N[1] - P[idx_y_ref + self.N])**2
        obj += (2.5 * Q_theta) * (st_N[2] - P[idx_th_ref + self.N])**2

        OPT_variables = ca.vertcat(ca.reshape(X, -1, 1), ca.reshape(U, -1, 1))
        nlp_prob = {'f': obj, 'x': OPT_variables, 'g': ca.vertcat(*g), 'p': P}

        opts = {
            'ipopt.print_level': 0,
            'print_time': 0,
            'ipopt.sb': 'yes',
            'ipopt.max_iter': 80,
            'ipopt.tol': 1e-4
        }
        self.solver = ca.nlpsol('solver', 'ipopt', nlp_prob, opts)
        self.lbx = []
        self.ubx = []
        for _ in range(self.N + 1):
            self.lbx += [-ca.inf, -1.75, -0.75, 0.0]
            self.ubx += [ ca.inf,  1.50,  0.75, 3.8]
        for _ in range(self.N):
            self.lbx += [-4.0, -0.45]
            self.ubx += [ 2.5,  0.45]
        self.lbg = [0.0] * ((self.N + 1) * n_states)
        self.ubg = [0.0] * ((self.N + 1) * n_states)

    def _publish_cmd(self, v_cmd, omega_cmd):
        msg_stamped = TwistStamped()
        msg_stamped.header.stamp = self.get_clock().now().to_msg()
        msg_stamped.header.frame_id = 'base_link'
        msg_stamped.twist.linear.x = float(v_cmd)
        msg_stamped.twist.angular.z = float(omega_cmd)
        self.cmd_pub_stamped.publish(msg_stamped)

        msg_unstamped = Twist()
        msg_unstamped.linear.x = float(v_cmd)
        msg_unstamped.angular.z = float(omega_cmd)
        self.cmd_pub_unstamped.publish(msg_unstamped)
        self.cmd_vel_pub.publish(msg_unstamped)

    # ==================== VÒNG LẶP ĐIỀU KHIỂN CHÍNH (20Hz) ====================
    def control_loop(self):
        now = self.get_clock().now()
        if not self.race_started:
            self.current_cmd_v = 0.0
            self.smoothed_delta = 0.0
            self._publish_cmd(0.0, 0.0)
            safety_msg = String()
            safety_msg.data = "WAITING_FOR_START: Chờ lệnh START từ terminal..."
            self.safety_pub.publish(safety_msg)
            return

        safety_msg = String()
        if self.emergency_brake:
            self.safe_stop_active = True
            self.current_cmd_v = 0.0
            self._publish_cmd(0.0, 0.0)
            safety_msg.data = "SAFE_STOP: Phanh khẩn cấp từ người dùng"
            self.safety_pub.publish(safety_msg)
            return

        wx = float(self.world_x)
        wy = float(self.current_y_road)
        eff_front_dist = self.front_dist

        if self.front_dist < 0.40 and self.left_dist < 0.30 and self.right_dist < 0.20:
            self.fsm_state = "SAFE_STOP"
            self.safe_stop_start_time = now
            self.safe_stop_active = True
            self.current_cmd_v = 0.0
            self._publish_cmd(0.0, 0.0)
            safety_msg.data = "SAFE_STOP: Vật cản phong tỏa hoàn toàn!"
            self.safety_pub.publish(safety_msg)
            return

        if self.fsm_state == "SAFE_STOP":
            time_stopped = (now - self.safe_stop_start_time).nanoseconds * 1e-9 if self.safe_stop_start_time else 0.0
            if time_stopped < self.safe_stop_duration:
                self.current_cmd_v = 0.0
                self._publish_cmd(0.0, 0.0)
                safety_msg.data = f"SAFE_STOP: Đang đếm ngược [{time_stopped:.1f}/{self.safe_stop_duration:.0f}s]"
                self.safety_pub.publish(safety_msg)
                return
            else:
                self.safe_stop_active = False
                self.fsm_state = "RAMP_STRAIGHT"
                self.target_y_road = wy
                self.current_cmd_v = 0.40

        elif self.fsm_state == "RAMP_STRAIGHT":
            self.cut_in_active = False
            y_curve, _ = self.get_road_reference(wx)
            self.target_y_road = y_curve
            safety_msg.data = f"RAMP_CURVE: x={wx:.1f}m | y_ref={y_curve:+.2f}m"
            self.safety_pub.publish(safety_msg)
            if wx >= 32.0:
                self.fsm_state = "MERGING"
                self.get_logger().info("🔀 [NHẬP LÀN] x=32m → Bắt đầu nhập vào làn chính!")
                safety_msg.data = "MERGING: Đang nhập vào làn chính!"
                self.safety_pub.publish(safety_msg)

        elif self.fsm_state == "MERGING":
            self.cut_in_active = False
            y_curve, _ = self.get_road_reference(wx)
            self.target_y_road = y_curve
            safety_msg.data = f"MERGING: x={wx:.1f}m | y_target={self.target_y_road:+.2f}m"
            self.safety_pub.publish(safety_msg)
            if wx >= 56.0 and abs(wy - self.LANE_RIGHT_Y) < 0.18:
                self.fsm_state = "NORMAL"
                self.target_y_road = self.LANE_RIGHT_Y
                self.get_logger().info("✅ [NHẬP LÀN HOÀN THÀNH] Tăng tốc lên 3.20 m/s trên làn chính (-0.25m)!")
                safety_msg.data = "NORMAL: Tăng tốc hành trình 3.20 m/s!"
                self.safety_pub.publish(safety_msg)

        elif self.fsm_state == "NORMAL":
            self.target_y_road = self.LANE_RIGHT_Y
            vis_fresh = (
                self.last_yolopv2_time is not None
                and ((now - self.last_yolopv2_time).nanoseconds * 1e-9) < 0.5
            )
            eff_front_dist = self.front_dist
            eff_obs_y = self.obs_y
            if vis_fresh and self.vis_obs_dist < eff_front_dist and abs(self.vis_obs_y) < 0.50:
                eff_front_dist = self.vis_obs_dist
                eff_obs_y = self.vis_obs_y

            in_my_lane = (0.35 <= eff_front_dist <= 6.5 and (self.obs_x > 0.0 or vis_fresh) and abs(eff_obs_y) < 0.30)
            cutting_across = (
                0.35 <= self.front_dist <= 7.0 and self.obs_x > 0.0 and
                abs(self.obs_y) < 0.54 and self.obs_vy < -0.04
            )
            self.cut_in_active = bool(in_my_lane or cutting_across)

            if self.cut_in_active:
                safety_msg.data = f"CUT_IN_YIELD: Xe cắt ngang cách {eff_front_dist:.1f}m (vy={self.obs_vy:+.2f}m/s)"
                self.safety_pub.publish(safety_msg)
            else:
                safety_msg.data = f"HIGHWAY_3.2: Bám làn chính | x={wx:.1f}m"
                self.safety_pub.publish(safety_msg)

        # 2. GIẢI BÀI TOÁN TỐI ƯU NMPC THEO QUỸ ĐẠO CONG PHÍA TRƯỚC
        y0 = float(np.clip(self.current_y_road, -1.70, 1.45))
        psi0 = float(self.imu_yaw)
        current_v = max(self.current_v, 0.0)
        cos_yaw = float(np.cos(psi0))
        sin_yaw = float(np.sin(psi0))

        # Điều chỉnh vận tốc mục tiêu (ACC tốc độ cao khi phát hiện xe cắt ngang)
        if self.fsm_state == "RAMP_STRAIGHT":
            target_v = 1.15
        elif self.fsm_state == "MERGING":
            target_v = 1.35
        elif self.fsm_state == "NORMAL" and self.cut_in_active:
            if eff_front_dist < 1.55:
                target_v = 0.0
            else:
                target_v = float(np.clip(0.95 * (eff_front_dist - 1.80) + 1.25, 0.0, self.v_ref))
        else:
            target_v = self.v_ref

        v_pred = max(current_v, 0.8)
        y_refs = []
        th_refs = []
        x_init_guess = np.zeros((4, self.N + 1))
        for k in range(self.N + 1):
            x_rel_k = k * v_pred * self.dt
            y_rk, th_rk = self.get_road_reference(wx + x_rel_k)
            y_refs.append(y_rk)
            th_refs.append(th_rk)
            x_init_guess[0, k] = x_rel_k
            x_init_guess[1, k] = y_rk
            x_init_guess[2, k] = th_rk
            x_init_guess[3, k] = target_v

        if wx >= 34.0 and self.front_dist < 8.0 and not self.cut_in_active:
            obs_x_road = float(cos_yaw * self.obs_x - sin_yaw * self.obs_y)
            obs_y_road = float(y0 + sin_yaw * self.obs_x + cos_yaw * self.obs_y)
        else:
            obs_x_road = 30.0
            obs_y_road = 5.0

        p_val = np.concatenate([
            np.array([0.0, y0, psi0, current_v]),
            np.array(y_refs),
            np.array(th_refs),
            np.array([target_v, obs_x_road, obs_y_road])
        ])

        x0_sol = np.vstack([
            x_init_guess.reshape((-1, 1), order='F'),
            np.zeros((self.N * 2, 1))
        ])

        try:
            res = self.solver(x0=x0_sol, lbx=self.lbx, ubx=self.ubx, lbg=self.lbg, ubg=self.ubg, p=p_val)
            u_opt = res['x'][(self.N + 1) * 4:]
            raw_delta_cmd = float(u_opt[1])

            # Giới hạn chặt góc lái ở tốc độ cao 3.2 m/s để tránh văng đuôi
            if self.fsm_state == "NORMAL":
                raw_delta_cmd = float(np.clip(raw_delta_cmd, -np.radians(11), np.radians(11)))
            else:
                raw_delta_cmd = float(np.clip(raw_delta_cmd, -np.radians(22), np.radians(22)))

            x_opt = res['x'][:(self.N + 1) * 4].full().reshape((4, self.N + 1), order='F')

            self.latest_trajectory = []
            for k in range(self.N + 1):
                dx_r = float(x_opt[0, k])
                dy_r = float(x_opt[1, k]) - y0
                bx = cos_yaw * dx_r + sin_yaw * dy_r
                by = -sin_yaw * dx_r + cos_yaw * dy_r
                self.latest_trajectory.append((bx, by))

            marker = Marker()
            marker.header.frame_id = "base_link"
            marker.header.stamp = self.get_clock().now().to_msg()
            marker.ns = "nmpc_trajectory"
            marker.id = 0
            marker.type = Marker.LINE_STRIP
            marker.action = Marker.ADD
            marker.scale.x = 0.06
            marker.color.r = 0.0; marker.color.g = 0.8; marker.color.b = 1.0; marker.color.a = 0.95
            marker.points = []
            for (px, py) in self.latest_trajectory:
                p = Point()
                p.x = px
                p.y = py
                p.z = 0.05
                marker.points.append(p)
            self.trajectory_pub.publish(marker)
        except Exception as e:
            self.get_logger().error(f"Lỗi bộ giải NMPC: {e}")
            raw_delta_cmd = self.smoothed_delta

        # 3. BỘ LỌC LÀM MƯỢT GÓC LÁI & PHANH CHỦ ĐỘNG TỐC ĐỘ CAO
        delta_change = float(np.clip(raw_delta_cmd - self.smoothed_delta,
                                     -self.max_delta_slew, self.max_delta_slew))
        slew_limited = self.smoothed_delta + delta_change
        self.smoothed_delta = float(0.25 * self.smoothed_delta + 0.75 * slew_limited)

        decel_step = self.max_accel_step * 3.0 if self.cut_in_active else self.max_accel_step * 1.5
        if self.current_cmd_v < target_v:
            self.current_cmd_v = min(target_v, self.current_cmd_v + self.max_accel_step)
        elif self.current_cmd_v > target_v:
            self.current_cmd_v = max(target_v, self.current_cmd_v - decel_step)

        v_cmd = float(self.current_cmd_v)
        omega_cmd = float((v_cmd / self.L) * np.tan(self.smoothed_delta))
        omega_cmd = float(np.clip(omega_cmd, -3.0, 3.0))
        self._publish_cmd(v_cmd, omega_cmd)
        self.log_evaluation_data()


def main(args=None):
    rclpy.init(args=args)
    node = AutonomousNMPCNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()