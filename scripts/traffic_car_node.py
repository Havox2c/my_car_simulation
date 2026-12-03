#!/usr/bin/env python3
"""
Traffic Car Node (Ego-Synchronized Cut-In Scenario):
Điều khiển xe giả định chạy trên làn trái (y = +0.25m), tự động đồng bộ cự ly
với xe chủ thể và đánh lái cắt ngang sang làn phải (y = -0.25m) ở khoảng cách
~3.2m ngay trước mũi xe chủ khi xe chủ đang tăng tốc trên cao tốc.
"""
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from std_msgs.msg import Bool


def euler_from_quaternion(q):
    siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
    cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return float(np.arctan2(siny_cosp, cosy_cosp))


class TrafficCarNode(Node):
    def __init__(self):
        super().__init__('traffic_car_node')
        qos_sensor = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=10
        )

        self.declare_parameter('scenario_mode', 'cut_in')
        self.declare_parameter('traffic_speed', 1.65)
        self.declare_parameter('post_cut_in_speed', 1.45)
        self.declare_parameter('cut_in_start_x', 59.5)
        self.declare_parameter('cut_in_length', 6.5)

        self.scenario_mode = str(self.get_parameter('scenario_mode').value)
        self.target_speed = float(self.get_parameter('traffic_speed').value)
        self.post_cut_in_speed = float(self.get_parameter('post_cut_in_speed').value)
        self.cut_in_start_x = float(self.get_parameter('cut_in_start_x').value)
        self.cut_in_length = float(self.get_parameter('cut_in_length').value)

        self.cmd_pub = self.create_publisher(Twist, '/traffic_car/cmd_vel', 10)
        self.race_sub = self.create_subscription(Bool, '/race_start', self.race_start_callback, 10)
        self.odom_sub = self.create_subscription(Odometry, '/traffic_car/odom', self.odom_callback, 10)
        self.ego_odom_sub = self.create_subscription(
            Odometry,
            '/ackermann_steering_controller/odometry',
            self.ego_odom_callback,
            qos_sensor
        )

        self.is_running = False
        self.current_x = 11.0
        self.current_y = 0.25
        self.current_yaw = 0.0
        self.ego_x = 20.0

        self.cut_in_triggered = False
        self.actual_cut_in_x0 = self.cut_in_start_x
        self.cut_in_done_logged = False

        self.timer = self.create_timer(0.05, self.timer_callback)
        self.get_logger().info(
            "🚗 [TRAFFIC CAR] Chế độ cắt ngang đồng bộ với xe chủ đã sẵn sàng!"
        )

    def race_start_callback(self, msg: Bool):
        self.is_running = msg.data
        if self.is_running:
            self.cut_in_triggered = False
            self.cut_in_done_logged = False
            self.ego_x = 20.0
            self.get_logger().info("🚦 [TRAFFIC CAR] Nhận lệnh START: Bắt đầu chạy trên làn trái (+0.25m)!")
        else:
            self.get_logger().info("🛑 [TRAFFIC CAR] Nhận lệnh STOP: Xe dừng lại.")
            self.stop_car()

    def odom_callback(self, msg: Odometry):
        self.current_x = float(msg.pose.pose.position.x)
        self.current_y = float(msg.pose.pose.position.y)
        self.current_yaw = euler_from_quaternion(msg.pose.pose.orientation)

    def ego_odom_callback(self, msg: Odometry):
        # Xe chủ xuất phát tại x = 20.0m trong hệ tọa độ bản đồ
        self.ego_x = 20.0 + float(msg.pose.pose.position.x)

    def stop_car(self):
        cmd = Twist()
        cmd.linear.x = 0.0
        cmd.angular.z = 0.0
        self.cmd_pub.publish(cmd)

    def _get_cut_in_reference(self, x_val: float):
        if self.scenario_mode != 'cut_in':
            return -0.25, 0.0, self.target_speed

        # Chưa kích hoạt cắt ngang: chạy trên làn trái và giữ cự ly ~3.2m phía trước xe chủ
        if not self.cut_in_triggered:
            gap = x_val - self.ego_x
            if x_val >= 57.5 and gap > 3.2:
                # Chờ nhẹ ở làn trái để xe chủ áp sát cự ly 3.2m trước khi tạt đầu
                v_hold = float(np.clip(self.target_speed - 0.8 * (gap - 3.2), 0.90, self.target_speed))
                return 0.25, 0.0, v_hold
            return 0.25, 0.0, self.target_speed

        # Đã kích hoạt cắt ngang: bẻ lái mượt chữ S từ làn trái (+0.25m) sang làn phải (-0.25m)
        x0 = self.actual_cut_in_x0
        x1 = x0 + self.cut_in_length
        if x_val <= x1:
            t = float(np.clip((x_val - x0) / self.cut_in_length, 0.0, 1.0))
            t_s = t * t * (3.0 - 2.0 * t)
            y_ref = 0.25 - 0.50 * t_s
            dy_dx = -0.50 * (6.0 * t * (1.0 - t)) / self.cut_in_length
            psi_ref = float(np.arctan(dy_dx))
            v_ref = self.target_speed + (self.post_cut_in_speed - self.target_speed) * t_s
            return float(y_ref), psi_ref, float(v_ref)
        else:
            return -0.25, 0.0, self.post_cut_in_speed

    def timer_callback(self):
        cmd = Twist()
        if not self.is_running or self.current_x >= 77.5:
            cmd.linear.x = 0.0
            cmd.angular.z = 0.0
            self.cmd_pub.publish(cmd)
            return

        # Kích hoạt cắt ngang khi xe chủ đã nhập xong vào làn chính (ego_x >= 56.2m)
        # và xe giả định đang ở phía trước trong tầm cảm biến LiDAR (2.4m <= gap <= 4.5m)
        if self.scenario_mode == 'cut_in' and not self.cut_in_triggered:
            gap = self.current_x - self.ego_x
            if self.ego_x >= 56.2 and (2.4 <= gap <= 4.5):
                self.cut_in_triggered = True
                self.actual_cut_in_x0 = self.current_x
                self.get_logger().warn(
                    f"⚠️ [TRAFFIC CAR - CUT-IN] Bắt đầu cắt ngang tại x={self.current_x:.1f}m "
                    f"(trước mũi xe chủ {gap:.2f}m)!"
                )

        if self.cut_in_triggered and not self.cut_in_done_logged:
            if self.current_x > (self.actual_cut_in_x0 + self.cut_in_length):
                self.cut_in_done_logged = True
                self.get_logger().info("➡️ [TRAFFIC CAR] Đã chiếm hoàn toàn làn phải (-0.25m) phía trước xe chủ!")

        y_ref, psi_ref, v_ref = self._get_cut_in_reference(self.current_x)
        err_y = y_ref - self.current_y
        err_psi = float(np.arctan2(np.sin(psi_ref - self.current_yaw), np.cos(psi_ref - self.current_yaw)))
        omega_cmd = float(np.clip(2.4 * err_y + 3.2 * err_psi, -1.2, 1.2))

        cmd.linear.x = float(v_ref)
        cmd.angular.z = omega_cmd
        self.cmd_pub.publish(cmd)


def main(args=None):
    rclpy.init(args=args)
    node = TrafficCarNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()