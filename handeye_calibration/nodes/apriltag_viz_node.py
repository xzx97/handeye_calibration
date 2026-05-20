#!/usr/bin/env python3
# handeye_calibration/nodes/apriltag_viz_node.py

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, CameraInfo
from cv_bridge import CvBridge
import cv2
import numpy as np

from handeye_calibration.detectors import create_detector

class AprilTagVizNode(Node):
    def __init__(self):
        super().__init__('apriltag_viz_node', 
                         allow_undeclared_parameters=True, 
                         automatically_declare_parameters_from_overrides=True)

        self.get_logger().info("启动 AprilTag Viz Node...")

        # 基础参数
        self.image_topic = self.get_parameter_or('image_topic', rclpy.Parameter('image_topic', rclpy.Parameter.Type.STRING, '/camera/color/image_raw')).value
        self.camera_info_topic = self.get_parameter_or('camera_info_topic', rclpy.Parameter('camera_info_topic', rclpy.Parameter.Type.STRING, '/camera/color/camera_info')).value
        self.board_type = self.get_parameter_or('board_type', rclpy.Parameter('board_type', rclpy.Parameter.Type.STRING, 'apriltag')).value

        # 参考坐标参数（给定一个期望放置的标定板空间位置及阈值）
        self.target_x = self.get_parameter_or('target_x', rclpy.Parameter('target_x', rclpy.Parameter.Type.DOUBLE, 0.0)).value
        self.target_y = self.get_parameter_or('target_y', rclpy.Parameter('target_y', rclpy.Parameter.Type.DOUBLE, 0.0)).value
        self.target_z = self.get_parameter_or('target_z', rclpy.Parameter('target_z', rclpy.Parameter.Type.DOUBLE, 0.5)).value
        self.target_tolerance = self.get_parameter_or('target_tolerance', rclpy.Parameter('target_tolerance', rclpy.Parameter.Type.DOUBLE, 0.05)).value

        self.get_logger().info(f"设定的目标参考坐标: ({self.target_x}, {self.target_y}, {self.target_z}), 误差阈值: {self.target_tolerance}")

        # 读取标定板参数
        board_params_prefix = f'board_params.{self.board_type}'
        specific_params = {}
        for key, param in self.get_parameters_by_prefix(board_params_prefix).items():
            specific_params[key] = param.value
        
        self.tag_size_m = float(specific_params.get('size_m', 0.04))

        # 初始化检测器
        self.detector = create_detector(self.board_type)
        self.detector.load_parameters(specific_params)

        self.bridge = CvBridge()
        self.camera_matrix = None
        self.dist_coeffs = None

        # 订阅与发布
        self.info_sub = self.create_subscription(CameraInfo, self.camera_info_topic, self.info_callback, 10)
        self.img_sub = self.create_subscription(Image, self.image_topic, self.image_callback, 10)
        self.viz_pub = self.create_publisher(Image, self.image_topic + '_viz', 10)

    def info_callback(self, msg: CameraInfo):
        if self.camera_matrix is None:
            self.camera_matrix = np.array(msg.k).reshape((3, 3))
            self.dist_coeffs = np.array(msg.d)
            self.get_logger().info("成功获取相机内参矩阵！")

    def image_callback(self, msg: Image):
        if self.camera_matrix is None:
            return

        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, "bgr8")
        except Exception as e:
            self.get_logger().error(f"图像转换失败: {e}")
            return

        # ==========================================
        # 1. 检测目标 AprilTag
        # ==========================================
        success, rvec, tvec = self.detector.detect(cv_image, self.camera_matrix, self.dist_coeffs)

        is_correct = False
        dist = 0.0
        if success:
            x, y, z = tvec.flatten()
            target_pos = np.array([self.target_x, self.target_y, self.target_z])
            current_pos = np.array([x, y, z])
            dist = np.linalg.norm(current_pos - target_pos)
            is_correct = dist <= self.target_tolerance

        # ==========================================
        # 2. 绘制目标的理想位置投影区域
        # ==========================================
        # 假设目标位姿旋转矩阵为 0 (正面平行于相机)
        target_rvec = np.zeros((3, 1), dtype=np.float32)
        target_tvec = np.array([[self.target_x], [self.target_y], [self.target_z]], dtype=np.float32)

        half_size = self.tag_size_m / 2.0
        obj_points = np.array([
            [-half_size,  half_size, 0],
            [ half_size,  half_size, 0],
            [ half_size, -half_size, 0],
            [-half_size, -half_size, 0]
        ], dtype=np.float32)

        # 获取投影点
        target_corners, _ = cv2.projectPoints(obj_points, target_rvec, target_tvec, self.camera_matrix, self.dist_coeffs)
        target_corners = np.int32(target_corners).reshape(-1, 2)

        # 绘制半透明覆盖层
        overlay = cv_image.copy()
        if is_correct:
            color = (0, 255, 0) # 绿色 (BGR)
        else:
            color = (0, 0, 255) # 红色 (BGR)
            
        cv2.fillPoly(overlay, [target_corners], color)
        
        # 将透明层叠加到原图 (alpha 控制透明度)
        alpha = 0.4
        cv_image = cv2.addWeighted(overlay, alpha, cv_image, 1 - alpha, 0)
        # 绘制外边框使区域更清晰
        cv2.polylines(cv_image, [target_corners], True, color, 2)

        # ==========================================
        # 3. 绘制当前检测到的 AprilTag 坐标和信息
        # ==========================================
        font = cv2.FONT_HERSHEY_SIMPLEX
        thickness = 2
        
        if success:
            # 获取 Tag 中心在图像上的像素坐标
            center_img, _ = cv2.projectPoints(np.array([[0.0, 0.0, 0.0]]), rvec, tvec, self.camera_matrix, self.dist_coeffs)
            cx, cy = int(center_img[0][0][0]), int(center_img[0][0][1])

            # 画当前位姿的坐标系
            cv2.drawFrameAxes(cv_image, self.camera_matrix, self.dist_coeffs, rvec, tvec, self.tag_size_m * 1.5)
            
            # 画信息文字
            status_text = "Status: CORRECT POSITION" if is_correct else "Status: ADJUST POSITION"
            
            cv2.putText(cv_image, f"Pos: {x:.3f}, {y:.3f}, {z:.3f} m", (cx, cy - 40), font, 0.6, color, thickness)
            cv2.putText(cv_image, f"Dist: {dist:.3f} m", (cx, cy - 15), font, 0.6, color, thickness)
            cv2.putText(cv_image, status_text, (cx, cy + 25), font, 0.7, color, thickness)
        else:
            # 没有检测到时，提示放入红色区域
            cv2.putText(cv_image, "No AprilTag Detected", (30, 40), font, 1.0, (0, 0, 255), 2)
            cv2.putText(cv_image, f"Place Tag in the red target region.", (30, 80), font, 0.7, (0, 0, 255), 2)
            cv2.putText(cv_image, f"Target Z: {self.target_z}m", (30, 115), font, 0.7, (0, 0, 255), 2)

        # ==========================================
        # 4. 发布可视化图像
        # ==========================================
        try:
            viz_msg = self.bridge.cv2_to_imgmsg(cv_image, "bgr8")
            viz_msg.header = msg.header
            self.viz_pub.publish(viz_msg)
        except Exception as e:
            self.get_logger().error(f"可视化图像发布失败: {e}")

def main(args=None):
    rclpy.init(args=args)
    node = AprilTagVizNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
