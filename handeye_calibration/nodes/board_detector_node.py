#!/usr/bin/env python3
# handeye_calibration/nodes/board_detector_node.py

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, CameraInfo
from geometry_msgs.msg import TransformStamped
from cv_bridge import CvBridge
from tf2_ros import TransformBroadcaster

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

# 导入我们写的策略模式工厂
from handeye_calibration.detectors import create_detector

class BoardDetectorNode(Node):
    def __init__(self):
        # 开启 allow_undeclared_parameters，允许节点自动接纳 YAML 里的所有配置，
        # 这样就不需要手动 declare 每一个嵌套参数了（ROS 2 进阶技巧）
        super().__init__('board_detector_node', 
                         allow_undeclared_parameters=True, 
                         automatically_declare_parameters_from_overrides=True)

        self.get_logger().info("启动 Board Detector Node...")

        # 1. 获取基础参数 (带默认值防止 YAML 漏写)
        self.image_topic = self.get_parameter_or('image_topic', rclpy.Parameter('image_topic', rclpy.Parameter.Type.STRING, '/camera/color/image_raw')).value
        self.camera_info_topic = self.get_parameter_or('camera_info_topic', rclpy.Parameter('camera_info_topic', rclpy.Parameter.Type.STRING, '/camera/color/camera_info')).value
        self.camera_frame = self.get_parameter_or('camera_frame', rclpy.Parameter('camera_frame', rclpy.Parameter.Type.STRING, 'camera_color_optical_frame')).value
        self.board_frame = self.get_parameter_or('board_frame', rclpy.Parameter('board_frame', rclpy.Parameter.Type.STRING, 'calibration_board')).value
        self.board_type = self.get_parameter_or('board_type', rclpy.Parameter('board_type', rclpy.Parameter.Type.STRING, 'apriltag')).value

        # 2. 动态读取特定标定板的嵌套参数字典
        board_params_prefix = f'board_params.{self.board_type}'
        specific_params = {}
        for key, param in self.get_parameters_by_prefix(board_params_prefix).items():
            specific_params[key] = param.value
        
        self.get_logger().info(f"使用的标定板类型: {self.board_type}")
        self.get_logger().info(f"标定板参数: {specific_params}")

        # 3. 实例化视觉大脑（策略模式）并加载参数
        self.detector = create_detector(self.board_type)
        self.detector.load_parameters(specific_params)

        # 4. 初始化 ROS 基础工具
        self.bridge = CvBridge()
        self.tf_broadcaster = TransformBroadcaster(self)
        self.camera_matrix = None
        self.dist_coeffs = None

        # 5. 订阅话题
        self.info_sub = self.create_subscription(CameraInfo, self.camera_info_topic, self.info_callback, 10)
        self.img_sub = self.create_subscription(Image, self.image_topic, self.image_callback, 10)

    def info_callback(self, msg: CameraInfo):
        """获取相机内参，获取成功后就可以停止订阅了（内参通常不变）"""
        if self.camera_matrix is None:
            self.camera_matrix = np.array(msg.k).reshape((3, 3))
            self.dist_coeffs = np.array(msg.d)
            self.get_logger().info("成功获取相机内参矩阵！")

    def image_callback(self, msg: Image):
        """处理每一帧图像"""
        if self.camera_matrix is None:
            return  # 等待内参就绪

        try:
            # 将 ROS 图像转换为 OpenCV 格式
            cv_image = self.bridge.imgmsg_to_cv2(msg, "bgr8")
        except Exception as e:
            self.get_logger().error(f"图像转换失败: {e}")
            return

        # 调用大脑进行检测
        success, rvec, tvec = self.detector.detect(cv_image, self.camera_matrix, self.dist_coeffs)

        if success:
            self.publish_tf(rvec, tvec, msg.header.stamp)

    def publish_tf(self, rvec, tvec, stamp):
        """将 OpenCV 的旋转向量和平移向量转换为 ROS TF 并发布"""
        t = TransformStamped()
        
        # 坐标系关系：从 camera_frame 指向 board_frame
        t.header.stamp = stamp
        t.header.frame_id = self.camera_frame
        t.child_frame_id = self.board_frame

        # 设置平移 (OpenCV 的 tvec 单位已经是米)
        t.transform.translation.x = float(tvec[0])
        t.transform.translation.y = float(tvec[1])
        t.transform.translation.z = float(tvec[2])

        # 设置旋转 (OpenCV rvec -> 旋转矩阵 -> 四元数)
        r_matrix, _ = cv2.Rodrigues(rvec)
        # 使用 scipy 优雅地将旋转矩阵转为四元数 (x, y, z, w 格式)
        quat = Rotation.from_matrix(r_matrix).as_quat()

        t.transform.rotation.x = quat[0]
        t.transform.rotation.y = quat[1]
        t.transform.rotation.z = quat[2]
        t.transform.rotation.w = quat[3]

        # 发布 TF
        self.tf_broadcaster.sendTransform(t)

def main(args=None):
    rclpy.init(args=args)
    node = BoardDetectorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
