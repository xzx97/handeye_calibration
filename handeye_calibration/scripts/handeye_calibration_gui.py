import sys
import os
import time
import json
import yaml
import argparse
import numpy as np
import cv2
from datetime import datetime

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, CameraInfo
from cv_bridge import CvBridge

from PyQt5.QtWidgets import QApplication, QMainWindow, QLabel, QPushButton, QVBoxLayout, QWidget, QTextEdit
from PyQt5.QtCore import QThread, pyqtSignal, Qt
from PyQt5.QtGui import QImage, QPixmap

# ==========================================
# 1. ROS2 后台处理线程
# ==========================================
class Ros2NodeThread(QThread):
    # 定义信号：(可视化图像, 纯净原图)
    update_frame_signal = pyqtSignal(np.ndarray, np.ndarray)
    # 定义信号：发送解析好的相机内参字典
    camera_info_signal = pyqtSignal(dict)

    def __init__(self, config_path):
        super().__init__()
        rclpy.init()
        self.node = rclpy.create_node('hand_eye_gui_node')
        self.bridge = CvBridge()
        
        self.config_path = config_path
        # 默认话题名 (如果配置文件中有，可以在 load_config 中覆盖)
        self.image_topic = "/camera/color/image_raw"
        self.camera_info_topic = "/camera/color/camera_info"
        self.load_config()

        # 初始化 AprilTag 检测器 (需安装 opencv-contrib-python-headless)
        self.aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
        self.aruco_params = cv2.aruco.DetectorParameters()
        self.detector = cv2.aruco.ArucoDetector(self.aruco_dict, self.aruco_params)

        # 订阅图像与内参话题
        self.sub_img = self.node.create_subscription(Image, self.image_topic, self.image_callback, 10)
        self.sub_info = self.node.create_subscription(CameraInfo, self.camera_info_topic, self.info_callback, 10)
        
        self.latest_raw_image = None
        self.info_extracted = False

    def load_config(self):
        """尝试从输入的配置文件中提取特定话题名 (可选增强)"""
        if os.path.exists(self.config_path):
            with open(self.config_path, 'r', encoding='utf-8') as f:
                try:
                    config = yaml.safe_load(f)
                    # 如果你的 yaml 里有特定层级的话题定义，可以在这里解析并覆盖默认话题
                    # 例如: self.image_topic = config['board_detector_node']['ros__parameters']['image_topic']
                except Exception as e:
                    self.node.get_logger().warn(f"解析 yaml 获取话题名失败，使用默认话题。错误: {e}")

    def info_callback(self, msg):
        """只执行一次的 CameraInfo 解析回调"""
        if self.info_extracted:
            return
            
        try:
            k = msg.k
            camera_matrix = [
                [float(k[0]), float(k[1]), float(k[2])],
                [float(k[3]), float(k[4]), float(k[5])],
                [float(k[6]), float(k[7]), float(k[8])]
            ]
            d = msg.d
            distortion_coeffs = [float(d[i]) for i in range(min(5, len(d)))]
            
            camera_intrinsics = {
                "resolution": [msg.width, msg.height],
                "camera_matrix": camera_matrix,
                "distortion_model": msg.distortion_model,
                "distortion_coeffs": distortion_coeffs
            }
            
            # 将提取好的内参字典发送给主 UI 线程
            self.camera_info_signal.emit(camera_intrinsics)
            self.info_extracted = True
            
        except Exception as e:
            self.node.get_logger().error(f"提取相机内参失败: {e}")

    def image_callback(self, msg):
        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            self.latest_raw_image = cv_image.copy()

            gray = cv2.cvtColor(cv_image, cv2.COLOR_BGR2GRAY)
            corners, ids, rejected = self.detector.detectMarkers(gray)

            vis_image = cv_image.copy()
            if ids is not None:
                cv2.aruco.drawDetectedMarkers(vis_image, corners, ids)

            self.update_frame_signal.emit(vis_image, self.latest_raw_image)
        except Exception as e:
            self.node.get_logger().error(f"图像处理失败: {e}")

    def run(self):
        rclpy.spin(self.node)

    def stop(self):
        self.node.destroy_node()
        rclpy.shutdown()
        self.quit()

# ==========================================
# 2. PyQt5 主界面前端
# ==========================================
class MainWindow(QMainWindow):
    def __init__(self, config_path, calibration_type):
        super().__init__()
        self.config_path = config_path
        self.calibration_type = calibration_type
        self.setWindowTitle("ROS 2 手眼标定数据采集终端")
        self.resize(800, 700)

        # 1. 优先定义变量和路径
        self.dataset_dir = f"hand_eye_dataset_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.images_dir = os.path.join(self.dataset_dir, "images")
        self.records_file = os.path.join(self.dataset_dir, "records.json")
        self.info_file = os.path.join(self.dataset_dir, "info.yaml") # 最终生成的后端配置

        self.records_data = {"samples_count": 0, "records": []}
        self.latest_raw_image = None
        self.sample_id = 0
        
        # 加载输入的源配置内容到内存
        self.base_config_data = {}
        if os.path.exists(self.config_path):
            with open(self.config_path, 'r', encoding='utf-8') as f:
                self.base_config_data = yaml.safe_load(f) or {}

        # 2. 必须先初始化 UI 控件
        self.init_ui()

        # 3. 再调用输出日志的操作
        self.init_dataset_folder()
        self.log_msg(f"读取输入配置: {self.config_path}")

        # 4. 启动 ROS 2 后台线程
        self.ros_thread = Ros2NodeThread(self.config_path)
        self.ros_thread.update_frame_signal.connect(self.update_image)
        self.ros_thread.camera_info_signal.connect(self.generate_info_yaml) # 连接内参信号
        self.ros_thread.start()

    def init_dataset_folder(self):
        os.makedirs(self.images_dir, exist_ok=True)
        self.log_msg(f"✅ 创建标定数据集目录: {self.dataset_dir}")

    def init_ui(self):
        central_widget = QWidget()
        layout = QVBoxLayout(central_widget)

        self.video_label = QLabel("等待相机画面接入...")
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setStyleSheet("background-color: black; color: white; font-size: 16px;")
        self.video_label.setMinimumSize(640, 480)
        layout.addWidget(self.video_label)

        self.btn_capture = QPushButton("📸 采集当前帧 (图像 + 模拟 Base2EE)")
        self.btn_capture.setFixedHeight(50)
        self.btn_capture.setStyleSheet("font-size: 16px; font-weight: bold; background-color: #4CAF50; color: white;")
        self.btn_capture.clicked.connect(self.capture_data)
        layout.addWidget(self.btn_capture)

        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setFixedHeight(150)
        layout.addWidget(self.log_text)

        self.setCentralWidget(central_widget)

    def log_msg(self, msg):
        time_str = datetime.now().strftime("%H:%M:%S")
        self.log_text.append(f"[{time_str}] {msg}")
        self.log_text.ensureCursorVisible()


    def generate_info_yaml(self, camera_intrinsics):
        """接收到 CameraInfo 后，生成结构化、符合后端解析规范的 info.yaml"""
        # 1. 自动生成任务时间戳
        current_time = datetime.now().strftime("%Y-%m-%dT%H:%M:%S")

        # 2. 尝试从输入的 config.yaml 中提取标定板信息 (兼容你之前的 ROS 参数格式)
        ros_params = self.base_config_data.get("board_detector_node", {}).get("ros__parameters", {})
        board_type = ros_params.get("board_type", "apriltag")
        
        target_info = {"type": board_type}
        if board_type == "apriltag":
            tag_params = ros_params.get("board_params", {}).get("apriltag", {})
            target_info["family"] = tag_params.get("family", "tag36h11")
            target_info["size_m"] = tag_params.get("size_m", 0.04)
        else:
            target_info.update({
                "dictionary": "DICT_5X5_250",
                "squares_x": 7,
                "squares_y": 5,
                "square_length": 0.03,
                "marker_length": 0.022
            })

        # 3. 严格按照后端需要的层级组装最终配置
        final_config = {
            "task_info": {
                "timestamp": current_time,
                "calibration_type": self.calibration_type  # 👈 这里使用终端传入的参数
            },
            
            "target_info": target_info,
            "camera_intrinsics": camera_intrinsics,
            
            "ros_topics_and_frames": self.base_config_data 
        }
        
        # 4. 写入文件
        with open(self.info_file, 'w', encoding='utf-8') as f:
            yaml.safe_dump(final_config, f, default_flow_style=None, sort_keys=False, allow_unicode=True)
            
        self.log_msg(f"✅ 成功获取相机内参，已按照后端规范生成: info.yaml (模式: {self.calibration_type})")

    def update_image(self, vis_image, raw_image):
        self.latest_raw_image = raw_image
        rgb_image = cv2.cvtColor(vis_image, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_image.shape
        bytes_per_line = ch * w
        q_img = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(q_img)
        self.video_label.setPixmap(pixmap.scaled(self.video_label.size(), Qt.KeepAspectRatio))

    def generate_mock_base2ee(self):
        tx, ty, tz = np.random.uniform(-0.5, 0.5, 3)
        random_rvec = np.random.uniform(-np.pi, np.pi, 3)
        rmat, _ = cv2.Rodrigues(random_rvec)

        translation = {
            "x": round(float(tx), 6),
            "y": round(float(ty), 6),
            "z": round(float(tz), 6)
        }
        rotation_matrix = np.round(rmat, 6).tolist()
        return translation, rotation_matrix

    def capture_data(self):
        if self.latest_raw_image is None:
            self.log_msg("❌ 采集失败：未收到相机图像。")
            return

        current_timestamp = time.time()
        image_filename = f"{self.sample_id:04d}.png"
        image_path = os.path.join(self.images_dir, image_filename)

        cv2.imwrite(image_path, self.latest_raw_image)

        translation, rotation_matrix = self.generate_mock_base2ee()

        record_entry = {
            "id": self.sample_id,
            "image_file": f"images/{image_filename}",
            "timestamp_image": current_timestamp,
            "timestamp_pose": current_timestamp, 
            "pose": {
                "translation": translation,
                "rotation_matrix": rotation_matrix
            }
        }
        
        self.records_data["records"].append(record_entry)
        self.records_data["samples_count"] += 1

        with open(self.records_file, 'w') as f:
            json.dump(self.records_data, f, indent=2)

        self.log_msg(f"✅ 成功采集第 {self.sample_id} 帧 -> {image_filename}")
        self.log_msg(f"✅ pose_translation {record_entry['pose']}")
        self.sample_id += 1

    def closeEvent(self, event):
        self.log_msg("正在安全关闭节点...")
        self.ros_thread.stop()
        event.accept()

if __name__ == '__main__':
    # 增加命令行参数解析
    parser = argparse.ArgumentParser(description="ROS 2 手眼标定 GUI 前端")
    parser.add_argument('--config', type=str, default='config.yaml', help='输入的配置文件路径 (例如: ./my_params.yaml)')
    parser.add_argument('--calibration_type', type=str, default='eye_to_hand', 
                        choices=['eye_in_hand', 'eye_to_hand'], 
                        help='标定模式: eye_in_hand 或 eye_to_hand (默认)')
    
    # 用 parse_known_args 防止与 ROS 2 内部可能传入的其他参数发生冲突
    args, unknown = parser.parse_known_args()

    app = QApplication(sys.argv)
    window = MainWindow(config_path=args.config, calibration_type=args.calibration_type)
    window.show()
    sys.exit(app.exec_())
