# handeye_calibration/detectors/apriltag_detector.py

import cv2
import numpy as np
from .base_detector import BoardDetectorBase

class AprilTagDetector(BoardDetectorBase):
    def __init__(self):
        self.tag_family = "tag36h11"
        self.tag_size_m = 0.05
        self.dictionary = None
        self.parameters = None
        self.detector = None  # 专为 OpenCV 4.7+ 准备的检测器对象
        
    def load_parameters(self, config: dict):
        self.tag_family = config.get('family', 'tag36h11')
        self.tag_size_m = float(config.get('size_m', 0.05))
        
        if self.tag_family == 'tag36h11':
            dict_id = cv2.aruco.DICT_APRILTAG_36h11
        elif self.tag_family == 'tag16h5':
            dict_id = cv2.aruco.DICT_APRILTAG_16h5
        else:
            print(f"[Warning] 暂不支持的 Tag 家族 '{self.tag_family}'，默认回退到 tag36h11")
            dict_id = cv2.aruco.DICT_APRILTAG_36h11
            
        # 兼容旧版与新版 OpenCV 获取 Dictionary 和 Parameters 的 API
        if hasattr(cv2.aruco, 'getPredefinedDictionary'):
            self.dictionary = cv2.aruco.getPredefinedDictionary(dict_id)
            self.parameters = cv2.aruco.DetectorParameters()
        else:
            self.dictionary = cv2.aruco.Dictionary_get(dict_id)
            self.parameters = cv2.aruco.DetectorParameters_create()

        # 【核心修复】如果当前 OpenCV 版本 >= 4.7.0，使用新的 ArucoDetector 对象
        if hasattr(cv2.aruco, 'ArucoDetector'):
            self.detector = cv2.aruco.ArucoDetector(self.dictionary, self.parameters)

    def detect(self, image: np.ndarray, camera_matrix: np.ndarray, dist_coeffs: np.ndarray) -> tuple[bool, np.ndarray, np.ndarray]:
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        # 【核心修复】根据 OpenCV 版本选择调用检测函数
        if self.detector is not None:
            # OpenCV 4.7+ 的新写法
            corners, ids, rejected = self.detector.detectMarkers(gray)
        else:
            # OpenCV 4.6 及以下的旧写法
            corners, ids, rejected = cv2.aruco.detectMarkers(gray, self.dictionary, parameters=self.parameters)

        if ids is not None and len(ids) > 0:
            tag_corners = corners[0][0] 
            
            half_size = self.tag_size_m / 2.0
            obj_points = np.array([
                [-half_size,  half_size, 0],
                [ half_size,  half_size, 0],
                [ half_size, -half_size, 0],
                [-half_size, -half_size, 0]
            ], dtype=np.float32)

            success, rvec, tvec = cv2.solvePnP(
                obj_points, 
                tag_corners, 
                camera_matrix, 
                dist_coeffs,
                flags=cv2.SOLVEPNP_IPPE_SQUARE  
            )
            
            if success:
                return True, rvec, tvec
                
        return False, None, None
