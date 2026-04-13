# handeye_calibration/detectors/base_detector.py

from abc import ABC, abstractmethod
import numpy as np

class BoardDetectorBase(ABC):
    """
    标定板检测器的抽象基类。
    所有具体的检测器（如棋盘格、AprilTag）都必须继承此类并实现以下方法。
    """

    @abstractmethod
    def load_parameters(self, config: dict):
        """
        加载标定板的特定参数。
        :param config: 包含参数的字典，例如 {'family': 'tag36h11', 'size_m': 0.05}
        """
        pass

    @abstractmethod
    def detect(self, image: np.ndarray, camera_matrix: np.ndarray, dist_coeffs: np.ndarray) -> tuple[bool, np.ndarray, np.ndarray]:
        """
        在图像中检测标定板，并计算其相对于相机的位姿。
        
        :param image: OpenCV 格式的图像 (灰度或 BGR)
        :param camera_matrix: 相机内参矩阵 (3x3 numpy array)
        :param dist_coeffs: 相机畸变系数 (numpy array)
        :return: (success: bool, rvec: np.ndarray, tvec: np.ndarray)
                 - success: 是否成功检测到标定板并解算出位姿
                 - rvec: 旋转向量 (3x1)
                 - tvec: 平移向量 (3x1)
        """
        pass
