# handeye_calibration/detectors/__init__.py

from .base_detector import BoardDetectorBase
from .apriltag_detector import AprilTagDetector

# 你甚至可以在这里写一个简单的工厂函数，根据字符串直接返回对应的检测器实例
def create_detector(board_type: str) -> BoardDetectorBase:
    if board_type.lower() == 'apriltag':
        return AprilTagDetector()
    # elif board_type.lower() == 'checkerboard':
    #     return CheckerboardDetector()
    else:
        raise ValueError(f"不支持的标定板类型: {board_type}")
