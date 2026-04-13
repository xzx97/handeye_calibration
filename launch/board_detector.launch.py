# handeye_calibration/launch/board_detector.launch.py

import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node

def generate_launch_description():
    # 1. 获取当前包在 install 下的共享目录路径
    pkg_share_dir = get_package_share_directory('handeye_calibration')
    
    # 2. 拼接 YAML 配置文件的完整路径
    config_file_path = os.path.join(pkg_share_dir, 'config', 'detector_params.yaml')
    
    # 3. 定义我们要启动的节点
    detector_node = Node(
        package='handeye_calibration',
        executable='board_detector_node',
        name='board_detector_node',
        output='screen',          # 将节点的打印信息直接输出到当前终端
        emulate_tty=True,         # 保证终端输出带有颜色，方便看 log
        parameters=[config_file_path] # 【核心】直接把整个 YAML 文件丢给节点！
    )
    
    # 4. 返回 Launch 描述符
    return LaunchDescription([
        detector_node
    ])

