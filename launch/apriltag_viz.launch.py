# handeye_calibration/launch/apriltag_viz.launch.py

import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node

def generate_launch_description():
    pkg_share_dir = get_package_share_directory('handeye_calibration')
    config_file_path = os.path.join(pkg_share_dir, 'config', 'apriltag_location_params.yaml')
    
    viz_node = Node(
        package='handeye_calibration',
        executable='apriltag_viz_node',
        name='apriltag_viz_node',
        output='screen',
        emulate_tty=True,
        parameters=[config_file_path]
    )
    
    return LaunchDescription([
        viz_node
    ])
