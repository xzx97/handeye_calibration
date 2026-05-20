import os
from glob import glob
from setuptools import find_packages, setup

package_name = 'handeye_calibration'

setup(
    name=package_name,
    version='0.1.0',
    # 核心：使用 find_packages 自动发现所有带有 __init__.py 的子目录
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        # 让 colcon 自动将 launch 和 config 复制到 install 目录
        (os.path.join('share', package_name, 'launch'), glob('launch/*.py')),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='xzx',
    maintainer_email='your_email@example.com',
    description='A modular hand-eye calibration tool for ROS 2',
    license='Apache-2.0',
    extras_require={'test': ['pytest']},
    entry_points={
        'console_scripts': [
            # 我们未来要注册的两个核心节点，先占位
            'board_detector_node = handeye_calibration.nodes.board_detector_node:main',
            'apriltag_viz_node = handeye_calibration.nodes.apriltag_viz_node:main',
            # 'calibration_solver_node = handeye_calibration.nodes.calibration_solver_node:main',
        ],
    },
)
