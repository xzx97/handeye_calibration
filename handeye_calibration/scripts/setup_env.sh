#!/bin/bash
echo "=== 1. 安装系统级依赖 (ROS 2 cv_bridge 和 Qt 基础库) ==="
sudo apt update
sudo apt install -y ros-humble-cv-bridge python3-venv libxcb-xinerama0 libxcb-cursor0

echo "=== 2. 创建并激活虚拟环境 (继承系统级包以使用 rclpy) ==="
# --system-site-packages 非常重要！否则虚拟环境里找不到 ROS 2
python3 -m venv .venv --system-site-packages
source .venv/bin/activate

echo "=== 3. 安装 Python 依赖 ==="
pip install -r requirements.txt

echo "✅ 环境配置完成！"
echo "以后运行前端请使用: source .venv/bin/activate && python3 scripts/handeye_calibration_gui.py"
