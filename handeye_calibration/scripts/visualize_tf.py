import os
import argparse
import numpy as np
import pyvista as pv

def read_transformation_matrix(file_path):
    """从 txt 文件读取 4x4 变换矩阵"""
    if not os.path.exists(file_path):
        print(f"❌ 找不到文件: {file_path}")
        return None
    # 读取以空格分隔的纯数字文件
    return np.loadtxt(file_path)

def add_coordinate_frame(plotter, T_matrix, frame_name, axis_length=0.15, is_reference=False):
    """
    在 PyVista 场景中绘制单个坐标系
    """
    # 提取原点位置
    origin = T_matrix[:3, 3]
    
    # 提取 X, Y, Z 轴的方向向量 (必须是单位向量)
    x_dir = T_matrix[:3, 0]
    y_dir = T_matrix[:3, 1]
    z_dir = T_matrix[:3, 2]

    # 根据是否为基准坐标系，调整箭头的粗细和透明度
    opacity = 0.3 if is_reference else 1.0
    shaft_radius = 0.01 if is_reference else 0.015
    tip_radius = 0.03 if is_reference else 0.04

    # 创建表示 XYZ 轴的 3D 箭头
    x_arrow = pv.Arrow(start=origin, direction=x_dir, scale=axis_length, shaft_radius=shaft_radius, tip_radius=tip_radius)
    y_arrow = pv.Arrow(start=origin, direction=y_dir, scale=axis_length, shaft_radius=shaft_radius, tip_radius=tip_radius)
    z_arrow = pv.Arrow(start=origin, direction=z_dir, scale=axis_length, shaft_radius=shaft_radius, tip_radius=tip_radius)

    # 将箭头添加到渲染器，RGB 对应 XYZ
    plotter.add_mesh(x_arrow, color='red', opacity=opacity)
    plotter.add_mesh(y_arrow, color='green', opacity=opacity)
    plotter.add_mesh(z_arrow, color='blue', opacity=opacity)

    # 在原点添加带背景板的文字标签，防止在 3D 空间中看不清
    plotter.add_point_labels(
        [origin], [f" {frame_name}"], 
        point_size=5, font_size=20, text_color='black', 
        shape_opacity=0.6, shape_color='white', margin=5
    )

def visualize_handeye_result(txt_file_path, calib_mode="eye_to_hand"):
    """主可视化逻辑"""
    T_cam = read_transformation_matrix(txt_file_path)
    if T_cam is None:
        return

    # 初始化 PyVista 渲染器
    plotter = pv.Plotter()
    plotter.set_background('#F0F0F0') # 设置一个护眼的浅灰色背景

    # 定义参考坐标系 (单位矩阵)
    T_ref = np.eye(4)
    
    if calib_mode == "eye_in_hand":
        ref_name = "Gripper Frame"
        cam_name = "Camera Frame"
    else:
        ref_name = "Base Frame"
        cam_name = "Camera Frame"

    # 1. 绘制参考坐标系 (半透明)
    add_coordinate_frame(plotter, T_ref, ref_name, axis_length=0.15, is_reference=True)
    
    # 2. 绘制相机坐标系 (实体)
    add_coordinate_frame(plotter, T_cam, cam_name, axis_length=0.05, is_reference=False)

    # 3. 用灰色线段连接两个原点，表示平移向量
    line = pv.Line(T_ref[:3, 3], T_cam[:3, 3])
    plotter.add_mesh(line, color='gray', line_width=3)

    # 添加全局网格边界和右下角的全局坐标轴提示
    plotter.show_grid(color='gray', font_size=12)
    plotter.add_axes()

    print(f"✅ 正在启动 3D 渲染: {cam_name} 相对于 {ref_name} 的位姿...")
    print("🖱️ 交互提示: [左键] 旋转空间 | [中键/滚轮] 平移与缩放")
    
    # 显示窗口
    plotter.show()

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="手眼标定结果 3D 可视化 (PyVista)")
    parser.add_argument('txt_file', type=str, help='calibration_result.txt 文件的路径')
    parser.add_argument('--mode', type=str, default='eye_to_hand', choices=['eye_in_hand', 'eye_to_hand'], help='标定模式')
    args = parser.parse_args()

    visualize_handeye_result(args.txt_file, args.mode)
