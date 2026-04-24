import os
import argparse
import yaml
import json
import numpy as np
import cv2

def load_data(dataset_dir):
    """读取 info.yaml 和 records.json"""
    info_path = os.path.join(dataset_dir, "info.yaml")
    records_path = os.path.join(dataset_dir, "records.json")

    with open(info_path, 'r', encoding='utf-8') as f:
        info = yaml.safe_load(f)
    
    with open(records_path, 'r', encoding='utf-8') as f:
        records_data = json.load(f)

    return info, records_data['records']

def detect_target_pose(image_path, camera_matrix, dist_coeffs, tag_size):
    """提取图像中 AprilTag 的位姿 (Target to Camera)"""
    img = cv2.imread(image_path)
    if img is None:
        print(f"⚠️ 无法读取图像: {image_path}")
        return None, None

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # 初始化 AprilTag 检测器
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    aruco_params = cv2.aruco.DetectorParameters()
    detector = cv2.aruco.ArucoDetector(aruco_dict, aruco_params)
    
    corners, ids, rejected = detector.detectMarkers(gray)
    
    if ids is None or len(ids) == 0:
        print(f"⚠️ 图像中未检测到 AprilTag: {image_path}")
        return None, None

    # 定义标签在自身坐标系下的 3D 坐标 (逆时针: 左上, 右上, 右下, 左下)
    s = tag_size / 2.0
    obj_pts = np.array([
        [-s,  s, 0],
        [ s,  s, 0],
        [ s, -s, 0],
        [-s, -s, 0]
    ], dtype=np.float32)

    # 提取第一个检测到的 tag 的角点
    img_pts = corners[0][0]

    # 解算位姿 (Target 坐标系到 Camera 坐标系的变换)
    success, rvec, tvec = cv2.solvePnP(obj_pts, img_pts, camera_matrix, dist_coeffs, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    
    if not success:
        return None, None

    # 将旋转向量转换为 3x3 旋转矩阵
    R_target2cam, _ = cv2.Rodrigues(rvec)
    t_target2cam = tvec

    return R_target2cam, t_target2cam

def main(dataset_dir):
    print(f"📁 正在加载数据集: {dataset_dir}")
    info, records = load_data(dataset_dir)

    # ==========================
    # 1. 提取静态配置
    # ==========================
    calib_type = info['task_info']['calibration_type']
    tag_size = info['target_info']['size_m']
    
    K = np.array(info['camera_intrinsics']['camera_matrix'], dtype=np.float64)
    D = np.array(info['camera_intrinsics']['distortion_coeffs'], dtype=np.float64)

    print(f"🔍 标定模式: {calib_type}")
    print(f"📏 标定板尺寸: {tag_size} m")

    # ==========================
    # 2. 收集数据对
    # ==========================
    R_gripper2base_list = []
    t_gripper2base_list = []
    R_target2cam_list = []
    t_target2cam_list = []

    valid_samples = 0

    for record in records:
        img_path = os.path.join(dataset_dir, record['image_file'])
        
        # 2.1 视觉计算：获取相机到标定板的位姿
        R_t2c, t_t2c = detect_target_pose(img_path, K, D, tag_size)
        
        if R_t2c is None:
            continue

        # 2.2 机械臂数据：获取基座到末端的位姿 (从 JSON 解析)
        pose = record['pose']
        R_ee2base = np.array(pose['rotation_matrix'], dtype=np.float64)
        t_ee2base = np.array([[pose['translation']['x']], 
                              [pose['translation']['y']], 
                              [pose['translation']['z']]], dtype=np.float64) / 1000.0

        # 2.3 核心处理：根据标定模式调整矩阵输入方向
        if calib_type == "eye_in_hand":
            # 眼在手上：算法需要 Gripper 相对于 Base 的位姿
            R_gripper2base_list.append(R_ee2base)
            t_gripper2base_list.append(t_ee2base)
        else:
            # 眼在手外：算法需要 Base 相对于 Gripper 的位姿 (求逆)
            R_base2ee = R_ee2base.T
            t_base2ee = -R_base2ee @ t_ee2base
            R_gripper2base_list.append(R_base2ee)
            t_gripper2base_list.append(t_base2ee)
            print(f" === eye_to_hand ===")

            print(f"R_base: {R_base2ee}")
            print(f"t_base: {t_base2ee}")

        R_target2cam_list.append(R_t2c)
        t_target2cam_list.append(t_t2c)
        
        valid_samples += 1

    print(f"✅ 有效标定数据对: {valid_samples} / {len(records)}")
    if valid_samples < 3:
        print("❌ 数据太少，无法进行手眼标定解算！(至少需要3对)")
        return

    # ==========================
    # 3. 运行手眼标定核心算法
    # ==========================
    # 这里使用 Tsai-Lenz 方法，也可以换成 cv2.CALIB_HAND_EYE_PARK 等
    R_result, t_result = cv2.calibrateHandEye(
        R_gripper2base_list, t_gripper2base_list,
        R_target2cam_list, t_target2cam_list,
        method=cv2.CALIB_HAND_EYE_TSAI
    )

    # 4. 输出结果
    T_result = np.eye(4)
    T_result[:3, :3] = R_result
    T_result[:3, 3] = t_result.flatten()

    print("\n🎉 =============== 标定结果 ===============")
    if calib_type == "eye_in_hand":
        print("物理意义: Camera 在 End-Effector (Gripper) 坐标系下的位姿矩阵")
    else:
        print("物理意义: Camera 在 Robot Base 坐标系下的位姿矩阵")
    
    print("\n[ 4x4 齐次变换矩阵 ]:")
    np.set_printoptions(precision=6, suppress=True)
    print(T_result)

    # ==========================
    # 5. 保存标定结果到 txt 文件
    # ==========================
    output_txt_path = os.path.join(dataset_dir, "calibration_result.txt")
    
    # 使用 numpy.savetxt 保存，fmt='%.4f' 保证固定 4 位小数，以空格分隔
    np.savetxt(output_txt_path, T_result, fmt='%.4f', delimiter=' ')
    
    print(f"💾 标定结果已保存至: {output_txt_path}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="手眼标定自动解算后端")
    parser.add_argument('dataset', type=str, help='数据集文件夹的路径')
    args = parser.parse_args()

    main(args.dataset)
