import sys
import json
import numpy as np
import pyvista as pv
from pyvistaqt import QtInteractor
from PyQt5.QtWidgets import QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QComboBox, QLabel, QFrame

class RecordsDebugger(QMainWindow):
    def __init__(self, json_path):
        super().__init__()
        self.setWindowTitle("Hand-Eye Records Debugger (PyVista)")
        self.resize(1000, 800)

        # 1. 解析数据
        self.records = self.load_records(json_path)
        self.target_actors = [] # 记录当前动态画出的对象，方便切换时清除

        # 2. 初始化 UI 和 3D 渲染器
        self.init_ui()

        if not self.records:
            print("❌ 未在 JSON 中读取到有效记录！")
            return

        # 3. 绘制静态的基准坐标系 (Base Frame)
        # 根据第一帧的平移距离估算一个合适的坐标轴长度
        first_trans = self.records[0]['T'][:3, 3]
        dist = np.linalg.norm(first_trans)
        # self.axis_length = dist * 0.2 if dist > 0 else 0.15  # 轴长设为距离的 20%
        self.axis_length = 30
        
        self.draw_coordinate_frame(np.eye(4), "Base Frame", is_reference=True)
        self.plotter.show_grid(color='gray')
        self.plotter.add_axes()

        # 4. 触发第一次渲染
        self.combo_box.setCurrentIndex(0)
        self.update_visualization(0)

    def load_records(self, filepath):
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            parsed_records = []
            for rec in data.get('records', []):
                # 提取平移和旋转
                tx = rec['pose']['translation']['x']
                ty = rec['pose']['translation']['y']
                tz = rec['pose']['translation']['z']
                rmat = rec['pose']['rotation_matrix']
                
                # 组装 4x4 矩阵
                T = np.eye(4)
                T[:3, :3] = np.array(rmat)
                T[:3, 3] = [tx, ty, tz]
                
                parsed_records.append({
                    'id': rec['id'],
                    'image': rec['image_file'],
                    'T': T
                })
            return parsed_records
        except Exception as e:
            print(f"读取 JSON 失败: {e}")
            return []

    def init_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)

        # --- 顶部控制面板 ---
        control_panel = QFrame()
        control_panel.setFixedHeight(60)
        h_layout = QHBoxLayout(control_panel)
        
        label = QLabel("🔍 选择要检查的记录 (ID):")
        label.setStyleSheet("font-size: 16px; font-weight: bold;")
        h_layout.addWidget(label)

        self.combo_box = QComboBox()
        self.combo_box.setStyleSheet("font-size: 14px; padding: 5px;")
        for rec in self.records:
            self.combo_box.addItem(f"Record {rec['id']} - [{rec['image']}]")
        self.combo_box.currentIndexChanged.connect(self.update_visualization)
        h_layout.addWidget(self.combo_box)
        h_layout.addStretch()

        main_layout.addWidget(control_panel)

        # --- 底部 PyVista 3D 窗口 ---
        self.plotter = QtInteractor(self)
        self.plotter.set_background('#F0F0F0') # 护眼灰底
        main_layout.addWidget(self.plotter.interactor)

    def draw_coordinate_frame(self, T_matrix, frame_name, is_reference=False):
        """绘制坐标系并返回生成的 actor 列表，方便后续清除"""
        origin = T_matrix[:3, 3]
        x_dir = T_matrix[:3, 0]
        y_dir = T_matrix[:3, 1]
        z_dir = T_matrix[:3, 2]

        opacity = 0.3 if is_reference else 1.0
        shaft_radius = self.axis_length * 0.005
        tip_radius = self.axis_length * 0.01

        x_arrow = pv.Arrow(start=origin, direction=x_dir, scale=self.axis_length, shaft_radius=shaft_radius, tip_radius=tip_radius)
        y_arrow = pv.Arrow(start=origin, direction=y_dir, scale=self.axis_length, shaft_radius=shaft_radius, tip_radius=tip_radius)
        z_arrow = pv.Arrow(start=origin, direction=z_dir, scale=self.axis_length, shaft_radius=shaft_radius, tip_radius=tip_radius)

        actors = []
        actors.append(self.plotter.add_mesh(x_arrow, color='red', opacity=opacity))
        actors.append(self.plotter.add_mesh(y_arrow, color='green', opacity=opacity))
        actors.append(self.plotter.add_mesh(z_arrow, color='blue', opacity=opacity))

        # 添加标签
        label_actor = self.plotter.add_point_labels(
            [origin], [f" {frame_name}"], 
            point_size=5, font_size=20, text_color='black', 
            shape_opacity=0.6, shape_color='white', margin=5
        )
        actors.append(label_actor)
        return actors

    def update_visualization(self, index):
        """下拉框切换时触发：清除旧姿态，绘制新姿态"""
        if index < 0 or index >= len(self.records):
            return

        # 1. 清除上一次绘制的 End-Effector 坐标系和连线
        for actor in self.target_actors:
            self.plotter.remove_actor(actor)
        self.target_actors.clear()

        # 2. 获取当前选择的变换矩阵
        T_ee = self.records[index]['T']
        rec_id = self.records[index]['id']

        # 3. 绘制新的 End-Effector 坐标系
        new_actors = self.draw_coordinate_frame(T_ee, f"End-Effector (ID:{rec_id})", is_reference=False)
        self.target_actors.extend(new_actors)

        # 4. 绘制 Base 到 EE 的连线
        line = pv.Line([0,0,0], T_ee[:3, 3])
        line_actor = self.plotter.add_mesh(line, color='gray', line_width=2, style='wireframe')
        self.target_actors.append(line_actor)

        # 5. 刷新画布
        self.plotter.reset_camera() # 自动调整视角框住所有物体
        self.plotter.update()


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("用法: python3 debug_records_pyvista.py <你的 records.json 路径>")
        sys.exit(1)

    app = QApplication(sys.argv)
    window = RecordsDebugger(sys.argv[1])
    window.show()
    sys.exit(app.exec_())
