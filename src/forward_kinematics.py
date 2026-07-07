"""
正运动学求解 (Forward Kinematics)
中国空间站太空机械臂 - 7自由度平面构型

该机械臂为平面构型，7个关节均绕 Y 轴旋转，运动在 X-Z 平面内。
采用平面连杆变换法计算末端位姿。
"""

import numpy as np


# ============ 连杆参数表 ============
# 从 SpaceRobot.ttt 场景精确提取
# 每个关节的连杆偏移 (dx, dz)：从当前关节到下一个关节的偏移量（局部坐标系，未旋转前）
# 关节旋转轴：Y轴
LINK_OFFSETS = np.array([
    # dx,        dz    (单位: m)
    [0.000,     0.035],   # L_Joint1: 基座→关节1 (垂直向上)
    [0.000,     0.050],   # L_Joint2: 关节1→关节2 (垂直向上)
    [-0.050,    0.000],   # L_Joint3: 关节2→关节3 (水平向左)
    [-0.100,    0.400],   # Joint4:  关节3→关节4 (斜向上左)
    [-0.100,   -0.400],   # R_Joint3: 关节4→关节5 (斜向下左)
    [-0.050,    0.000],   # R_Joint2: 关节5→关节6 (水平向左)
    [0.000,    -0.050],   # R_Joint1: 关节6→关节7 (垂直向下)
])

# 末端到 R_Base 的偏移
END_OFFSET = np.array([0.000, -0.035])  # 关节7→R_Base (垂直向下)

# 关节名称
JOINT_NAMES = [
    'L_Joint1', 'L_Joint2', 'L_Joint3',
    'Joint4',
    'R_Joint3', 'R_Joint2', 'R_Joint1'
]


def rot_y(theta):
    """
    绕 Y 轴旋转的 4x4 齐次变换矩阵

    Y轴朝上的右手坐标系中，正角度使 X 轴向 -Z 方向旋转
    """
    c = np.cos(theta)
    s = np.sin(theta)
    return np.array([
        [ c, 0, s, 0],
        [ 0, 1, 0, 0],
        [-s, 0, c, 0],
        [ 0, 0, 0, 1]
    ])


def trans(dx, dz):
    """
    X-Z 平面内的平移变换
    """
    return np.array([
        [1, 0, 0, dx],
        [0, 1, 0,  0],
        [0, 0, 1, dz],
        [0, 0, 0,  1]
    ])


def joint_transform(theta, dx, dz):
    """
    单个关节的变换：先旋转，再平移

    T_i = RotY(θ_i) * Trans(dx_i, 0, dz_i)

    参数:
        theta: 关节角 (rad)
        dx, dz: 连杆偏移 (m)
    """
    return rot_y(theta) @ trans(dx, dz)


def forward_kinematics(joint_angles, link_offsets=LINK_OFFSETS, end_offset=END_OFFSET):
    """
    计算正运动学：给定7个关节角，求末端(R_Base)位姿

    参数:
        joint_angles: [θ1, θ2, ..., θ7] 7个关节角 (rad)
        link_offsets: 7x2 连杆偏移表
        end_offset: 末端到R_Base的偏移 [dx, dz]

    返回:
        T_end: 4x4 末端位姿矩阵
        T_list: 各关节变换矩阵列表 (含基座和末端)
    """
    T = np.eye(4)
    T_list = [T.copy()]  # 基座坐标系

    for i in range(7):
        dx, dz = link_offsets[i]
        T_i = joint_transform(joint_angles[i], dx, dz)
        T = T @ T_i
        T_list.append(T.copy())

    # 末端偏移
    T_end = T @ trans(end_offset[0], end_offset[1])
    T_list.append(T_end.copy())

    return T_end, T_list


def get_joint_positions(joint_angles):
    """
    计算各关节在世界坐标系中的位置

    返回:
        positions: 9x3 数组 [基座, J1, J2, J3, J4, J5, J6, J7, 末端]
    """
    _, T_list = forward_kinematics(joint_angles)
    positions = np.array([T[:3, 3] for T in T_list])
    return positions


# ============ 验证 ============
if __name__ == '__main__':
    print("=" * 60)
    print("正运动学求解 - 中国空间站太空机械臂 (7DOF)")
    print("=" * 60)

    # 初始状态：所有关节角为0
    theta_zero = np.zeros(7)

    print("\n1. 初始状态 (所有关节角 = 0):")
    T_end, T_list = forward_kinematics(theta_zero)
    pos = T_end[:3, 3]
    print(f"   末端(R_Base)位置: ({pos[0]:.4f}, {pos[1]:.4f}, {pos[2]:.4f})")

    # 场景中的实际值: R_Base = (0.350, 0, 0.235), L_Base = (0.650, 0, 0.235)
    # 相对 L_Base: (0.350-0.650, 0, 0.235-0.235) = (-0.300, 0, 0)
    print(f"   期望值:           (-0.3000, 0.0000, 0.0000)")

    # 各关节位置
    positions = get_joint_positions(theta_zero)
    labels = ['Base', 'L_J1', 'L_J2', 'L_J3', 'J4', 'R_J3', 'R_J2', 'R_J1', 'R_Base']
    print("\n   各关节位置 (相对基座):")
    for label, p in zip(labels, positions):
        print(f"     {label:8s}: ({p[0]:.4f}, {p[1]:.4f}, {p[2]:.4f})")

    # 场景中的实际值对比
    print("\n   场景实际值 (相对L_Base):")
    scene_pos = np.array([
        [0.000, 0.000, 0.000],   # L_Base
        [0.000, 0.000, 0.035],   # L_Joint1
        [0.000,-0.050, 0.085],   # L_Joint2  (y偏移是link厚度)
        [-0.050,-0.100, 0.085],  # L_Joint3
        [-0.150,-0.100, 0.485],  # Joint4
        [-0.250,-0.100, 0.085],  # R_Joint3
        [-0.300,-0.050, 0.085],  # R_Joint2
        [-0.300, 0.000, 0.035],  # R_Joint1
        [-0.300, 0.000, 0.000],  # R_Base
    ])
    for label, p in zip(labels, scene_pos):
        print(f"     {label:8s}: ({p[0]:.4f}, {p[1]:.4f}, {p[2]:.4f})")

    # 测试：弯曲关节使末端抬起
    print("\n2. 测试: 关节4旋转0.5rad:")
    theta_test = np.array([0, 0, 0, 0.5, 0, 0, 0])
    T_test, _ = forward_kinematics(theta_test)
    pos_test = T_test[:3, 3]
    print(f"   末端位置: ({pos_test[0]:.4f}, {pos_test[1]:.4f}, {pos_test[2]:.4f})")

    print("\n3. 测试: 所有关节对称弯曲:")
    theta_sym = np.array([0.1, 0.1, 0.1, -0.2, 0.1, 0.1, 0.1])
    T_sym, T_list_sym = forward_kinematics(theta_sym)
    pos_sym = T_sym[:3, 3]
    print(f"   末端位置: ({pos_sym[0]:.4f}, {pos_sym[1]:.4f}, {pos_sym[2]:.4f})")
    positions_sym = get_joint_positions(theta_sym)
    print("   各关节位置:")
    for label, p in zip(labels, positions_sym):
        print(f"     {label:8s}: ({p[0]:.4f}, {p[1]:.4f}, {p[2]:.4f})")
