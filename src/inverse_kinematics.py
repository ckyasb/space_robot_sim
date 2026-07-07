"""
逆运动学求解 (Inverse Kinematics)
中国空间站太空机械臂 - 7自由度平面构型

采用几何法 + 数值修正的混合求解策略。
利用对称性简化计算，再用牛顿迭代修正。
"""

import numpy as np
from scipy.optimize import minimize
from forward_kinematics import forward_kinematics, get_joint_positions


def ik_numerical(target_pos, q_init=None):
    """
    数值逆运动学：使用优化方法求解7个关节角

    参数:
        target_pos: [x, y, z] 末端目标位置 (相对固定基座)
        q_init: 初始猜测关节角

    返回:
        joint_angles: 7个关节角 (rad)
    """
    if q_init is None:
        q_init = np.zeros(7)

    target = np.array([target_pos[0], target_pos[1], target_pos[2]])

    def cost(q):
        T, _ = forward_kinematics(q)
        pos = T[:3, 3]
        # 位置误差
        pos_err = np.sum((pos - target) ** 2)
        # 关节角惩罚（鼓励小角度）
        joint_pen = 0.001 * np.sum(q ** 2)
        return pos_err + joint_pen

    result = minimize(
        cost, q_init, method='L-BFGS-B',
        options={'maxiter': 1000, 'ftol': 1e-12}
    )

    return result.x


def ik_symmetric(target_x, target_z):
    """
    对称逆运动学：利用机械臂镜像对称性

    设 θ1=θ7, θ2=θ6, θ3=θ5, θ4 为中间关节
    只需求解4个参数

    参数:
        target_x, target_z: 末端X和Z坐标 (相对固定基座)

    返回:
        joint_angles: 7个关节角
    """
    # 参数
    d_base = 0.035
    d1 = 0.050   # J1→J2 垂直
    d2 = 0.050   # J2→J3 水平
    L3_h = 0.100  # J3→J4 水平分量
    L3_v = 0.400  # J3→J4 垂直分量
    d3 = np.sqrt(L3_h**2 + L3_v**2)
    beta = np.arctan2(L3_h, L3_v)  # 斜杆与垂直方向夹角

    # 目标: 末端在 (target_x, target_z)
    # 关节7在末端上方 d_base (z方向)
    # 关节1在基座上方 d_base

    # 从关节1到关节7的位移 = (target_x, target_z)
    x_eff = target_x
    z_eff = target_z

    # 对称条件下，Joint4 在中点
    x_mid = x_eff / 2.0

    # 路径: J1→J2→J3→J4
    # J1 = (0, d_base)
    # J2 = J1 + Rot(θ1)*Trans(0, 0, d1)   → 当θ1=0: J2=(0, d_base+d1)
    # J3 = J2 + Rot(θ1+θ2)*Trans(-d2, 0, 0) → 当θ1=θ2=0: J3=(-d2, d_base+d1)
    # J4 = J3 + Rot(θ1+θ2+θ3)*Trans(-L3_h, 0, L3_v)

    # 设 θ1=θ2=0，只调 θ3:
    # J3 = (-d2, d_base+d1)
    # J4 = J3 + Rot(θ3) * (-L3_h, 0, L3_v)
    #    = (-d2 - L3_h*cos(θ3) + L3_v*sin(θ3), d_base+d1 + L3_h*sin(θ3) + L3_v*cos(θ3))

    # 要求 J4_x = x_mid:
    # -d2 - L3_h*cos(θ3) + L3_v*sin(θ3) = x_mid
    # L3_v*sin(θ3) - L3_h*cos(θ3) = x_mid + d2

    # 设 A*sin(θ3+φ) = x_mid + d2
    # 其中 A = sqrt(L3_v^2 + L3_h^2) = d3, φ = atan2(-L3_h, L3_v) = -beta
    # d3 * sin(θ3 - beta) = x_mid + d2

    val = (x_mid + d2) / d3
    val = np.clip(val, -1.0, 1.0)
    theta3 = np.arcsin(val) + beta

    # 验证 J4 高度
    j4_x = -d2 - L3_h * np.cos(theta3) + L3_v * np.sin(theta3)
    j4_z = d_base + d1 + L3_h * np.sin(theta3) + L3_v * np.cos(theta3)

    # θ4 使右半部分镜像
    # 右半: J4→J5→J6→J7→End
    # 对称条件: θ5=θ3, θ6=θ2=0, θ7=θ1=0, θ4=-2*θ3
    theta4 = -2 * theta3

    # 组装
    theta1 = 0.0
    theta2 = 0.0
    theta5 = theta3
    theta6 = 0.0
    theta7 = 0.0

    q = np.array([theta1, theta2, theta3, theta4, theta5, theta6, theta7])

    # 数值修正（用对称解作为初值）
    q_refined = ik_numerical([target_x, 0, target_z], q_init=q)

    return q, q_refined


# ============ 测试 ============
if __name__ == '__main__':
    print("=" * 60)
    print("逆运动学求解 - 中国空间站太空机械臂")
    print("=" * 60)

    test_cases = [
        ("初始位置", -0.300, 0.000),
        ("位置1",    -0.200, 0.000),
        ("位置2",    -0.100, 0.000),
        ("偏高位置", -0.250, 0.050),
        ("极端位置", -0.050, 0.100),
    ]

    for label, tx, tz in test_cases:
        print(f"\n--- {label} (目标: x={tx:.3f}, z={tz:.3f}) ---")

        # 对称解
        q_sym, q_num = ik_symmetric(tx, tz)

        # 验证对称解
        T_sym, _ = forward_kinematics(q_sym)
        pos_sym = T_sym[:3, 3]
        err_sym = np.linalg.norm(pos_sym[:3] - np.array([tx, 0, tz]))

        # 验证数值解
        T_num, _ = forward_kinematics(q_num)
        pos_num = T_num[:3, 3]
        err_num = np.linalg.norm(pos_num[:3] - np.array([tx, 0, tz]))

        print(f"  对称解  角度: {np.degrees(q_sym)}")
        print(f"          末端: ({pos_sym[0]:.4f}, {pos_sym[2]:.4f})  误差: {err_sym:.6f} m")
        print(f"  数值解  角度: {np.degrees(q_num)}")
        print(f"          末端: ({pos_num[0]:.4f}, {pos_num[2]:.4f})  误差: {err_num:.6f} m")

        # 各关节位置
        positions = get_joint_positions(q_num)
        jlabels = ['Base','L_J1','L_J2','L_J3','J4','R_J3','R_J2','R_J1','R_Base']
        print(f"  各关节位置:")
        for jl, p in zip(jlabels, positions):
            print(f"    {jl:8s}: ({p[0]:.4f}, {p[2]:.4f})")
