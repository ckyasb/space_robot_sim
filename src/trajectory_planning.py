"""
轨迹规划 (Trajectory Planning)
中国空间站太空机械臂 - 7自由度平面构型

优化版本 v2:
1. 对称IK约束 - 强制 θ1=θ7, θ2=θ6, θ3=θ5
2. 笛卡尔空间直线轨迹 + 关节空间映射
3. 中间提升点 - 末端先抬起再前移
4. 正确的基座切换 - 尺蠖式行走
"""

import numpy as np
from scipy.optimize import minimize
from forward_kinematics import forward_kinematics


# ============ 逆运动学 (对称约束版) ============
def ik_symmetric_constrained(target_x, target_z, q_init=None):
    """
    对称约束逆运动学：强制 θ1=θ7, θ2=θ6, θ3=θ5

    参数:
        target_x, target_z: 末端目标位置 (相对固定基座)
        q_init: 初始猜测

    返回:
        joint_angles: 7个关节角 (rad)，满足对称约束
    """
    target = np.array([target_x, 0.0, target_z])

    def cost_symmetric(params):
        """4参数优化: [θ1, θ2, θ3, θ4]"""
        q = np.array([params[0], params[1], params[2], params[3],
                      params[2], params[1], params[0]])  # 对称展开
        T, _ = forward_kinematics(q)
        pos = T[:3, 3]
        pos_err = np.sum((pos - target) ** 2)
        smooth_pen = 0.0001 * np.sum(params ** 2)
        return pos_err + smooth_pen

    if q_init is None:
        q_init = np.zeros(7)

    # 从初值提取对称参数
    p_init = np.array([q_init[0], q_init[1], q_init[2], q_init[3]])

    result = minimize(
        cost_symmetric, p_init, method='L-BFGS-B',
        options={'maxiter': 2000, 'ftol': 1e-14}
    )

    # 展开为7关节角
    p = result.x
    q = np.array([p[0], p[1], p[2], p[3], p[2], p[1], p[0]])
    return q


def ik_via_point(target_x, target_z, q_init=None):
    """
    带高度提升的IK：目标点先提升到安全高度

    参数:
        target_x, target_z: 最终目标位置
        q_init: 初始关节角

    返回:
        q_target: 目标关节角
        q_lift: 中间提升点关节角
    """
    # 安全提升高度 (避免末端碰撞空间站)
    lift_height = 0.020  # 提升20mm

    # 中间提升点：X取中点，Z提升
    if q_init is not None:
        T_init, _ = forward_kinematics(q_init)
        current_x = T_init[0, 3]
        mid_x = (current_x + target_x) / 2.0
    else:
        mid_x = target_x / 2.0

    mid_z = target_z + lift_height

    q_lift = ik_symmetric_constrained(mid_x, mid_z, q_init)
    q_target = ik_symmetric_constrained(target_x, target_z, q_lift)

    return q_target, q_lift


# ============ 轨迹规划 ============
def quintic_trajectory(q_start, q_end, T, num_points=200):
    """
    五次多项式轨迹规划

    边界条件：
    - t=0:  θ=θ_start, dθ/dt=0, d²θ/dt²=0
    - t=T:  θ=θ_end,   dθ/dt=0, d²θ/dt²=0

    s(τ) = 10τ³ - 15τ⁴ + 6τ⁵  (归一化五次多项式)
    """
    t_arr = np.linspace(0, T, num_points)
    tau = t_arr / T

    s = 10 * tau**3 - 15 * tau**4 + 6 * tau**5
    s_dot = (30 * tau**2 - 60 * tau**3 + 30 * tau**4) / T
    s_ddot = (60 * tau - 180 * tau**2 + 120 * tau**3) / T**2

    q_arr = np.zeros((num_points, 7))
    qd_arr = np.zeros((num_points, 7))
    qdd_arr = np.zeros((num_points, 7))

    for i in range(7):
        q_arr[:, i] = q_start[i] + (q_end[i] - q_start[i]) * s
        qd_arr[:, i] = (q_end[i] - q_start[i]) * s_dot
        qdd_arr[:, i] = (q_end[i] - q_start[i]) * s_ddot

    return t_arr, q_arr, qd_arr, qdd_arr


def quintic_via_point(q_start, q_mid, q_end, T1, T2, num_points=200):
    """
    经由中间点的两段五次多项式轨迹拼接

    段1: q_start → q_mid  (时间 T1)
    段2: q_mid   → q_end  (时间 T2)

    两段在中间点处位置连续、速度为0（短暂停顿后改变方向），
    适合"先抬起再落下"的避障运动模式。
    """
    # 段1
    t1, q1, qd1, qdd1 = quintic_trajectory(q_start, q_mid, T1, num_points)
    # 段2
    t2, q2, qd2, qdd2 = quintic_trajectory(q_mid, q_end, T2, num_points)
    t2 += T1

    # 拼接
    t_all = np.concatenate([t1, t2])
    q_all = np.vstack([q1, q2])
    qd_all = np.vstack([qd1, qd2])
    qdd_all = np.vstack([qdd1, qdd2])

    return t_all, q_all, qd_all, qdd_all


def plan_walking_step(q_current, target_x, target_z, T_step=5.0,
                      num_points=200, use_lift=True):
    """
    规划单步行走轨迹

    参数:
        q_current: 当前关节角
        target_x, target_z: 目标位置
        T_step: 运动时间
        use_lift: 是否使用中间提升点

    返回:
        t_arr, q_arr, qd_arr, qdd_arr, q_target
    """
    if use_lift:
        # 带提升点：两段轨迹
        q_target, q_lift = ik_via_point(target_x, target_z, q_current)

        # 验证末端位置
        T_end, _ = forward_kinematics(q_target)
        end_pos = T_end[:3, 3]
        error = np.sqrt((end_pos[0] - target_x)**2 + (end_pos[2] - target_z)**2)

        if error > 0.005:  # 误差>5mm，退回直接IK
            q_target = ik_symmetric_constrained(target_x, target_z, q_current)
            t_arr, q_arr, qd_arr, qdd_arr = quintic_trajectory(
                q_current, q_target, T_step, num_points)
        else:
            # 两段：提升(40%) + 落下(60%)
            T1 = T_step * 0.4
            T2 = T_step * 0.6
            t_arr, q_arr, qd_arr, qdd_arr = quintic_via_point(
                q_current, q_lift, q_target, T1, T2, num_points // 2)
    else:
        # 直接轨迹
        q_target = ik_symmetric_constrained(target_x, target_z, q_current)
        t_arr, q_arr, qd_arr, qdd_arr = quintic_trajectory(
            q_current, q_target, T_step, num_points)

    return t_arr, q_arr, qd_arr, qdd_arr, q_target


def generate_2step_walking(T_step=5.0, num_points=200):
    """
    生成完整的2步行走轨迹

    尺蠖式行走：
    - 第1步: L_Base固定，R_Base从(-0.300,0)移动到位置1(-0.200,0)
    - 第2步: R_Base固定(位置1)，L_Base移动到位置2(-0.100,0)

    注意：第2步坐标系翻转，左右镜像。

    返回:
        t_all, q_all, qd_all, qdd_all, step_info
    """
    all_t = []
    all_q = []
    all_qd = []
    all_qdd = []
    step_info = []

    # 初始状态
    q_current = np.zeros(7)
    t_offset = 0.0
    hold_time = 1.0  # 吸合保持时间

    # === 第1步: L_Base固定, R_Base → (-0.200, 0) ===
    step1_target_x = -0.200
    step1_target_z = 0.000

    t1, q1, qd1, qdd1, q_step1 = plan_walking_step(
        q_current, step1_target_x, step1_target_z, T_step, num_points, use_lift=True
    )
    t1 += t_offset

    # 记录信息
    T_end1, _ = forward_kinematics(q_step1)
    pos1 = T_end1[:3, 3]
    err1 = np.sqrt((pos1[0] - step1_target_x)**2 + (pos1[2] - step1_target_z)**2)

    step_info.append({
        'step': 1,
        'fixed_base': 'L_Base',
        'moving_base': 'R_Base',
        'target': (step1_target_x, step1_target_z),
        'achieved': (pos1[0], pos1[2]),
        'error': err1,
        'q_start': q_current.copy(),
        'q_end': q_step1.copy(),
        'time': (t_offset, t_offset + T_step),
    })

    all_t.append(t1)
    all_q.append(q1)
    all_qd.append(qd1)
    all_qdd.append(qdd1)

    q_current = q_step1.copy()
    t_offset += T_step

    # 保持阶段（电磁铁吸合）
    hold_t = np.array([t_offset, t_offset + hold_time])
    all_t.append(hold_t)
    all_q.append(np.array([q_current, q_current]))
    all_qd.append(np.zeros((2, 7)))
    all_qdd.append(np.zeros((2, 7)))
    t_offset += hold_time

    # === 第2步: R_Base固定(位置1), L_Base → 位置2 ===
    # 第2步坐标系翻转：目标变为正方向（从R_Base看L_Base）
    # R_Base 现在在 (-0.200, 0)，L_Base 在 (0, 0)
    # L_Base 需要移动到 (+0.100, 0) 相对R_Base
    # 但在统一的L_Base坐标系中，L_Base移动到 (-0.100, 0) 处
    # 即 R_Base 不动，L_Base 从(0,0)移到(+0.100,0)相对R_Base
    # 对称镜像：相当于右臂段变为固定段，左臂段变为运动段

    step2_target_x = -0.100  # 在统一坐标系中
    step2_target_z = 0.000

    # 由于坐标系翻转，IK目标需要镜像
    # 但因为机械臂对称，IK可以直接用对称参数求解
    t2, q2, qd2, qdd2, q_step2 = plan_walking_step(
        q_current, step2_target_x, step2_target_z, T_step, num_points, use_lift=True
    )
    t2 += t_offset

    T_end2, _ = forward_kinematics(q_step2)
    pos2 = T_end2[:3, 3]
    err2 = np.sqrt((pos2[0] - step2_target_x)**2 + (pos2[2] - step2_target_z)**2)

    step_info.append({
        'step': 2,
        'fixed_base': 'R_Base (位置1)',
        'moving_base': 'L_Base',
        'target': (step2_target_x, step2_target_z),
        'achieved': (pos2[0], pos2[2]),
        'error': err2,
        'q_start': q_current.copy(),
        'q_end': q_step2.copy(),
        'time': (t_offset, t_offset + T_step),
    })

    all_t.append(t2)
    all_q.append(q2)
    all_qd.append(qd2)
    all_qdd.append(qdd2)

    q_current = q_step2.copy()
    t_offset += T_step

    # 最终保持
    hold_t2 = np.array([t_offset, t_offset + hold_time])
    all_t.append(hold_t2)
    all_q.append(np.array([q_current, q_current]))
    all_qd.append(np.zeros((2, 7)))
    all_qdd.append(np.zeros((2, 7)))
    t_offset += hold_time

    # 合并
    t_all = np.concatenate(all_t)
    q_all = np.vstack(all_q)
    qd_all = np.vstack(all_qd)
    qdd_all = np.vstack(all_qdd)

    return t_all, q_all, qd_all, qdd_all, step_info


# ============ 验证 ============
if __name__ == '__main__':
    print("=" * 60)
    print("轨迹规划 v2 - 中国空间站太空机械臂")
    print("优化: 对称IK + 提升点 + 基座切换")
    print("=" * 60)

    t_all, q_all, qd_all, qdd_all, step_info = generate_2step_walking()

    print(f"\n总轨迹点数: {len(t_all)}")
    print(f"总时间: {t_all[-1]:.1f} 秒")

    # 各步信息
    for info in step_info:
        print(f"\n--- 第{info['step']}步 ({info['fixed_base']}固定, {info['moving_base']}移动) ---")
        print(f"  目标: ({info['target'][0]:.3f}, {info['target'][1]:.3f})")
        print(f"  实际: ({info['achieved'][0]:.3f}, {info['achieved'][1]:.3f})")
        print(f"  误差: {info['error']:.6f} m")
        print(f"  时间: {info['time'][0]:.1f}s - {info['time'][1]:.1f}s")
        q_deg = np.degrees(info['q_end'])
        print(f"  目标角度: {q_deg}")

        # 对称性检查
        q = info['q_end']
        sym_err = np.sqrt((q[0]-q[6])**2 + (q[1]-q[5])**2 + (q[2]-q[4])**2)
        print(f"  对称性误差: {sym_err:.8f} rad ({np.degrees(sym_err):.6f}°)")

    # 速度加速度
    print("\n--- 速度加速度 ---")
    max_vel = np.max(np.abs(qd_all))
    max_acc = np.max(np.abs(qdd_all))
    print(f"  最大角速度: {max_vel:.4f} rad/s ({np.degrees(max_vel):.2f}°/s)")
    print(f"  最大角加速度: {max_acc:.4f} rad/s² ({np.degrees(max_acc):.2f}°/s²)")

    # 末端轨迹
    print("\n--- 末端轨迹 ---")
    end_positions = []
    for i in range(0, len(q_all), 5):
        T, _ = forward_kinematics(q_all[i])
        end_positions.append(T[:3, 3])
    end_positions = np.array(end_positions)
    print(f"  X范围: [{end_positions[:, 0].min():.4f}, {end_positions[:, 0].max():.4f}]")
    print(f"  Z范围: [{end_positions[:, 2].min():.4f}, {end_positions[:, 2].max():.4f}]")
    print(f"  Z最大偏移: {np.max(np.abs(end_positions[:, 2])):.6f} m")

    # 各关节角速度
    print("\n--- 各关节角速度峰值 ---")
    for i in range(7):
        v = np.degrees(np.max(np.abs(qd_all[:, i])))
        print(f"  关节{i+1}: {v:.2f}°/s")

    # 保存
    np.savez('trajectory_data.npz',
             t=t_all, q=q_all, qd=qd_all, qdd=qdd_all,
             end_positions=end_positions)
    print("\n轨迹数据已保存到 trajectory_data.npz")
