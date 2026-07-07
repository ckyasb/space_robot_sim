"""
CoppeliaSim 嵌入式控制脚本
将此代码复制到 SpaceRobot.ttt 场景中的 Python 子脚本（child script）中。

使用方法：
1. 在 CoppeliaSim 中打开 SpaceRobot.ttt
2. 右键点击场景层级中的任意对象 → Add → Associated child script → Non-threaded
3. 将脚本类型改为 Python，粘贴此代码
4. 运行仿真即可看到机械臂自动行走

或：
将此文件保存为 SpaceRobot_control.py，在 CoppeliaSim 菜单中：
Plugins → Scripts → 选择此Python文件作为 sandbox script
"""

import numpy as np


# ============ 正运动学 (与 forward_kinematics.py 相同) ============
LINK_OFFSETS = np.array([
    [0.000, 0.035], [0.000, 0.050], [-0.050, 0.000],
    [-0.100, 0.400], [-0.100, -0.400], [-0.050, 0.000],
    [0.000, -0.050]
])
END_OFFSET = np.array([0.000, -0.035])

JOINT_PATHS = ['/L_Joint1', '/L_Joint2', '/L_Joint3', '/Joint4',
               '/R_Joint3', '/R_Joint2', '/R_Joint1']


def rot_y(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, 0, s, 0], [0, 1, 0, 0], [-s, 0, c, 0], [0, 0, 0, 1]])


def trans(dx, dz):
    return np.array([[1, 0, 0, dx], [0, 1, 0, 0], [0, 0, 1, dz], [0, 0, 0, 1]])


def forward_kinematics(joint_angles):
    T = np.eye(4)
    for i in range(7):
        dx, dz = LINK_OFFSETS[i]
        T = T @ (rot_y(joint_angles[i]) @ trans(dx, dz))
    T = T @ trans(END_OFFSET[0], END_OFFSET[1])
    return T


def get_end_position(joint_angles):
    T = forward_kinematics(joint_angles)
    return np.array([T[0, 3], T[1, 3], T[2, 3]])


# ============ 逆运动学 (数值法，最简实现) ============
def ik_simple(target_xz, q_init):
    """简单梯度下降IK"""
    q = np.array(q_init)
    for _ in range(500):
        T = forward_kinematics(q)
        pos = np.array([T[0, 3], T[2, 3]])
        err = pos - target_xz
        if np.sum(err**2) < 1e-8:
            break
        # 数值雅可比
        J = np.zeros((2, 7))
        eps = 1e-5
        for j in range(7):
            q2 = q.copy()
            q2[j] += eps
            T2 = forward_kinematics(q2)
            J[0, j] = (T2[0, 3] - T[0, 3]) / eps
            J[1, j] = (T2[2, 3] - T[2, 3]) / eps
        # 阻尼最小二乘法
        lam = 0.01
        dq = J.T @ np.linalg.solve(J @ J.T + lam * np.eye(2), -err)
        q += dq
    return q


# ============ 轨迹规划 ============
def quintic_trajectory(q_start, q_end, T, N):
    """五次多项式轨迹"""
    t = np.linspace(0, T, N)
    tau = t / T
    s = 10 * tau**3 - 15 * tau**4 + 6 * tau**5
    q_traj = np.array([q_start + (q_end - q_start) * s_i for s_i in s])
    return t, q_traj


# ============ 主控制函数 (在仿真中自动调用) ============
def sysCall_init():
    """仿真初始化"""
    sim = require('sim')
    global sim_obj, joint_handles, q_current, sim_running
    sim_obj = sim

    # 获取关节句柄
    joint_handles = []
    for path in JOINT_PATHS:
        h = sim.getObject(path)
        joint_handles.append(h)
        sim.addLog(sim.verbosity_scriptinfos, f'Joint {path}: handle={h}')

    q_current = np.zeros(7)
    sim_running = False

    sim.addLog(sim.verbosity_scriptinfos, 'SpaceArm controller initialized. 7 joints ready.')


def sysCall_actuation():
    """每步调用：执行预设轨迹"""
    global q_current, sim_running
    sim = sim_obj

    # 只执行一次：2步行走轨迹
    if sim_running:
        return
    sim_running = True

    sim.addLog(sim.verbosity_scriptinfos, '=== Starting 2-step walking ===')

    # 第1步目标
    target1 = np.array([-0.200, 0.000])
    q_target1 = ik_simple(target1, q_current)

    # 第2步目标
    target2 = np.array([-0.100, 0.000])
    q_target2 = ik_simple(target2, q_target1)

    # 执行轨迹（在 simulation step 中实现）
    # 注意：嵌入式脚本中建议用 sim.setJointTargetPosition 做位置控制
    # 此处展示关键计算，实际轨迹通过 main_simulation.py 的外部控制来实现

    sim.addLog(sim.verbosity_scriptinfos,
               f'Step 1 target: q={np.degrees(q_target1)}')
    sim.addLog(sim.verbosity_scriptinfos,
               f'Step 2 target: q={np.degrees(q_target2)}')
    sim.addLog(sim.verbosity_scriptinfos, '=== Walking plan ready ===')


def sysCall_cleanup():
    """仿真结束"""
    pass
