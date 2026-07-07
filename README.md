# 中国空间站机械臂运动仿真

> 2026年短学期《机器人与智能系统综合实践》实验1

## 项目简介

以中国空间站太空机械臂为仿真对象，在 CoppeliaSim 中实现7自由度机械臂的运动控制，完成尺蠖式2步行走。

## 文件结构

```
.
├── README.md                        # 本文件
├── requirements.txt                 # Python 依赖清单
├── SpaceRobot.ttt                   # CoppeliaSim 场景文件
├── src/
│   ├── forward_kinematics.py        # 正运动学求解
│   ├── inverse_kinematics.py        # 逆运动学求解
│   ├── trajectory_planning.py       # 轨迹规划
│   └── main_simulation.py           # CoppeliaSim 仿真主程序
├── report/
│   ├── 实验报告.md                   # 完整实验报告
│   └── dh_parameters.md             # D-H 参数表
├── docs/
│   └── 任务清单.md                   # 任务分解
└── trajectory_data.npz              # 轨迹数据
```

## 快速开始

### 环境配置

```bash
/mnt/c/Users/ckyasb/anaconda3/python.exe -m pip install -r requirements.txt
```

该命令会安装仿真所需的直接依赖：CoppeliaSim ZMQ Remote API 客户端、NumPy 和 SciPy。

### 运行仿真

1. 启动 CoppeliaSim 并加载 `SpaceRobot.ttt`
2. 运行主程序：

```bash
cd src
/mnt/c/Users/ckyasb/anaconda3/python.exe main_simulation.py
```

### 单独测试各模块

```bash
# 正运动学验证
/mnt/c/Users/ckyasb/anaconda3/python.exe src/forward_kinematics.py

# 逆运动学验证
/mnt/c/Users/ckyasb/anaconda3/python.exe src/inverse_kinematics.py

# 轨迹规划验证
/mnt/c/Users/ckyasb/anaconda3/python.exe src/trajectory_planning.py
```

## 机械臂结构

7自由度对称构型，关于 Joint4 镜像对称：

```
L_Base → J1 → J2 → J3 → J4(顶点) → J5 → J6 → J7 → R_Base
```

- 关节数：7（全部旋转关节）
- 行走方式：尺蠖式（两端交替固定）
- 轨迹规划：五次 Hermite 分段插值，内部 waypoint 连续通过，两步均先抬出，再平移和对孔停靠

## 当前两步运动节点

场景中左侧端点为 A（`/L_Base`），右侧端点为 B（`/R_Base`）。PPT 方向映射到仿真世界坐标后，右向为 `-X`，外侧为 `+Y`，下向为 `-Z`。

| 节点 | A 坐标 [m] | B 坐标 [m] | 说明 |
|------|------------|------------|------|
| 初始 | (0.650, 0.000, 0.235) | (0.350, 0.000, 0.235) | A、B 初始相距 300 mm |
| 第1步后 | (-0.250, 0.000, 0.235) | (0.350, 0.000, 0.235) | B 固定，A 抬出后经低幅避让点到目标孔上方，再下落到中间节点，`B-A=(600,0,0)` mm |
| 第2步后 | (-0.250, 0.000, 0.235) | (-0.650, 0.1325, 0.1000) | A 固定，B 到达侧面孔位，`B-A=(-400,132.5,-135)` mm |

最终状态中，B 端安装方向（`/R_Base -> /R_Joint1`）指向世界坐标 `+Y`，同时 B 相对 A 具有外侧 `+Y` 和下向 `-Z` 偏移。
