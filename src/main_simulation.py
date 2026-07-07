"""
Created: 2026-07-07
Author: ckyasb
Purpose: Drive the CoppeliaSim space-arm scene through the PPT two-step walk.
Added summary: Replaces base teleporting with fixed-support kinematic motion.

Run with the host Anaconda Python:
    C:\\Users\\ckyasb\\anaconda3\\python.exe main_simulation.py
"""

import time

import numpy as np
from coppeliasim_zmqremoteapi_client import RemoteAPIClient


JOINT_PATHS = [
    "/L_Joint1",
    "/L_Joint2",
    "/L_Joint3",
    "/Joint4",
    "/R_Joint3",
    "/R_Joint2",
    "/R_Joint1",
]

# PPT slide 4 landing distances plus scene-derived docking offsets, in meters.
INITIAL_A_TO_B = 0.300
STEP1_B_TO_A = 0.600
STEP2_A_TO_B = 0.400
STEP2_OUTWARD_OFFSET = 0.1325
# The side hole center is at world z=0.100 m in the supplied SpaceStation mesh.
STEP2_DOWNWARD_OFFSET = 0.135

# In the supplied scene, PPT rightward is -X, outward is +Y, and downward is -Z.
LANDING_DIRECTION = np.array([-1.0, 0.0, 0.0])
OUTWARD_DIRECTION = np.array([0.0, 1.0, 0.0])
DOWNWARD_DIRECTION = np.array([0.0, 0.0, -1.0])

# Original scene start pose of A (L_Base), in world coordinates.
START_A_MATRIX = np.array(
    [
        [0.0, 0.0, 1.0, 0.650],
        [0.0, 1.0, 0.0, 0.000],
        [-1.0, 0.0, 0.0, 0.235],
        [0.0, 0.0, 0.0, 1.000],
    ],
    dtype=float,
)

# Original local pose of B (R_Base) relative to R_Joint1.
R_BASE_LOCAL_MATRIX = np.array(
    [
        [0.0, 0.0, 1.0, 0.000],
        [0.0, 1.0, 0.0, 0.000],
        [-1.0, 0.0, 0.0, -0.035],
        [0.0, 0.0, 0.0, 1.000],
    ],
    dtype=float,
)

# These target angles were solved from the supplied SpaceRobot.ttt scene model
# so that the support-to-moving-base distances match PPT slide 4.
STEP1_TARGET_Q = np.array(
    [
        -2.09439510,
        -0.000006337,
        0.706955387,
        -1.41390346,
        -0.706948069,
        0.000006337,
        2.09439510,
    ],
    dtype=float,
)

STEP1_LIFT_Q = np.array(
    [
        -0.3715692471,
        0.3237806426,
        -0.2779555747,
        0.2758738118,
        -0.0020818747,
        -0.3237808447,
        0.3715690969,
    ],
    dtype=float,
)

STEP1_CLEAR_Q = np.array(
    [
        -1.0471699578,
        1.5700700135,
        0.0004451735,
        -0.0000919806,
        -0.0006033222,
        -0.2682070378,
        1.5706157418,
    ],
    dtype=float,
)

STEP1_PRE_DOCK_Q = np.array(
    [
        -2.0877386355,
        0.0569417703,
        0.8154474644,
        -1.4292495968,
        -0.6134388017,
        -0.0572452521,
        2.0876850013,
    ],
    dtype=float,
)

STEP2_TARGET_Q = np.array(
    [
        -1.5703899745,
        1.0388724482,
        -0.3459153757,
        1.0676942245,
        0.7213073349,
        0.5319238140,
        1.5705571577,
    ],
    dtype=float,
)

STEP2_LIFT_Q = np.array(
    [
        -2.0909241899,
        -0.0411728053,
        0.6386526267,
        -1.4218082146,
        -0.7831554897,
        0.0411727668,
        2.0909241970,
    ],
    dtype=float,
)

STEP2_OUTWARD_TOP_Q = np.array(
    [
        -1.6038935364,
        -0.0060841633,
        0.7523376042,
        -1.6675094131,
        -0.9151715698,
        0.0060840194,
        1.6038939708,
    ],
    dtype=float,
)

STEP2_RIGHT_TOP_Q = np.array(
    [
        -1.6924660599,
        -0.1205940123,
        0.0238720434,
        -0.2904163729,
        -0.2665453163,
        0.1205950536,
        1.6924658625,
    ],
    dtype=float,
)

STEP2_OUTSIDE_HIGH_Q = np.array(
    [
        -1.3756763695,
        0.1095042002,
        -0.0502118672,
        -0.5767831254,
        -0.8012719519,
        0.6589125575,
        1.3245641508,
    ],
    dtype=float,
)

STEP2_SIDE_CLEAR_Q = np.array(
    [
        -1.6460474816,
        0.8251214860,
        -0.2344615205,
        1.2174284370,
        1.0852367342,
        0.7430642957,
        1.6401177077,
    ],
    dtype=float,
)

STEP2_SIDE_APPROACH_Q = np.array(
    [
        -1.8796922552,
        1.0862914738,
        -0.5293183336,
        1.3192523238,
        1.1360341866,
        0.4597513035,
        1.7294653468,
    ],
    dtype=float,
)

STEP1_PHASE_FRAMES = (80, 90, 90, 80)
STEP2_PHASE_FRAMES = (80, 100, 160, 80, 120, 80, 80)
WAYPOINT_VELOCITY_BLEND = 0.55
HOLD_FRAMES = 20
FRAME_SLEEP = 0.006


def sim_matrix_to_np(values):
    """Convert CoppeliaSim's 12-value matrix to a 4x4 homogeneous matrix."""
    return np.array(
        [
            [values[0], values[1], values[2], values[3]],
            [values[4], values[5], values[6], values[7]],
            [values[8], values[9], values[10], values[11]],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=float,
    )


def np_matrix_to_sim(matrix):
    """Convert a 4x4 homogeneous matrix to CoppeliaSim's 12-value format."""
    return [
        float(matrix[0, 0]),
        float(matrix[0, 1]),
        float(matrix[0, 2]),
        float(matrix[0, 3]),
        float(matrix[1, 0]),
        float(matrix[1, 1]),
        float(matrix[1, 2]),
        float(matrix[1, 3]),
        float(matrix[2, 0]),
        float(matrix[2, 1]),
        float(matrix[2, 2]),
        float(matrix[2, 3]),
    ]


def rotation_z(angle):
    """Return the local revolute-joint rotation used by CoppeliaSim joints."""
    cos_angle = np.cos(angle)
    sin_angle = np.sin(angle)
    return np.array(
        [
            [cos_angle, -sin_angle, 0.0, 0.0],
            [sin_angle, cos_angle, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=float,
    )


def estimate_waypoint_velocities(waypoints, phase_frames):
    """Estimate internal waypoint velocities so the arm does not pause at every point."""
    velocities = [np.zeros_like(waypoints[0])]
    durations = np.array([max(frames - 1, 1) for frames in phase_frames], dtype=float)

    for index in range(1, len(waypoints) - 1):
        previous_duration = durations[index - 1]
        next_duration = durations[index]
        velocity = (waypoints[index + 1] - waypoints[index - 1]) / (
            previous_duration + next_duration
        )
        velocities.append(WAYPOINT_VELOCITY_BLEND * velocity)

    velocities.append(np.zeros_like(waypoints[-1]))
    return velocities


def quintic_hermite_samples(start, end, start_velocity, end_velocity, frames):
    """Generate a quintic segment with matched endpoint velocities and zero acceleration."""
    duration = max(frames - 1, 1)
    start_slope = start_velocity * duration
    end_slope = end_velocity * duration
    delta = end - start

    c3 = 10.0 * delta - 6.0 * start_slope - 4.0 * end_slope
    c4 = -15.0 * delta + 8.0 * start_slope + 7.0 * end_slope
    c5 = 6.0 * delta - 3.0 * start_slope - 3.0 * end_slope

    tau = np.linspace(0.0, 1.0, frames)
    return np.array(
        [
            start
            + start_slope * value
            + c3 * value**3
            + c4 * value**4
            + c5 * value**5
            for value in tau
        ]
    )


def unwrap_joint_waypoints(waypoints):
    """Choose equivalent cyclic joint angles so each phase follows the short arc."""
    unwrapped = [waypoints[0].copy()]
    for waypoint in waypoints[1:]:
        previous = unwrapped[-1]
        delta = (waypoint - previous + np.pi) % (2.0 * np.pi) - np.pi
        unwrapped.append(previous + delta)
    return unwrapped


def quintic_waypoint_samples(waypoints, phase_frames):
    """Generate smooth phases through all waypoints without stopping internally."""
    if len(waypoints) != len(phase_frames) + 1:
        raise ValueError("phase_frames must have one fewer item than waypoints")

    waypoints = unwrap_joint_waypoints(waypoints)
    velocities = estimate_waypoint_velocities(waypoints, phase_frames)
    samples = []
    for index, (start, end, start_velocity, end_velocity, frames) in enumerate(
        zip(waypoints[:-1], waypoints[1:], velocities[:-1], velocities[1:], phase_frames)
    ):
        phase = quintic_hermite_samples(
            start, end, start_velocity, end_velocity, frames
        )
        if index > 0:
            phase = phase[1:]
        samples.extend(phase)
    return np.array(samples)


def get_object_matrix(sim, handle, relative_to=-1):
    return sim_matrix_to_np(sim.getObjectMatrix(handle, relative_to))


def set_object_matrix(sim, handle, matrix, relative_to=-1):
    sim.setObjectMatrix(handle, relative_to, np_matrix_to_sim(matrix))


def relative_matrix(sim, parent_handle, child_handle):
    parent_matrix = get_object_matrix(sim, parent_handle, -1)
    child_matrix = get_object_matrix(sim, child_handle, -1)
    return np.linalg.inv(parent_matrix) @ child_matrix


def reset_to_start(sim, handles):
    """Restore the original hierarchy and zero pose before each run."""
    sim.setObjectParent(handles["l_base"], -1, True)
    sim.setObjectParent(handles["r_base"], handles["r_joint1"], False)
    set_object_matrix(sim, handles["r_base"], R_BASE_LOCAL_MATRIX, handles["r_joint1"])
    set_object_matrix(sim, handles["l_base"], START_A_MATRIX, -1)
    for joint_handle in handles["joints"]:
        sim.setJointPosition(joint_handle, 0.0)


def read_scene_kinematics(sim, handles):
    """Read zero-pose transforms directly from SpaceRobot.ttt."""
    joints = handles["joints"]
    base_to_first_joint = relative_matrix(sim, handles["l_base"], joints[0])
    zero_rels = [relative_matrix(sim, a, b) for a, b in zip(joints[:-1], joints[1:])]
    zero_rels.append(relative_matrix(sim, joints[-1], handles["r_base"]))
    return base_to_first_joint, zero_rels


def a_to_b_transform(joint_angles, kinematics):
    """Return B pose relative to A for the given joint angles."""
    transform = kinematics[0].copy()
    for joint_angle, zero_rel in zip(joint_angles, kinematics[1]):
        transform = transform @ rotation_z(joint_angle) @ zero_rel
    return transform


def set_joint_positions(sim, joint_handles, joint_angles):
    for joint_handle, joint_angle in zip(joint_handles, joint_angles):
        sim.setJointPosition(joint_handle, float(joint_angle))


def step_frames(client, frames):
    for _ in range(frames):
        client.step()
        time.sleep(FRAME_SLEEP)


def play_joint_samples_with_fixed_b(
    sim, client, handles, kinematics, joint_samples, fixed_b_matrix
):
    """Move A along precomputed joint samples while B's world pose stays fixed."""
    final_a_matrix = None
    for joint_angles in joint_samples:
        a_to_b = a_to_b_transform(joint_angles, kinematics)
        final_a_matrix = fixed_b_matrix @ np.linalg.inv(a_to_b)
        set_object_matrix(sim, handles["l_base"], final_a_matrix, -1)
        set_joint_positions(sim, handles["joints"], joint_angles)
        client.step()
        time.sleep(FRAME_SLEEP)
    return final_a_matrix


def play_joint_samples_with_fixed_a(sim, client, handles, joint_samples, fixed_a_matrix):
    """Move B along precomputed joint samples while A's world pose stays fixed."""
    for joint_angles in joint_samples:
        set_object_matrix(sim, handles["l_base"], fixed_a_matrix, -1)
        set_joint_positions(sim, handles["joints"], joint_angles)
        client.step()
        time.sleep(FRAME_SLEEP)


def print_landing_report(sim, handles, label):
    a_pos = np.array(sim.getObjectPosition(handles["l_base"], -1))
    b_pos = np.array(sim.getObjectPosition(handles["r_base"], -1))
    a_joint_pos = np.array(sim.getObjectPosition(handles["joints"][0], -1))
    a_axis = a_joint_pos - a_pos
    a_axis /= np.linalg.norm(a_axis)
    b_joint_pos = np.array(sim.getObjectPosition(handles["r_joint1"], -1))
    b_axis = b_joint_pos - b_pos
    b_axis /= np.linalg.norm(b_axis)
    b_from_a_mm = (b_pos - a_pos) * 1000.0
    print(
        f"{label}: A=({a_pos[0]:.3f}, {a_pos[1]:.3f}, {a_pos[2]:.3f}) "
        f"B=({b_pos[0]:.3f}, {b_pos[1]:.3f}, {b_pos[2]:.3f}) "
        f"AB={np.linalg.norm(b_pos - a_pos) * 1000:.0f} mm "
        f"B-A=({b_from_a_mm[0]:.0f}, {b_from_a_mm[1]:.0f}, {b_from_a_mm[2]:.0f}) mm "
        f"A-axis=({a_axis[0]:.3f}, {a_axis[1]:.3f}, {a_axis[2]:.3f}) "
        f"B-axis=({b_axis[0]:.3f}, {b_axis[1]:.3f}, {b_axis[2]:.3f})"
    )


def main():
    print("Program started")
    client = RemoteAPIClient()
    sim = client.getObject("sim")

    handles = {
        "space_station": sim.getObject("/SpaceStation"),
        "l_base": sim.getObject("/L_Base"),
        "r_base": sim.getObject("/R_Base"),
        "r_joint1": sim.getObject("/R_Joint1"),
        "joints": [sim.getObject(path) for path in JOINT_PATHS],
    }

    default_idle_fps = sim.getInt32Param(sim.intparam_idle_fps)
    sim.setInt32Param(sim.intparam_idle_fps, 0)
    client.setStepping(True)

    try:
        reset_to_start(sim, handles)
        kinematics = read_scene_kinematics(sim, handles)

        sim.startSimulation()
        reset_to_start(sim, handles)
        step_frames(client, HOLD_FRAMES)

        zero_q = np.zeros(7)
        fixed_b_matrix = get_object_matrix(sim, handles["r_base"], -1)
        initial_a_pos = START_A_MATRIX[:3, 3]
        initial_b_pos = fixed_b_matrix[:3, 3]
        expected_a1 = initial_b_pos + LANDING_DIRECTION * STEP1_B_TO_A
        expected_b2 = (
            expected_a1
            + LANDING_DIRECTION * STEP2_A_TO_B
            + OUTWARD_DIRECTION * STEP2_OUTWARD_OFFSET
            + DOWNWARD_DIRECTION * STEP2_DOWNWARD_OFFSET
        )

        print_landing_report(sim, handles, "Initial")
        print(
            "PPT targets: "
            f"A0-B0={INITIAL_A_TO_B * 1000:.0f} mm, "
            f"B0-A1={STEP1_B_TO_A * 1000:.0f} mm, "
            f"A1-B2={STEP2_A_TO_B * 1000:.0f} mm right + "
            f"{STEP2_OUTWARD_OFFSET * 1000:.0f} mm outward + "
            f"{STEP2_DOWNWARD_OFFSET * 1000:.0f} mm downward"
        )
        print(
            "Expected landing positions: "
            f"A1=({expected_a1[0]:.3f}, {expected_a1[1]:.3f}, {expected_a1[2]:.3f}), "
            f"B2=({expected_b2[0]:.3f}, {expected_b2[1]:.3f}, {expected_b2[2]:.3f})"
        )

        print("[Step 1] B fixed, A lifts out, clears the station, aligns above the hole, and docks")
        step1_samples = quintic_waypoint_samples(
            [zero_q, STEP1_LIFT_Q, STEP1_CLEAR_Q, STEP1_PRE_DOCK_Q, STEP1_TARGET_Q],
            STEP1_PHASE_FRAMES,
        )
        a1_matrix = play_joint_samples_with_fixed_b(
            sim, client, handles, kinematics, step1_samples, fixed_b_matrix
        )
        a1_matrix[:3, :3] = START_A_MATRIX[:3, :3]
        set_object_matrix(sim, handles["l_base"], a1_matrix, -1)
        sim.setObjectParent(handles["l_base"], handles["space_station"], True)
        print_landing_report(sim, handles, "After step 1")
        step_frames(client, HOLD_FRAMES)

        print("[Step 2] A fixed, B lifts out, translates outside, and docks to position 2")
        step2_samples = quintic_waypoint_samples(
            [
                STEP1_TARGET_Q,
                STEP2_LIFT_Q,
                STEP2_OUTWARD_TOP_Q,
                STEP2_RIGHT_TOP_Q,
                STEP2_OUTSIDE_HIGH_Q,
                STEP2_SIDE_CLEAR_Q,
                STEP2_SIDE_APPROACH_Q,
                STEP2_TARGET_Q,
            ],
            STEP2_PHASE_FRAMES,
        )
        play_joint_samples_with_fixed_a(
            sim, client, handles, step2_samples, a1_matrix
        )
        sim.setObjectParent(handles["r_base"], handles["space_station"], True)
        print_landing_report(sim, handles, "After step 2")
        step_frames(client, HOLD_FRAMES)

        final_a = np.array(sim.getObjectPosition(handles["l_base"], -1))
        final_b = np.array(sim.getObjectPosition(handles["r_base"], -1))
        print("\nWalking complete")
        print(f"A displacement: {np.linalg.norm(final_a - initial_a_pos):.3f} m")
        print(f"B displacement: {np.linalg.norm(final_b - initial_b_pos):.3f} m")
    finally:
        sim.stopSimulation()
        for _ in range(20):
            if sim.getSimulationState() == sim.simulation_stopped:
                break
            client.step()
        sim.setInt32Param(sim.intparam_idle_fps, default_idle_fps)
        print("Program ended")


if __name__ == "__main__":
    main()
