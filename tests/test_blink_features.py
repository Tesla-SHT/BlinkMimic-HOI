import numpy as np
import pytest
import torch

from blinkmimic2.motion import CompactMotionLib
from blinkmimic2.robot import get_robot
from motion_tools.blink_reference import build_goal_table, load_lafan

NAMES = get_robot("g1_29dof").joint_names


def compare_compact(ref):
    class Fp32(CompactMotionLib):
        STORE_DTYPE = torch.float32
    lib = Fp32.from_clips(["test"], *([torch.from_numpy(x)] for x in (ref.p, ref.quat, ref.q)), None, "cpu")
    table = build_goal_table(ref)
    assert table.shape == (len(ref.q), 10, 73) and table.dtype == np.float32
    goal = lib.goal(torch.arange(len(ref.q)), 10).numpy().reshape(table.shape)
    np.testing.assert_allclose(table, goal, atol=2e-5, rtol=2e-5)
    return table


def test_all_frames(body_clips):
    for clip in body_clips:
        compare_compact(load_lafan(clip, NAMES))


def test_two_frames(tmp_path):
    path = tmp_path / "test.npz"
    angle = np.array([.4, .6])
    quat = np.c_[np.cos(angle), np.zeros((2, 2)), np.sin(angle)]
    q = np.arange(58).reshape(2, 29) / 30
    data = dict(body_names=["other", "pelvis"], joint_names=NAMES[::-1], fps=50,
                quaternion_order="wxyz", joint_pos=q[:, ::-1],
                body_pos_w=np.array([[[5,5,5],[0,0,0]],[[8,8,8],[1,0,0]]]),
                body_quat_w=np.repeat(quat[:, None], 2, axis=1))
    np.savez(path, **data)
    r = load_lafan(path, NAMES)
    table = compare_compact(r)
    np.testing.assert_allclose(r.q, q)
    np.testing.assert_allclose(r.w[:, 2], 20, atol=1e-5)
    np.testing.assert_array_equal(table[:, 0], table[:, -1])
    data["body_quat_w"][1] *= -1
    np.savez(path, **data)
    np.testing.assert_array_equal(build_goal_table(load_lafan(path, NAMES)), table)
    for key, value in (("fps", 30), ("quaternion_order", "xyzw"), ("joint_names", ["bad"]*29),
                       ("joint_pos", q[:1]), ("joint_pos", q * np.nan)):
        np.savez(path, **{**data, key: value})
        with pytest.raises(ValueError):
            load_lafan(path, NAMES)


def test_so3_log_half_turn():
    from motion_tools.blink_reference import rotation_matrices, so3_log
    axis = np.array([1., 2., -3.])
    axis /= np.linalg.norm(axis)
    angles = np.array([0., 1e-10, np.pi-1e-10, np.pi])
    half = angles[:, None] * .5
    quat = np.column_stack((np.cos(half), np.sin(half)*axis))
    vector = so3_log(rotation_matrices(quat))
    np.testing.assert_allclose(vector[:3], angles[:3, None]*axis, atol=2e-6)
    np.testing.assert_allclose(np.abs(vector[3] @ axis), np.pi, atol=1e-10)
