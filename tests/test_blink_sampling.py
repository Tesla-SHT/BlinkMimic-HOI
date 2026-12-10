import pytest
import torch
from blinkmimic2.sampling import gumbel_top, horizon_indices


@pytest.mark.parametrize("n", [1, 2, 6])
def test_priority_fallback_and_horizon(n):
    weights = torch.arange(1, n+1).float()
    ids, mask = gumbel_top(weights, 64)
    assert len(ids) == len(mask) == 64 and mask.sum() == n
    assert ids[mask].unique().numel() == n
    assert not gumbel_top(weights*0, 64)[1].any()
    length, H = 20, 8
    clip_id = torch.arange(n).repeat_interleave(length)
    end = torch.arange(1, n+1)*length-1
    candidates = torch.cat((end-H, end-1))
    idx = horizon_indices(candidates, clip_id, end, H, 64)
    assert (candidates[idx]+H <= end[clip_id[candidates[idx]]]).all()
    assert (horizon_indices(end, clip_id, end, H, 64) == n).all()


@pytest.mark.parametrize("count", [1, 2])
def test_named_library_never_crosses_clip(count, body_clips):
    from blinkmimic2.motion import TrackingMotionLib
    from blinkmimic2.kinematics import Kinematics
    from blinkmimic2.robot import get_robot

    robot = get_robot("g1_29dof")
    lib = TrackingMotionLib.load_paths(body_clips[:count], robot, Kinematics(robot, "cpu"), "cpu")
    for end in lib.clip_end:
        table = lib.goal(end[None], 10).reshape(10, 73)
        torch.testing.assert_close(table[:, 15:44], lib.q[end].expand(10, 29))
        torch.testing.assert_close(table[:, 44:], (.1 * lib.qd[end]).expand(10, 29))
    feet = [robot.tracked_bodies.index(name) for name in robot.feet]
    lib.set_ref_contact(feet)
    assert lib.ref_contact.shape == (lib.num_frames, 2)
