import mujoco
import numpy as np
import torch

from blinkmimic2.mdp import MDP
from blinkmimic2.motion import TrackingMotionLib
from blinkmimic2.kinematics import Kinematics
from blinkmimic2.robot import get_robot
from deploy.sim_env.blink_player import BlinkPolicyPlayer


def test_closed_loop_matches_blink_observation(tmp_path, body_policy, body_clips):
    player = BlinkPolicyPlayer(body_policy, tmp_path / "output")
    robot = get_robot("g1_29dof")
    kin = Kinematics(robot, "cpu")
    lib = TrackingMotionLib.load_paths(body_clips[:1], robot, kin, "cpu")
    mdp = MDP(kin, lib, torch.tensor(robot.default_joint_pos_list()), 30, robot.sensing)
    prev = np.zeros(29, dtype=np.float32)
    history = []
    for t in range(12):
        q, dq, R, w = player.state()
        state = tuple(torch.tensor(x[None], dtype=torch.float32) for x in (
            player.data.qpos[:3], R, player.data.qvel[:3], w, q, dq))
        expected = mdp.obs(state, torch.tensor(prev[None]), torch.zeros(1,30), torch.tensor([t]))[0]
        history.append(expected.numpy())
        samples = ([history[0]] * 9 + history)[-10:]
        if not t:
            np.testing.assert_allclose(player.data.qpos[7:], np.clip(player.ref.q[0], *player.maps["limits"].T))
            np.testing.assert_allclose(player.data.qvel[6:], player.ref.dq[0])
        player.step()
        np.testing.assert_allclose(player.actor.history, samples, atol=2e-5, rtol=2e-5)
        np.testing.assert_allclose(player.data.ctrl[player.maps["actuator"]],
                                   player.actor.q0 + player.actor.alpha * player.raw)
        prev = player.raw.copy()
    player.reset()
    assert np.all(player.actor.history[...,64:93] == 0)
    assert np.all(player.actor.history == player.actor.history[0])
    assert player.data.time == 0
    while not player.finished:
        player.step()
    player.save()
    assert player.report()["control_steps"] == len(lib.root_p)
    with np.load(player.output / "trajectory.npz") as data:
        assert data["actions"].shape == (len(lib.root_p),29)
        assert np.isfinite(data["qpos"]).all()


def test_mjlab_and_cpu_use_identical_nominal_robot():
    from blinkmimic2.env import make_scene_cfg, make_sim
    from mjlab.scene import Scene
    from motion_tools.blink_model import build_model
    robot = get_robot("g1_29dof")
    train = Scene(make_scene_cfg(robot, 1), device="cpu").compile()
    make_sim(robot).mujoco.apply(train)
    cpu = build_model()
    # Resolve by name because mjlab namespaces and attaches the robot to a scene.
    for name in robot.joint_names:
        a, b = train.actuator("robot/"+name), cpu.actuator(name)
        for field in ("gainprm", "biasprm", "forcerange", "ctrllimited"):
            np.testing.assert_array_equal(getattr(a, field), getattr(b, field))
        ja, jb = train.joint("robot/"+name), cpu.joint(name)
        np.testing.assert_array_equal(ja.range, jb.range)
        for field in ("dof_armature", "dof_damping", "dof_frictionloss"):
            np.testing.assert_array_equal(getattr(train, field)[ja.dofadr], getattr(cpu, field)[jb.dofadr])
    for field in ("solver", "iterations", "ls_iterations", "ccd_iterations", "tolerance", "timestep", "integrator", "cone"):
        assert getattr(train.opt, field) == getattr(cpu.opt, field)
    for i in range(cpu.ngeom):
        name = cpu.geom(i).name
        counterpart = train.geom("terrain" if name == "floor" else "robot/"+name)
        for field in ("contype", "conaffinity", "friction", "condim", "solref", "solimp"):
            np.testing.assert_allclose(getattr(counterpart, field), getattr(cpu.geom(i), field))
