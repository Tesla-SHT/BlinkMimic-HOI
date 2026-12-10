"""Free-basket state, real contacts, actor parity and physical playback."""
from dataclasses import replace
import os
import subprocess
import sys

import mujoco
import numpy as np
import pytest
import torch

from blinkmimic2.g1_inspire_hoi.g1_inspire_hoi_constants import SPEC
from blinkmimic2.dr import XiLayout
from blinkmimic2.env import TrackingSim, make_sim
from blinkmimic2.export_onnx import export_bundle
from blinkmimic2.kinematics import Kinematics
from blinkmimic2.mdp import BasketMDP, flatten_state, unflatten_state
from blinkmimic2.motion import TrackingMotionLib
from blinkmimic2.networks import Policy, WorldModel, policy_kwargs, warm_start_actor
from deploy.sim_env.blink_player import BlinkPolicyPlayer
from motion_tools.blink_model import BasketGeometry, HOI_DATA, build_hoi_xml, drive_contract


def setup_scene(name, directory, device):
    path = HOI_DATA/name/"motion.npz"
    robot = replace(SPEC, physical=drive_contract(path.parent), solver=(10,20,1e-8,35))
    kin = Kinematics(robot,device)
    motion = TrackingMotionLib.load_paths([path],robot,kin,device,objects=True)
    motion.scene_xml = build_hoi_xml(path.parent,directory,objects=True)
    geometry = BasketGeometry(mujoco.MjModel.from_xml_path(str(motion.scene_xml)), robot.tracked_bodies)
    mdp = BasketMDP(kin,motion,torch.tensor(robot.default_joint_pos_list(),device=device),
                    XiLayout(robot,device).dim,geometry=geometry)
    return path, robot, motion, mdp


@pytest.mark.parametrize("name",["transfer_basket"])
def test_object_state_and_actor(tmp_path,name,monkeypatch):
    path, robot, motion, mdp = setup_scene(name,tmp_path/"model","cpu")
    args = dict(enc_hidden=(32,), dec_hidden=(32,), **policy_kwargs({"pi_ref_skip":True},robot))
    stage3, actor = Policy(126,850,41,**args), Policy(153,940,41,**args)
    history, goal = torch.randn(2,10,153), torch.randn(2,10,94)
    warm_start_actor(actor,stage3.state_dict())
    torch.testing.assert_close(actor(history,goal.flatten(1)),stage3(history[...,:126],goal[...,:85].flatten(1)))
    policy = export_bundle(actor,robot,path,tmp_path/"bundle",motion.goal_table.numpy())
    player = BlinkPolicyPlayer(policy,tmp_path/"replay")
    m,d,g = player.model, player.data, player.geometry
    qs = [m.joint(n).qposadr.item() for n in robot.sim_joint_names]
    vs = [m.joint(n).dofadr.item() for n in robot.sim_joint_names]
    initial = d.qpos.copy()
    wm = WorldModel(53,mdp.xi_dim,action_dim=41,hidden=(32,),structured=True,basket_mdp=mdp)
    for t in range(12):
        op, oR = d.xpos[g.basket], d.xmat[g.basket].reshape(3,3)
        _,_,R,w,*_ = player.state()
        S = tuple(torch.tensor(x.copy(),dtype=torch.float32)[None] for x in
                  (d.xpos[player.root_id],R,d.qvel[player.root_v:player.root_v+3],w,d.qpos[qs],d.qvel[vs],op,oR,
                   d.qvel[g.vadr:g.vadr+3],oR @ d.qvel[g.vadr+3:g.vadr+6]))
        packed = flatten_state(S)
        assert packed.shape == (1,132) and wm.out_dim == 130
        for actual, expected in zip(unflatten_state(packed),S,strict=True):
            torch.testing.assert_close(actual,expected)
        state = (*S,torch.zeros(1,17))
        if t == 8:
            relative = mdp.privileged(state)[0,:12*16].reshape(12,16).numpy()
            for i,name in enumerate(g.points):
                b = m.body(name).id
                dp = d.xpos[b]-op
                jp,jr = np.zeros((3,m.nv)),np.zeros((3,m.nv))
                mujoco.mj_jac(m,d,jp,jr,d.xpos[b],b)
                ov,ow = S[8].numpy()[0],S[9].numpy()[0]
                expected = np.r_[oR.T @ dp,(oR.T @ d.xmat[b].reshape(3,3))[:,:2].ravel(),
                                 oR.T @ (jp @ d.qvel-ov-np.cross(ow,dp)),oR.T @ (jr @ d.qvel-ow),0.]
                np.testing.assert_allclose(relative[i],expected,atol=2e-5)
        xi = torch.zeros(1,mdp.xi_dim)
        a = torch.tensor(player.raw.copy(),dtype=torch.float32)[None]
        obs = mdp.obs(state,a,xi,torch.tensor([t]))
        if t:
            target = wm.targets(previous,state)
            predicted = wm.integrate(previous,target)
            for actual,expected in zip(predicted,S,strict=True):
                torch.testing.assert_close(actual,expected)
        previous = state
        player.step()
        np.testing.assert_allclose(obs[0],player.actor.history[-1],atol=2e-5)
        output = actor(torch.tensor(player.actor.history[None]),motion.goal(torch.tensor([t]),10))
        np.testing.assert_allclose(output.detach()[0],player.states["actions"][-1],atol=2e-5,rtol=2e-5)
    assert not np.array_equal(initial[g.qadr:g.qadr+7], d.qpos[g.qadr:g.qadr+7])
    report = player.report()
    assert report["control_steps"] == 12
    assert report["trajectory_impulse_channels"] == [*g.points,"left_hand","right_hand","ground","table","cart"]
    np.testing.assert_array_equal(np.asarray(player.states["contact_impulse_Ns"])[:,12:],
                                  [row["normal_impulse_Ns"] for row in player.records])
    def fail_step(*args):
        raise mujoco.FatalError("injected solver failure")
    monkeypatch.setattr(mujoco,"mj_step",fail_step)
    with pytest.raises(mujoco.FatalError,match="solver failure"):
        player.step()
    assert player.report()["physics_failure"]["frame"] == 12
    assert player.report()["control_steps"] == 12 and not player.report()["physical_task_completed"]


@pytest.mark.skipif(not torch.cuda.is_available(),reason="requires CUDA Warp")
@pytest.mark.parametrize("name,frame",[("transfer_basket",539)])
def test_two_free_joint_resets(tmp_path,name,frame):
    _, robot, motion, mdp = setup_scene(name,tmp_path,"cuda")
    env = TrackingSim(make_sim(robot),2,robot,motion,mdp,"cuda",randomize=False,reset_noise=False)
    frames = torch.tensor([frame,frame+1],device="cuda")
    env.reset(torch.arange(2,device="cuda"),frames)
    def verify(i):
        S = env.state()
        expected = (*motion.ref_state(frames),*(x[frames] for x in motion.basket))
        for k in (0,1,2,3,6,7,8,9):
            torch.testing.assert_close(S[k][i],expected[k][i],atol=2e-5,rtol=2e-5)
        torch.testing.assert_close(env.a_prev[i],mdp.initial_action(S[4])[i])
        assert not S[-1][i].any()
    verify(0)
    verify(1)
    transition = env.step_core(env.a_prev)
    assert transition["impulse"][:,12:14].sum() > 0
    assert not env.overflow.any()
    before = [x.clone() for x in env.state()]
    frames[0] += 3
    env.reset_masked(torch.tensor([True,False],device="cuda"),frames)
    verify(0)
    for prior,after in zip(before,env.state(),strict=True):
        torch.testing.assert_close(prior[1],after[1],atol=0,rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(),reason="requires CUDA Warp")
def test_gpu_training_and_cpu_replay(tmp_path):
    run = tmp_path/"smoke"
    cmd = [sys.executable,"scripts/blink_hoi.py","train","transfer_basket","--backend","blinkmimic","--",
           "--scene_mode","object","--iterations","2","--num_envs","32","--wm_batch","32","--pi_batch","32",
           "--log_dir",str(run)]
    subprocess.run(cmd,check=True)
    completed = subprocess.run([os.getenv("REPLAY_PYTHON",sys.executable),"scripts/blink_hoi.py","replay","transfer_basket",
                    "--policy",str(run/"exported/policy.onnx"),"--output",str(run/"replay")])
    assert completed.returncode in (0, 1)
    with np.load(run/"replay/trajectory.npz") as tr:
        assert tr["qpos"].shape == (950,67)
