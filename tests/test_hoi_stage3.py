"""Full released-clip FK, Physical control and portable actor integration checks."""
from dataclasses import replace

import mujoco
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
import torch

from blinkmimic2.g1_inspire_hoi.g1_inspire_hoi_constants import SPEC
from blinkmimic2.dr import XiLayout
from blinkmimic2.export_onnx import export_bundle
from blinkmimic2.kinematics import Kinematics
from blinkmimic2.mdp import MDP
from blinkmimic2.motion import TrackingMotionLib
from blinkmimic2.networks import Policy, WorldModel, policy_kwargs
from deploy.sim_env.blink_player import BlinkPolicyPlayer
from motion_tools.blink_model import named_drives, HOI_DATA, drive_contract
from motion_tools.blink_reference import load_hoi, build_goal_table
from motion_tools.hoi_control import HoiControl, PayloadDrive


@pytest.mark.parametrize("name,frames", [("transfer_basket",950)])
def test_all_54_bodies(name, frames):
    path = HOI_DATA / name / "motion.npz"
    ref = load_hoi(path)
    assert len(ref.p) == frames and build_goal_table(ref).shape == (frames,10,85)
    nobjects = len(ref.scene["names"])
    assert ref.contacts["contact_truth_left"].shape == (frames,nobjects,5)
    assert ref.padding["core_mask"].sum() == frames - 400
    kin = Kinematics(SPEC,"cpu")
    ctr = HoiControl(SPEC.physical, SPEC.sim_joint_names)
    joints = ctr.expand(ref.q)
    state = [torch.as_tensor(x, dtype=torch.float32) for x in (ref.p,ref.R,ref.v,ref.w,joints,
                                                                ref.dq[:,ctr.source]*ctr.factor)]
    bp,bR,_,_ = kin.forward(*state, all_bodies=True)
    tids = [kin.body_names.index(n) for n in ref.body_names]
    model = mujoco.MjModel.from_xml_path(SPEC.mjcf_path)
    data = mujoco.MjData(model)
    root = model.jnt_qposadr[model.body("pelvis").jntadr.item()]
    cols = named_drives(model,SPEC.sim_joint_names)["qpos"]
    bids = [model.body(n).id for n in ref.body_names]
    cp, cR = [], []
    for p,quat,q in zip(ref.p,ref.quat,joints,strict=True):
        data.qpos[root:root+7] = np.r_[p,quat]
        data.qpos[cols] = q
        mujoco.mj_kinematics(model,data)
        cp.append(data.xpos[bids])
        cR.append(data.xmat[bids].reshape(-1,3,3))

    def errors(p,R,reference_p,reference_R):
        pos = np.linalg.norm(p-reference_p,axis=-1).max()
        rot = Rotation.from_matrix(np.reshape(R,(-1,3,3)))
        original = Rotation.from_matrix(np.reshape(reference_R,(-1,3,3)))
        return pos,(rot.inv()*original).magnitude().max()

    tp,tR = bp[:,tids].numpy(), bR[:,tids].numpy()
    cpu = errors(np.array(cp),cR,ref.body_p,ref.body_R)
    training = errors(tp,tR,ref.body_p,ref.body_R)
    parity = errors(tp,tR,np.array(cp),cR)
    print(name,"CPU vs motion",cpu,"Torch vs motion",training,"CPU vs Torch",parity)
    assert max(*cpu,*training,*parity) < 1e-5


@pytest.mark.parametrize("name", ["transfer_basket"])
def test_control(name):
    c = drive_contract(HOI_DATA/name)
    sim = list(SPEC.sim_joint_names)
    ctr = HoiControl(c,sim)
    tensor = HoiControl(c,sim,"cpu")
    rng = np.random.default_rng(781)
    model = mujoco.MjModel.from_xml_path(SPEC.mjcf_path)
    data = mujoco.MjData(model)
    maps = named_drives(model,sim)
    q0 = ctr.expand(ctr.offset)
    data.qpos[maps["qpos"]] = q0
    torque = model.actuator_gainprm[maps["actuator"],0]
    error = 0.
    for i,n in enumerate(c["action_joint_names"]):
        for sign in [-1,1]:
            raw = np.zeros(41)
            raw[i] = sign*.001
            q,applied = ctr.shape(raw, np.zeros(41))
            np.testing.assert_allclose(applied, raw, atol=1e-8)
            target = ctr.expand(q)
            expected = np.zeros(53)
            delta = raw[i]*ctr.scale[i]
            expected[sim.index(n)] = delta
            for child,(parent,gain,_) in c["mimic_joint_mapping"].items():
                if parent == n:
                    expected[sim.index(child)] = gain*delta
            error = max(error, np.max(np.abs(target-q0-expected)))
            data.ctrl[maps["actuator"]] = target
            mujoco.mj_forward(model,data)
            np.testing.assert_allclose(data.qfrc_actuator[maps["qvel"]],torque*expected,atol=1e-7)
    assert error < 1e-6
    print(name,"82 signed pulses max rad",error)
    last = rng.normal(0,.1,41)
    raw = rng.normal(0,50,41)
    q,applied = ctr.shape(raw,last)
    expected = ctr.offset + ctr.scale*raw
    for n,vmax in c["action_config"]["joint_target_velocity_limits"].items():
        i = c["action_joint_names"].index(n)
        previous = ctr.offset[i]+ctr.scale[i]*last[i]
        limits = c["soft_joint_pos_limits"][c["simulation_joint_names"].index(n)]
        expected[i] = previous + np.clip(np.clip(expected[i],*limits)-previous,-vmax*.02,vmax*.02)
    np.testing.assert_allclose(q,expected)
    for sign in [-1,1]:
        previous = np.zeros(41)
        for _ in range(50):
            q,previous = ctr.shape(np.full(41, 100.*sign),previous)
        for n in c["action_config"]["joint_target_velocity_limits"]:
            low, high = c["soft_joint_pos_limits"][c["simulation_joint_names"].index(n)]
            assert q[c["action_joint_names"].index(n)] == pytest.approx(low if sign < 0 else high)
    q,applied = ctr.shape(raw,last)
    t,ta = tensor.shape(torch.Tensor(raw),torch.Tensor(last))
    np.testing.assert_allclose(t,q,atol=1e-5)
    np.testing.assert_allclose(ta,applied,atol=1e-5)
    drive = PayloadDrive(model,c)
    jac = np.zeros((3,model.nv))
    expected = np.zeros(model.nv)
    data.qpos[maps["qpos"]] += rng.uniform(-.1,.1,len(sim))
    mujoco.mj_forward(model,data)
    for side in ("L_","R_"):
        assert model.body_mass[model.body(side+"hand_base_link").id] == pytest.approx(.38756)
        for b in range(model.nbody):
            if model.body(b).name.startswith(side):
                mujoco.mj_jacBodyCom(model,data,jac,None,b)
                expected += jac.T @ (model.body_mass[b]*-model.opt.gravity)
    drive.apply(model.actuator_biasprm,model.actuator_forcerange,data.xipos,data.xanchor,data.xaxis,data.qvel)
    gc = c["action_config"]["gravity_compensation_joint_names"]
    assert len(gc) == 17
    out = np.array([expected[model.joint(n).dofadr.item()] if n in gc else 0 for n in sim])
    np.testing.assert_allclose(model.actuator_biasprm[maps["actuator"],0],out,atol=1e-10)
    for sign in (-1, 1):
        data.qvel[drive.vids] = sign * (drive.speed + .01)
        drive.apply(model.actuator_biasprm, model.actuator_forcerange, data.xipos,
                    data.xanchor, data.xaxis, data.qvel)
        limits = model.actuator_forcerange[drive.aids]
        np.testing.assert_allclose(limits[:, 0], -drive.effort if sign > 0 else 0)
        np.testing.assert_allclose(limits[:, 1], drive.effort if sign < 0 else 0)


def setup_mdp(path,device):
    robot = replace(SPEC, physical=drive_contract(path.parent))
    kin = Kinematics(robot,device)
    motion = TrackingMotionLib.load_paths([path],robot,kin,device)
    layout = XiLayout(robot,device)
    return robot,motion,MDP(kin,motion,torch.tensor(robot.default_joint_pos_list(),device=device),layout.dim)


@pytest.mark.parametrize("name", ["transfer_basket"])
def test_export_and_history(tmp_path,name):
    path = HOI_DATA/name/"motion.npz"
    robot,lib,mdp = setup_mdp(path,"cpu")
    actor = Policy(126,850,41,enc_hidden=(32,),dec_hidden=(32,),**policy_kwargs({"pi_ref_skip":True},robot))
    policy = export_bundle(actor,robot,path,tmp_path/"bundle")
    player = BlinkPolicyPlayer(policy,tmp_path/"replay")
    with np.load(policy.parent/"motion.npz") as bundle:
        np.testing.assert_allclose(bundle["body_lin_vel_w"], player.ref.body_v)
        assert all(np.isfinite(bundle[k]).all() for k in bundle if bundle[k].dtype.kind == "f")
    for t in range(12):
        q,dq,R,w,_,_ = player.state()
        sim = named_drives(player.model,robot.sim_joint_names)
        d = player.data
        S = tuple(torch.tensor(np.asarray(x)[None],dtype=torch.float32) for x in (
            d.xpos[player.root_id],R,d.qvel[player.root_v:player.root_v+3],w,d.qpos[sim["qpos"]],d.qvel[sim["qvel"]]))
        prev = torch.tensor(player.raw.copy(),dtype=torch.float32)[None]
        obs = mdp.obs(S,prev,torch.zeros(1,mdp.xi_dim),torch.tensor([t]))
        player.step()
        np.testing.assert_allclose(player.actor.history[-1],obs[0].numpy(),atol=2e-5)
        raw = actor(torch.tensor(player.actor.history[None]),lib.goal(torch.tensor([t]),10))
        np.testing.assert_allclose(player.raw,mdp.applied_action(raw,prev)[0].detach().numpy(),rtol=2e-5,atol=2e-5)


def test_mjlab_and_portable_model():
    from blinkmimic2.env import make_scene_cfg, make_sim
    from mjlab.scene import Scene
    cpu = mujoco.MjModel.from_xml_path(SPEC.mjcf_path)
    train = Scene(make_scene_cfg(SPEC,1),device="cpu").compile()
    make_sim(SPEC).mujoco.apply(train)
    assert cpu.nq == train.nq == 60
    for n in SPEC.sim_joint_names:
        for field in ("gainprm","biasprm","forcerange"):
            np.testing.assert_array_equal(getattr(cpu.actuator(n),field),getattr(train.actuator("robot/"+n),field))
        np.testing.assert_array_equal(cpu.joint(n).range,train.joint("robot/"+n).range)
        assert cpu.dof_armature[cpu.joint(n).dofadr] == train.dof_armature[train.joint("robot/"+n).dofadr]
    for field in ("solver","iterations","ls_iterations","ccd_iterations","tolerance","timestep","integrator","cone"):
        assert getattr(train.opt,field) == getattr(cpu.opt,field)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA MuJoCo Warp")
def test_gpu_applied_feedback():
    from blinkmimic2.env import TrackingSim, make_sim
    path = HOI_DATA/"transfer_basket/motion.npz"
    robot,lib,mdp = setup_mdp(path,"cuda")
    env = TrackingSim(make_sim(robot),2,robot,lib,mdp,"cuda",eval_mode=True)
    prev = env.a_prev.clone()
    raw = torch.full_like(prev, 10.)
    transition = env.step_core(raw)
    q,applied = mdp.control.shape(raw,prev)
    torch.testing.assert_close(transition["a"],applied)
    torch.testing.assert_close(env.a_prev,applied)
    torch.testing.assert_close(env.robot.data.joint_pos_target,mdp.control.expand(q))
    drives = named_drives(env.sim.mj_model, robot.sim_joint_names, "robot/")
    ctrl = env.sim.data.ctrl[:].cpu().numpy()[:,drives["actuator"]]
    np.testing.assert_allclose(ctrl,mdp.control.expand(q).cpu().numpy(),atol=1e-6)
    assert transition["s"].shape == (2,119)
    assert WorldModel(53,mdp.xi_dim,action_dim=41,hidden=(8,)).out_dim == 118
