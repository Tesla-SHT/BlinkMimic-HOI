import json
import torch
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from blinkmimic2.kinematics import Kinematics
from blinkmimic2.g1_29dof.g1_29dof_constants import SPEC, robot_xml
from motion_tools.blink_model import MODEL_XML, build_model, build_joint_maps
from motion_tools.blink_reference import load_lafan


def test_all_body_fk(body_clips):
    model = build_model()
    data = mujoco.MjData(model)
    maximum = np.zeros(2)
    kin = Kinematics(SPEC, "cpu")
    train_maximum = np.zeros(2)
    frames = 0
    for clip in body_clips:
        r = load_lafan(clip, SPEC.joint_names)
        with np.load(clip) as raw:
            bodies = [model.body(n).id for n in raw["body_names"]]
            pos, quat = raw["body_pos_w"], raw["body_quat_w"]
            tracked = [raw["body_names"].tolist().index(n) for n in SPEC.tracked_bodies]
        state = [torch.as_tensor(x, dtype=torch.float32) for x in (r.p, r.R, r.v, r.w, r.q, r.dq)]
        bp, bR, _, _ = kin.forward(*state)
        train_rot = Rotation.from_matrix(bR.numpy().reshape(-1, 3, 3))
        data_rot = Rotation.from_quat(quat[:, tracked].reshape(-1, 4)[:, [1, 2, 3, 0]])
        train_maximum = np.maximum(train_maximum, [np.linalg.norm(bp.numpy()-pos[:, tracked], axis=-1).max(),
                                                   (train_rot.inv()*data_rot).magnitude().max()])
        ids = [model.joint(n).qposadr[0] for n in SPEC.joint_names]
        for t in range(len(r.q)):
            data.qpos[:7] = np.r_[r.p[t], r.quat[t]]
            data.qpos[ids] = r.q[t]
            mujoco.mj_kinematics(model, data)
            actual = Rotation.from_quat(data.xquat[bodies][:, [1,2,3,0]])
            expected = Rotation.from_quat(quat[t][:, [1,2,3,0]])
            maximum = np.maximum(maximum, [np.linalg.norm(data.xpos[bodies]-pos[t], axis=-1).max(),
                                           (actual.inv()*expected).magnitude().max()])
        frames += len(r.q)
    print("body FK", frames, maximum, "training FK", train_maximum)
    assert frames == 811 and max(maximum) < 1e-5 and max(train_maximum) < 1e-5


def test_nominal_drives_and_three_orders(body_policy):
    assert MODEL_XML.read_text() == robot_xml()
    model = build_model()
    data = mujoco.MjData(model)
    dex = json.loads(body_policy.with_name("bundle.json").read_text())["contract"]
    source = SPEC.joint_names[::-1]
    m = build_joint_maps(model, {"joint_names": source}, dex)
    signal = np.arange(29)
    np.testing.assert_array_equal(signal[m["source_to_actor"]],
                                  signal[m["source_to_reference"]][m["reference_to_actor"]])
    for i, n in enumerate(dex["action_joint_names"]):
        a = m["actuator"][i]
        assert model.actuator_trnid[a, 0] == model.joint(n).id
        for sign in (1, -1):
            data.ctrl[:] = 0
            data.ctrl[a] = .01 * sign
            mujoco.mj_forward(model, data)
            expected = np.zeros(model.nv)
            expected[m["qvel"][i]] = sign * .01 * model.actuator_gainprm[a, 0]
            np.testing.assert_allclose(data.qfrc_actuator, expected, atol=1e-10)
