import builtins
import json
from pathlib import Path
import sys

import mujoco
import numpy as np
import pytest


@pytest.fixture
def replay_imports_only(monkeypatch):
    """Limit direct imports from playback code to its CPU runtime dependencies."""
    local = {"deploy", "motion_tools", "scripts"}
    allowed = sys.stdlib_module_names | local | {"numpy", "scipy", "mujoco", "onnxruntime"}
    original = builtins.__import__

    def guarded(name, globals=None, locals=None, fromlist=(), level=0):
        caller = (globals or {}).get("__name__", "").split(".")[0]
        if caller in local and not level:
            assert name.split(".")[0] in allowed, f"Unexpected replay dependency: {name}"
        return original(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", guarded)


@pytest.mark.parametrize("joint_count", [29, 53])
def test_paired_reference_geometry(joint_count, body_policy, replay_imports_only, tmp_path):
    from deploy.recording.overlay import GHOST_RGBA, ReferenceOverlay
    from deploy.sim_env.blink_player import BlinkPolicyPlayer

    bundle = (body_policy.parent if joint_count == 29 else
              Path(__file__).resolve().parents[1] / "pretrained/transfer_basket")
    player = BlinkPolicyPlayer(bundle / "policy.onnx", tmp_path / "replay")
    model = player.model
    overlay = ReferenceOverlay(model, player)
    opt = mujoco.MjvOption()
    opt.geomgroup[:] = [0, 1, 1, 0, 0, 0]
    scene = mujoco.MjvScene(model, maxgeom=model.ngeom * 2 + 100)
    roots = [player.root_id]
    if player.geometry:
        roots.append(player.geometry.basket)
    expected = set(np.flatnonzero(np.isin(model.body_rootid[model.geom_bodyid], roots)
                                  & opt.geomgroup[model.geom_group].astype(bool)))
    initial = player.data.qpos.copy()
    contract = json.loads((bundle / "bundle.json").read_text())["contract"]
    mimics = contract.get("mimic_joint_mapping", {})

    with np.load(bundle / "motion.npz", allow_pickle=False) as motion:
        pelvis = motion["body_names"].tolist().index("pelvis")
        source_names = motion["joint_names"].tolist()
        for frame in (0, len(player.ref.q) // 2):
            mujoco.mjv_updateScene(model, player.data, opt, None, mujoco.MjvCamera(),
                                   mujoco.mjtCatBit.mjCAT_ALL, scene)
            first = scene.ngeom
            overlay.append(frame, opt, scene)
            data = overlay.data
            if frame == 0:
                np.testing.assert_array_equal(data.qpos, initial)
            np.testing.assert_array_equal(player.data.qpos, initial)
            np.testing.assert_allclose(data.xpos[player.root_id], motion["body_pos_w"][frame, pelvis], atol=1e-6)
            np.testing.assert_allclose(data.xquat[player.root_id], motion["body_quat_w"][frame, pelvis], atol=1e-6)
            if player.geometry:
                i = int(motion["scene_primary_object_index"])
                np.testing.assert_allclose(data.xpos[roots[1]], motion["scene_object_pos"][i, frame], atol=1e-6)
                np.testing.assert_allclose(data.xquat[roots[1]], motion["scene_object_quat"][i, frame], atol=1e-6)
            hinges = np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_HINGE)
            assert len(hinges) == joint_count
            angles = motion["joint_pos"][frame]
            for j in hinges:
                joint = model.joint(j)
                source, gain, bias = mimics.get(joint.name, (joint.name, 1, 0))
                angle = np.clip(angles[source_names.index(source)] * gain + bias, *joint.range)
                np.testing.assert_allclose(data.qpos[joint.qposadr], angle, atol=1e-6)
            ghosts = scene.geoms[first:scene.ngeom]
            assert sorted(g.objid for g in ghosts) == sorted(expected)
            for g in ghosts:
                np.testing.assert_allclose(g.pos, data.geom_xpos[g.objid], atol=1e-6)
                np.testing.assert_allclose(g.mat, data.geom_xmat[g.objid].reshape(3, 3), atol=1e-6)
                np.testing.assert_allclose(g.rgba, GHOST_RGBA)
