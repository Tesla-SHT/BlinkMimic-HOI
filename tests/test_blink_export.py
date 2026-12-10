import json
import shutil

import numpy as np
import onnxruntime as ort
import pytest
import torch

from blinkmimic2.export_onnx import export_bundle
from blinkmimic2.networks import Policy, policy_kwargs
from blinkmimic2.robot import get_robot
from motion_tools.blink_reference import build_goal_table, load_lafan
from motion_tools.policy_bundle import load_bundle, read_manifest, sha256


def tiny_export(directory, motion):
    robot = get_robot("g1_29dof")
    actor = Policy(99, 730, 29, enc_hidden=(32,), dec_hidden=(32,),
                   **policy_kwargs({"pi_ref_skip": True}, robot))
    with torch.no_grad():
        actor.obs_norm.mean.uniform_(-1, 1)
        actor.goal_norm.var.uniform_(.3, 2)
        actor.dec[-1].bias.uniform_(.1, .2)
    return actor, motion, export_bundle(actor, robot, motion, directory)


def test_bundle_relocation_parity_and_asset_closure(tmp_path, body_clips):
    actor, motion, policy = tiny_export(tmp_path / "original", body_clips[0])
    moved = tmp_path / "moved"
    shutil.move(policy.parent, moved)
    path = moved / policy.name
    contract = load_bundle(path)
    names = contract["action_joint_names"]
    goal = build_goal_table(load_lafan(motion, names))[24:25]
    hist = torch.randn(1, 10, 99)
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    actual = session.run(None, {"hist":hist.numpy(), "goal":goal})[0]
    with torch.no_grad():
        np.testing.assert_allclose(actual, actor(hist, torch.from_numpy(goal).flatten(1)), rtol=2e-5, atol=2e-5)
    manifest = read_manifest(path)
    mesh = next(iter((moved / "meshes").glob("*.STL")))
    del manifest["files_sha256"][str(mesh.relative_to(moved))]
    (moved / "bundle.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="closure"):
        load_bundle(path)
    manifest["files_sha256"][str(mesh.relative_to(moved))] = sha256(mesh)
    (moved / "bundle.json").write_text(json.dumps(manifest))
    mesh.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="SHA-256"):
        load_bundle(path)


def test_verification_failure_never_publishes(tmp_path, monkeypatch, body_clips):
    import blinkmimic2.export_onnx as exporter
    monkeypatch.setattr(exporter, "write_actor", lambda *args: (_ for _ in ()).throw(ValueError("injected")))
    with pytest.raises(ValueError, match="injected"):
        tiny_export(tmp_path / "exported", body_clips[0])
    assert not list(tmp_path.iterdir())
