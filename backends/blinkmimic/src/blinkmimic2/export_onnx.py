"""Publish a self-contained, CPU-verified schema 3 Blink actor."""
from copy import deepcopy
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn

from blinkmimic2 import networks
from motion_tools.blink_reference import build_goal_table, load_hoi, load_lafan
from motion_tools.policy_bundle import load_bundle, same_motion_hash, sha256, validate_blink_io


class ExportActor(nn.Module):
    def __init__(self, actor):
        super().__init__()
        self.actor = actor
        self.skip_end = 15 + actor.ref_q0.numel()

    def forward(self, hist, goal):
        a = self.actor
        latent = torch.tanh(a.enc(a.goal_norm(goal.flatten(1))))
        observation = a.obs_norm(hist).flatten(1)
        correction = a.dec(torch.cat((latent, observation), -1))
        return correction + (goal[:, 0, 15:self.skip_end] - a.ref_q0) / a.ref_alpha


def write_actor(actor, path, hist, goal):
    torch.onnx.export(ExportActor(actor).eval(), (hist, goal), str(path), input_names=["hist", "goal"],
                      output_names=["actions"], opset_version=11, dynamo=False)
    proto = onnx.load(path)
    onnx.checker.check_model(proto)
    if [(op.domain, op.version) for op in proto.opset_import] != [("", 11)]:
        raise ValueError("Expected a standard opset 11 ONNX")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
    validate_blink_io(session, len(actor.ref_q0), objects=hist.shape[-1] == 153)
    return session


@torch.no_grad()
def export_bundle(actor, robot, motion_path, destination, goal_table=None):
    ref = (load_hoi(motion_path, robot.action_joint_names, robot.physical["command_velocity_joint_names"])
           if robot.physical else load_lafan(motion_path, robot.joint_names))
    objects = actor.obs_norm.mean.numel() == 153
    expected = build_goal_table(ref, objects)
    if goal_table is None:
        goal_table = expected
    np.testing.assert_array_equal(goal_table, expected)
    if actor.ref_off != 15 or actor.hist != 10:
        raise ValueError("Incompatible Blink residual or history")
    a = deepcopy(actor).cpu().float().eval()
    q0, alpha = robot.default_joint_pos_list(), robot.action_scale_list()
    np.testing.assert_array_equal(a.ref_q0.numpy(), np.float32(q0))
    np.testing.assert_array_equal(a.ref_alpha.numpy(), np.float32(alpha))
    if not all(torch.isfinite(v).all() for v in a.state_dict().values()):
        raise ValueError("Nonfinite actor parameters")
    contract = dict(profile=robot.name, action_joint_names=list(robot.joint_names),
                    reference_joint_names=list(ref.names), q0=q0, alpha=alpha,
                    control_dt=.02, physics_dt=.005, motion_frames=len(ref.p),
                    source_motion_sha256=sha256(motion_path))
    if robot.physical:
        fields = ("simulation_joint_names", "reference_joint_names", "action_config", "mimic_joint_mapping",
                  "command_velocity_joint_names", "joint_pos_limits", "soft_joint_pos_limits", "joint_velocity_limits", "joint_effort_limits")
        contract.update({key: robot.physical[key] for key in fields}, scene_mode="object" if objects else "no_object",
                        velocity_obs_names=list(robot.velocity_obs_names), tracked_body_names=list(robot.tracked_bodies),
                        action_offset=q0, action_scale=alpha)
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(destination)
    with TemporaryDirectory(dir=destination.parent) as temp:
        directory = Path(temp) / "bundle"
        directory.mkdir()
        path = directory / "policy.onnx"
        generator = torch.Generator().manual_seed(9132)
        hist = torch.randn(1, 10, a.obs_norm.mean.numel(), generator=generator)
        goal = torch.from_numpy(goal_table[:1])
        session = write_actor(a, path, hist, goal)
        amp = networks.AMP_DTYPE
        try:
            networks.AMP_DTYPE = None
            for t in {0, len(ref.q)//2, len(ref.q)-1}:
                g = torch.from_numpy(goal_table[t:t+1])
                result = session.run(None, {"hist": hist.numpy(), "goal": g.numpy()})[0]
                if not np.isfinite(result).all():
                    raise ValueError("Nonfinite ONNX action")
                np.testing.assert_allclose(result, a(hist, g.flatten(1)).numpy(), atol=2e-5, rtol=2e-5)
        finally:
            networks.AMP_DTYPE = amp

        # Exercise the same exported graph construction on a decoder with zero output.
        a.dec[-1].weight.zero_()
        a.dec[-1].bias.zero_()
        zero = write_actor(a, Path(temp) / "zero.onnx", hist, goal)
        observed = zero.run(None, {"hist": hist.numpy(), "goal": goal.numpy()})[0]
        np.testing.assert_allclose(observed, (goal.numpy()[:, 0, 15:15+len(a.ref_q0)] - a.ref_q0.numpy()) / a.ref_alpha.numpy(),
                                   atol=2e-5, rtol=2e-5)
        with np.load(motion_path, allow_pickle=False) as src:
            arrays = ref.export_arrays(src) if robot.physical else dict(src)
        arrays.update(blink_goal=goal_table, quaternion_order=np.array("wxyz"))
        np.savez_compressed(directory / "motion.npz", **arrays)
        if objects:
            from motion_tools.blink_model import build_hoi_xml
            xml = build_hoi_xml(Path(motion_path).parent, Path(temp)/"source", objects=True, contract=robot.physical)
        else:
            xml = Path(robot.mjcf_path)
        model_name = "scene.xml" if objects else "robot.xml"
        shutil.copyfile(xml, directory / model_name)
        (directory / "meshes").mkdir()
        for mesh in ET.parse(xml).findall("./asset/mesh"):
            relative = Path("meshes") / mesh.attrib["file"]
            shutil.copyfile(xml.parent / relative, directory / relative)
        hashes = {p.relative_to(directory).as_posix(): sha256(p) for p in sorted(directory.rglob("*")) if p.is_file()}
        manifest = dict(schema_version=3, contract=contract, files_sha256=hashes)
        (directory / "bundle.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
        load_bundle(path)
        mujoco.MjModel.from_xml_path(str(directory / model_name))
        directory.rename(destination)
    return destination / "policy.onnx"


def main():
    import argparse
    from blinkmimic2.robot import get_robot

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--motion", type=Path, help="Local copy of the release motion for a relocated HOI checkpoint")
    args = parser.parse_args()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    cfg = checkpoint["args"]
    robot = get_robot(cfg["robot"], args.motion or cfg.get("hoi_motion"))
    if robot.physical:
        motion = args.motion or Path(cfg["hoi_motion"])
        if cfg.get("source_motion_sha256") and not same_motion_hash(sha256(motion), cfg["source_motion_sha256"]):
            raise ValueError("Local motion differs from the training motion")
        if args.motion and motion.parent.name != Path(cfg["hoi_motion"]).parent.name:
            raise ValueError("Local HOI task differs from the checkpoint")
    else:
        original, = cfg["lafan_motion"]
        motion = args.motion or original
        if cfg.get("source_motion_sha256") and not same_motion_hash(sha256(motion), cfg["source_motion_sha256"]):
            raise ValueError("Local motion differs from the training motion")
    sd = checkpoint["pi"]
    actor = networks.Policy(sd["obs_norm.mean"].numel(), sd["goal_norm.mean"].numel(), len(robot.action_joint_names),
                            hist=cfg["hist"], enc_hidden=tuple(map(int,cfg["enc_hidden"].split(","))),
                            dec_hidden=tuple(map(int,cfg["dec_hidden"].split(","))),
                            **networks.policy_kwargs(cfg,robot))
    actor.load_state_dict(sd)
    print(export_bundle(actor, robot, motion, args.destination))


if __name__ == "__main__":
    main()
