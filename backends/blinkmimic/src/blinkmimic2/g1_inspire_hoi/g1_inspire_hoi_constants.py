"""Build the robot from the same packaged Physical contract used for CPU replay."""
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco
import numpy as np
from mjlab.actuator import XmlActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

from blinkmimic2.g1_29dof.g1_29dof_constants import SPEC as G1
from motion_tools.blink_model import HOI_PROFILE, HOI_DATA, build_hoi_xml, drive_contract


@lru_cache
def robot_spec(directory):
    assets = TemporaryDirectory(prefix="blink-inspire-")
    contract = drive_contract(directory)
    xml = build_hoi_xml(directory, assets.name, contract=contract)
    model = mujoco.MjModel.from_xml_path(str(xml))
    sim_names = tuple(model.joint(i).name for i in range(model.njnt)
                      if model.jnt_type[i] == mujoco.mjtJoint.mjJNT_HINGE)
    action_names = tuple(contract["action_joint_names"])
    offset = dict(zip(action_names, contract["action_offset"], strict=True))
    with np.load(directory / "motion.npz") as archive:
        validation_names = tuple(archive["body_names"].tolist())

    def entity_spec():
        # Keep the generated MJCF directory alive while this entity exists.
        spec = mujoco.MjSpec.from_file(str(Path(assets.name) / xml.name))
        spec.delete(spec.geom("ground"))
        return spec

    def robot_cfg():
        return EntityCfg(spec_fn=entity_spec, init_state=EntityCfg.InitialStateCfg(
            pos=(0., 0., .76), joint_pos=offset, joint_vel={".*": 0.}),
            articulation=EntityArticulationInfoCfg(actuators=(XmlActuatorCfg(
                target_names_expr=(".*",), command_field="position"),), soft_joint_pos_limit_factor=1.))

    return replace(G1, name=HOI_PROFILE, mjcf_path=str(xml), joint_names=action_names,
                   reference_joint_names=tuple(contract["reference_joint_names"]), sim_joint_names=sim_names,
                   velocity_obs_names=tuple(contract["state_joint_names"]["body_joint_vel"]),
                   fk_validation_body_names=validation_names, tracked_bodies=tuple(contract["body_names"]),
                   mimic=contract["mimic_joint_mapping"], physical=contract,
                   action_scale=dict(zip(action_names, contract["action_scale"], strict=True)),
                   default_joint_pos=offset, robot_cfg=robot_cfg,
                   dr=replace(G1.dr, joint_offset={}), solver=(10,20,1e-8,50), njmax=512)


def __getattr__(name):
    if name == "SPEC":
        return robot_spec(HOI_DATA / "transfer_basket")
    raise AttributeError(name)
