"""Nominal DexWeave geometry with Blink gains and ground-only collision."""
import numpy as np
import xml.etree.ElementTree as ET

import mujoco
from mjlab.actuator import XmlActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from blinkmimic2.robot import RobotSpec
from motion_tools.blink_model import MODEL_XML
ARMATURE_5020 = 0.003609725
ARMATURE_7520_14 = 0.010177520
ARMATURE_7520_22 = 0.025101925
ARMATURE_4010 = 0.00425

NATURAL_FREQ = 10 * 2.0 * 3.1415926535  # 10 Hz
DAMPING_RATIO = 2.0


def _kp(arm):
    return arm * NATURAL_FREQ**2


def _kd(arm):
    return 2.0 * DAMPING_RATIO * arm * NATURAL_FREQ


# Joint order of the LAFAN1 retarget CSVs (Unitree SDK order).
G1_JOINT_NAMES = [
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint",
    "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint", "right_knee_joint",
    "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint",
    "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint",
    "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
]  # fmt: skip

# BeyondMimic's tracked bodies; the anchor/root is the pelvis.
TRACKED_BODIES = [
    "pelvis", "left_hip_roll_link", "left_knee_link", "left_ankle_roll_link",
    "right_hip_roll_link", "right_knee_link", "right_ankle_roll_link", "torso_link",
    "left_shoulder_roll_link", "left_elbow_link", "left_wrist_yaw_link",
    "right_shoulder_roll_link", "right_elbow_link", "right_wrist_yaw_link",
]  # fmt: skip

# Per-joint (effort limit, velocity limit, armature) by motor type.
_M5020 = (25.0, 37.0, ARMATURE_5020)
_M4010 = (5.0, 22.0, ARMATURE_4010)
JOINT_MOTORS = {
    "hip_pitch": (88.0, 32.0, ARMATURE_7520_14),
    "hip_roll": (139.0, 20.0, ARMATURE_7520_22),
    "hip_yaw": (88.0, 32.0, ARMATURE_7520_14),
    "knee": (139.0, 20.0, ARMATURE_7520_22),
    "ankle_pitch": (50.0, 37.0, 2.0 * ARMATURE_5020),
    "ankle_roll": (50.0, 37.0, 2.0 * ARMATURE_5020),
    "waist_yaw": (88.0, 32.0, ARMATURE_7520_14),
    "waist_roll": (50.0, 37.0, 2.0 * ARMATURE_5020),
    "waist_pitch": (50.0, 37.0, 2.0 * ARMATURE_5020),
    "shoulder_pitch": _M5020,
    "shoulder_roll": _M5020,
    "shoulder_yaw": _M5020,
    "elbow": _M5020,
    "wrist_roll": _M5020,
    "wrist_pitch": _M4010,
    "wrist_yaw": _M4010,
}


def motor_of(joint_name: str) -> tuple[float, float, float]:
    key = joint_name.replace("left_", "").replace("right_", "").replace("_joint", "")
    return JOINT_MOTORS[key]


def action_scale(joint_name: str) -> float:
    effort, _, arm = motor_of(joint_name)
    return 0.25 * effort / _kp(arm)


DEFAULT_JOINT_POS = {
    ".*_hip_pitch_joint": -0.312,
    ".*_knee_joint": 0.669,
    ".*_ankle_pitch_joint": -0.363,
    ".*_elbow_joint": 0.6,
    "left_shoulder_roll_joint": 0.2,
    "left_shoulder_pitch_joint": 0.2,
    "right_shoulder_roll_joint": -0.2,
    "right_shoulder_pitch_joint": 0.2,
}





def robot_xml():
    tree = ET.parse(MODEL_XML.with_name("g1_29dof_no_hands.xml"))
    root = tree.getroot()
    root.find("option").attrib.update(solver="Newton", iterations="10", ls_iterations="20",
                                     tolerance="1e-8", ccd_iterations="50", cone="pyramidal")
    drives = root.find("actuator")
    drives.clear()
    for name in G1_JOINT_NAMES:
        effort, _, arm = motor_of(name)
        limits = f"{-effort:g} {effort:g}"
        joint = root.find(f".//body/joint[@name='{name}']")
        joint.attrib.update(armature=str(arm), actuatorfrcrange=limits)
        ET.SubElement(drives, "position", name=name, joint=name, kp=str(_kp(arm)),
                      kv=str(_kd(arm)), forcerange=limits)
    for geom in root.findall(".//body/geom"):
        if geom.get("contype") != "0":
            geom.attrib.update(contype="0", conaffinity="1")
    ET.SubElement(root.find("worldbody"), "geom", name="floor", type="plane", size="0 0 0.01")
    custom = ET.SubElement(root, "custom")
    for name, values in (("q0", SPEC.default_joint_pos_list()), ("alpha", SPEC.action_scale_list())):
        ET.SubElement(custom, "numeric", name=name, data=" ".join(map(str, values)))
    ET.indent(tree)
    return ET.tostring(root, encoding="unicode") + "\n"


def entity_spec():
    spec = mujoco.MjSpec.from_file(str(MODEL_XML))
    # The mjlab scene supplies the matching world plane, including randomized training friction.
    spec.delete(spec.geom("floor"))
    return spec


def robot_cfg():
    return EntityCfg(spec_fn=entity_spec, init_state=EntityCfg.InitialStateCfg(
        pos=(0., 0., .76), joint_pos=DEFAULT_JOINT_POS, joint_vel={".*": 0.}),
        articulation=EntityArticulationInfoCfg(actuators=(XmlActuatorCfg(
            target_names_expr=(".*",), command_field="position"),), soft_joint_pos_limit_factor=1.))


SPEC = RobotSpec(
    name="g1_29dof", mjcf_path=str(MODEL_XML), robot_cfg=robot_cfg,
    joint_names=tuple(G1_JOINT_NAMES), tracked_bodies=tuple(TRACKED_BODIES),
    default_joint_pos=DEFAULT_JOINT_POS, action_scale={n: action_scale(n) for n in G1_JOINT_NAMES},
    com_body="torso_link", com_range=((-0.025, 0.025), (-0.05, 0.05), (-0.05, 0.05)),
    feet=("left_ankle_roll_link", "right_ankle_roll_link"), solver=(10, 20, 1e-8, 50),
)
