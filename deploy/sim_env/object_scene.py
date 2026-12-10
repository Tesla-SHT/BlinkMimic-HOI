"""Build a MuJoCo scene from the exact source robot and prepared object assets."""

from __future__ import annotations

import hashlib
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco

from motion_tools.scene import read_scene


def numbers(values):
    return " ".join(format(float(v), ".12g") for v in values)


def convert_urdf(path, output, prefix, floating):
    """Import separately; unique mesh names avoid URDF basename collisions."""
    xml = ET.parse(path).getroot()
    for node in xml.findall("mujoco"):
        xml.remove(node)
    compiler = ET.SubElement(ET.SubElement(xml, "mujoco"), "compiler")
    compiler.attrib.update(
        meshdir=str(output / "meshes"), discardvisual="false", fusestatic="false"
    )
    (output / "meshes").mkdir(exist_ok=True)
    for mesh in xml.findall(".//mesh"):
        original = (path.parent / mesh.get("filename")).resolve()
        if not original.is_file():
            raise FileNotFoundError(f"Missing mesh {original}")
        key = (
            hashlib.sha256(original.read_bytes()).hexdigest()[:12]
            + "_"
            + original.name
        )
        shutil.copy2(original, output / "meshes" / key)
        mesh.set("filename", key)
    if floating:
        children = {j.find("child").get("link") for j in xml.findall("joint")}
        roots = [
            link.get("name")
            for link in xml.findall("link")
            if link.get("name") not in children
        ]
        if len(roots) != 1:
            raise ValueError(f"URDF is not one tree: {path}")
        ET.SubElement(xml, "link", name="world")
        joint = ET.SubElement(xml, "joint", name=prefix + "free", type="floating")
        ET.SubElement(joint, "parent", link="world")
        ET.SubElement(joint, "child", link=roots[0])
    urdf = output / (prefix + "import.urdf")
    ET.ElementTree(xml).write(urdf, encoding="unicode")
    model = mujoco.MjModel.from_xml_path(str(urdf))
    converted = output / (prefix + "import.xml")
    mujoco.mj_saveLastXML(str(converted), model)
    root = ET.parse(converted).getroot()
    # Prefix every named object and its references, keeping robot joint names stable.
    names = {
        n.get("name"): prefix + n.get("name") for n in root.iter() if n.get("name")
    }
    if prefix == "robot_":
        names = {
            k: v
            for k, v in names.items()
            if any(m.get("name") == k for m in root.findall("asset/*"))
        }
    for node in root.iter():
        for attr in ("name", "mesh", "material", "texture", "joint", "body", "class"):
            if node.get(attr) in names:
                node.set(attr, names[node.get(attr)])
        if node.tag == "mesh" and node.get("file"):
            node.set("file", str(output / "meshes" / Path(node.get("file")).name))
    return root


def build_scene(robot_urdf, motion_file, contract, output, *, include_objects=True):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    scene = dict(names=[], primary=None, dynamic=[], pos=[], quat=[])
    if include_objects and len(contract["action_joint_names"]) == 41:
        scene = read_scene(motion_file)
        if scene["collision_enabled"] is None or scene["urdf_paths"] is None:
            raise ValueError("Physical bundle must specify object URDFs and collision flags")
        if scene["pos"].shape[1] != contract["motion_frames"]:
            raise ValueError("Object trajectory length differs from the robot reference")
    root = ET.Element("mujoco", model="policy_replay")
    ET.SubElement(
        root, "compiler", angle="radian", autolimits="true", fusestatic="false"
    )
    ET.SubElement(
        root,
        "option",
        timestep=str(contract["physics_dt"]),
        integrator="implicitfast",
        gravity=numbers(contract["gravity"]),
        iterations="100",
        cone="elliptic",
    )
    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "global", offwidth="1280", offheight="720")
    default = ET.SubElement(root, "default")
    ET.SubElement(default, "geom", friction=numbers([contract["friction"], 0.005, 0.0001]), condim="3")
    asset = ET.SubElement(root, "asset")
    world = ET.SubElement(root, "worldbody")
    ET.SubElement(world, "light", pos="0 0 4", dir="0 0 -1", directional="true")
    ET.SubElement(
        world,
        "geom",
        name="ground",
        group="2",
        type="plane",
        size="10 10 0.1",
        rgba="0.22 0.25 0.28 1",
    )
    imported = convert_urdf(Path(robot_urdf), output, "robot_", True)
    if imported.find("asset") is not None:
        asset.extend(list(imported.find("asset")))
    robot_bodies = imported.find("worldbody")
    if contract["replace_cylinders_with_capsules"]:
        for geom in robot_bodies.iter("geom"):
            if geom.get("type") == "cylinder" and geom.get("group", "0") == "0":
                geom.set("type", "capsule")
    world.extend(list(robot_bodies))
    joint_elements = {j.get("name"): j for j in world.iter("joint")}
    actuator = ET.SubElement(root, "actuator")
    for i, name in enumerate(contract["simulation_joint_names"]):
        j = joint_elements[name]
        # Training has no extra passive damping/friction. PD damping is in the actuator.
        j.set("armature", str(contract["joint_armature"][i]))
        j.attrib.pop("actuatorfrcrange", None)
        j.attrib.pop("actuatorfrclimited", None)
        j.set("damping", "0")
        j.set("frictionloss", "0")
        kp, kd = contract["joint_stiffness"][i], contract["joint_damping"][i]
        effort = contract["joint_effort_limits"][i]
        ET.SubElement(
            actuator,
            "general",
            name=name,
            joint=name,
            gainprm=str(kp),
            biastype="affine",
            biasprm=numbers([0, -kp, -kd]),
            forcelimited="true",
            forcerange=numbers([-effort, effort]),
        )
    robot_body_names = [b.get("name") for b in world.iter("body")]
    contact = ET.SubElement(root, "contact")
    # Preserve the robot self-collision setting from the drive contract.
    if not contract["self_collisions"]:
        for i, a in enumerate(robot_body_names):
            for b in robot_body_names[i + 1 :]:
                ET.SubElement(contact, "exclude", body1=a, body2=b)
    object_bodies = []
    for index, name in enumerate(scene["names"]):
        prefix = f"object{index}_"
        path = Path(scene["urdf_paths"][index])
        if path.name != f"object_{index}.urdf" or len(path.parts) != 1:
            raise ValueError(f"Invalid bundled object URDF for {name}: {path}")
        imported = convert_urdf(Path(motion_file).parent / path, output, prefix, True)
        if imported.find("asset") is not None:
            asset.extend(list(imported.find("asset")))
        bodies = list(imported.find("worldbody"))
        if len(bodies) != 1 or bodies[0].tag != "body":
            raise ValueError(f"Expected one object root body for {name}")
        body = bodies[0]
        inertials = list(body.iter("inertial"))
        mass = scene["masses"][index]
        if not inertials or not mass > 0:
            raise ValueError(f"Object {name} needs URDF inertial properties and a positive mass")
        ratio = mass / sum(float(node.get("mass")) for node in inertials)
        for node in inertials:
            node.set("mass", str(float(node.get("mass")) * ratio))
            for key in ("diaginertia", "fullinertia"):
                if key in node.attrib:
                    node.set(key, numbers(float(x) * ratio for x in node.get(key).split()))
        body.set("pos", numbers(scene["pos"][index, 0]))
        body.set("quat", numbers(scene["quat"][index, 0]))
        if not scene["dynamic"][index]:
            for j in list(body):
                if j.tag == "freejoint" or (
                    j.tag == "joint" and j.get("type") == "free"
                ):
                    body.remove(j)
        if not scene["collision_enabled"][index]:
            for geom in body.iter("geom"):
                geom.set("contype", "0")
                geom.set("conaffinity", "0")
        object_bodies.append(body.get("name"))
        world.append(body)
    for mesh in asset.findall("mesh"):
        mesh.set("file", "meshes/" + Path(mesh.get("file")).name)
    ET.indent(root)
    path = output / "scene.xml"
    ET.ElementTree(root).write(path, encoding="unicode")
    model = mujoco.MjModel.from_xml_path(str(path))
    return model, scene, object_bodies
