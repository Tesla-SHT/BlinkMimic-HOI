"""File and tensor contract shared by the exporter and CPU player."""

import hashlib
import json
from pathlib import Path

POLICY = "policy.onnx"
MOTION = "motion.npz"
BODY_PROFILE = "g1_29dof"
HOI_PROFILE = "g1_inspire_hoi"


def canonical_profile(name):
    return {"dexweave_g1": BODY_PROFILE, "dexweave_g1_inspire_hoi": HOI_PROFILE}.get(name, name)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def same_motion_hash(first, second):
    if first == second:
        return True
    # These reference archives have identical samples and normalized preparation metadata.
    catalog = Path(__file__).resolve().parents[1] / "configs/sequences.json"
    return any({first, second} == {row["original_motion_sha256"], row["motion_sha256"]}
               for row in json.loads(catalog.read_text()).values() if "original_motion_sha256" in row)


def read_manifest(policy):
    policy = Path(policy).expanduser().resolve()
    directory = policy.parent
    path = directory / "bundle.json"
    if not path.is_file():
        raise ValueError(f"Missing bundle.json beside {policy}; replay a complete training export")
    return json.loads(path.read_text())


def load_bundle(policy):
    policy = Path(policy).expanduser().resolve()
    manifest = read_manifest(policy)
    version = manifest.get("schema_version")
    if version == 3:
        return validate_v3(policy, manifest)
    raise ValueError(f"Unsupported policy bundle version {version}")


def verify_files(policy, files, required):
    directory = policy.parent
    if policy.name != POLICY:
        raise ValueError(f"Expected {POLICY} inside the exported bundle")
    if not required.issubset(files):
        raise ValueError(f"Bundle must include checksums for {sorted(required)}")
    for name, digest in files.items():
        asset = directory / name
        root = Path(__file__).resolve().parents[1]
        shared_mesh = (directory.parent == root / "pretrained" and Path(name).parts[:1] == ("meshes",)
                       and any(asset.resolve().is_relative_to(root / folder) for folder in ("assets/robots", "data/hoi")))
        if Path(name).is_absolute() or ".." in Path(name).parts or not (asset.resolve().is_relative_to(directory) or shared_mesh):
            raise ValueError(f"Bundle files must remain inside the export directory: {name}")
        if not asset.is_file() or sha256(asset) != digest:
            raise ValueError(f"Missing file or SHA-256 mismatch: {asset}")


def validate_blink_io(session, actions=29, objects=False):
    spec = [("hist", [1, 10, 99]), ("goal", [1, 10, 73]), ("actions", [1, 29])]
    if actions == 41:
        spec = [("hist", [1, 10, 153 if objects else 126]), ("goal", [1, 10, 94 if objects else 85]), ("actions", [1, 41])]
    nodes = session.get_inputs() + session.get_outputs()
    if len(session.get_inputs()) != 2 or [(n.name, n.shape, n.type) for n in nodes] != [
            (name, shape, "tensor(float)") for name, shape in spec]:
        raise ValueError("Invalid Blink actor signature")


def validate_v3(policy, manifest):
    import xml.etree.ElementTree as ET
    import numpy as np
    from motion_tools.blink_reference import build_goal_table, load_lafan, permutation

    directory = policy.parent
    model_name = "scene.xml" if manifest["contract"].get("scene_mode") == "object" else "robot.xml"
    required = {POLICY, MOTION, model_name}
    files = manifest["files_sha256"]
    verify_files(policy, files, required)
    xml = ET.parse(directory / model_name).getroot()
    compiler = xml.find("compiler")
    if compiler is None or compiler.get("meshdir") != "meshes" or xml.findall(".//include"):
        raise ValueError("Expected portable Blink MJCF")
    for node in xml.iter():
        if "file" in node.attrib:
            name = Path(node.attrib["file"])
            if node.tag != "mesh" or name.name != str(name):
                raise ValueError("Unexpected MJCF asset path")
            required.add("meshes/" + name.name)
    # MuJoCo consumes the mesh geometry. Some bundles also ship the OBJ
    # material libraries for tools that open individual meshes.
    if any(name.endswith(".mtl") for name in files):
        for obj in [directory / name for name in required if name.lower().endswith(".obj")]:
            with obj.open("rb") as stream:
                for line in stream:
                    fields = line.split()
                    if fields[:1] == [b"mtllib"]:
                        required.update("meshes/" + field.decode() for field in fields[1:])
    if files.keys() != required:
        raise ValueError("Incomplete Blink asset closure")
    c = manifest["contract"]
    c["profile"] = canonical_profile(c["profile"])
    names = c["action_joint_names"]
    if c["profile"] == HOI_PROFILE:
        return validate_hoi(c, xml, directory / MOTION)
    drives = [a.attrib["joint"] for a in xml.findall("./actuator/position")]
    actuator_ids = permutation(drives, names)
    permutation(names, c["reference_joint_names"])
    if c["profile"] != BODY_PROFILE or (c["control_dt"], c["physics_dt"]) != (.02, .005):
        raise ValueError("Invalid Blink control profile")
    for field in ("alpha", "q0"):
        v = np.asarray(c[field])
        if v.shape != (29,) or not np.isfinite(v).all() or (field == "alpha" and (v <= 0).any()):
            raise ValueError(f"Invalid Blink {field}")
        numeric = xml.find(f"./custom/numeric[@name='{field}']")
        values = [] if numeric is None else list(map(float, numeric.attrib["data"].split()))
        if len(values) != 29 or not np.array_equal(v, np.asarray(values)[actuator_ids]):
            raise ValueError(f"Blink {field} differs from the nominal MJCF")
    ref = load_lafan(directory / MOTION, names)
    with np.load(directory / MOTION, allow_pickle=False) as motion:
        g = motion["blink_goal"]
        if (len(ref.q) != c["motion_frames"] or g.shape != (len(ref.q), 10, 73)
                or g.dtype != np.float32 or not np.allclose(g, build_goal_table(ref), rtol=2e-5, atol=2e-5)):
            raise ValueError("Invalid Blink goal table")
    return c


def validate_hoi(c, xml, motion_path):
    import numpy as np
    from motion_tools.blink_reference import load_hoi, build_goal_table

    objects = c["scene_mode"] == "object"
    if c["scene_mode"] not in ("object","no_object") or (c["control_dt"], c["physics_dt"]) != (.02,.005):
        raise ValueError("Invalid HOI control timing or scene")
    sim, active = c["simulation_joint_names"], c["action_joint_names"]
    mimic = c["mimic_joint_mapping"]
    drives = [a.get("joint") for a in xml.findall("./actuator/general")]
    if (len(drives) != 53 or len(set(drives)) != 53 or drives != sim or len(active) != 41
            or len(set(active)) != 41 or set(sim)-set(active) != set(mimic)
            or len(c["reference_joint_names"]) != 41 or set(c["reference_joint_names"]) != set(active)
            or len(set(c["velocity_obs_names"])) != 29 or not set(c["velocity_obs_names"]) <= set(active)):
        raise ValueError("Invalid HOI joint layout")
    for field, values in (("q0",c["action_offset"]), ("alpha",c["action_scale"]),
                          ("soft_range",np.ravel(c["soft_joint_pos_limits"])), ("speed_limit",c["joint_velocity_limits"])):
        expected = np.fromstring(xml.find(f"./custom/numeric[@name='{field}']").get("data"), sep=" ")
        if not np.array_equal(expected, values) or not np.isfinite(expected).all():
            raise ValueError(f"Invalid HOI {field}")
    if c["q0"] != c["action_offset"] or c["alpha"] != c["action_scale"] or min(c["alpha"]) <= 0:
        raise ValueError("Invalid HOI action affine map")
    ref = load_hoi(motion_path, active, c["command_velocity_joint_names"])
    if objects:
        roots = [b for b in xml.findall("./worldbody/body") if b.get("name","").startswith("object")]
        dynamic = [b.find("./joint[@type='free']") is not None or b.find("freejoint") is not None for b in roots]
        if dynamic != list(ref.scene["dynamic"]):
            raise ValueError("Object MJCF and motion disagree on free/fixed bodies")
        if dynamic.count(True) > 1 or (not any(dynamic) and len(dynamic) != 1):
            raise ValueError("Expected one free primary object or one fixed task object")
    with np.load(motion_path, allow_pickle=False) as archive:
        table = archive["blink_goal"]
        if (table.shape != (c["motion_frames"],10,94 if objects else 85) or table.dtype != np.float32
                or not np.allclose(table, build_goal_table(ref, objects), atol=2e-5, rtol=2e-5)):
            raise ValueError("Invalid HOI goal table")
    return c
