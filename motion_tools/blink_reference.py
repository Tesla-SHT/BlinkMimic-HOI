"""Named LAFAN reference data and the Blink compact 50 Hz target."""
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from motion_tools.policy_bundle import sha256


# Known LAFAN1 reference archives predate the explicit quaternion_order field.
LEGACY_WXYZ = {
    "b99c168c4e29fe9500cc5fcd1c075bb053e7749f08faa1c111e4aea390c12ac0",
    "9105c3c811a0ab52338994c3f6ffef226a53ce5162e8e4c02ea45c5d621cd924",
    "5aae3f733fbfa881e597bed07b556288f25d87d3da158e8546e6509d6a90e431",
}


@dataclass(frozen=True)
class Reference:
    names: tuple
    p: np.ndarray
    quat: np.ndarray
    q: np.ndarray
    R: np.ndarray
    v: np.ndarray
    w: np.ndarray
    dq: np.ndarray


@dataclass(frozen=True)
class HoiReference(Reference):
    velocity_columns: tuple
    scene: dict
    contacts: dict
    padding: dict
    body_names: tuple
    body_p: np.ndarray
    body_R: np.ndarray
    body_v: np.ndarray
    body_w: np.ndarray

    def primary_hand_contacts(self):
        if "reference_primary_hand_contact" in self.contacts:
            return self.contacts["reference_primary_hand_contact"]
        primary = self.scene["primary"]
        desired = []
        for side in ("left", "right"):
            truth = self.contacts.get("contact_truth_" + side)
            active = (truth[:, primary].any(-1) if truth is not None else
                      self.contacts["contact_activity_" + side][:, primary] > 0)
            desired.append(active)
        return np.stack(desired, axis=-1)


    def export_arrays(self, source):
        arrays = {k: value for k, value in source.items()
                  if value.dtype.kind != "f" or np.isfinite(value).all()}
        for side in ("left","right"):
            key = "contact_target_link_names_"+side
            if key in self.contacts:
                arrays[key] = np.asarray(self.contacts[key])
        columns = [self.names.index(n) for n in source["joint_names"]]
        arrays.update(joint_vel=self.dq[:, columns], body_lin_vel_w=self.body_v,
                      body_ang_vel_w=self.body_w, root_lin_vel=self.v, root_ang_vel=self.w,
                      scene_object_contact_activity=np.stack((self.contacts["contact_activity_left"],
                          self.contacts["contact_activity_right"]), axis=-1).swapaxes(0, 1),
                      padding_core_mask=self.padding["core_mask"])
        objects = (list(source["object_names"]) if "object_names" in source else
                   [source["object_name"].item()] if "object_name" in source else self.scene["names"])
        obj_cols = [self.scene["names"].index(n) for n in objects]
        for field in ("lin_vel", "ang_vel"):
            velocity = self.scene[field]
            arrays["scene_object_" + field] = velocity
            legacy = velocity[obj_cols].swapaxes(0, 1)
            if "object_" + field in source:
                arrays["object_" + field] = legacy.reshape(source["object_" + field].shape)
        return arrays


def pose_velocities(p, R, lo, hi, seconds):
    """World velocities of link origins from same-clip centered differences."""
    linear = (p[hi] - p[lo]) / seconds
    relative = R[hi] @ R[lo].swapaxes(-1, -2)
    angular = so3_log(relative.reshape(-1, 3, 3)).reshape(p.shape) / seconds
    return linear, angular


def load_hoi(path, actor_joint_names=None, velocity_names=None):
    from motion_tools.blink_model import drive_contract
    from motion_tools.scene import read_scene
    if actor_joint_names is None or velocity_names is None:
        contract = drive_contract(Path(path).parent)
        if actor_joint_names is None:
            actor_joint_names = contract["action_joint_names"]
        if velocity_names is None:
            velocity_names = contract["command_velocity_joint_names"]
    names = tuple(actor_joint_names)
    if len(velocity_names) != 29 or len(set(velocity_names)) != 29 or not set(velocity_names) <= set(names):
        raise ValueError("Expected 29 distinct named body velocities")
    scene = read_scene(path)
    with np.load(path, allow_pickle=False) as data:
        if data["fps"].item() != 50 or data["quaternion_order"].item() != "wxyz":
            raise ValueError("Expected 50 Hz wxyz HOI reference")
        source = list(data["joint_names"])
        if len(set(source)) != 41 or len(source) != 41 or len(names) != 41 or set(source) != set(names):
            raise ValueError("Expected 41 distinct HOI action names")
        bodies = tuple(data["body_names"])
        q = data["joint_pos"][:, [source.index(n) for n in names]]
        p, quat = data["body_pos_w"], data["body_quat_w"]
        T = len(q)
        if (len(set(bodies)) != 54 or len(bodies) != 54 or q.shape != (T, 41) or p.shape != (T, 54, 3)
                or quat.shape != (T, 54, 4) or T < 2 or scene["pos"].shape[1] != T
                or not np.isfinite(q).all() or not np.isfinite(p).all()
                or not np.allclose(np.linalg.norm(quat, axis=-1), 1, atol=2e-4)):
            raise ValueError("Invalid HOI reference samples")
        # Lift stores T,N contact fields. Transfer stores only its primary basket,
        # and squeezes the object axis on the five fingertip truth values.
        contacts = {k: data[k] for k in data if k.startswith(("contact_truth_", "contact_target_valid_",
                    "contact_target_pos_left_obj", "contact_target_pos_right_obj", "contact_activity_"))}
        source_names = (list(data["object_names"]) if "object_names" in data else
                        [data["object_name"].item()] if "object_name" in data else scene["names"])
        scene_cols = [scene["names"].index(n) for n in source_names]
        for key, values in contacts.items():
            if key.startswith("contact_truth_") and values.ndim == 2:
                values = values[:,None]
            if values.shape[:2] != (T,len(source_names)):
                raise ValueError(f"Unexpected object axes in {key}")
            normalized = np.zeros((T,len(scene["names"]),*values.shape[2:]), np.float32)
            normalized[:,scene_cols] = values
            contacts[key] = normalized
        for index, side in enumerate(("left", "right")):
            key = "contact_activity_" + side
            if key not in contacts:
                activity = scene["contact_activity"]
                if activity is None or activity.shape != (len(scene["names"]), T, 2):
                    raise ValueError(f"Missing per-hand activity for {side}")
                contacts[key] = activity[:, :, index].T
        for key in ("reference_primary_hand_contact", "reference_primary_foot_contact"):
            if key in data:
                value = data[key]
                if value.dtype != bool or value.shape != (T,2):
                    raise ValueError(f"Invalid named effector contacts for {key}")
                contacts[key] = value
        for side in ("l", "r"):
            key = f"source_{side}_foot_sole_stick_active"
            if key in data:
                value = data[key]
                if value.shape != (T,) or not np.isin(value, (0, 1)).all():
                    raise ValueError(f"Invalid sole contact schedule for {key}")
                contacts[key] = value.astype(bool)
        if not all(np.isfinite(a).all() for a in contacts.values()):
            raise ValueError("Invalid HOI contact samples")
        for side in ("left","right"):
            key = "contact_target_link_names_" + side
            if key in data:
                contacts[key] = tuple(data[key].astype(str))
        # Older prepared archives omitted the source labels. A digest-bound
        # sidecar restores them without invalidating verified stage-3 parents.
        sidecar = Path(path).with_name("contact-target-links.json")
        if sidecar.is_file():
            labels = json.loads(sidecar.read_text())
            if labels["motion_sha256"] != sha256(path):
                raise ValueError("Contact link metadata belongs to a different motion")
            for side in ("left","right"):
                key = "contact_target_link_names_"+side
                annotated = tuple(labels[key])
                if (len(annotated)!=6 or not set(annotated)<=set(bodies)
                        or contacts.get(key,annotated)!=annotated):
                    raise ValueError(f"Invalid or conflicting sidecar labels for {side}")
                contacts[key] = annotated
        padding = {k: data[k] for k in data if k.startswith(("transition_", "end_padding_", "object_metadata_target_core_"))}
        start, end = (int(padding["object_metadata_target_core_"+key]) for key in ("start","end"))
        if not 0 <= start <= end <= T:
            raise ValueError("Invalid padded motion interval")
        padding["core_mask"] = (np.arange(T) >= start) & (np.arange(T) < end)
    root = bodies.index("pelvis")
    R = rotation_matrices(quat.reshape(-1, 4)).reshape(T, len(bodies), 3, 3)
    t = np.arange(T)
    lo, hi = np.maximum(t-1, 0), np.minimum(t+1, T-1)
    h = ((hi-lo)*.02)[:, None]
    v, w = pose_velocities(p, R, lo, hi, h[..., None])
    object_p = scene["pos"].swapaxes(0, 1)
    object_q = scene["quat"].swapaxes(0, 1)
    object_R = rotation_matrices(object_q.reshape(-1, 4)).reshape(*object_q.shape[:-1], 3, 3)
    object_v, object_w = pose_velocities(object_p, object_R, lo, hi, h[..., None])
    scene.update(lin_vel=object_v.swapaxes(0, 1), ang_vel=object_w.swapaxes(0, 1))
    return HoiReference(names, p[:,root], quat[:,root], q, R[:,root], v[:,root], w[:,root],
                        (q[hi]-q[lo])/h, tuple(names.index(n) for n in velocity_names), scene, contacts,
                        padding, bodies, p, R, v, w)


def permutation(source, target, count=29):
    source, target = tuple(source), tuple(target)
    if len(set(source)) != count or len(source) != count or len(target) != count or set(source) != set(target):
        raise ValueError(f"Expected the same {count} distinct named joints")
    return np.array([source.index(n) for n in target])


def rotation_matrices(quat):
    """Unit wxyz quaternions as a batch of active rotation matrices."""
    q = quat.astype(np.float64)
    w, x, y, z = (q / np.linalg.norm(q, axis=1, keepdims=True)).T
    return np.stack((1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y),
                     2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x),
                     2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)), axis=-1).reshape(-1, 3, 3)


def so3_log(R):
    """Principal rotation vector, with a stable axis at a half-turn."""
    sine_axis = .5 * np.stack((R[:, 2, 1]-R[:, 1, 2], R[:, 0, 2]-R[:, 2, 0],
                               R[:, 1, 0]-R[:, 0, 1]), axis=-1)
    sine = np.linalg.norm(sine_axis, axis=1)
    cosine = (R.trace(axis1=1, axis2=2) - 1) * .5
    angle = np.arctan2(sine, cosine)
    scale = np.divide(angle, sine, out=np.ones_like(angle), where=sine > 0)
    result = sine_axis * scale[:, None]
    half_turn = (cosine < 0) & (sine < 1e-6)
    if half_turn.any():
        symmetric = R[half_turn] + R[half_turn].transpose(0, 2, 1)
        axis = np.linalg.eigh(symmetric)[1][:, :, -1]
        # Exactly at pi either sign is equivalent; choose the largest component positive.
        largest = np.take_along_axis(axis, np.abs(axis).argmax(axis=1)[:, None], axis=1)[:, 0]
        sign = np.where(sine[half_turn] > 0, (axis*sine_axis[half_turn]).sum(axis=1), largest)
        result[half_turn] = axis * np.copysign(angle[half_turn], sign)[:, None]
    return result


def load_lafan(path, actor_joint_names):
    with np.load(path, allow_pickle=False) as data:
        if data["fps"].size != 1 or data["fps"].item() != 50:
            raise ValueError("Expected a 50 Hz motion")
        if "quaternion_order" in data:
            if data["quaternion_order"].item() != "wxyz":
                raise ValueError("Expected wxyz quaternions")
        elif sha256(Path(path)) not in LEGACY_WXYZ:
            raise ValueError("Missing quaternion_order")
        bodies = data["body_names"].tolist()
        if len(set(bodies)) != len(bodies):
            raise ValueError("Duplicate body name")
        pelvis = bodies.index("pelvis")
        cols = permutation(data["joint_names"], actor_joint_names)
        q = data["joint_pos"].astype(np.float32)
        pos, quat = data["body_pos_w"], data["body_quat_w"]
        T = len(q)
        if T < 2 or q.shape != (T, 29) or pos.shape != (T, len(bodies), 3) or quat.shape != (T, len(bodies), 4):
            raise ValueError("Invalid LAFAN dimensions")
        if not all(np.isfinite(x).all() for x in (q, pos, quat)):
            raise ValueError("Nonfinite motion samples")
        if not np.allclose(np.linalg.norm(quat, axis=-1), 1, atol=2e-4):
            raise ValueError("Expected unit body quaternions")
        p, quat, q = pos[:, pelvis].astype(np.float32), quat[:, pelvis].astype(np.float32), q[:, cols]
    R = rotation_matrices(quat)
    t = np.arange(T)
    lo, hi = np.maximum(t - 1, 0), np.minimum(t + 1, T - 1)
    h = ((hi - lo) * .02)[:, None]
    w = so3_log(R[hi] @ R[lo].transpose(0, 2, 1)) / h
    return Reference(tuple(actor_joint_names), p, quat, q, R, (p[hi] - p[lo]) / h, w, (q[hi] - q[lo]) / h)


def rot6(R):
    return R[..., :, :2].reshape((*R.shape[:-2], 6))


def basket_reference(reference):
    scene = reference.scene
    i = scene["primary"]
    if sum(scene["dynamic"]) != 1 and (any(scene["dynamic"]) or len(scene["names"]) != 1):
        raise ValueError("Expected one free primary object or a single fixed task object")
    return (scene["pos"][i], rotation_matrices(scene["quat"][i]),
            scene["lin_vel"][i], scene["ang_vel"][i])


def build_goal_table(reference, objects=False):
    r = reference
    T = len(r.q)
    future = np.minimum(np.arange(T)[:, None] + np.arange(1, 11), T - 1)
    x, y = r.R[:, 0, 0], r.R[:, 1, 0]
    norm = np.sqrt(x*x + y*y + 1e-9)
    c, s = x / norm, y / norm
    heading_t = np.zeros((T, 3, 3))
    heading_t[:, 0, 0] = heading_t[:, 1, 1] = c
    heading_t[:, 0, 1], heading_t[:, 1, 0], heading_t[:, 2, 2] = s, -s, 1
    Rt = r.R.transpose(0, 2, 1)
    dp = (heading_t[:, None] @ (r.p[future] - r.p[:, None])[..., None])[..., 0]
    rot = rot6(heading_t[:, None] @ r.R[future])
    local_v = (Rt @ r.v[..., None])[..., 0]
    local_w = (Rt @ r.w[..., None])[..., 0]
    fields = [dp, rot, local_v[future], local_w[future], r.q[future],
              .1*r.dq[future][..., getattr(r, "velocity_columns", slice(None))]]
    if objects:
        p, R, _, _ = basket_reference(r)
        fields += [(heading_t[:,None] @ (p[future] - r.p[:,None])[...,None])[...,0],
                   rot6(heading_t[:,None] @ R[future])]
    return np.concatenate(fields, axis=-1).astype(np.float32)
