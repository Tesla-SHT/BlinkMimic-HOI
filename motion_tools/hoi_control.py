"""Physical G1 control in named coordinates, shared by NumPy and batched Torch."""
import re
import numpy as np


def arrays(device):
    if device is None:
        return np, np.asarray
    import torch
    return torch, lambda x: torch.as_tensor(x, device=device, dtype=(
        torch.long if np.asarray(x).dtype.kind in "iu" else torch.float32))


class HoiControl:
    def __init__(self, contract, sim_names, device=None):
        self.ops, array = arrays(device)
        names = list(contract["action_joint_names"])
        published = list(contract["simulation_joint_names"])
        mimic = contract["mimic_joint_mapping"]
        source, gain, offset = zip(*(mimic.get(n, (n, 1., 0.)) for n in sim_names))
        self.source = array([names.index(n) for n in source])
        self.factor, self.bias = array(gain), array(offset)
        self.offset, self.scale = array(contract["action_offset"]), array(contract["action_scale"])
        soft = dict(zip(published, contract["soft_joint_pos_limits"], strict=True))
        vmax = contract["action_config"]["joint_target_velocity_limits"]
        # Unshaped axes pass through exactly (including gradients).
        self.lo = array([soft[n][0] if n in vmax else -np.inf for n in names])
        self.hi = array([soft[n][1] if n in vmax else np.inf for n in names])
        self.delta = array([vmax.get(n, np.inf)*contract["control_dt"] for n in names])

    def expand(self, active):
        return active[..., self.source] * self.factor + self.bias

    def shape(self, raw, previous):
        target = self.offset + self.scale * raw
        last = self.offset + self.scale * previous
        ops = self.ops
        desired = ops.minimum(ops.maximum(target, self.lo), self.hi)
        target = ops.maximum(ops.minimum(desired, last + self.delta), last - self.delta)
        return target, (target - self.offset) / self.scale


class PayloadDrive:
    """Hinge Jacobian transpose for the hand COMs, clipped inside each PD drive."""
    def __init__(self, model, contract, prefix="", device=None):
        from motion_tools.blink_model import named_drives
        self.ops, array = arrays(device)
        names = contract["simulation_joint_names"]
        drive = named_drives(model, names, prefix)
        self.aids, self.vids = array(drive["actuator"]), array(drive["qvel"])
        self.effort, self.speed = array(contract["joint_effort_limits"]), array(contract["joint_velocity_limits"])
        cfg = contract["action_config"]
        gc = cfg["gravity_compensation_joint_names"]
        self.gc_joints = array([model.joint(prefix+n).id for n in gc])
        self.gc_drives = array([model.actuator(prefix+n).id for n in gc])
        self.hands = []
        for pattern, expected in zip(cfg["gravity_compensation_body_names"],
                                     cfg["gravity_compensation_expected_payload_masses"], strict=True):
            bodies = [b for b in range(1, model.nbody) if model.body(b).name.startswith(prefix)
                      and re.fullmatch(pattern, model.body(b).name[len(prefix):])]
            mass = model.body_mass[bodies]
            if not np.isclose(sum(mass), expected, atol=1e-5):
                raise ValueError(f"Unexpected hand mass for {pattern}: {sum(mass)}")
            palms = [model.body(prefix + side + "_hand_base_link").id for side in ("L","R")]
            palm, = [body for body in palms if body in bodies]
            ancestors = set()
            b = palm
            while b:
                ancestors.add(b)
                b = model.body_parentid[b]
            chain = [float(model.jnt_bodyid[model.joint(prefix+n).id] in ancestors) for n in gc]
            self.hands.append((array(bodies), array(mass[:,None]), float(sum(mass)), array(chain)))
        self.up = array(-np.array(cfg["gravity_compensation_gravity"])*cfg["gravity_compensation_scale"])

    def torque(self, xipos, xanchor, xaxis):
        anchor, axis = xanchor[...,self.gc_joints,:], xaxis[...,self.gc_joints,:]
        moment = 0.
        for bodies, masses, total, chain in self.hands:
            first = (xipos[...,bodies,:] * masses).sum(-2)
            moment = moment + (first[...,None,:] - total*anchor)*chain[...,None]
        # (axis x r) dot (-g) = axis dot (r x (-g)).
        if self.ops is np:
            torque = np.cross(moment, self.up)
        else:
            torque = self.ops.linalg.cross(moment, self.up.expand_as(moment))
        return (axis * torque).sum(-1)

    def apply(self, bias, force_range, xipos, xanchor, xaxis, qvel):
        bias[...,self.gc_drives,0] = self.torque(xipos, xanchor, xaxis)
        v = qvel[...,self.vids]
        force_range[...,self.aids,0] = -(self.effort*(v > -self.speed))
        force_range[...,self.aids,1] = self.effort*(v < self.speed)
