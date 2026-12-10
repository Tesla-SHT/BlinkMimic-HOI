"""Physical perturbations of the schema 3 CPU player, in SI units."""
from collections import deque

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from deploy.sim_env.blink_player import BlinkPolicyPlayer


def penetration_depths(model, data):
    depths = {}
    for (a, b), distance in zip(data.contact.geom, data.contact.dist):
        if distance < 0:
            pair = "|".join(sorted((model.geom(a).name, model.geom(b).name)))
            depths[pair] = max(depths.get(pair, 0.), float(-distance))
    return depths


def offset_pose(player, initial):
    d = player.data
    for address, delta, yaw in ((player.root_q, initial["robot_xy"], initial["robot_yaw"]),
                                (player.geometry.qadr, initial["object_xy"], initial["object_yaw"])):
        d.qpos[address:address+2] += delta
        q = d.qpos[address+3:address+7]
        mujoco.mju_mulQuat(q, np.array([np.cos(yaw/2), 0., 0., np.sin(yaw/2)]), q.copy())
    m = player.sim_maps
    q = d.qpos[player.maps["qpos"]] + initial["joints"]
    d.qpos[m["qpos"]] = np.clip(player.control.expand(q), *m["limits"].T)


class ObjectCamera:
    """30 Hz acquisition and transport on a continuous clock. Pre-roll holds the reset pose."""

    def __init__(self, config, pose):
        self.config = config
        self.rng = np.random.default_rng(config["noise_seed"])
        self.pending = deque()
        self.delivered = None
        self.history = []
        self.next_time = config["phase_s"] - 4/30
        while self.next_time <= 0:
            self.sample(pose[:3], Rotation.from_quat(np.roll(pose[3:], -1)))
        self.read(0.)

    def sample(self, pos, rot):
        measurement = (pos + self.rng.normal(0., .005, 3),
                       (Rotation.from_rotvec(self.rng.normal(0., np.deg2rad(1.), 3))*rot).as_matrix())
        self.pending.append((self.next_time, measurement))
        self.next_time += 1/30

    def advance(self, t0, dt, before, after):
        if self.next_time > t0 + dt + 1e-12:
            return
        alpha = np.clip((self.next_time-t0)/dt, 0., 1.)
        a, b = Rotation.from_quat(np.roll(before[3:], -1)), Rotation.from_quat(np.roll(after[3:], -1))
        self.sample(before[:3] + alpha*(after[:3]-before[:3]),
                    a*Rotation.from_rotvec(alpha*(a.inv()*b).as_rotvec()))

    def read(self, time):
        while self.pending and self.pending[0][0] + self.config["delay_s"] <= time + 1e-12:
            self.delivered = self.pending.popleft()
        stamp, measurement = self.delivered
        if not self.history or self.history[-1][0] != time:
            self.history.append((time, stamp))
        return measurement


class PerturbedPlayer(BlinkPolicyPlayer):
    """An independent model/data and independent clock for each rollout."""

    def __init__(self, policy, output, case):
        self.case = case
        self.original_inertia = None
        super().__init__(policy, output)

    def reset(self):
        m, b = self.model, self.geometry.basket
        if self.original_inertia is None:
            self.original_inertia = (float(m.body_mass[b]), m.body_inertia[b].copy())
        if self.case.get("material"):
            scale = self.case["material"]["mass"]
            m.body_mass[b] = self.original_inertia[0]*scale
            m.body_inertia[b] = self.original_inertia[1]*scale
            mujoco.mj_setConst(m, self.data)
        self.impulse = np.zeros(3)
        self.applied_points = []
        self.friction_readback = {}
        self.camera = None
        super().reset()

    def configure_initial_pose(self):
        if self.case.get("initial"):
            offset_pose(self, self.case["initial"])
        if self.case.get("camera"):
            q = self.geometry.qadr
            self.camera = ObjectCamera(self.case["camera"], self.data.qpos[q:q+7])

    def state(self):
        state = super().state()
        if self.camera:
            return (*state[:-2], *self.camera.read(self.data.time))
        return state

    def _step(self, select_action):
        push = self.case.get("push")
        if push:
            t = len(self.records)
            force = self.data.xfrc_applied[self.root_id, :3]
            if push["frame"] <= t < push["frame"] + 5:
                force[:] = push["force_N"]
            else:
                force[:] = 0.
        try:
            return super()._step(select_action)
        finally:
            if push:
                self.data.xfrc_applied[self.root_id] = 0.

    def material_step(self):
        # Apply sliding scales AFTER nominal priority/max mixing and BEFORE the
        # pyramidal solver builds the Jacobian. Other contact pairs retain their
        # original friction, including the robot feet on the same support.
        m, d = self.model, self.data
        mujoco.mj_step1(m, d)
        tags = self.geometry.group[d.contact.geom]
        basket = (tags == -2).any(axis=1)
        others = tags.max(axis=1)
        touched = False
        for name, mask in (("hand", (others == 12) | (others == 13)), ("support", others >= 14)):
            ids = np.flatnonzero(basket & mask)
            if len(ids):
                touched = True
                d.contact.friction[ids, :2] *= self.case["material"][name]
                actual = d.contact.friction[ids, 0]
                prior = self.friction_readback.get(name, [float("inf"), 0., 0])
                self.friction_readback[name] = [min(prior[0], float(actual.min())),
                                                max(prior[1], float(actual.max())), prior[2]+len(ids)]
        if touched:
            mujoco.mj_makeConstraint(m, d)
            mujoco.mj_island(m, d)
            mujoco.mj_projectConstraint(m, d)
            mujoco.mj_referenceConstraint(m, d)
        mujoco.mj_step2(m, d)

    def physics_step(self):
        d, dt = self.data, self.model.opt.timestep
        time = d.time
        q = self.geometry.qadr
        capture = self.camera and self.camera.next_time <= time + dt + 1e-12
        if capture:
            before = d.qpos[q:q+7].copy()
        if self.case.get("push") and d.xfrc_applied[self.root_id, :3].any():
            self.impulse += d.xfrc_applied[self.root_id, :3]*dt
            self.applied_points.append(d.xipos[self.root_id].tolist())
        if self.case.get("material"):
            self.material_step()
        else:
            super().physics_step()
        if capture:
            self.camera.advance(time, dt, before, d.qpos[q:q+7])
