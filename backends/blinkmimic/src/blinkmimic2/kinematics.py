"""Differentiable forward kinematics of the robot in torch, built from its MJCF.

The same FK computes tracked-body poses and velocities for the reference motion, for logged
simulator states, and for world-model predictions, so the analytic reward head matches the
reward the simulator transitions are labeled with.
"""

from __future__ import annotations

import mujoco
import numpy as np
import torch

from .robot import RobotSpec
from .rotations import axis_angle_to_mat, mm3, mv3, quat_to_mat


class Kinematics:
    def __init__(self, robot: RobotSpec, device: str):
        m = mujoco.MjModel.from_xml_path(robot.mjcf_path)
        self.device = device
        self.robot = robot
        tracked = robot.tracked_bodies
        jname_to_idx = {n: i for i, n in enumerate(robot.sim_joint_names)}
        # moving bodies in tree order (mujoco orders parents before children)
        bodies, parent, joint_idx, axes, offs_p, offs_R = [], [], [], [], [], []
        mj_to_local = {}
        root = m.body("pelvis").id
        for b in range(1, m.nbody):
            name = m.body(b).name
            if b != root and m.body_parentid[b] not in mj_to_local:
                continue
            jid = m.body_jntadr[b] if m.body_jntnum[b] else None
            mj_to_local[b] = len(bodies)
            bodies.append(name)
            if jid is not None and m.jnt_type[jid] == mujoco.mjtJoint.mjJNT_FREE:
                parent.append(-1)
                joint_idx.append(-1)
            else:
                pb = m.body_parentid[b]
                parent.append(mj_to_local[pb])
                joint_idx.append(-1 if jid is None else jname_to_idx[m.joint(jid).name])
            axes.append(np.zeros(3) if jid is None else m.jnt_axis[jid].copy())
            offs_p.append(m.body_pos[b].copy())
            offs_R.append(m.body_quat[b].copy())
        self.body_names = bodies
        self.parent = parent
        self.joint_idx = joint_idx
        self.axes = torch.tensor(np.array(axes), dtype=torch.float32, device=device)
        self.off_p = torch.tensor(np.array(offs_p), dtype=torch.float32, device=device)
        self.off_R = quat_to_mat(torch.tensor(np.array(offs_R), dtype=torch.float32, device=device))
        self.tracked_idx = [bodies.index(n) for n in tracked]
        self.num_bodies = len(bodies)
        self.torso_chain = []
        if robot.physical:
            i = bodies.index("torso_link")
            while parent[i] >= 0:
                self.torso_chain.insert(0, i)
                i = parent[i]
            # Compose all children at a given depth in one batched operation.
            levels = [[0]]
            while children := [i for i, par in enumerate(parent) if par in levels[-1]]:
                levels.append(children)
            self.levels = [(ids, [parents.index(parent[i]) for i in ids])
                           for parents, ids in zip(levels, levels[1:])]
            order = sum(levels, [])
            self.order = [order.index(i) for i in range(len(bodies))]
            self.columns = torch.tensor([max(0,j) for j in joint_idx], device=device)
            self.moving = torch.tensor([j >= 0 for j in joint_idx], device=device)
        # joint limits (in joint_names order)
        lo, hi = np.zeros(robot.num_joints), np.zeros(robot.num_joints)
        for j in range(m.njnt):
            n = m.joint(j).name
            if n in jname_to_idx:
                lo[jname_to_idx[n]], hi[jname_to_idx[n]] = m.jnt_range[j]
        self.q_lo = torch.tensor(lo, dtype=torch.float32, device=device)
        self.q_hi = torch.tensor(hi, dtype=torch.float32, device=device)

    def forward(self, p, R, v, w, q, qd, all_bodies: bool = False):
        """Tracked-body world positions, rotations, linear (link-origin) and angular velocities.

        Args:
            p, R, v, w: root position (B,3), rotation (B,3,3), world lin/ang velocity (B,3).
            q, qd: joint positions/velocities (B,J) in joint_names order.
        """
        if self.robot.physical:
            return self._batched(p, R, v, w, q, qd, all_bodies)
        P, Rs, V, W = [None] * self.num_bodies, [None] * self.num_bodies, [None] * self.num_bodies, [None] * self.num_bodies
        for i in range(self.num_bodies):
            par = self.parent[i]
            if par < 0:
                P[i], Rs[i], V[i], W[i] = p, R, v, w
                continue
            j = self.joint_idx[i]
            Rp = Rs[par]
            pi = P[par] + mv3(Rp, self.off_p[i])
            R_off = mm3(Rp, self.off_R[i])
            if j < 0:
                P[i], Rs[i], W[i] = pi, R_off, W[par]
                V[i] = V[par] + torch.cross(W[par], pi - P[par], dim=-1)
                continue
            Ri = mm3(R_off, axis_angle_to_mat(self.axes[i], q[..., j]))
            axis_w = mv3(R_off, self.axes[i])
            wi = W[par] + axis_w * qd[..., j : j + 1]
            vi = V[par] + torch.cross(W[par], pi - P[par], dim=-1)
            P[i], Rs[i], V[i], W[i] = pi, Ri, vi, wi
        idx = range(self.num_bodies) if all_bodies else self.tracked_idx
        return (
            torch.stack([P[i] for i in idx], -2),
            torch.stack([Rs[i] for i in idx], -3),
            torch.stack([V[i] for i in idx], -2),
            torch.stack([W[i] for i in idx], -2),
        )

    def torso(self, p, R, q):
        for i in self.torso_chain:
            p = p + mv3(R, self.off_p[i])
            R = mm3(mm3(R, self.off_R[i]), axis_angle_to_mat(self.axes[i], q[...,self.joint_idx[i]]))
        return p, R

    def _batched(self, p, R, v, w, q, qd, all_bodies):
        local = mm3(self.off_R, axis_angle_to_mat(self.axes, q[...,self.columns]*self.moving))
        joint_w = mv3(self.off_R, self.axes)*qd[...,self.columns,None]
        P, Rs, V, W = [p.unsqueeze(-2)], [R.unsqueeze(-3)], [v.unsqueeze(-2)], [w.unsqueeze(-2)]
        for ids, parents in self.levels:
            Rp, wp = Rs[-1][...,parents,:,:], W[-1][...,parents,:]
            delta = mv3(Rp, self.off_p[ids])
            P.append(P[-1][...,parents,:] + delta)
            Rs.append(mm3(Rp, local[...,ids,:,:]))
            V.append(V[-1][...,parents,:] + torch.cross(wp, delta, dim=-1))
            W.append(wp + mv3(Rp, joint_w[...,ids,:]))
        take = self.order if all_bodies else [self.order[i] for i in self.tracked_idx]
        return (torch.cat(P,-2)[...,take,:], torch.cat(Rs,-3)[...,take,:,:],
                torch.cat(V,-2)[...,take,:], torch.cat(W,-2)[...,take,:])
