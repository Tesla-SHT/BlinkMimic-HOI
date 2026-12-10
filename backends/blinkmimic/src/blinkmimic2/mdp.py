"""Analytic MDP heads shared by the simulator and the world model (paper Appendix A).

State tuple ``S = (p, R, v, w, q, qd)``: root position, rotation matrix, world linear/angular
velocity of the root link frame, joint positions and velocities. ``J`` is the number of joints.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .kinematics import Kinematics
from .motion import CONTROL_DT, MotionLib
from .rotations import mat_to_6d, mm3, mv3, quat_to_mat, mat_to_quat, rot_angle_sq, yaw_mat
from .sensing import SensingCfg, obs_noise


def state_dim(J: int, objects=False) -> int:
    return 13 + 2*J + 13*objects


def obs_dim(J: int) -> int:
    return J + J + 3 + 3 + J + 6


def obs_scale(J: int) -> torch.Tensor:
    # normalization of the obs before the policy (qd and angular velocity are large)
    return torch.cat(
        (torch.ones(J), torch.full((J,), 0.1), torch.full((3,), 0.25), torch.ones(3), torch.ones(J), torch.ones(6))
    )


CONTACT_Z = 0.045  # ankle-roll link origin height below which a foot counts as in contact
MAX_STEP_REWARD = (4 * 1.0 + 2 * 0.5) * CONTROL_DT


@dataclass
class RewardCfg:
    body_pos_std: float = 0.3
    body_ori_std: float = 0.4
    body_linvel_std: float = 1.0
    body_angvel_std: float = 3.14
    root_pos_std: float = 0.3
    root_ori_std: float = 0.4
    w_action_rate: float = -0.1
    w_joint_limit: float = -2.0
    soft_limit_factor: float = 0.9
    term_height: float = 0.25
    term_tilt: float = 0.8


def flatten_state(S) -> torch.Tensor:
    p, R, v, w, q, qd = S[:6]
    fields = (p, mat_to_quat(R), v, w, q, qd)
    if len(S) > 6:
        op, oR, ov, ow = S[6:10]
        fields += (op, mat_to_quat(oR), ov, ow)
    return torch.cat(fields, -1)


def unflatten_state(x: torch.Tensor):
    if x.shape[-1] == 132:
        return (*unflatten_state(x[..., :119]), x[...,119:122], quat_to_mat(x[...,122:126]),
                x[...,126:129], x[...,129:132])
    J = (x.shape[-1] - 13) // 2
    return x[..., 0:3], quat_to_mat(x[..., 3:7]), x[..., 7:10], x[..., 10:13], x[..., 13 : 13 + J], x[..., 13 + J :]


def invariant_features(S) -> torch.Tensor:
    """Heading- and position-invariant state features: height, tilt (6D), body-frame velocities, joints."""
    p, R, v, w, q, qd = S[:6]
    H = yaw_mat(R)
    Rt = R.transpose(-1, -2)
    return torch.cat(
        (
            p[..., 2:3],
            mat_to_6d(mm3(H.transpose(-1, -2), R)),
            mv3(Rt, v),
            mv3(Rt, w),
            q,
            qd,
        ),
        -1,
    )


def inv_dim(J: int) -> int:
    return 1 + 6 + 3 + 3 + J + J



class MDP:
    max_step_reward = MAX_STEP_REWARD

    def __init__(self, kin: Kinematics, motion: MotionLib, default_q: torch.Tensor, xi_dim: int,
                 sensing: SensingCfg = SensingCfg(), cfg: RewardCfg = RewardCfg()):  # fmt: skip
        self.kin, self.motion, self.cfg = kin, motion, cfg
        self.default_q = default_q
        mid, half = (kin.q_lo + kin.q_hi) / 2, (kin.q_hi - kin.q_lo) / 2
        self.soft_lo, self.soft_hi = mid - half * cfg.soft_limit_factor, mid + half * cfg.soft_limit_factor
        dev = default_q.device
        robot = kin.robot
        J = robot.num_joints
        self.num_j = J
        self.obs_dim, self.xi_dim = obs_dim(J), xi_dim
        self.critic_extra = J + len(kin.tracked_idx) * 3 + 3 + 6 + self.xi_dim
        self.obs_noise = obs_noise(sensing, J).to(dev)
        self.obs_scale = obs_scale(J).to(dev)
        # contact reward (training only): tracked-body indices of the feet, set by the trainer
        self.feet: list[int] = []
        self.control = None
        if robot.physical:
            from motion_tools.hoi_control import HoiControl
            self.control = HoiControl(robot.physical, robot.sim_joint_names, dev)
            self.active = torch.tensor([robot.sim_joint_names.index(n) for n in robot.action_joint_names], device=dev)
            self.velocity = [robot.sim_joint_names.index(n) for n in robot.velocity_obs_names]
            self.torso_id = robot.tracked_bodies.index("torso_link")
            self.tips = [i for i,n in enumerate(robot.tracked_bodies) if n.startswith(("L_", "R_"))]
            self.wrists = [robot.tracked_bodies.index(("left" if robot.tracked_bodies[i].startswith("L_")
                           else "right")+"_wrist_yaw_link") for i in self.tips]
            self.obs_dim = 2*len(self.active)+len(self.velocity)+15
            self.obs_noise = obs_noise(sensing,len(self.active),len(self.velocity),9).to(dev)
            self.obs_scale = torch.cat((torch.ones(len(self.active)), torch.full((len(self.velocity),), .1),
                                        torch.full((3,), .25), torch.ones(3 + len(self.active) + 9))).to(dev)
            self.soft_lo, self.soft_hi = torch.tensor([robot.physical["soft_joint_pos_limits"][
                robot.physical["simulation_joint_names"].index(n)] for n in robot.sim_joint_names],
                device=dev).T

    def initial_action(self, q):
        if self.control:
            return (q[..., self.active] - self.control.offset) / self.control.scale
        return torch.zeros_like(q)

    def applied_action(self, raw, previous):
        return self.control.shape(raw, previous)[1] if self.control else raw

    # ---------------- observation ----------------
    def obs(self, S, a_prev, xi, f) -> torch.Tensor:
        """Noise-free proprioceptive observation (+ reference-relative root orientation)."""
        p, R, v, w, q, qd = S[:6]
        Rt = R.transpose(-1, -2)
        dq0 = xi[..., 1 : 1 + q.shape[-1]]
        g_b = -R[..., 2, :]  # R^T (0,0,-1)
        if self.control:
            tp, tR = self.kin.torso(p, R, q)
            inverse = tR.transpose(-1,-2)
            ref_p = self.motion.body_p[f, self.torso_id]
            ref_R = self.motion.body_R[f, self.torso_id]
            observation = torch.cat((q[...,self.active] - self.default_q - dq0[...,self.active],
                              qd[...,self.velocity], mv3(Rt,w), g_b, a_prev,
                              mv3(inverse, ref_p-tp), mat_to_6d(mm3(inverse,ref_R))), -1)
            if len(S) > 6:
                def relative(pos, rot):
                    return torch.cat((mv3(inverse, pos-tp), mat_to_6d(mm3(inverse, rot))), -1)
                measured = relative(S[6], S[7])
                rp, rR = self.motion.basket[:2]
                reference = relative(rp[f], rR[f])
                observation = torch.cat((observation, measured, reference, measured-reference), -1)
            return observation
        rel = mat_to_6d(mm3(Rt, self.motion.root_R[f]))
        return torch.cat((q - self.default_q - dq0, qd, mv3(Rt, w), g_b, a_prev, rel), -1)

    def add_noise(self, o: torch.Tensor) -> torch.Tensor:
        return o + (2 * torch.rand_like(o) - 1) * self.obs_noise

    # ---------------- reward / termination ----------------
    def reward(self, S, f, a, a_prev, terms: bool = False, w_contact: float = 0.0):
        """Per-step reward (already multiplied by dt) comparing S with reference frame f.

        ``w_contact`` > 0 adds a contact term: a smooth foot-contact indicator (ankle-roll
        origin below 4.5 cm) matched to the reference's contact state, plus low horizontal foot speed while
        the reference foot is down. Evaluation keeps ``w_contact = 0``, i.e. the paper's reward."""
        c, m = self.cfg, self.motion
        p, R, v, w, q, qd = S[:6]
        bp, bR, bv, bw = self.kin.forward(p, R, v, w, q, qd)
        rbp, rbR, rbv, rbw = m.ref_bodies(f)
        rp, rR = m.root_p[f], m.root_R[f]
        # reference bodies re-anchored to the robot's root (xy + yaw), as in BeyondMimic
        dR = yaw_mat(mm3(R, rR.transpose(-1, -2)))
        anchor = torch.cat((p[..., :2], rp[..., 2:3]), -1)
        ref_bp = anchor.unsqueeze(-2) + mv3(dR.unsqueeze(-3), rbp - rp.unsqueeze(-2))
        ref_bR = mm3(dR.unsqueeze(-3), rbR)
        e_pos = ((ref_bp - bp) ** 2).sum(-1).mean(-1)
        e_ori = rot_angle_sq(ref_bR, bR).mean(-1)
        e_lv = ((rbv - bv) ** 2).sum(-1).mean(-1)
        e_av = ((rbw - bw) ** 2).sum(-1).mean(-1)
        e_rp = ((rp - p) ** 2).sum(-1)
        e_ro = rot_angle_sq(rR, R)
        r_track = (
            torch.exp(-e_pos / c.body_pos_std**2)
            + torch.exp(-e_ori / c.body_ori_std**2)
            + torch.exp(-e_lv / c.body_linvel_std**2)
            + torch.exp(-e_av / c.body_angvel_std**2)
            + 0.5 * torch.exp(-e_rp / c.root_pos_std**2)
            + 0.5 * torch.exp(-e_ro / c.root_ori_std**2)
        )
        if self.control:
            def wrist_frame(pos, rot):
                return mv3(rot[...,self.wrists,:,:].transpose(-1,-2), pos[...,self.tips,:]-pos[...,self.wrists,:])
            e_tip = (wrist_frame(bp,bR) - wrist_frame(rbp,rbR)).square().sum(-1).mean(-1)
            e_joint = (q[...,self.active] - m.q[f][...,self.active]).square().mean(-1)
            target = self.control.offset + self.control.scale*a
            target_error = (target - m.q[f][...,self.active]).square().mean(-1)
            if len(S) == 6:
                r_track = (.8*r_track + .5*torch.exp(-e_joint/.2**2) + .5*torch.exp(-e_tip/.03**2)
                           - 4*target_error)
            else:
                wrist = self.both_wrists
                def wrist_pose(pos, rot, origin, axes):
                    inverse = axes[...,wrist,:,:].transpose(-1,-2)
                    return mv3(inverse, pos.unsqueeze(-2)-origin[...,wrist,:]), mm3(inverse,rot.unsqueeze(-3))
                op, oR = S[6:8]
                ref_p, ref_R = (x[f] for x in m.basket[:2])
                wp, wr = wrist_pose(op, oR, bp, bR)
                rwp, rwr = wrist_pose(ref_p, ref_R, rbp, rbR)
                tip_rot = mm3(bR[...,self.wrists,:,:].transpose(-1,-2), bR[...,self.tips,:,:])
                ref_rot = mm3(rbR[...,self.wrists,:,:].transpose(-1,-2), rbR[...,self.tips,:,:])
                joint_sq = (q - m.q[f]).square()
                body_joint = torch.exp(-joint_sq[...,self.body_cols].mean(-1)/.4**2)
                hand_joint = .3*torch.exp(-joint_sq[...,self.hand_cols].mean(-1)/.5**2)
                tip_pos = .3*torch.exp(-e_tip/.1**2)
                tip_ori = .3*torch.exp(-rot_angle_sq(tip_rot,ref_rot).mean(-1)/.4**2)
                wrist_pos = 1.2*torch.exp(-(wp-rwp).square().sum(-1).mean(-1)/.2**2)
                wrist_ori = torch.exp(-rot_angle_sq(wr,rwr).mean(-1)/.4**2)
                basket_pos = self.basket_position_weight*torch.exp(
                    -(op-ref_p).square().sum(-1)/self.basket_position_variance)
                basket_ori = torch.exp(-rot_angle_sq(oR,ref_R)/.9**2)
                r_track = (.8*r_track - 4*target_error + body_joint + hand_joint + tip_pos + tip_ori
                           + wrist_pos + wrist_ori + basket_pos + basket_ori)
        r_rate = ((a - a_prev) ** 2).sum(-1)
        r_lim = (torch.relu(q - self.soft_hi) + torch.relu(self.soft_lo - q)).sum(-1)
        r = (r_track + c.w_action_rate * r_rate + c.w_joint_limit * r_lim) * CONTROL_DT
        if w_contact > 0:
            fz, rz = bp[..., self.feet, 2], rbp[..., self.feet, 2]
            c_sim = torch.sigmoid((CONTACT_Z - fz) / 0.005)
            rc = getattr(m, "ref_contact", None)  # MotionLib.set_ref_contact, else the fixed 4.5 cm
            c_ref = rc[f] if rc is not None else (rz < CONTACT_Z).float()
            slip = (bv[..., self.feet, :2] ** 2).sum(-1)
            r_contact = (1 - (c_sim - c_ref) ** 2) + c_ref * torch.exp(-slip / 0.3**2)
            r = r + w_contact * r_contact.mean(-1) * CONTROL_DT
        if terms:
            components = {}
            if len(S) > 6 and getattr(self, "log_basket_terms", False):
                components = dict(body_joint=body_joint, hand_joint=hand_joint, tip_pos=tip_pos, tip_ori=tip_ori,
                                  wrist_pos=wrist_pos, wrist_ori=wrist_ori, basket_pos=basket_pos,
                                  basket_ori=basket_ori, target_error=target_error)
            return r, {
                **components, "track": r_track * CONTROL_DT,
                "e_body_pos": e_pos,
                "e_body_ori": e_ori,
                "e_root_pos": e_rp,
                "action_rate": r_rate,
                "joint_limit": r_lim,
            }
        return r

    def termination(self, S, f) -> torch.Tensor:
        p, R = S[0], S[1]
        rp, rR = self.motion.root_p[f], self.motion.root_R[f]
        e_z = (rp[..., 2] - p[..., 2]).abs()
        e_tilt = (rR[..., 2, 2] - R[..., 2, 2]).abs()
        return (e_z > self.cfg.term_height) | (e_tilt > self.cfg.term_tilt)

    def danger(self, S, f) -> torch.Tensor:
        """Danger ratio max(e_z / term_height, e_tilt / term_tilt) of the errors that ``termination`` tests (>= 1:
        terminated)."""
        p, R = S[0], S[1]
        rp, rR = self.motion.root_p[f], self.motion.root_R[f]
        e_z = (rp[..., 2] - p[..., 2]).abs()
        e_tilt = (rR[..., 2, 2] - R[..., 2, 2]).abs()
        return torch.maximum(e_z / self.cfg.term_height, e_tilt / self.cfg.term_tilt)

    def soft_termination(self, S, f, tz: float = 0.02, tt: float = 0.04, scale: float = 1.0) -> torch.Tensor:
        """Differentiable termination probability for imagined rollouts; ``scale`` < 1 tightens both thresholds (train.py
        --imag_term_scale)."""
        p, R = S[0], S[1]
        rp, rR = self.motion.root_p[f], self.motion.root_R[f]
        e_z = (rp[..., 2] - p[..., 2]).abs()
        e_tilt = (rR[..., 2, 2] - R[..., 2, 2]).abs()
        alive = (1 - torch.sigmoid((e_z - scale * self.cfg.term_height) / tz)) * (1 - torch.sigmoid((e_tilt - scale * self.cfg.term_tilt) / tt))
        return 1 - alive

    def critic_features(self, S, f, xi) -> torch.Tensor:
        """Critic input: invariant state, goal, sim context, and robot-vs-reference errors."""
        m = self.motion
        p, R, v, w, q, qd = S[:6]
        H = yaw_mat(R)
        Ht = H.transpose(-1, -2)
        rp, rR = m.root_p[f], m.root_R[f]
        bp = self.kin.forward(p, R, v, w, q, qd)[0]
        dR = yaw_mat(mm3(R, rR.transpose(-1, -2)))
        anchor = torch.cat((p[..., :2], rp[..., 2:3]), -1)
        ref_bp = anchor.unsqueeze(-2) + mv3(dR.unsqueeze(-3), m.ref_bodies(f)[0] - rp.unsqueeze(-2))
        e_body = mv3(Ht.unsqueeze(-3), ref_bp - bp).flatten(-2)
        e_root = mv3(Ht, rp - p)
        rel = mat_to_6d(mm3(R.transpose(-1, -2), rR))
        return torch.cat((invariant_features(S), m.q[f] - q, e_body, e_root, rel, xi), -1)


class BasketMDP(MDP):
    basket_position_weight = 1.2
    basket_position_variance = .15**2
    privileged_dim = 12*16 + 3 + 3 + 2
    max_step_reward = (4. + 1.3 + .6 + 2.2 + 2.2)*CONTROL_DT

    def __init__(self, *args, geometry):
        super().__init__(*args)
        dev = self.default_q.device
        self.obs_dim += 27
        self.obs_noise = torch.cat((self.obs_noise, torch.zeros(27, device=dev)))
        self.obs_scale = torch.cat((self.obs_scale, torch.ones(27, device=dev)))
        self.critic_extra += self.privileged_dim
        robot = self.kin.robot
        self.hand_cols = [robot.sim_joint_names.index(n) for n in robot.action_joint_names if n.startswith(("L_", "R_"))]
        self.body_cols = [robot.sim_joint_names.index(n) for n in robot.action_joint_names if not n.startswith(("L_", "R_"))]
        self.points = [self.kin.body_names.index(n) for n in geometry.points]
        self.both_wrists = [robot.tracked_bodies.index(s+"_wrist_yaw_link") for s in ("left", "right")]
        self.vertices = torch.as_tensor(geometry.vertices, device=dev)
        self.heights = torch.tensor([x or 0. for x in geometry.support_heights], device=dev, dtype=torch.float32)
        self.supports = torch.tensor([x is not None for x in geometry.support_heights], device=dev)

    def privileged(self, S):
        op, oR, ov, ow, contact = S[6:]
        p, R, v, w = self.kin.forward(*S[:6], all_bodies=True)
        inverse = oR.transpose(-1,-2).unsqueeze(-3)
        dp = p[...,self.points,:] - op.unsqueeze(-2)
        dv = v[...,self.points,:] - ov.unsqueeze(-2) - torch.cross(ow.unsqueeze(-2).expand_as(dp), dp, dim=-1)
        points = torch.cat((mv3(inverse,dp), mat_to_6d(mm3(inverse,R[...,self.points,:,:])),
                            mv3(inverse,dv), mv3(inverse,w[...,self.points,:]-ow.unsqueeze(-2)),
                            contact[...,:12,None]), -1)
        bottom = op[...,2:3] + (oR[...,2,:] @ self.vertices.T).amin(-1, keepdim=True)
        gaps = torch.where(self.supports, bottom-self.heights, 0.)
        return torch.cat((points.flatten(-2), gaps, contact[...,14:17], contact[...,12:14]), -1)

    def critic_features(self, S, f, xi):
        return torch.cat((super().critic_features(S,f,xi), self.privileged(S)), -1)

    def basket_errors(self, S, f):
        p, R = self.motion.basket[:2]
        return (S[6]-p[f]).norm(dim=-1), rot_angle_sq(S[7], R[f]).sqrt()

    def object_bottom(self, S):
        return S[6][...,2] + (S[7][...,2,:] @ self.vertices.T).amin(-1)

    def termination(self, S, f):
        ep, er = self.basket_errors(S,f)
        failed = super().termination(S,f) | (ep > .30) | (er > 2.)
        return failed | (self.object_bottom(S) < -.03)

    def danger(self, S, f):
        ep, er = self.basket_errors(S,f)
        ratio = torch.maximum(super().danger(S,f), torch.maximum(ep/.30,er/2.))
        return torch.maximum(ratio, -self.object_bottom(S)/.03)

    def soft_termination(self, S, f, **kw):
        ep, er = self.basket_errors(S,f)
        alive = (1-super().soft_termination(S,f,**kw))*torch.sigmoid((.3-ep)/.02)*torch.sigmoid((2.-er)/.1)
        alive = alive*torch.sigmoid((self.object_bottom(S)+.03)/.004)
        return 1-alive
