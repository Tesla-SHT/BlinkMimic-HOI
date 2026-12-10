"""On-policy PPO on free-basket MuJoCo Warp rollouts. Only the mean actor is deployed."""
import argparse
import csv
from dataclasses import replace
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import mujoco
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import yaml

from .dr import XiLayout
from .env import TrackingSim, capture_control_step, make_sim
from .export_onnx import export_bundle
from .kinematics import Kinematics
from .mdp import BasketMDP
from .motion import CONTROL_DT, TrackingMotionLib
from .networks import Critic, Policy, policy_kwargs, warm_start_actor
from .robot import get_robot
from motion_tools.blink_model import BasketGeometry, HOI_PROFILE, build_hoi_xml
from motion_tools.blink_reference import load_hoi
from motion_tools.hoi_gait import STANCE_LOAD_N
from motion_tools.policy_bundle import canonical_profile, sha256, same_motion_hash


def gae(reward, value, next_value, terminated, truncated, gamma, lam):
    """next_value is evaluated on the physical successor before any reset."""
    delta = reward + gamma * torch.where(terminated, 0., next_value) - value
    carry = torch.zeros_like(delta[0])
    advantage = torch.empty_like(delta)
    for t in reversed(range(len(delta))):
        carry = delta[t] + gamma * lam * torch.where(terminated[t] | truncated[t], 0., carry)
        advantage[t] = carry
    return advantage, value + advantage


def log_prob(action, mean, log_std):
    return (-0.5 * ((action - mean) * (-log_std).exp()).square()
            - log_std - 0.5 * math.log(2 * math.pi)).sum(-1)


def clipped_loss(log_ratio, advantage, value, old_value, returns, clip):
    ratio = log_ratio.exp()
    policy_loss = -torch.minimum(advantage * ratio, advantage * ratio.clamp(1-clip, 1+clip)).mean()
    clipped = old_value + (value - old_value).clamp(-clip, clip)
    value_loss = torch.maximum(F.smooth_l1_loss(value, returns, reduction="none"),
                               F.smooth_l1_loss(clipped, returns, reduction="none")).mean()
    return policy_loss, value_loss


def read_stage3(path, motion_hash):
    if Path(path).suffix != ".pt":
        raise ValueError("Expected a stage 3 no_object checkpoint")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    source = checkpoint["args"]
    if (canonical_profile(source["robot"]) != HOI_PROFILE or source["scene_mode"] != "no_object" or
            source.get("init_from") or source.get("resume") or source.get("rollout_anchor") or
            source.get("anchor_examples") or not source["pi_ref_skip"] or source["hist"] != 10):
        raise ValueError("Expected an independently trained stage 3 no_object actor")
    source_hash = source.get("source_motion_sha256")
    if not source_hash:
        # The original stage 3 checkpoint predates the hash field.
        motion = Path(source["hoi_motion"])
        if motion.name != "motion.npz":
            raise ValueError("Expected the stage 3 source motion.npz")
        source_hash = sha256(motion)
    if not same_motion_hash(source_hash, motion_hash):
        raise ValueError("Stage 3 checkpoint motion mismatch")
    weights = checkpoint["pi"]
    if weights["obs_norm.mean"].shape != (126,) or weights["goal_norm.mean"].shape != (850,):
        raise ValueError("Invalid stage 3 actor layout")
    return {**source, "source_motion_sha256": source_hash}, weights


def actor_for(cfg, robot):
    options = dict(hist=10, pi_ref_skip=True, enc_hidden="512,256,128", dec_hidden="512,256,128")
    weights = None
    if cfg.init_from != "none":
        source, weights = read_stage3(cfg.init_from, cfg.source_motion_sha256)
        options.update({k: source[k] for k in options})
    actor = Policy(153, 940, 41, hist=10, **policy_kwargs(options, robot),
                   enc_hidden=list(map(int, options["enc_hidden"].split(","))),
                   dec_hidden=list(map(int, options["dec_hidden"].split(","))))
    if weights is not None:
        warm_start_actor(actor, weights)
    vars(cfg).update(options)
    return actor


def episode_cap(requested_steps, clip_frames):
    return requested_steps if requested_steps > 0 else clip_frames


def make_env(cfg, robot, directory):
    path = Path(cfg.hoi_motion)
    scene = build_hoi_xml(path.parent, directory, objects=True, contract=robot.physical)
    cpu_model = mujoco.MjModel.from_xml_path(str(scene))
    geometry = BasketGeometry(cpu_model, robot.tracked_bodies)
    kin = Kinematics(robot, "cuda:0")
    motion = TrackingMotionLib.load_paths([path], robot, kin, "cuda:0", objects=True)
    motion.scene_xml = scene
    motion.merge_tail_bins()
    mdp = BasketMDP(kin, motion, torch.tensor(robot.default_joint_pos_list(), device="cuda"),
                    XiLayout(robot, "cuda").dim, robot.sensing, geometry=geometry)
    mdp.log_basket_terms = True
    mdp.basket_position_weight = cfg.basket_position_weight
    mdp.basket_position_variance = cfg.basket_position_sigma**2
    if cfg.sigma_curriculum_updates:
        mdp.basket_position_variance = torch.tensor(mdp.basket_position_variance, device="cuda")
    mdp.reward, mdp.obs = torch.compile(mdp.reward), torch.compile(mdp.obs)
    cfg.resolved_max_episode_steps = episode_cap(cfg.max_episode_steps, motion.num_frames)
    env = TrackingSim(make_sim(robot), cfg.num_envs, robot, motion, mdp, "cuda:0", gamma=cfg.gamma,
                      max_episode_steps=cfg.resolved_max_episode_steps, randomize=False, reset_noise=False,
                      fail_reset=cfg.fail_reset, bin_fix=True)
    env.alloc_uniform = True
    count = round(cfg.num_envs * cfg.first_frame_fraction)
    if count:
        env.set_exam(count, torch.zeros(1, dtype=torch.long, device="cuda"))
    factors = cfg.dr_factors.split(",")
    sensors = set(factors) & {"S","S-delay","S-noise"}
    if sensors or "P" in factors:
        from .hoi_dr import ObjectMeasurements, PelvisPush
        if sensors:
            env.object_camera = ObjectMeasurements(env,sensors.pop(),cfg)
        if "P" in factors:
            ref = load_hoi(path, robot.action_joint_names, robot.physical["command_velocity_joint_names"])
            env.pelvis_push = PelvisPush(env,ref,cfg)
        env.reset_hoi_signals(torch.ones(env.N,device=env.device,dtype=torch.bool))
    if set(factors) & {"M1","M2"}:
        from .hoi_dr import materials
        materials(env, cpu_model.body(geometry.basket).name, factors, cfg)
    if "I" in factors:
        from .hoi_dr import InitialPoses
        ref = load_hoi(path, robot.action_joint_names, robot.physical["command_velocity_joint_names"])
        env.initial_poses = InitialPoses(cpu_model, ref, robot, geometry, cfg.seed, cfg.log_dir, env.device)
        # Exercise both reset paths before capture. The ongoing worlds must retain
        # their complete physical state across a reset of their neighbours.
        ids = torch.arange(env.N, device=env.device)
        env.reset(ids)
        before = env.sim.data.qpos.clone()
        mask = ids % 2 == 0
        env.reset_masked(mask)
        if not torch.equal(before[~mask], env.sim.data.qpos[~mask]) or torch.equal(before[mask], env.sim.data.qpos[mask]):
            raise RuntimeError("I masked reset isolation failed")
    return env


def critic_state(state, mdp):
    p, rot, v, w, q, qd, op, obj_rot, ov, ow, contacts = state
    bottom = op[:, 2:3] + (obj_rot[:, 2, :] @ mdp.vertices.T).amin(-1, keepdim=True)
    gaps = torch.where(mdp.supports, bottom - mdp.heights, 0.)
    return torch.cat((p, rot.flatten(1), v, w, q, qd, op, obj_rot.flatten(1), ov, ow, contacts, gaps), -1)


def support_foot_scores(ankles, targets, approach, desired, contact):
    """Guide the named foot toward its world-space step, then require solver contact."""
    # Labels include soles up to 1 cm above the support surface. Aim through
    # that clearance while support is requested so the reference can bear load.
    delta = ankles - targets
    vertical = delta[..., 2] + .01 * desired
    distance = torch.cat((delta[..., :2], vertical.unsqueeze(-1)), dim=-1).norm(dim=-1)
    alignment = ((torch.exp(-distance/.07) - 2*distance.clamp(max=.6)) * approach).sum(-1)
    agreement = (contact * desired).sum(-1) / desired.sum(-1).clamp_min(1)
    return alignment / approach.sum(-1).clamp_min(1), agreement


def grasp_lift_scores(relative_tips, targets, valid, desired, contacts, rise, ref_rise, body_supported=None,
                      digit_contacts=None):
    """Use object-frame tip annotations and require loaded fingers on an unsupported lift."""
    tip_contact = (contacts[:, 2:12] if digit_contacts is None else digit_contacts).reshape_as(valid)
    distances = (relative_tips - targets).norm(dim=-1)
    alignment = (torch.exp(-distances/.035) * valid).sum((1,2)) / valid.sum((1,2)).clamp_min(1)
    # One thumb and at least one other loaded digit on the same requested hand.
    opposition = tip_contact[:,:,0] * tip_contact[:,:,1:].amax(-1)
    grip = (opposition * desired).sum(-1) / desired.sum(-1).clamp_min(1)
    height_fraction = (rise / ref_rise.clamp_min(.015)).clamp(0.,1.)
    off_support = 1. - contacts[:,14:17].amax(-1)
    if body_supported is not None:
        off_support = off_support * (~body_supported)
    lift = height_fraction * torch.exp(-(rise-ref_rise).abs()/.04) * off_support * grip * (ref_rise > .015)
    return alignment, grip, lift


def opening_stance_cost(phase, joint_delta, target_delta, root_delta, joint_weight):
    joint_cost = ((joint_delta.square() + .25 * target_delta.square()) * joint_weight).mean(-1)
    root_cost = 5. * root_delta.square().sum(-1) + 1.25 * root_delta[..., 2].square()
    return phase * (joint_cost + root_cost)


def foot_reward_terms(impulses, stance, clearance_error, support_impulse):
    total, _, intended, slip_integral = impulses.unbind(-1)
    contact = torch.where(stance, (intended / support_impulse).clamp(max=1.),
                          1. - (total / support_impulse).clamp(max=1.))
    speed = slip_integral / intended.clamp_min(1e-8)
    slip = stance * speed / (.08 + speed)
    swing = (~stance) * (1. - torch.exp(-clearance_error.abs() / .025))
    return .6 * contact.mean(-1), -.4 * slip.mean(-1), -.6 * swing.mean(-1)


def gait_costs(loaded, previous_load, transition_allowed, stance, sole_xy_error,
               leg_action, previous_leg_action, older_leg_action, episode_step):
    # An unplanned transition is a discrete event. Pin and smoothness are cost rates.
    toggles = (loaded != previous_load) & ~transition_allowed
    chatter = toggles.float().mean(-1) * (episode_step > 0)
    distance = sole_xy_error.norm(dim=-1)
    pin = (stance * (distance.square() / (.05 * (.05 + distance))).clamp(max=8.)).mean(-1)
    acceleration = leg_action - 2. * previous_leg_action + older_leg_action
    smooth = acceleration.square().mean(-1).clamp(max=4.) * (episode_step >= 2)
    return chatter, pin, smooth


def reference_swing_bonus(total_impulse, stance, clearance_error):
    """Score every reference swing interval, with zero credit on a loaded sole."""
    unload = (1. - total_impulse / (STANCE_LOAD_N * CONTROL_DT)).clamp(0., 1.)
    height_match = torch.exp(-clearance_error.abs() / .025)
    return ((~stance) * unload * (.5 + .5 * height_match)).mean(-1)


class Collector:
    def __init__(self, cfg, env, actor, critic, log_std):
        self.cfg, self.env = cfg, env
        self.actor, self.critic, self.log_std = actor, critic, log_std
        self.history = torch.zeros(env.N, 10, 153, device=env.device)
        from motion_tools.hoi_contacts import standing_prefix, grasp_sites, digit_columns
        ref, = env.motion.contact_references
        self.desired = torch.as_tensor(ref.primary_hand_contacts(), device=env.device)
        self.release = self.desired.int().cummax(0).values.bool() & ~self.desired
        self.stance = torch.as_tensor(standing_prefix(ref), device=env.device)
        legs = [i for i,n in enumerate(ref.names) if any(k in n for k in ("hip","knee","ankle","waist"))]
        self.leg = torch.tensor(legs,device=env.device)
        gait_legs = [i for i, name in enumerate(env.spec.action_joint_names)
                     if any(joint in name for joint in ("hip_", "knee_", "ankle_"))]
        self.gait_legs = torch.tensor(gait_legs, device=env.device)
        self.older_leg_action = torch.zeros(env.N, len(gait_legs), device=env.device)
        self.previous_foot_load = torch.zeros(env.N, 2, device=env.device, dtype=torch.bool)
        self.leg_weight = torch.tensor([
            1.25 if any(axis in ref.names[i] for axis in ("hip_roll", "knee", "waist")) else 1.
            for i in legs], device=env.device)
        self.leg_ref = torch.as_tensor(ref.q[:,legs], dtype=torch.float32,device=env.device)
        model = mujoco.MjModel.from_xml_path(str(env.motion.scene_xml))
        geometry = BasketGeometry(model,env.spec.tracked_bodies)
        robot_weight = model.body_subtreemass[model.body("pelvis").id]*abs(model.opt.gravity[2])
        self.fixture_scale = float(robot_weight*CONTROL_DT)
        self.primary_scale = float(max(model.body_mass[geometry.basket]*abs(model.opt.gravity[2]),1.)*CONTROL_DT)
        feet = ref.contacts.get("reference_primary_foot_contact")
        self.foot_support = None if feet is None else torch.as_tensor(feet, device=env.device)
        if self.foot_support is not None:
            feet_names = ("left_ankle_roll_link", "right_ankle_roll_link")
            self.ankle_ids = torch.tensor([env.sim.mj_model.body("robot/"+n).id for n in feet_names], device=env.device)
            self.ankle_ref = torch.as_tensor(ref.body_p[:,[ref.body_names.index(n) for n in feet_names]],
                                             dtype=torch.float32, device=env.device)
            preview = F.pad(self.foot_support.float().T[None], (0, 50))
            self.foot_approach = F.max_pool1d(preview, 51, stride=1)[0].T
        # Start rewarding alignment one second before the annotated contact.
        anticipatory = F.pad(self.desired.float().T[None], (0, 50))
        self.approach = F.max_pool1d(anticipatory, 51, stride=1)[0].T
        names = [[side + "_wrist_yaw_link", *(n for n,_ in digit_columns(ref,env.spec.tracked_bodies,side))]
                 for side in ("left","right")]
        names = [n for group in names for n in group]
        self.point_ids = torch.tensor([env.sim.mj_model.body("robot/"+n).id for n in names], device=env.device)
        sites = grasp_sites(model, geometry, ref, env.spec.tracked_bodies) if cfg.grasp_lift_weight and geometry.qadr is not None else None
        self.grasp_tip_ids = None
        if sites is not None:
            digits, targets, offsets, valid = sites
            self.grasp_tip_ids = torch.tensor([env.sim.mj_model.body("robot/"+n).id for n in digits],device=env.device)
            self.tip_targets = torch.as_tensor(targets.reshape(-1,2,5,3),device=env.device)
            self.tip_offsets = torch.as_tensor(offsets,device=env.device)
            self.tip_valid = torch.as_tensor(valid.reshape(-1,2,5),device=env.device)
        self.point_ref = torch.as_tensor(ref.body_p[:, [ref.body_names.index(n) for n in names]],
                                         dtype=torch.float32, device=env.device)
        self.point_ref = (self.point_ref - env.motion.basket[0][:, None]) @ env.motion.basket[1]
        self.arm = torch.tensor([i for i,n in enumerate(env.spec.action_joint_names)
                                 if any(k in n for k in ("shoulder", "elbow", "wrist"))], device=env.device)
        self.arm_ref = torch.as_tensor(ref.q, dtype=torch.float32, device=env.device)[:, self.arm]

    def grasp_alignment(self, state):
        env = self.env
        points = env.sim.data.xpos[:, self.point_ids] - env.scene.env_origins[:, None]
        relative = (points - state[6][:, None]) @ state[7]
        distance = (relative - self.point_ref[env.f]).norm(dim=-1).reshape(env.N, 2, 6).mean(-1)
        phase = self.approach[env.f]
        # A broad linear term provides a signal even when fingers start outside the handle.
        score = (torch.exp(-distance/.07) - 2*distance.clamp(max=.6)) * phase
        return score.sum(-1) / phase.sum(-1).clamp_min(1)

    @torch.no_grad()
    def step(self):
        env = self.env
        f, steps, previous = env.f, env.ep_step, env.a_prev
        obs = env.observe()
        goal = env.motion.goal(f, 10)
        hist = torch.where((steps == 0)[:, None, None], obs[:, None],
                           torch.cat((self.history[:, 1:], obs[:, None]), 1))
        self.history.copy_(hist)
        mean = self.actor(hist, goal)
        raw = mean + self.log_std.exp() * torch.randn_like(mean)
        state = critic_state(env.state(), env.mdp)
        value = self.critic(torch.cat((state, goal), -1))
        out = env.step_core(raw.clamp(-20., 20.))
        # env.f, state and contacts still belong to the ending episode here.
        succ = env.state()
        successor = critic_state(succ, env.mdp)
        next_value = self.critic(torch.cat((successor, env.motion.goal(env.f, 10)), -1))
        ep, er = env.mdp.basket_errors(succ, env.f)
        contact = succ[-1][:, 12:14]
        desired = self.desired[env.f]
        agreement = (contact * desired).mean(-1)
        alignment = self.grasp_alignment(succ)
        if self.foot_support is not None:
            ankles = env.sim.data.xpos[:,self.ankle_ids] - env.scene.env_origins[:,None]
            foot_alignment, foot_agreement = support_foot_scores(
                ankles, self.ankle_ref[env.f], self.foot_approach[env.f], self.foot_support[env.f], succ[-1][:,15:17])
            agreement = agreement + foot_agreement
        targets = env.mdp.control.offset + env.mdp.control.scale * out["a"]
        released_contact = (contact*self.release[env.f]).sum(-1)
        # Integrated normal force normalized by weight gives a duration-sensitive
        # cost. A momentary tap costs one interval, sustained bracing costs each.
        clamp_load = (env.body_load[:,1]/self.primary_scale).clamp(max=3.)
        fixture_load = (env.body_load[:,2]/self.fixture_scale).clamp(max=2.)
        leg_delta = succ[4][:,env.mdp.active][:,self.leg] - self.leg_ref[env.f]
        target_delta = targets[:,self.leg] - self.leg_ref[env.f]
        phase = self.stance[env.f]
        stance_cost = opening_stance_cost(phase, leg_delta, target_delta, succ[0] - env.motion.root_p[env.f],
                                         self.leg_weight)
        stance_penalty = CONTROL_DT * self.cfg.stance_weight * stance_cost
        arm_target_error = (targets[:, self.arm] - self.arm_ref[env.f]).square().mean(-1)
        shaping = (self.cfg.contact_weight * agreement + self.cfg.alignment_weight * alignment
                   - self.cfg.arm_target_weight * arm_target_error - 2.*clamp_load - 5.*fixture_load
                   - 2.*released_contact)
        if self.foot_support is not None:
            shaping = shaping + self.cfg.alignment_weight * foot_alignment
        reward = out["r"] + CONTROL_DT * shaping - stance_penalty - self.cfg.failure_cost * out["term"].float()
        sole = env.sim.data.geom_xpos[:, env.sole_geoms]
        sole_z = (sole[..., 2] - env.sole_offset_z).amin(-1)
        stance = env.foot_target[env.f] >= 0
        contact_term, slip_term, clearance_term = foot_reward_terms(
            env.foot_impulse, stance, sole_z - env.foot_reference_z[env.f],
            .08 * self.fixture_scale)
        foot_scale = CONTROL_DT * self.cfg.foot_reward_weight
        clearance_term = self.cfg.swing_clearance_scale * clearance_term
        foot_reward = foot_scale * (contact_term + slip_term + clearance_term)
        loaded = env.foot_impulse[..., 0] >= STANCE_LOAD_N * CONTROL_DT
        sole_xy = sole[..., :2].mean(-2) - env.scene.env_origins[:, None, :2]
        previous_leg = out["a_prev"][:, self.gait_legs]
        chatter, pin, smooth = gait_costs(
            loaded, self.previous_foot_load, env.foot_transition_window[env.f], stance,
            sole_xy - env.foot_reference_xy[env.f], out["a"][:, self.gait_legs],
            previous_leg, self.older_leg_action, out["ep_step"])
        self.previous_foot_load.copy_(loaded)
        self.older_leg_action.copy_(previous_leg)
        chatter_cost = self.cfg.foot_chatter_weight * chatter
        pin_cost = CONTROL_DT * self.cfg.stance_pin_weight * pin
        smooth_cost = CONTROL_DT * self.cfg.leg_action_smooth_weight * smooth
        swing_bonus = CONTROL_DT * self.cfg.foot_swing_bonus_weight * reference_swing_bonus(
            env.foot_impulse[..., 0], stance, sole_z - env.foot_reference_z[env.f])
        gait_reward = foot_reward - chatter_cost - pin_cost - smooth_cost + swing_bonus
        reward = reward + gait_reward
        done = out["done"]
        metrics = dict(pos_m=ep, ori_rad=er, contact=contact.amax(-1), contact_reward=agreement,
                       grasp_alignment=alignment, arm_target_error=arm_target_error,
                       episode_steps=env.ep_step * done, **out["terms"])
        if self.foot_support is not None:
            metrics.update(foot_alignment=foot_alignment, foot_support_contact=foot_agreement)
        metrics.update(primary_nonhand_N=env.body_load[:,0]/CONTROL_DT, clamp_load=clamp_load,
                       fixture_load=fixture_load, released_contact=released_contact, stance_cost=stance_cost,
                       stance_penalty=stance_penalty, stance_phase=phase)
        metrics.update(foot_contact_reward=foot_scale * contact_term, foot_slip_reward=foot_scale * slip_term,
                       foot_clearance_reward=foot_scale * clearance_term, foot_reward=foot_reward,
                       foot_chatter_cost=chatter_cost, stance_pin_cost=pin_cost,
                       leg_action_smooth_cost=smooth_cost, foot_swing_bonus=swing_bonus, gait_reward=gait_reward)
        if self.grasp_tip_ids is not None:
            tips = env.sim.data.xpos[:,self.grasp_tip_ids] - env.scene.env_origins[:,None]
            rot = env.sim.data.xmat[:,self.grasp_tip_ids].reshape(env.N,-1,3,3)
            tips = tips + (rot @ self.tip_offsets[env.f].unsqueeze(-1)).squeeze(-1)
            local = ((tips-succ[6][:,None]) @ succ[7]).reshape(env.N,2,5,3)
            baseline_z = env.motion.basket[0][0,2]
            alignment, grip, lift = grasp_lift_scores(
                local, self.tip_targets[env.f], self.tip_valid[env.f], desired, succ[-1],
                succ[6][:,2]-baseline_z, env.motion.basket[0][env.f,2]-baseline_z, env.body_load[:,0]>0,
                (env.digit_impulse>0).float())
            reward = reward + CONTROL_DT*self.cfg.grasp_lift_weight*(.5*alignment + grip + 2.*lift)
            metrics.update(digit_alignment=alignment, digit_grasp=grip, grasp_lift=lift)
        if self.cfg.pose_recovery_weight:
            # A broad orientation term retains signal during retract; matching angular
            # velocity also rewards a resting placement through the post-release tail.
            angular_error = (succ[9]-env.motion.basket[3][env.f]).norm(dim=-1)
            pose = (1.+torch.cos(er))*.5 + .5*torch.exp(-angular_error/1.5)
            reward = reward + CONTROL_DT*self.cfg.pose_recovery_weight*pose
            metrics.update(pose_recovery=pose)
        batch = dict(hist=hist, f=out["f"], state=state, raw=raw, mean=mean,
                     logp=log_prob(raw, mean, self.log_std), value=value, next_value=next_value,
                     reward=reward, term=out["term"], trunc=done & ~out["term"])
        # TrackingSim rebinds these buffers. Keep stable addresses across graph replays.
        f.copy_(env.f)
        steps.copy_(env.ep_step)
        previous.copy_(env.a_prev)
        env.f, env.ep_step, env.a_prev = f, steps, previous
        env.step_tail_masked(out)
        return batch, metrics

    def capture(self):
        self.graph, self.warp_graph, self.output = capture_control_step(self.env.sim, self.step)

    def collect(self):
        self.graph.replay()
        return self.output


@torch.no_grad()
def calibrate(collector):
    actor = collector.actor
    env, cfg = collector.env, collector.cfg
    goal = env.motion.goal_table.flatten(1)
    # Calibrate once, then freeze for all PPO likelihood evaluations.
    full = cfg.init_from == "none"
    selected = slice(None) if full else slice(85, None)
    for dest, estimate in ((actor.goal_norm.mean, goal.mean(0)), (actor.goal_norm.var, goal.var(0, unbiased=False))):
        dest.view(10, 94)[:, selected].copy_(estimate.view(10, 94)[:, selected])
    obs, critic_inputs = [], []
    for _ in range(cfg.warmup_steps):
        row, _ = collector.step()
        obs.append(row["hist"][:, -1].clone())
        critic_inputs.append(torch.cat((row["state"], env.motion.goal(row["f"], 10)), -1))
    values = torch.cat(obs)
    selected = slice(None) if full else slice(126, None)
    actor.obs_norm.mean[selected].copy_(values.mean(0)[selected])
    actor.obs_norm.var[selected].copy_(values.var(0, unbiased=False)[selected].clamp_min(0.0025))
    collector.critic.norm.update(torch.cat(critic_inputs))
    collector.critic.norm.var.clamp_min_(0.01)


def update(cfg, actor, critic, log_std, optimizer, buffer, goals):
    old_std = log_std.detach().clone()
    adv, target = gae(*(buffer[k] for k in ("reward", "value", "next_value", "term", "trunc")), cfg.gamma, cfg.lam)
    adv = (adv.flatten() - adv.mean()) / adv.std(unbiased=False).clamp_min(1e-8)
    target = target.flatten()
    data = {k: v.flatten(0, 1) for k, v in buffer.items()}
    lr = optimizer.param_groups[0]["lr"]
    metrics = []
    params = [*actor.parameters(), log_std]
    for _ in range(cfg.epochs):
        order = torch.randperm(len(adv), device=adv.device)
        for idx in order.tensor_split(cfg.minibatches):
            goal = goals[data["f"][idx]].flatten(1)
            mean = actor(data["hist"][idx], goal)
            value = critic(torch.cat((data["state"][idx], goal), -1))
            log_ratio = log_prob(data["raw"][idx], mean, log_std) - data["logp"][idx]
            policy_loss, value_loss = clipped_loss(log_ratio, adv[idx], value, data["value"][idx], target[idx], cfg.clip)
            with torch.no_grad():
                kl = (log_std - old_std + 0.5 * ((2*(old_std-log_std)).exp() - 1 +
                      ((data["mean"][idx] - mean) / log_std.exp()).square())).sum(-1).mean()
                value_kl = kl.item()
                if value_kl > 2 * cfg.target_kl:
                    lr = max(1e-6, lr / 1.5)
                elif 0 < value_kl < cfg.target_kl / 2:
                    lr = min(1e-3, lr * 1.5)
                optimizer.param_groups[0]["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            (policy_loss + value_loss).backward()
            norm = nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)
            nn.utils.clip_grad_norm_(critic.parameters(), cfg.max_grad_norm)
            # Limit the first Adam displacement too. Migrated small-variance observation
            # columns can make a nominal 3e-4 update many Gaussian standard deviations.
            before = [p.detach().clone() for p in params]
            optimizer.step()
            with torch.no_grad():
                sample = slice(0, min(512, len(idx)))
                new_mean = actor(data["hist"][idx[sample]], goal[sample])
                step_kl = (0.5 * ((new_mean - mean[sample]) / log_std.exp()).square().sum(-1)).mean()
                fraction = (cfg.target_kl / (4 * step_kl.clamp_min(1e-12))).sqrt().clamp(max=1)
                torch._foreach_lerp_(params, before, 1 - fraction)
                if fraction.item() < 0.5:
                    lr = max(1e-6, lr * fraction.item())
                    optimizer.param_groups[0]["lr"] = lr
                log_std.clamp_(math.log(cfg.min_std), math.log(cfg.max_std))
            metrics.append(torch.stack((kl, policy_loss.detach(), value_loss.detach(), norm)))
    return torch.stack(metrics).mean(0).tolist(), lr


def train(cfg):
    from . import rotations
    start = time.monotonic()
    path = Path(cfg.log_dir)
    path.mkdir(parents=True, exist_ok=True)
    if (path / "metrics.csv").exists() or (path / "exported").exists():
        raise FileExistsError(f"Choose a fresh run directory: {path}")
    torch.manual_seed(cfg.seed)
    torch.set_float32_matmul_precision("high")
    rotations.ELEMENTWISE = True
    cfg.source_motion_sha256 = sha256(Path(cfg.hoi_motion))
    cfg.robot, cfg.scene_mode = HOI_PROFILE, "object"
    # A pyramidal condim=4 contact consumes six constraint rows, in addition
    # to the robot's joint limits and mimic equalities. Reserve headroom for both.
    robot = replace(get_robot(HOI_PROFILE, cfg.hoi_motion), nconmax=128, njmax=1024, solver=(10,20,1e-8,35))
    actor = actor_for(cfg, robot).cuda()
    with TemporaryDirectory() as tmp, (path / "metrics.csv").open("x") as stream:
        env = make_env(cfg, robot, tmp)
        print(f"Warp constraint capacity: {env.sim.wp_data.njmax} rows per world", flush=True)
        (path / "args.json").write_text(json.dumps(vars(cfg), indent=2))
        print(f"Warp EPA horizon capacity: {env.epa_horizon} edges", flush=True)
        critic = Critic(critic_state(env.state(), env.mdp).shape[1] + 940).cuda()
        log_std = nn.Parameter(torch.full((41,), math.log(cfg.init_std), device="cuda"))
        optimizer = torch.optim.Adam([{"params": [*actor.parameters(), log_std]}, {"params": critic.parameters()}],
                                     lr=cfg.lr, fused=True)
        collector = Collector(cfg, env, actor, critic, log_std)
        calibrate(collector)
        collector.capture()
        batch, metrics = collector.output
        buffer = {k: v.new_empty((cfg.rollout_steps, *v.shape)) for k, v in batch.items()}
        writer = None
        for iteration in range(1, cfg.iterations + 1):
            sigma = cfg.basket_position_sigma
            if cfg.sigma_curriculum_updates:
                fraction = min(1., max(0., (iteration/cfg.sigma_curriculum_updates-.25)/.45))
                sigma += (.06 - sigma)*fraction
                env.mdp.basket_position_variance.fill_(sigma**2)
            torch.cuda.synchronize()
            t0 = time.monotonic()
            sums = []
            for t in range(cfg.rollout_steps):
                batch, metrics = collector.collect()
                for key, dest in buffer.items():
                    dest[t].copy_(batch[key])
                sums.append(torch.stack([x.float().mean() for x in metrics.values()]))
            torch.cuda.synchronize()
            rollout_time = time.monotonic() - t0
            losses, lr = update(cfg, actor, critic, log_std, optimizer, buffer, env.motion.goal_table)
            steps = cfg.num_envs * cfg.rollout_steps
            ends = (buffer["term"] | buffer["trunc"]).float().mean().item()
            means = dict(zip(metrics, torch.stack(sums).mean(0).tolist(), strict=True))
            episode_sum = means.pop("episode_steps")
            row = dict(iteration=iteration, steps=iteration*steps, wall_s=time.monotonic()-start,
                       rollout_sps=steps/rollout_time, train_sps=steps/(time.monotonic()-t0),
                       episode_length=episode_sum/ends if ends else None, term_rate=buffer["term"].float().mean().item(),
                       basket_position_sigma=sigma, kl=losses[0], policy_loss=losses[1], value_loss=losses[2], grad_norm=losses[3],
                       std=log_std.exp().mean().item(), lr=lr, reward=buffer["reward"].mean().item(), **means)
            if not all(v is None or math.isfinite(v) for v in row.values()):
                raise FloatingPointError(f"Nonfinite training metric at iteration {iteration}")
            if env.overflow.any().item():
                raise RuntimeError(f"Warp capacity overflow: {env.overflow.unique().tolist()}")
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
            stream.flush()
            if iteration == 1 or iteration % 10 == 0:
                print(json.dumps(row), flush=True)
            if iteration == cfg.iterations or iteration % cfg.ckpt_every == 0:
                if env.pelvis_push is not None:
                    p = env.pelvis_push
                    if p.applied.any() or p.max_force_error.any():
                        raise RuntimeError("Pelvis force readback or clear failed")
                    np.savez_compressed(path/"push_readback.npz",sample_frame=p.frame.cpu().numpy(),
                           force=p.force.cpu().numpy(),episode_impulse=p.integral.cpu().numpy(),
                           nonzero_substeps=p.total_substeps.cpu().numpy())
                if env.object_camera is not None:
                    c = env.object_camera
                    if (c.max_age > c.hi+1/30+1e-6).any():
                        raise RuntimeError("Stale object camera sample")
                    np.savez_compressed(path/"camera_readback.npz",delay=c.delay.cpu().numpy(),
                            max_age=c.max_age.cpu().numpy(),updates=c.updates.cpu().numpy())
                if hasattr(env,"material_readback"):
                    scales, actual = env.material_readback
                    seen = actual > 0
                    if not seen.any(dim=0).all():
                        raise RuntimeError("Missing real hand/object or support/object friction readback")
                    torch.testing.assert_close(actual[seen], scales[seen])
                    np.savez_compressed(path/"friction_readback.npz",scales=scales.cpu().numpy(),actual=actual.cpu().numpy())
                tmp_ckpt = path / "actor.tmp"
                torch.save(dict(pi=actor.state_dict(), iteration=iteration, args=vars(cfg),
                                log_std=log_std.detach(), wall_time=row["wall_s"]), tmp_ckpt)
                tmp_ckpt.replace(path / f"ckpt_{iteration:06d}.pt")
        export_bundle(actor, robot, cfg.hoi_motion, path / "exported", env.motion.goal_table.cpu().numpy())
        summary = dict(seconds=time.monotonic()-start, steps=row["steps"], peak_torch_mib=torch.cuda.max_memory_allocated()/2**20,
                       gpu=torch.cuda.get_device_name(), init_sha256=sha256(Path(cfg.init_from)) if cfg.init_from != "none" else None)
        (path / "timing.json").write_text(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    default_path = Path(__file__).resolve().parents[4] / "configs/training/blink_hoi_ppo.yaml"
    parser.add_argument("--preset", default=str(default_path))
    preset, _ = parser.parse_known_args()
    defaults = yaml.safe_load(default_path.read_text())
    overrides = yaml.safe_load(Path(preset.preset).read_text())
    if not isinstance(overrides, dict) or overrides.keys() - defaults.keys():
        parser.error("Unknown keys in Warp PPO preset")
    parser.add_argument("--hoi_motion", required=True)
    parser.add_argument("--log_dir", required=True)
    parser.add_argument("--init_from", default="none")
    for key, value in defaults.items():
        parser.add_argument("--" + key, default=type(value)(overrides.get(key, value)), type=type(value))
    cfg = parser.parse_args()
    if any(not math.isfinite(v) or v < 0 for v in (cfg.grasp_lift_weight, cfg.pose_recovery_weight,
                                                   cfg.stance_weight, cfg.foot_reward_weight, cfg.swing_clearance_scale,
                                                   cfg.foot_chatter_weight, cfg.stance_pin_weight, cfg.leg_action_smooth_weight,
                                                   cfg.foot_swing_bonus_weight)):
        parser.error("Invalid grasp, recovery, stance or foot reward weight")
    factors = cfg.dr_factors.split(",")
    if (len(factors) != len(set(factors)) or set(factors)-{"off","I","M1","M2","S","S-delay","S-noise","P"} or
            len(set(factors) & {"S","S-delay","S-noise"})>1 or
            ("off" in factors and len(factors)>1)):
        parser.error("Unknown HOI DR factor")
    if not 0 < cfg.mass_half_range < 1 or not 0 < cfg.friction_half_range < 1:
        parser.error("Invalid mass or friction half range")
    if not (0 < cfg.push_min_N <= cfg.push_max_N and 0 <= cfg.camera_pos_std and
            0 <= cfg.camera_angle_deg and 0 <= cfg.camera_delay_min <= cfg.camera_delay_max <= .06):
        parser.error("Invalid push or camera distribution")
    if (not math.isfinite(cfg.basket_position_weight) or cfg.basket_position_weight <= 0
            or not math.isfinite(cfg.basket_position_sigma) or cfg.basket_position_sigma <= 0
            or cfg.sigma_curriculum_updates < 0):
        parser.error("Invalid basket position reward or curriculum")
    if min(cfg.num_envs, cfg.iterations, cfg.epochs, cfg.minibatches, cfg.rollout_steps, cfg.ckpt_every, cfg.warmup_steps) < 1:
        parser.error("Training dimensions must be positive")
    if not (0 < cfg.min_std <= cfg.init_std <= cfg.max_std and cfg.minibatches <= cfg.rollout_steps*cfg.num_envs
            and 0 <= cfg.first_frame_fraction <= 1 and 0 <= cfg.fail_reset < 1):
        parser.error("Invalid exploration, minibatch or sampling configuration")
    if not (0 < cfg.clip < 1 and 0 < cfg.gamma <= 1 and 0 <= cfg.lam <= 1 and
            cfg.target_kl > 0 and cfg.lr > 0 and cfg.max_grad_norm > 0):
        parser.error("Invalid PPO discount or update parameters")
    train(cfg)


if __name__ == "__main__":
    main()
