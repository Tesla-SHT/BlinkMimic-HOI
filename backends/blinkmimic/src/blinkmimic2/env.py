"""Motion-tracking simulator on mjlab (MuJoCo-Warp).

The environment is a thin batched wrapper: it applies the joint setpoint, steps MuJoCo-Warp, labels
the transition with the analytic reward/termination of :mod:`blinkmimic2.mdp`, and resets episodes to
reference-motion states drawn by return-based bin sampling (paper Appendix D.1). Domain randomization
(:mod:`blinkmimic2.dr`) and the policy's sensing (:mod:`blinkmimic2.sensing`) follow ``RobotSpec``.
"""

from __future__ import annotations

import torch
import mujoco_warp as mjwarp
import warp as wp
from mjlab.entity.data import EntityData
from mjlab.utils.lab_api.math import quat_apply_inverse
from mjlab.scene import Scene, SceneCfg
from mjlab.sim import MujocoCfg, Simulation, SimulationCfg
from mjlab.terrains import TerrainEntityCfg

from .dr import DomainRandomizer, XiLayout
from .mdp import MDP, flatten_state
from .motion import CONTROL_DT, MotionLib
from .robot import RobotSpec
from .rotations import mat_to_quat, quat_to_mat, so3_exp
from .sensing import ObsPipeline


# A python scalar written through a tensor index (x[ids] = 0.0) is copied host-to-device from pageable memory, which
# synchronizes the stream: 13 of the 14 host syncs per training step came from the reset path.
# The same writes with a device-side 0-dim value do not synchronize and give identical values.
def _dev_scalar(t: torch.Tensor, v):
    return torch.full((), v, dtype=t.dtype, device=t.device)


def _clear_state(self, env_ids=None) -> None:  # mjlab EntityData.clear_state without host syncs
    if self.is_actuated:
        env_ids = self._resolve_env_ids(env_ids)
        for t in (self.joint_pos_target, self.joint_vel_target, self.joint_effort_target, self.tendon_len_target,
                  self.tendon_vel_target, self.tendon_effort_target, self.site_effort_target):  # fmt: skip
            t[env_ids] = _dev_scalar(t, 0.0)


def _sim_reset(self, env_ids=None) -> None:  # mjlab Simulation.reset without host syncs
    with wp.ScopedDevice(self.wp_device):
        if env_ids is None:
            self._reset_mask.fill_(True)
        else:
            self._reset_mask.fill_(False)
            self._reset_mask[env_ids] = _dev_scalar(self._reset_mask._tensor, True)
        if self.use_cuda_graph and self.reset_graph is not None:
            wp.capture_launch(self.reset_graph)
        else:
            mjwarp.reset_data(self.wp_model, self.wp_data, reset=self._reset_mask_wp)


EntityData.clear_state, Simulation.reset = _clear_state, _sim_reset

DECIMATION = 4  # 4 physics substeps of 5 ms per 50 Hz control step
PHYSICS_DT = CONTROL_DT / DECIMATION


@wp.func
def _point_velocity(velocity: wp.spatial_vector, offset: wp.vec3):
    return wp.spatial_bottom(velocity) + wp.cross(wp.spatial_top(velocity), offset)


@wp.kernel
def _sole_impulse(ncon: wp.array[int], pairs: wp.array[wp.vec2i], worlds: wp.array[int],
                  positions: wp.array[wp.vec3], axes: wp.array[wp.mat33], forces: wp.array[wp.spatial_vector],
                  feet: wp.array[int], surfaces: wp.array[int], geom_body: wp.array[int], roots: wp.array[int],
                  cvel: wp.array2d[wp.spatial_vector], com: wp.array2d[wp.vec3], frames: wp.array[wp.int64],
                  targets: wp.array2d[int], dt: float, totals: wp.array3d[float]):
    i = wp.tid()
    if i >= ncon[0]:
        return
    a, b = pairs[i][0], pairs[i][1]
    normal = axes[i][0]
    first_is_foot = feet[a] >= 0
    side = wp.where(first_is_foot, feet[a], feet[b])
    surface = wp.where(first_is_foot, surfaces[b], surfaces[a])
    upward = wp.where(first_is_foot, -normal[2], normal[2])
    impulse = forces[i][0] * dt
    if side < 0 or surface < 0 or upward <= 0.5 or impulse <= 0.0:
        return
    w = worlds[i]
    ba, bb = geom_body[a], geom_body[b]
    relative = (_point_velocity(cvel[w,ba], positions[i] - com[w,roots[ba]]) -
                _point_velocity(cvel[w,bb], positions[i] - com[w,roots[bb]]))
    slip = wp.length(relative - wp.dot(relative, normal) * normal)
    wp.atomic_add(totals, w, side, 0, impulse)
    wp.atomic_add(totals, w, side, 1, impulse * slip)
    if surface == targets[int(frames[w]), side]:
        wp.atomic_add(totals, w, side, 2, impulse)
        wp.atomic_add(totals, w, side, 3, impulse * slip)


@wp.kernel
def _basket_impulse(ncon: wp.array[int], pair: wp.array[wp.vec2i], world: wp.array[int],
                    group: wp.array[int], point: wp.array[int], forces: wp.array[wp.spatial_vector],
                    dt: float, impulse: wp.array2d[float], labels: wp.array2d[int],
                    allowed: wp.array2d[wp.uint8], frames: wp.array[wp.int64], load: wp.array2d[float],
                    clips: wp.array[wp.int64], digits: wp.array2d[int], digit_impulse: wp.array2d[float]):
    i = wp.tid()
    if i < ncon[0]:
        a, b = pair[i][0], pair[i][1]
        value = wp.max(forces[i][0], 0.0)*dt
        label = labels[a,b]
        if label != 0:
            w = world[i]
            if label > 0:
                wp.atomic_add(load, w, 0, value)
            if allowed[int(frames[w]),wp.abs(label)] == wp.uint8(0):
                channel = wp.where(label > 0, 1, 2)
                wp.atomic_add(load, w, channel, value)
        other = int(-1)
        if group[a] == -2:
            other = b
        if group[b] == -2:
            other = a
        if other >= 0:
            if group[other] >= 0:
                wp.atomic_add(impulse, world[i], group[other], value)
            if point[other] >= 0:
                wp.atomic_add(impulse, world[i], point[other], value)
            w = world[i]
            digit = digits[int(clips[int(frames[w])]),other]
            if digit >= 0:
                wp.atomic_add(digit_impulse, w, digit, value)


def make_scene_cfg(robot: RobotSpec, num_envs: int) -> SceneCfg:
    return SceneCfg(
        num_envs=num_envs,
        env_spacing=0.0,
        terrain=TerrainEntityCfg(terrain_type="plane"),
        entities={"robot": robot.robot_cfg()},
    )


def make_sim(robot: RobotSpec) -> SimulationCfg:
    return SimulationCfg(
        njmax=robot.njmax,
        nconmax=robot.nconmax,
        mujoco=MujocoCfg(
            timestep=PHYSICS_DT,
            integrator="implicitfast",
            cone="pyramidal",
            solver="newton",
            iterations=robot.solver[0],
            ls_iterations=robot.solver[1],
            tolerance=robot.solver[2],
            ccd_iterations=robot.solver[3],
        ),
    )


def configure_epa_capacity(ccd_iterations):
    # mujoco-warp 3.11 sizes the scratch allocation with this module constant.
    # GJK bounds its writes against the allocated array's runtime shape.
    from mujoco_warp._src import collision_convex
    collision_convex.MJ_MAX_EPAHORIZON = max(collision_convex.MJ_MAX_EPAHORIZON, 2*ccd_iterations+6)
    return collision_convex.MJ_MAX_EPAHORIZON


def capture_control_step(sim, step):
    """Capture Torch and Warp on one stream, keeping Warp's kernel modules alive."""
    from mjlab.sim.sim_data import TorchArray

    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    previous_graph, setitem = sim.use_cuda_graph, TorchArray.__setitem__
    sim.use_cuda_graph = False
    TorchArray.__setitem__ = lambda array, idx, value: array._tensor.__setitem__(idx, value)
    try:
        with torch.cuda.graph(graph, capture_error_mode="thread_local"):
            stream = wp.stream_from_torch(torch.cuda.current_stream())
            with wp.ScopedStream(stream, sync_enter=False, sync_exit=False):
                wp.capture_begin(stream=stream, external=True)
                try:
                    output = step()
                finally:
                    warp_graph = wp.capture_end(stream=stream)
    finally:
        TorchArray.__setitem__, sim.use_cuda_graph = setitem, previous_graph
    return graph, warp_graph, output


def _bin_ema_w(stat: torch.Tensor, bins: torch.Tensor, x: torch.Tensor, wt: torch.Tensor, old: float) -> torch.Tensor:
    """_bin_ema over the samples with weight wt = 1 (the others weight 0): fixed size, no host-side selection."""
    sums = torch.zeros_like(stat).index_add_(0, bins, x * wt)
    cnt = torch.zeros_like(stat).index_add_(0, bins, wt)
    return torch.where(cnt > 0, old * stat + (1 - old) * sums / cnt.clamp(min=1), stat)


def _bin_ema(stat: torch.Tensor, bins: torch.Tensor, x: torch.Tensor, old: float) -> torch.Tensor:
    """EMA update of per-bin statistics with possibly repeated bin indices: the samples of a bin are averaged, then
    one EMA step is taken for every bin that received at least one sample (no host sync)."""
    sums = torch.zeros_like(stat).index_add_(0, bins, x)
    cnt = torch.zeros_like(stat).index_add_(0, bins, torch.ones_like(x))
    return torch.where(cnt > 0, old * stat + (1 - old) * sums / cnt.clamp(min=1), stat)


class TrackingSim:
    """Batched motion-tracking simulator for the robot of ``robot``."""

    def __init__(self, sim_cfg: SimulationCfg, num_envs: int, robot: RobotSpec, motion: MotionLib, mdp: MDP,
                 device: str, gamma: float = 0.99, eval_mode: bool = False, max_episode_steps: int = 500,
                 reset_noise: bool = True, randomize: bool | None = None, fail_reset: float = 0.0, bin_fix: bool = False):  # fmt: skip
        """``randomize`` (default: not eval_mode) switches domain randomization, observation noise and
        delay, and pushes; ``eval_mode`` switches evaluation bookkeeping (no auto-reset, episode starts
        exactly on the reference)."""
        self.device = device
        cfg = make_scene_cfg(robot, num_envs)
        self.objects = hasattr(motion, "basket")
        if self.objects:
            from motion_tools.blink_model import attach_hoi_objects
            cfg.terrain = None
            cfg.spec_fn = lambda spec: attach_hoi_objects(spec, motion.scene_xml)
        self.scene = Scene(cfg, device=device)
        if self.objects:
            self.epa_horizon = configure_epa_capacity(robot.solver[3])
        self.sim = Simulation(num_envs=num_envs, cfg=sim_cfg, model=self.scene.compile(), device=device)
        self.scene.initialize(mj_model=self.sim.mj_model, model=self.sim.model, data=self.sim.data)
        self.robot = self.scene["robot"]
        assert list(self.robot.joint_names) == list(robot.sim_joint_names), self.robot.joint_names
        self.N = num_envs
        if self.objects:
            import numpy as np
            from motion_tools.blink_model import BasketGeometry
            geo = BasketGeometry(self.sim.mj_model, robot.tracked_bodies)
            from motion_tools.hoi_contacts import ContactIntent, LOAD_CHANNELS
            intents = [ContactIntent(self.sim.mj_model, geo, ref, robot.physical, prefix="robot/")
                       for ref in motion.contact_references]
            if any(not np.array_equal(intent.pairs, intents[0].pairs) for intent in intents):
                raise ValueError("All clips in a scene must share contact pair identities")
            self.pair_ids = wp.array(intents[0].pairs, dtype=int, device=self.sim.wp_device)
            self.allowed = wp.array(np.concatenate([i.allowed for i in intents]).astype(np.uint8),
                                    dtype=wp.uint8, device=self.sim.wp_device)
            self.body_load = torch.zeros(num_envs,len(LOAD_CHANNELS),device=device)
            self.body_load_wp = wp.from_torch(self.body_load)
            self.contact_clips = wp.from_torch(motion.clip_id)
            self.contact_digits = wp.array(np.stack([i.digit_by_geom for i in intents]), dtype=int,
                                           device=self.sim.wp_device)
            self.digit_impulse = torch.zeros(num_envs,10,device=device)
            self.digit_impulse_wp = wp.from_torch(self.digit_impulse)
            from motion_tools.hoi_gait import FootSupport, transition_window
            schedules = [FootSupport(self.sim.mj_model, ref, prefix="robot/") for ref in motion.contact_references]
            sole = schedules[0]
            self.foot_target = torch.as_tensor(np.concatenate([s.target for s in schedules]), device=device)
            self.foot_reference_z = torch.as_tensor(np.concatenate([s.clearance for s in schedules]), device=device)
            self.foot_reference_xy = torch.as_tensor(np.concatenate([s.center_xy for s in schedules]), device=device)
            self.foot_transition_window = torch.as_tensor(
                np.concatenate([transition_window(s.target) for s in schedules]), device=device)
            self.sole_geoms = torch.as_tensor(sole.geoms, device=device)
            self.sole_offset_z = torch.as_tensor(sole.radii + sole.floor_z, device=device, dtype=torch.float32)
            self.foot_impulse = torch.zeros(num_envs, 2, 4, device=device)
            self.foot_ids = wp.array(sole.foot, dtype=int, device=self.sim.wp_device)
            self.surface_ids = wp.array(sole.surface, dtype=int, device=self.sim.wp_device)
            self.foot_target_wp = wp.from_torch(self.foot_target)
            self.foot_impulse_wp = wp.from_torch(self.foot_impulse)
            self.object_body = geo.basket
            self.object_q = slice(geo.qadr, geo.qadr+7) if geo.qadr is not None else None
            self.object_v = slice(geo.vadr, geo.vadr+6) if geo.vadr is not None else None
            sim = self.sim
            self.contact_group, self.contact_point = [wp.array(a, device=sim.wp_device) for a in (geo.group,geo.point)]
            count = sim.wp_data.naconmax
            self.contact_ids = wp.array(np.arange(count, dtype=np.int32), device=sim.wp_device)
            self.forces = wp.zeros(count, dtype=wp.spatial_vector, device=sim.wp_device)
            self.impulse = torch.zeros(num_envs,17,device=device)
            self.impulse_wp = wp.from_torch(self.impulse)
            self.overflow = torch.zeros_like(wp.to_torch(sim.wp_data.overflow))
        self.J = robot.num_joints
        self.spec = robot
        self.motion, self.mdp, self.gamma = motion, mdp, gamma
        self.eval_mode = eval_mode
        self.randomize = (not eval_mode) if randomize is None else randomize
        self.max_episode_steps = max_episode_steps if not eval_mode else 10**9
        self.reset_noise = reset_noise and not eval_mode
        self.initial_poses = None
        self.object_camera = self.pelvis_push = None
        dev = self.device
        self.default_q = self.robot.data.default_joint_pos[0].clone()
        self.alpha = torch.tensor(robot.action_scale_list(), device=dev)

        # ---- sim context xi (layout in blinkmimic2.dr; paper setup: friction, joint offsets, com offset) ----
        self.layout = XiLayout(robot, dev)
        assert self.layout.dim == mdp.xi_dim, (self.layout.dim, mdp.xi_dim)
        self.xi = torch.zeros(self.N, self.layout.dim, device=dev)
        self.randomizer = DomainRandomizer(robot, self.layout, self, eval_mode=not self.randomize)
        self.randomizer.startup(self.xi)
        self.drive = None
        if robot.physical:
            from motion_tools.hoi_control import PayloadDrive
            sim = self.sim
            self.drive = PayloadDrive(sim.mj_model, robot.physical, "robot/", dev)
            sim.expand_model_fields(("actuator_biasprm", "actuator_forcerange"))
            self.drive_arrays = tuple(wp.to_torch(field) for field in (
                sim.wp_model.actuator_biasprm, sim.wp_model.actuator_forcerange,
                sim.wp_data.xipos, sim.wp_data.xanchor, sim.wp_data.xaxis, sim.wp_data.qvel))

        # ---- sensing (stateful signal chain only if the robot defines one) ----
        self.pipe = ObsPipeline(robot, mdp, self.layout, dev, PHYSICS_DT)
        self.obs_fresh = torch.ones(self.N, dtype=torch.bool, device=dev)
        self._obs = self._obs_state = None
        if robot.sensing.imu is not None:
            m = self.sim.mj_model
            adr = lambda name: int(m.sensor_adr[m.sensor(f"robot/{name}").id])  # noqa: E731
            self._gyro_adr, self._accel_adr = adr(robot.sensing.imu.gyro_sensor), adr(robot.sensing.imu.accel_sensor)
        self.push_timer = torch.zeros(self.N, device=dev)
        self.push_enabled = robot.dr.push_interval_s is not None and self.randomize
        if self.push_enabled:
            self.push_timer.uniform_(*robot.dr.push_interval_s)

        # ---- episode bookkeeping ----
        self.f = torch.zeros(self.N, dtype=torch.long, device=dev)
        self.ep_step = torch.zeros(self.N, dtype=torch.long, device=dev)
        self.a_prev = torch.zeros(self.N, len(robot.action_joint_names), device=dev)
        self.start_bin = torch.zeros(self.N, dtype=torch.long, device=dev)
        self.ep_disc_ret = torch.zeros(self.N, device=dev)
        self.ep_ret = torch.zeros(self.N, device=dev)
        self.G_max = mdp.max_step_reward / (1 - gamma)
        self.bin_G = torch.full((motion.num_bins,), 0.0, device=dev)
        self.bin_w_avg = torch.full((motion.num_bins,), 1.0 / motion.num_bins, device=dev)
        # share of resets sent one bin before recent failure points (per-bin termination rate)
        self.fail_reset = fail_reset
        # base distribution uniform over episode starts instead of the return softmax mix (off)
        self.alloc_uniform = False
        # index_put_ with duplicate bin indices keeps one arbitrary episode per bin and step (undefined
        # behaviour); bin_fix averages the episodes of a bin first (as supermimic_vibed's update_bin_returns)
        self.bin_fix = bin_fix
        # externally set reset distribution (train.py: the frontier regions of failing clips), mixed in with share
        # focus_share
        self.focus_q, self.focus_share = None, 0.0
        self.focus_static, self.focus_share_t = False, None  # use_static_focus()
        self.audit = None  # dict of per-bin accumulators (see _audit_reset), off
        # detector worlds (set_detectors, unused by train.py) run in deployment conditions
        self.det, self.det_nominal, self.track_fail = None, False, fail_reset > 0
        # --reset_aprev_ref (train.py): a reset in the middle of a clip records the previous action as the one that holds the
        # reset pose, (q - q0) / alpha, which is the actuator target the reset writes; starts on a clip's first frame keep
        # a_prev = 0, as the evaluation. Default off (a_prev = 0 for every reset)
        self.aprev_ref = False
        self.aprev_gate = None  # train.py --phase: 0-dim bool tensor that switches --reset_aprev_ref on/off in place
        self.exam = None  # --exam_frac (set_exam): mask of the exam worlds
        self.bin_fail = torch.zeros(motion.num_bins, device=dev)
        prev = torch.arange(motion.num_bins, device=dev) - 1
        self.bin_prev = torch.where((prev >= 0) & (motion.bin_clip[prev.clamp(min=0)] == motion.bin_clip), prev, prev + 1)
        self.done_eval = torch.zeros(self.N, dtype=torch.bool, device=dev)
        self.failed_eval = torch.zeros(self.N, dtype=torch.bool, device=dev)
        self.reset(torch.arange(self.N, device=dev))

    @property
    def num_envs(self) -> int:
        return self.N

    def set_detectors(self, n_det: int, nominal: bool, burn: int = 25):
        """Worlds 0 .. n_det-1 become detectors (train.py collects them with the Polyak policy, no action noise). With
        ``nominal`` they also run in deployment conditions: nominal friction, CoM and joint offsets, no observation or
        reset noise. Their episodes start from det_q (set by train.py, default uniform over episode
        starts) and their terminations after ``burn`` steps are counted per bin in det_fail; the other worlds' terminations
        go to bin_fail (training-condition failures, the nominations)."""
        dev, m = self.device, self.motion
        assert not self.pipe.stateful and not self.push_enabled and not self.eval_mode, "detectors: reset_masked configuration"
        self.det = torch.arange(self.N, device=dev) < n_det
        self.det_nominal, self.det_burn, self.track_fail = nominal, burn, True
        self.det_q = m.bin_w.clone()
        self.det_fail = torch.zeros(m.num_bins, device=dev)
        self.det_visit = torch.zeros(m.num_bins, device=dev)  # detector steps per bin (/ BIN_FRAMES = passes)
        self.det_ends = torch.zeros((), device=dev)  # detector episodes ended (any cause) since the last read
        if nominal and self.randomize:
            L, r, sim = self.layout, self.randomizer, self.sim
            d1 = self.det.unsqueeze(-1)
            self.xi[:, L.slices["friction"]] = torch.where(d1, 1.0, self.xi[:, L.slices["friction"]])
            fr = sim.model.geom_friction
            fr[:, r.ground_geoms, 0] = torch.where(d1, 1.0, fr[:, r.ground_geoms, 0])
            fr[:, r.friction_geoms, 0] = torch.where(d1, 1.0, fr[:, r.friction_geoms, 0])
            if "com" in L.slices and self.spec.dr.com_mass_range is None:
                self.xi[:, L.slices["com"]] = torch.where(d1, 0.0, self.xi[:, L.slices["com"]])
                default_com = sim.get_default_field("body_ipos")[r.com_body_id]
                sim.model.body_ipos[:, r.com_body_id] = torch.where(d1, default_com, sim.model.body_ipos[:, r.com_body_id])
            sl = L.slices["joint_offset"]
            self.xi[:, sl] = torch.where(d1, 0.0, self.xi[:, sl])

    def set_exam(self, n_ex: int, clips: torch.Tensor):
        """--exam_frac (train.py): worlds N - n_ex .. N - 1 run exam episodes, as the evaluation runs a clip (from its
        first frame to its end, no episode cap) but in training conditions (randomization, reset and observation
        noise); train.py collects them with the Polyak policy plus noise. Each episode takes a clip drawn uniformly from
        ``clips``. Their episode ends do not enter the reset statistics (bin_G, bin_fail): only their data are used."""
        assert not self.eval_mode
        dev = self.device
        self.exam = torch.arange(self.N, device=dev) >= self.N - n_ex
        self.exam_clips = clips
        self.exam_sampler = None  # train.py --exam_mix: n -> clip ids (default: uniform over clips)
        # train.py --collect_graph: (mask of the n_ex exam worlds being reset) -> a clip id for every exam world
        self.exam_sampler_masked, self.n_ex = None, n_ex
        self.max_ep_base = self.max_episode_steps
        self.max_episode_steps = torch.where(self.exam, 10**9, self.max_episode_steps)
        ids = self.exam.nonzero(as_tuple=False).squeeze(-1)
        self.reset(ids, self.exam_frames(len(ids)))

    def set_exam_active(self, n_act: int) -> torch.Tensor:
        """train.py --phase: of the n_ex exam slots (the last n_ex worlds) the last n_act run exam episodes; the others
        run practice episodes. self.exam and the episode cap change in place (captured graphs follow them). Returns the
        mask of the worlds whose role changed (the caller resets them)."""
        assert 0 <= n_act <= self.n_ex
        new = torch.arange(self.N, device=self.device) >= self.N - n_act
        changed = new != self.exam
        self.exam.copy_(new)
        self.max_episode_steps.copy_(torch.where(self.exam, 10**9, self.max_ep_base))
        return changed

    def exam_frames(self, n: int) -> torch.Tensor:
        if self.exam_sampler is not None:
            return self.motion.clip_start[self.exam_sampler(n)]
        c = self.exam_clips[torch.randint(0, len(self.exam_clips), (n,), device=self.device)]
        return self.motion.clip_start[c]

    # ------------------------------------------------------------------ state
    def state(self):
        # root state from the free joint (qpos/qvel are current after a step; derived xpos lag a substep)
        idx = self.robot.indexing
        root_q = self.sim.data.qpos[:, idx.free_joint_q_adr]
        root_v = self.sim.data.qvel[:, idx.free_joint_v_adr]
        p = root_q[:, :3] - self.scene.env_origins
        R = quat_to_mat(root_q[:, 3:7])  # MuJoCo uses wxyz
        # free joint velocity: world-frame linear velocity of the root origin, angular velocity in the root frame
        w = (R @ root_v[:, 3:6].unsqueeze(-1)).squeeze(-1)
        d = self.robot.data
        state = (p, R, root_v[:, :3].clone(), w, d.joint_pos.clone(), d.joint_vel.clone())
        if self.objects:
            if self.object_q is None:
                pos = self.sim.data.xpos[:,self.object_body] - self.scene.env_origins
                rot = quat_to_mat(self.sim.data.xquat[:,self.object_body])
                stationary = torch.zeros_like(pos)
                return state + (pos, rot, stationary, stationary, (self.impulse > 0).float())
            pose = self.sim.data.qpos[:,self.object_q]
            vel = self.sim.data.qvel[:,self.object_v]
            rot = quat_to_mat(pose[:,3:])
            state += (pose[:,:3]-self.scene.env_origins, rot, vel[:,:3].clone(),
                      (rot @ vel[:,3:,None]).squeeze(-1), (self.impulse > 0).float())
        return state

    def basket_reset_state(self, frames, origins):
        p, R, v, w = (x[frames] for x in self.motion.basket)
        return (torch.cat((p+origins, mat_to_quat(R)), -1),
                torch.cat((v, (R.transpose(-1,-2) @ w.unsqueeze(-1)).squeeze(-1)), -1))

    # ------------------------------------------------------------------ reset
    def sample_frames(self, n: int, gate: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """``gate`` (reset_masked): a 0-dim bool; the running average bin_w_avg only advances where it is true (the
        eager reset samples only when an episode ended)."""
        m = self.motion
        if self.alloc_uniform:
            soft, probs = None, m.bin_w
        else:
            soft = torch.softmax(-25.0 * self.bin_G / self.G_max, 0)
            if gate is None:
                self.bin_w_avg.mul_(0.999).add_(0.001 * soft)
            else:
                self.bin_w_avg.copy_(torch.where(gate, self.bin_w_avg * 0.999 + 0.001 * soft, self.bin_w_avg))
            probs = 0.5 / m.num_bins + 0.4 * soft + 0.1 * self.bin_w_avg / self.bin_w_avg.sum()
        if self.fail_reset > 0:
            fail = torch.zeros_like(self.bin_fail).index_add_(0, self.bin_prev, self.bin_fail)
            fail = fail / fail.sum().clamp(min=1e-6)
            probs = (1 - self.fail_reset) * probs + self.fail_reset * torch.where(fail.sum() > 0, fail, probs)
        if self.focus_static:  # reset_masked: device-side focus (share 0 leaves probs bitwise unchanged)
            probs = (1 - self.focus_share_t) * probs + self.focus_share_t * self.focus_q
        elif self.focus_q is not None and self.focus_share > 0:
            probs = (1 - self.focus_share) * probs + self.focus_share * self.focus_q
        if self.audit is not None:  # diagnostic (train.py --audit): expected resets per bin, split by sampler component
            self._audit_reset(n, soft)
        bins = torch.multinomial(probs, n, replacement=True)
        start = m.bin_start[bins]
        end = m.bin_end[bins]  # = min(start + 50, clip end) unless --bin_merge_tail; keeps >= 1 step before the clip end
        f = start + (torch.rand(n, device=self.device) * (end - start).float()).long()
        return f, bins

    def _audit_reset(self, n: int, soft: torch.Tensor):
        """Adds n x (the share of each sampler component in the reset distribution) per bin to self.audit (no random
        numbers, no host sync); mirrors sample_frames."""
        N, A = self.motion.num_bins, self.audit
        if soft is None:  # --alloc e
            parts = {"w_uni": self.motion.bin_w.clone()}
        else:
            parts = {"w_uni": torch.full_like(soft, 0.5 / N), "w_soft": 0.4 * soft, "w_avg": 0.1 * self.bin_w_avg / self.bin_w_avg.sum()}
        base = sum(parts.values())
        if self.fail_reset > 0:
            fail = torch.zeros_like(self.bin_fail).index_add_(0, self.bin_prev, self.bin_fail)
            fail = fail / fail.sum().clamp(min=1e-6)
            has = (fail.sum() > 0).float()  # without failures the fail share falls back to the base distribution
            parts = {k: v * (1 - self.fail_reset * has) for k, v in parts.items()}
            parts["w_fail"] = self.fail_reset * has * fail
        if self.focus_q is not None and self.focus_share > 0:
            parts = {k: v * (1 - self.focus_share) for k, v in parts.items()}
            parts["w_focus"] = self.focus_share * self.focus_q
        for k, v in parts.items():
            A.setdefault(k, torch.zeros_like(self.bin_G)).add_(n * v)

    def reset(self, env_ids: torch.Tensor, frames: torch.Tensor | None = None):
        if len(env_ids) == 0:
            return
        n = len(env_ids)
        dev = self.device
        if frames is None:
            frames, bins = self.sample_frames(n)
        else:
            bins = self.motion.frame_bin[frames]
        m, c = self.motion, self.spec.dr
        p, R, v, w, q, qd = (x.clone() for x in m.ref_state(frames))
        if self.reset_noise:
            u = lambda half: torch.stack([torch.empty(n, device=dev).uniform_(-h, h) for h in half], -1)  # noqa: E731
            p = p + u(c.reset_pos)
            R = so3_exp(u(c.reset_rot)) @ R
            v = v + u(c.reset_lin_vel)
            w = w + u(c.reset_ang_vel)
            q = q + torch.empty_like(q).uniform_(-c.reset_joint_pos, c.reset_joint_pos)
            if c.reset_joint_vel > 0:
                qd = qd + torch.empty_like(qd).uniform_(-c.reset_joint_vel, c.reset_joint_vel)
        q = torch.clamp(q, self.mdp.kin.q_lo, self.mdp.kin.q_hi)
        if self.initial_poses is not None:
            root, initial_object, q = self.initial_poses.sample(frames)
            p, R = root[:,:3], quat_to_mat(root[:,3:])
        # mjlab's reset clears solver warm-start data and actuator targets, so it runs before the writes
        self.sim.reset(env_ids)
        self.scene.reset(env_ids)
        pose = torch.cat((p + self.scene.env_origins[env_ids], mat_to_quat(R)), -1)
        self.robot.write_root_link_pose_to_sim(pose, env_ids=env_ids)
        self.robot.write_root_link_velocity_to_sim(torch.cat((v, w), -1), env_ids=env_ids)
        self.robot.write_joint_position_to_sim(q, env_ids=env_ids)
        self.robot.write_joint_velocity_to_sim(qd, env_ids=env_ids)
        if self.objects and self.object_q is not None:
            pose, vel = self.basket_reset_state(frames, self.scene.env_origins[env_ids])
            if self.initial_poses is not None:
                pose = torch.cat((initial_object[:,:3]+self.scene.env_origins[env_ids],initial_object[:,3:]),-1)
            self.sim.data.qpos[env_ids,self.object_q] = pose
            self.sim.data.qvel[env_ids,self.object_v] = vel
        if self.objects:
            self.impulse.index_fill_(0,env_ids,0.)
        self.robot.set_joint_position_target(q, env_ids=env_ids)
        self.f[env_ids] = frames
        self.ep_step.index_fill_(0, env_ids, 0)  # index_fill_: no host sync (see _dev_scalar)
        self.a_prev.index_fill_(0, env_ids, 0.0)
        if self.mdp.control:
            self.a_prev[env_ids] = self.mdp.initial_action(q)
        elif self.aprev_ref and not self.eval_mode:
            first = frames == self.motion.clip_start[self.motion.clip_id[frames]]
            if self.aprev_gate is not None:
                first = first | ~self.aprev_gate
            self.a_prev[env_ids] = torch.where(first.unsqueeze(-1), 0.0, (q - self.default_q) / self.alpha)
        self.start_bin[env_ids] = bins
        self.ep_disc_ret.index_fill_(0, env_ids, 0.0)
        self.ep_ret.index_fill_(0, env_ids, 0.0)
        self.randomizer.reset(self.xi, env_ids)  # after scene.reset, which would restore actuator defaults
        self.obs_fresh.index_fill_(0, env_ids, True)
        if self.object_camera is not None or self.pelvis_push is not None:
            mask = torch.zeros_like(self.obs_fresh)
            mask[env_ids] = True
            self.reset_hoi_signals(mask)

    def reset_hoi_signals(self, mask):
        if self.object_camera is not None:
            p, R = self.state()[6:8]
            self.object_camera.reset(mask,p,R)
        if self.pelvis_push is not None:
            self.pelvis_push.reset(mask,self.f)

    def use_static_focus(self):
        """Keep the focus distribution and share in fixed device tensors (updated in place by set_focus), so a captured
        reset_masked follows them."""
        self.focus_static = True
        self.focus_q = torch.full((self.motion.num_bins,), 1.0 / self.motion.num_bins, device=self.device)
        self.focus_share_t = torch.zeros((), device=self.device)

    def set_focus(self, q: torch.Tensor, share: float):
        if self.focus_static:
            self.focus_q.copy_(q), self.focus_share_t.fill_(share)
        else:
            self.focus_q, self.focus_share = q, share

    def reset_masked(self, mask: torch.Tensor, frames: torch.Tensor | None = None):
        """reset() of the worlds where ``mask`` is true, as fixed-size masked updates of all worlds (no host-side ids, so
        it can be captured in a CUDA graph). Worlds outside the mask are left bitwise unchanged; the reset worlds get the
        same values as reset() would give them for the same frames and random draws (random draws are made for all
        worlds, so the random stream differs from reset()). Only the configuration used here is supported: no pushes,
        no sensing state, no per-episode mjlab randomization terms, no actuator delays, no audit."""
        assert not self.eval_mode and self.audit is None and not self.pipe.stateful and not self.push_enabled
        assert not self.randomizer._terms and self.spec.dr.solref_geoms is None and self.spec.dr.com_mass_range is None
        N, dev, m, c = self.N, self.device, self.motion, self.spec.dr
        d = mask
        d1 = d.unsqueeze(-1)
        if frames is None:
            frames, bins = self.sample_frames(N, gate=d.any())
            if self.det is not None:  # detector episodes start from det_q (uniform coverage + nominated places)
                db = torch.multinomial(self.det_q, N, replacement=True)
                df = m.bin_start[db] + (torch.rand(N, device=dev) * (m.bin_end[db] - m.bin_start[db]).float()).long()
                frames, bins = torch.where(self.det, df, frames), torch.where(self.det, db, bins)
            if self.exam is not None:  # exam episodes start on a clip's first frame (the last n_ex worlds)
                n = self.n_ex
                ex = self.exam[N - n :]  # active exam slots (all of them unless train.py --phase lowers the share)
                if self.exam_sampler_masked is not None:
                    ec = self.exam_sampler_masked(d[N - n :] & ex)
                else:
                    ec = self.exam_clips[(torch.rand(n, device=dev) * len(self.exam_clips)).long().clamp(max=len(self.exam_clips) - 1)]
                ef = m.clip_start[ec]
                ef, eb = torch.where(ex, ef, frames[N - n :]), torch.where(ex, m.frame_bin[ef], bins[N - n :])
                frames, bins = torch.cat((frames[: N - n], ef)), torch.cat((bins[: N - n], eb))
        else:
            bins = m.frame_bin[frames]
        p, R, v, w, q, qd = (x.clone() for x in m.ref_state(frames))
        if self.reset_noise:
            clean = (p, R, v, w, q, qd)
            u = lambda half: torch.stack([torch.empty(N, device=dev).uniform_(-h, h) for h in half], -1)  # noqa: E731
            p = p + u(c.reset_pos)
            R = so3_exp(u(c.reset_rot)) @ R
            v = v + u(c.reset_lin_vel)
            w = w + u(c.reset_ang_vel)
            q = q + torch.empty_like(q).uniform_(-c.reset_joint_pos, c.reset_joint_pos)
            if c.reset_joint_vel > 0:
                qd = qd + torch.empty_like(qd).uniform_(-c.reset_joint_vel, c.reset_joint_vel)
            if self.det_nominal:  # detectors start exactly on the reference, as the evaluation
                dn = self.det.view(-1, *([1] * (R.dim() - 1)))
                p, R, v, w, q, qd = (torch.where(dn if x.dim() == 3 else self.det.unsqueeze(-1), x0, x)
                                     for x0, x in zip(clean, (p, R, v, w, q, qd)))  # fmt: skip
        q = torch.clamp(q, self.mdp.kin.q_lo, self.mdp.kin.q_hi)
        if self.initial_poses is not None:
            root, initial_object, q = self.initial_poses.sample(frames)
            p, R = root[:,:3], quat_to_mat(root[:,3:])
        # Simulation.reset (solver warm start, controls, ...) of the masked worlds, before the writes
        sim = self.sim
        sim._reset_mask.copy_(d)
        with wp.ScopedDevice(sim.wp_device):
            if sim.use_cuda_graph and sim.reset_graph is not None:
                wp.capture_launch(sim.reset_graph)
            else:
                mjwarp.reset_data(sim.wp_model, sim.wp_data, reset=sim._reset_mask_wp)
        # Scene.reset: the robot's actuator targets (no actuator delays, no sensors; the terrain has no state)
        ed = self.robot.data
        for t in (ed.joint_pos_target, ed.joint_vel_target, ed.joint_effort_target, ed.tendon_len_target,
                  ed.tendon_vel_target, ed.tendon_effort_target, ed.site_effort_target):  # fmt: skip
            t.masked_fill_(d.view(-1, *([1] * (t.dim() - 1))), 0.0)
        # the writes of reset(): root pose, root velocity (angular in the new root frame), joints, position targets
        idx = self.robot.indexing
        qa, va = idx.free_joint_q_adr, idx.free_joint_v_adr
        qpos, qvel = sim.data.qpos, sim.data.qvel
        pose = torch.cat((p + self.scene.env_origins, mat_to_quat(R)), -1)
        qpos[:, qa] = torch.where(d1, pose, qpos[:, qa])
        qvel[:, va] = torch.where(d1, torch.cat((v, quat_apply_inverse(pose[:, 3:7], w)), -1), qvel[:, va])
        qpos[:, idx.joint_q_adr] = torch.where(d1, q, qpos[:, idx.joint_q_adr])
        qvel[:, idx.joint_v_adr] = torch.where(d1, qd, qvel[:, idx.joint_v_adr])
        if self.objects and self.object_q is not None:
            op, ov = self.basket_reset_state(frames, self.scene.env_origins)
            if self.initial_poses is not None:
                op = torch.cat((initial_object[:,:3]+self.scene.env_origins,initial_object[:,3:]),-1)
            qpos[:, self.object_q] = torch.where(d1,op,qpos[:,self.object_q])
            qvel[:, self.object_v] = torch.where(d1,ov,qvel[:,self.object_v])
        if self.objects:
            self.impulse.masked_fill_(d1,0.)
        ed.joint_pos_target.copy_(torch.where(d1, q, ed.joint_pos_target))
        self.f.copy_(torch.where(d, frames, self.f))
        self.ep_step.masked_fill_(d, 0)
        self.a_prev.masked_fill_(d1, 0.0)
        if self.mdp.control:
            reset_action = self.mdp.initial_action(q)
            self.a_prev.copy_(torch.where(d1, reset_action, self.a_prev))
        elif self.aprev_ref and not self.eval_mode:
            mid = d & (frames != self.motion.clip_start[self.motion.clip_id[frames]])
            if self.aprev_gate is not None:
                mid = mid & self.aprev_gate
            self.a_prev.copy_(torch.where(mid.unsqueeze(-1), (q - self.default_q) / self.alpha, self.a_prev))
        self.start_bin.copy_(torch.where(d, bins, self.start_bin))
        self.ep_disc_ret.masked_fill_(d, 0.0)
        self.ep_ret.masked_fill_(d, 0.0)
        self.randomizer.reset_masked(self.xi, d)
        if self.det_nominal:
            sl = self.layout.slices["joint_offset"]
            self.xi[:, sl] = torch.where(self.det.unsqueeze(-1), 0.0, self.xi[:, sl])
        self.obs_fresh |= d
        self.reset_hoi_signals(d)

    def step_tail_masked(self, out: dict) -> dict:
        """step_tail() without host-side ids (capturable): bin statistics of the ended episodes and reset_masked. Instead
        of per-episode tensors, out gets n_done and the sums ep_len_sum / ep_ret_norm_sum over the ended episodes."""
        assert self.bin_fix, "reset_masked needs --bin_fix (the index_put_ update keeps an arbitrary episode per bin)"
        done, term, f = out["done"], out["term"], out["f"]
        dw = done.float()
        T = self.ep_step.float()
        boot = torch.where(term, 0.0, (self.gamma**T) * (self.ep_ret / T) / (1 - self.gamma))
        G = self.ep_disc_ret + boot
        fb = self.motion.frame_bin[f.clamp(max=self.motion.num_frames - 1)]
        if self.det is not None:  # detector episodes feed det_fail only (deployment conditions)
            self.det_fail.index_add_(0, fb, (done & term & self.det & (self.ep_step >= self.det_burn)).float())
            self.det_visit.index_add_(0, fb, (self.det & (self.ep_step >= self.det_burn)).float())
            self.det_ends += (done & self.det).float().sum()
            dw = (done & ~self.det).float()
        if self.exam is not None:  # exam episodes: outside the statistics (as step_tail)
            dw = (done & ~self.exam).float()
        self.bin_G.copy_(_bin_ema_w(self.bin_G, self.start_bin, G, dw, 0.8))
        if self.track_fail:
            bf = torch.where(dw.sum() > 0, self.bin_fail * 0.999, self.bin_fail)
            self.bin_fail.copy_(_bin_ema_w(bf, fb, term.float(), dw, 0.9))
        out["n_done"] = dw.sum()
        out["ep_len_sum"] = (T * dw).sum()
        out["ep_ret_norm_sum"] = (self.ep_ret / (T * self.mdp.max_step_reward) * dw).sum()
        self.reset_masked(done)
        return out

    def refresh(self):
        """Recompute derived quantities (body poses) so the robot's mjlab data match ``state()`` after a reset."""
        self.sim.forward()

    # ------------------------------------------------------------------ observation
    def _imu_site(self) -> tuple[torch.Tensor, torch.Tensor]:
        d = self.sim.data.sensordata
        return d[:, self._gyro_adr : self._gyro_adr + 3], d[:, self._accel_adr : self._accel_adr + 3]

    def observe(self) -> torch.Tensor:
        """Policy observation of the current state (training: noisy; eval: noise- and delay-free)."""
        S = self.state()
        if not self.pipe.stateful:
            if self.object_camera is not None:
                measured = self.object_camera.read(self.ep_step.double()*CONTROL_DT)
                S = (*S[:6],*measured,*S[8:])
            o = self.mdp.obs(S, self.a_prev, self.xi, self.f)
            self._obs = self.mdp.add_noise(o) if self.randomize else o
            if self.det_nominal and self.randomize:
                self._obs = torch.where(self.det.unsqueeze(-1), o, self._obs)
            return self._obs
        if self._obs_state is None or self.obs_fresh.any():
            # just reset: filters start converged on the true values (accelerometer: gravity only)
            fresh = self.obs_fresh.unsqueeze(-1)
            Rs = S[1] @ self.pipe.site_rot if self.spec.sensing.imu is not None else S[1]
            gyro = (Rs.transpose(-1, -2) @ S[3].unsqueeze(-1)).squeeze(-1)
            accel = Rs[..., 2, :] * 9.81
            init = self.pipe.init_state(S, self.xi, gyro, accel)
            init["prev_raw"] = self.pipe.raw_obs(init, S, self.a_prev, self.xi, self.f)
            st = init if self._obs_state is None else {k: torch.where(fresh, init[k], x) for k, x in self._obs_state.items()}
        else:
            st = self._obs_state
        raw = self.pipe.raw_obs(st, S, self.a_prev, self.xi, self.f)
        self._obs, self._obs_state = self.pipe.observe(st, raw, noise=self.randomize, delay=self.randomize)
        self.obs_fresh[:] = False
        return self._obs

    def _push(self, done: torch.Tensor) -> torch.Tensor:
        """Root velocity kicks at random intervals (between steps, after s1 is recorded)."""
        self.push_timer -= CONTROL_DT
        due = (self.push_timer <= 0) & ~done
        ids = due.nonzero(as_tuple=False).squeeze(-1)
        if len(ids) > 0:
            c = self.spec.dr
            v, w = self.state()[2:4]
            kick = torch.stack([torch.empty(len(ids), device=self.device).uniform_(-h, h) for h in c.push_velocity], -1)
            vel = torch.cat((v[ids], w[ids]), -1) + kick
            self.robot.write_root_link_velocity_to_sim(vel, env_ids=ids)
            self.push_timer[ids] = torch.empty(len(ids), device=self.device).uniform_(*c.push_interval_s)
        return due

    # ------------------------------------------------------------------ step
    def step(self, a: torch.Tensor) -> dict:
        out = self.step_core(a)
        if self.eval_mode:
            self.failed_eval |= out["term"] & ~self.done_eval
            self.done_eval |= out["done"]
            return out
        return self.step_tail(out)

    def step_core(self, a: torch.Tensor) -> dict:
        """The step up to the episode ends: no host synchronization (pushes aside), so it can be captured in a CUDA
        graph (train.py --collect_graph). The simulator wrapper rebinds f, ep_step and a_prev."""
        if self.pipe.stateful and self._obs is None:
            self.observe()
        o, o_state = self._obs, self._obs_state
        self._obs = None
        S = self.state()
        f = self.f.clone()
        xi = self.xi.clone()
        a_prev = self.a_prev.clone()
        ep_step = self.ep_step.clone()
        if self.mdp.control:
            active, a = self.mdp.control.shape(a, a_prev)
            target = self.mdp.control.expand(active) + self.layout.get(xi,"joint_offset")
        else:
            target = self.default_q + xi[:, 1 : 1 + self.J] + self.alpha * a
        self.robot.set_joint_position_target(target)
        if self.objects:
            self.impulse.zero_()
            self.body_load.zero_()
            self.digit_impulse.zero_()
            self.foot_impulse.zero_()
            contact_frame = wp.from_torch(torch.minimum(f+1, self.motion.clip_end[self.motion.clip_id[f]]))
        if self.pelvis_push is not None:
            self.pelvis_push.apply(f)
        for substep in range(DECIMATION):
            if self.object_camera is not None:
                before = self.sim.data.qpos[:,self.object_q].clone()
            self.scene.write_data_to_sim()
            if self.pelvis_push is not None:
                self.pelvis_push.apply_substep(PHYSICS_DT)
            if self.drive:
                mjwarp.kinematics(self.sim.wp_model, self.sim.wp_data)
                self.drive.apply(*self.drive_arrays)
            self.sim.step()
            if self.object_camera is not None:
                self.object_camera.advance(ep_step.double()*CONTROL_DT+substep*PHYSICS_DT,PHYSICS_DT,
                                          before,self.sim.data.qpos[:,self.object_q])
            if self.objects:
                sim = self.sim
                d = sim.wp_data
                self.overflow.bitwise_or_(wp.to_torch(d.overflow))
                mjwarp.contact_force(sim.wp_model,d,self.contact_ids,False,self.forces)
                m = sim.wp_model
                wp.launch(_sole_impulse, dim=d.naconmax, inputs=[
                    d.nacon, d.contact.geom, d.contact.worldid, d.contact.pos, d.contact.frame, self.forces,
                    self.foot_ids, self.surface_ids, m.geom_bodyid, m.body_rootid, d.cvel, d.subtree_com,
                    contact_frame, self.foot_target_wp, PHYSICS_DT, self.foot_impulse_wp], device=sim.wp_device)
                wp.launch(_basket_impulse, dim=d.naconmax, inputs=[
                    d.nacon,d.contact.geom,d.contact.worldid,self.contact_group,self.contact_point,
                    self.forces,PHYSICS_DT,self.impulse_wp,self.pair_ids,self.allowed,contact_frame,
                    self.body_load_wp,self.contact_clips,self.contact_digits,self.digit_impulse_wp], device=sim.wp_device)
            self.scene.update(PHYSICS_DT)
            if self.pipe.stateful:
                gyro, accel = self._imu_site() if self.spec.sensing.imu is not None else (None, None)
                self._obs_state = self.pipe.filter_update(self._obs_state, self.robot.data.joint_vel, gyro, accel, self.xi,
                                                          PHYSICS_DT, noise=self.randomize)  # fmt: skip
        if self.pelvis_push is not None:
            self.pelvis_push.applied.zero_()
        S1 = self.state()
        f1 = f + 1
        r, terms = self.mdp.reward(S1, f1, a, a_prev, terms=True)
        term = self.mdp.termination(S1, f1)
        clip_end = self.motion.clip_end[self.motion.clip_id[f]]
        timeout = (f1 >= clip_end) | (ep_step + 1 >= self.max_episode_steps)
        done = term | timeout
        out = {
            "s": flatten_state(S), "a": a.clone(), "a_prev": a_prev, "f": f, "s1": flatten_state(S1), "r": r,
            "term": term, "done": done, "ep_step": ep_step, "xi": xi, "terms": terms, "cut": done,
        }  # fmt: skip
        if self.objects:
            out.update(contact=S[-1], contact1=S1[-1], impulse=self.impulse.clone())
        if self.pipe.stateful:
            out["o"], out["obs_state"] = o, self.pipe.pack(o_state)
        if self.push_enabled:
            out["cut"] = done | self._push(done)
        # bookkeeping
        self.ep_disc_ret += (self.gamma ** ep_step.float()) * r
        self.ep_ret += r
        self.f = f1
        self.ep_step = ep_step + 1
        self.a_prev = a.clone()
        return out

    def step_tail(self, out: dict) -> dict:
        """Episode ends of a training step: bin statistics and resets of the ended episodes (host-side ids)."""
        done, term, f = out["done"], out["term"], out["f"]
        ids = done.nonzero(as_tuple=False).squeeze(-1)
        ids_ex = None
        if self.exam is not None and len(ids) > 0:  # exam episodes restart on a clip's first frame, outside the statistics
            ex = self.exam[ids]
            ids_ex, ids = ids[ex], ids[~ex]
        if len(ids) > 0:
            # bin return estimate; truncated episodes bootstrap with their mean reward
            T = self.ep_step[ids].float()
            boot = torch.where(term[ids], 0.0, (self.gamma**T) * (self.ep_ret[ids] / T) / (1 - self.gamma))
            G = self.ep_disc_ret[ids] + boot
            b = self.start_bin[ids]
            if self.bin_fix:
                self.bin_G.copy_(_bin_ema(self.bin_G, b, G, 0.8))
            else:
                self.bin_G.index_put_((b,), 0.8 * self.bin_G[b] + 0.2 * G)
            if self.fail_reset > 0:
                # termination rate of the bin where each episode ended (decays toward 0 as bins are mastered)
                fb = self.motion.frame_bin[f[ids].clamp(max=self.motion.num_frames - 1)]
                self.bin_fail.mul_(0.999)  # bins no episode ends in any more fade out
                if self.bin_fix:
                    self.bin_fail.copy_(_bin_ema(self.bin_fail, fb, term[ids].float(), 0.9))
                else:
                    self.bin_fail.index_put_((fb,), 0.9 * self.bin_fail[fb] + 0.1 * term[ids].float())
            out["ep_len"] = T
            out["ep_ret_norm"] = self.ep_ret[ids] / (T * self.mdp.max_step_reward)
            self.reset(ids)
        if ids_ex is not None and len(ids_ex) > 0:
            self.reset(ids_ex, self.exam_frames(len(ids_ex)))
        return out
