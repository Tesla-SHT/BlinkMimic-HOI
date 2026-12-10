"""Independent teacher-free perturbations for the captured free-object collector."""
import json
from pathlib import Path

import mujoco
import numpy as np
import torch
import warp as wp
from mjlab.managers.event_manager import RecomputeLevel
from mujoco_warp._src.types import vec5

from motion_tools.blink_model import named_drives
from motion_tools.hoi_control import HoiControl
from .rotations import quat_to_mat, so3_exp, so3_log


def _depths(m, d):
    mujoco.mj_kinematics(m, d)
    mujoco.mj_comPos(m, d)
    mujoco.mj_collision(m, d)
    result = {}
    for pair, dist in zip(d.contact.geom, d.contact.dist):
        if dist < 0:
            key = tuple(sorted(pair))
            result[key] = max(result.get(key, 0.), -dist)
    return result


def initial_bank(m, ref, contract, sim_names, geometry, seed, count=8):
    """Rejection-sample in the actual scene, off the GPU capture path.

    Each frame gets an independent set of feasible draws. More draws at frame
    zero cover the first-frame sampling share. The achieved poses (including
    clamped mimic joints) are used verbatim at reset.
    """
    drives = named_drives(m, sim_names)
    control = HoiControl(contract, sim_names)
    root = m.jnt_qposadr[m.body_jntadr[m.body("pelvis").id]]
    obj = geometry.qadr
    primary = ref.scene["primary"]
    d = mujoco.MjData(m)
    draws, rejected = [], []
    for frame, active in enumerate(ref.q):
        base = m.qpos0.copy()
        base[root:root+7] = np.r_[ref.p[frame], ref.quat[frame]]
        base[obj:obj+7] = np.r_[ref.scene["pos"][primary,frame], ref.scene["quat"][primary,frame]]
        base[drives["qpos"]] = np.clip(control.expand(active), *drives["limits"].T)
        d.qpos[:] = base
        nominal = _depths(m, d)
        rng = np.random.default_rng([seed, frame, 215403])
        n = 256 if frame == 0 else count
        bank = []
        attempts = 0
        bounds = np.r_[.02,.02,np.deg2rad(3.),.01,.01,np.deg2rad(2.),np.full(41,.015)]

        def propose(values):
            d.qpos[:] = base
            for addr, delta in ((root,values[:3]),(obj,values[3:6])):
                d.qpos[addr:addr+2] += delta[:2]
                half = delta[2]*.5
                mujoco.mju_mulQuat(d.qpos[addr+3:addr+7],np.array([np.cos(half),0.,0.,np.sin(half)]),base[addr+3:addr+7])
            d.qpos[drives["qpos"]] = np.clip(control.expand(active+values[6:]), *drives["limits"].T)
            if all(depth <= nominal.get(pair,0.)+1e-8 for pair,depth in _depths(m,d).items()):
                return np.r_[d.qpos[root:root+7], d.qpos[obj:obj+7], d.qpos[drives["qpos"]]]

        while len(bank) < n and attempts < 200*n:
            attempts += 1
            pose = propose(rng.uniform(-bounds,bounds))
            if pose is not None:
                bank.append(pose)
        rejects = attempts-len(bank)
        # During an annotated grasp, full-dimensional rejection can be very
        # unlikely. Coordinate proposals with symmetric uniform marginals keep
        # the same box-conditioned feasible distribution invariant. Each sample
        # starts from the known feasible reference and runs four shuffled sweeps.
        while len(bank) < n:
            values = np.zeros_like(bounds)
            pose = None
            for _ in range(4):
                for j in rng.permutation(len(bounds)):
                    candidate = values.copy()
                    candidate[j] = rng.uniform(-bounds[j],bounds[j])
                    new_pose = propose(candidate)
                    if new_pose is None:
                        rejects += 1
                    else:
                        pose, values = new_pose, candidate
            if pose is None:
                raise RuntimeError(f"Could not perturb reference frame {frame}")
            bank.append(pose)
        draws.append(np.asarray(bank,np.float32))
        rejected.append(rejects)
    return np.concatenate(draws), rejected


class InitialPoses:
    def __init__(self, scene, ref, robot, geometry, seed, directory, device):
        data, rejected = initial_bank(scene, ref, robot.physical, robot.sim_joint_names, geometry, seed)
        lengths = np.full(len(ref.q), 8, dtype=int)
        lengths[0] = 256
        self.limits = torch.tensor(lengths, device=device)
        self.offsets = torch.tensor(np.cumsum(lengths)-lengths, device=device)
        self.poses = torch.from_numpy(data).to(device)
        np.savez_compressed(Path(directory)/"initial_samples.npz", poses=data, count=lengths, rejected=rejected)

    def sample(self, f):
        choice = (torch.rand(f.shape, device=f.device)*self.limits[f]).long()
        pose = self.poses[self.offsets[f]+choice]
        return pose[:,:7], pose[:,7:14], pose[:,14:]


@wp.kernel
def _friction(ncon: wp.array[int], geoms: wp.array[wp.vec2i], world: wp.array[int],
              groups: wp.array[int], scales: wp.array2d[float], friction: wp.array[vec5],
              actual: wp.array2d[float]):
    i = wp.tid()
    if i < ncon[0]:
        a = groups[geoms[i][0]]
        b = groups[geoms[i][1]]
        other = wp.max(a,b)
        if (a == -2 or b == -2) and other >= 12:
            group = int(other >= 14)
            w = world[i]
            value = friction[i]
            value[0] = value[0]*scales[w,group]
            value[1] = value[1]*scales[w,group]
            friction[i] = value
            wp.atomic_max(actual,w,group,value[0])


def materials(env, geometry, factors, cfg):
    """Draw independent per-world material parameters once, then verify actual solver inputs."""
    sim = env.sim
    report = {}
    if "M1" in factors:
        fields = ("body_mass","body_inertia","body_subtreemass","dof_invweight0",
                  "body_invweight0","tendon_length0","tendon_invweight0","actuator_acc0")
        sim.expand_model_fields(fields)
        b = sim.mj_model.body(geometry).id
        ratio = torch.empty(env.N,device=env.device).uniform_(1-cfg.mass_half_range,1+cfg.mass_half_range)
        mass = wp.to_torch(sim.wp_model.body_mass)
        inertia = wp.to_torch(sim.wp_model.body_inertia)
        mass[:,b] = sim.get_default_field("body_mass")[b]*ratio
        inertia[:,b] = sim.get_default_field("body_inertia")[b]*ratio[:,None]
        sim.recompute_constants(RecomputeLevel.set_const)
        torch.testing.assert_close(wp.to_torch(sim.wp_model.body_subtreemass)[:,b], mass[:,b])
        report.update(mass_scale=ratio.tolist(), actual_mass_kg=mass[:,b].tolist(), inertia=inertia[:,b].tolist())
    if "M2" in factors:
        if sim.wp_model.callback.contactfilter is not None:
            raise ValueError("Contact material hook already installed")
        scales = torch.empty(env.N,2,device=env.device).uniform_(1-cfg.friction_half_range,1+cfg.friction_half_range)
        actual = torch.zeros_like(scales)
        factors_wp, actual_wp = wp.from_torch(scales), wp.from_torch(actual)
        def contact_material(model, data):
            wp.launch(_friction, dim=data.naconmax, inputs=[data.nacon,data.contact.geom,data.contact.worldid,
                      env.contact_group,factors_wp,data.contact.friction,actual_wp], device=sim.wp_device)
        sim.wp_model.callback.contactfilter = contact_material
        sim.create_graph()
        env.material_readback = (scales, actual)
        report["hand_support_scales"] = scales.tolist()
    (Path(cfg.log_dir)/"materials.json").write_text(json.dumps(report))


class ObjectMeasurements:
    """Per-world exposure ring, read at the latest delivered timestamp."""
    def __init__(self, env, factor, cfg):
        n, device = env.N, env.device
        self.noise = factor in ("S","S-noise")
        self.delayed = factor in ("S","S-delay")
        self.pos_std, self.rot_std = cfg.camera_pos_std, np.deg2rad(cfg.camera_angle_deg)
        self.stamps = torch.zeros(n,4,device=device,dtype=torch.float64)
        self.pos = torch.zeros(n,4,3,device=device)
        self.rot = torch.zeros(n,4,3,3,device=device)
        self.delay = self.stamps[:,0].clone()
        self.next = self.delay.clone()
        self.lo, self.hi = cfg.camera_delay_min, cfg.camera_delay_max
        self.rows = torch.arange(n,device=device)
        self.last_read = torch.full_like(self.next,-1.)
        self.max_age = torch.zeros_like(self.next)
        self.updates = torch.zeros_like(self.rows)

    def noise_pose(self, p, R):
        if self.noise:
            return p+torch.randn_like(p)*self.pos_std, so3_exp(torch.randn_like(p)*self.rot_std) @ R
        return p,R

    def reset(self, mask, p, R):
        phase = torch.rand_like(self.next)/30
        self.next.copy_(torch.where(mask,phase,self.next))
        self.last_read.masked_fill_(mask,-1.)
        delay = torch.rand_like(self.delay)*(self.hi-self.lo)+self.lo if self.delayed else torch.zeros_like(self.delay)
        self.delay.copy_(torch.where(mask,delay,self.delay))
        stamps = phase[:,None]-torch.arange(4,0,-1,device=p.device,dtype=torch.float64)/30
        pos,rot = self.noise_pose(p[:,None].expand_as(self.pos),R[:,None].expand_as(self.rot))
        self.stamps.copy_(torch.where(mask[:,None],stamps,self.stamps))
        self.pos.copy_(torch.where(mask[:,None,None],pos,self.pos))
        self.rot.copy_(torch.where(mask[:,None,None,None],rot,self.rot))

    def advance(self, time, dt, before, after):
        due = self.next <= time+dt+1e-12
        alpha = ((self.next-time)/dt).clamp(0,1).float()[:,None]
        a,b = quat_to_mat(before[:,3:]),quat_to_mat(after[:,3:])
        pos = before[:,:3]+alpha*(after[:,:3]-before[:,:3])
        rot = a @ so3_exp(alpha*so3_log(a.transpose(-2,-1) @ b))
        new_p,new_R = self.noise_pose(pos,rot)
        for array,new in ((self.stamps,self.next),(self.pos,new_p),(self.rot,new_R)):
            shifted = torch.cat((array[:,1:],new[:,None]),1)
            array.copy_(torch.where(due.view(-1,*([1]*(array.ndim-1))),shifted,array))
        self.next.add_(due.double()/30)

    def read(self, time):
        valid = self.stamps+self.delay[:,None] <= time[:,None]+1e-12
        ix = valid.long().sum(1)-1
        stamp = self.stamps[self.rows,ix]
        self.updates.add_((stamp!=self.last_read).long())
        self.last_read.copy_(stamp)
        self.max_age.copy_(torch.maximum(self.max_age,time-stamp))
        return self.pos[self.rows,ix],self.rot[self.rows,ix]


class PelvisPush:
    def __init__(self, env, ref, cfg):
        self.root = env.sim.mj_model.body("robot/pelvis").id
        self.applied = wp.to_torch(env.sim.wp_data.xfrc_applied)[:,self.root,:3]
        n,device=env.N,env.device
        truth = ref.primary_hand_contacts().any(axis=-1)
        near = np.convolve(truth.astype(int),np.ones(51,int),mode="full")[50:50+len(truth)] > 0
        frames = np.flatnonzero(near & ref.padding["core_mask"] & (np.arange(len(truth))<len(truth)-5))
        if not len(frames):
            raise ValueError("No reference approach/hold window for P")
        self.window = torch.tensor(frames,device=device)
        self.frame = torch.zeros(n,dtype=torch.long,device=device)
        self.force = torch.zeros_like(self.applied)
        self.integral = torch.zeros_like(self.force)
        self.expected = torch.zeros_like(self.force)
        self.total_substeps = torch.zeros(n,device=device,dtype=torch.long)
        self.max_force_error = torch.zeros(n,device=device)
        self.lo,self.hi=cfg.push_min_N,cfg.push_max_N
        self.horizon = cfg.max_episode_steps

    def reset(self, mask, frame):
        first = torch.searchsorted(self.window,frame)
        end = torch.searchsorted(self.window,frame+self.horizon-4)
        draw = first+(torch.rand_like(frame,dtype=torch.float)*(end-first)).long()
        start = torch.where(end>first,self.window[draw.clamp(max=len(self.window)-1)],-10)
        self.frame.copy_(torch.where(mask,start,self.frame))
        theta = torch.rand_like(frame,dtype=torch.float)*2*np.pi
        magnitude = torch.rand_like(theta)*(self.hi-self.lo)+self.lo
        force = torch.stack((theta.cos()*magnitude,theta.sin()*magnitude,torch.zeros_like(theta)),-1)
        self.force.copy_(torch.where(mask[:,None],force,self.force))
        self.integral.masked_fill_(mask[:,None],0)
        self.applied.masked_fill_(mask[:,None],0)

    def apply(self, frame):
        active=(frame>=self.frame) & (frame<self.frame+5)
        self.expected.copy_(self.force*active[:,None])

    def apply_substep(self, dt):
        # mjlab writes entity wrenches to MjData each substep. Install our force
        # afterwards and integrate that same solver buffer.
        self.applied.copy_(self.expected)
        self.integral.add_(self.applied*dt)
        self.total_substeps.add_(self.applied.any(dim=1).long())
        self.max_force_error.copy_(torch.maximum(self.max_force_error,(self.applied-self.expected).abs().amax(1)))
