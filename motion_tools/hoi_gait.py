"""Per-foot support targets and nominal gait measurements for physical HOI."""
import mujoco
import numpy as np


FEET = ("left_ankle_roll_link", "right_ankle_roll_link")
STANCE_LOAD_N = 5.


def transition_window(target, radius=3):
    """Per-foot tolerance around labeled support changes, including fixture changes."""
    changed = np.zeros_like(target, dtype=bool)
    changed[1:] = target[1:] != target[:-1]
    padded = np.pad(changed, ((radius, radius), (0, 0)))
    return np.lib.stride_tricks.sliding_window_view(padded, 2*radius + 1, axis=0).any(-1)


class FootSupport:
    """Surface IDs are -1 for swing, 0 for the floor, and 1 + scene object index."""

    def __init__(self, model, ref, prefix="", dt=.02):
        active = (model.geom_contype | model.geom_conaffinity) != 0
        self.foot = np.full(model.ngeom, -1, np.int32)
        self.surface = np.full(model.ngeom, -1, np.int32)
        floor, = np.flatnonzero(active & (model.geom_type == mujoco.mjtGeom.mjGEOM_PLANE))
        self.surface[floor] = 0
        data = mujoco.MjData(model)
        mujoco.mj_kinematics(model, data)
        self.floor_z = float(data.geom_xpos[floor, 2])
        for index in range(len(ref.scene["names"])):
            root, = [b for b in range(1, model.nbody) if model.body_parentid[b] == 0
                     and model.body(b).name.startswith(f"object{index}_")]
            self.surface[active & (model.body_rootid[model.geom_bodyid] == root)] = index + 1

        geoms, clearance, speeds, centers_xy = [], [], [], []
        for side, name in enumerate(FEET):
            ids = np.flatnonzero(active & (model.geom_bodyid == model.body(prefix + name).id))
            if not len(ids) or not np.all(model.geom_type[ids] == mujoco.mjtGeom.mjGEOM_SPHERE):
                raise ValueError(f"Expected spherical sole contact points on {name}")
            self.foot[ids] = side
            geoms.append(ids)
            b = ref.body_names.index(name)
            center = ref.body_p[:, b] + ref.body_R[:, b] @ model.geom_pos[ids].mean(axis=0)
            centers_xy.append(center[:, :2])
            centers_z = ref.body_p[:, b, 2, None] + ref.body_R[:, b, 2] @ model.geom_pos[ids].T
            clearance.append((centers_z - model.geom_size[ids, 0]).min(axis=1) - self.floor_z)
            speeds.append(np.linalg.norm(np.gradient(ref.body_p[:, b, :2], dt, axis=0), axis=1))
        self.geoms = np.stack(geoms)
        self.radii = model.geom_size[self.geoms, 0].copy()
        self.clearance = np.stack(clearance, axis=1).astype(np.float32)
        self.center_xy = np.stack(centers_xy, axis=1).astype(np.float32)
        speed = np.stack(speeds, axis=1)
        # Correct only a positive hover datum. Explicit support labels and their
        # physical clearance (including a raised fixture) stay in scene coordinates.
        self.floor_offset = np.zeros(2)
        primary = ref.contacts.get("reference_primary_foot_contact")
        for side, label in enumerate(("l", "r")):
            if f"source_{label}_foot_sole_stick_active" in ref.contacts or (
                    primary is not None and primary[:, side].any()):
                continue
            height = self.clearance[:, side]
            low_slow = (height <= np.quantile(height, .30)) & (speed[:, side] <= .15)
            if low_slow.any():
                self.floor_offset[side] = max(0., float(np.median(height[low_slow])))
        self.clearance -= self.floor_offset
        enter = (self.clearance <= .01) & (speed <= .15)
        leave = (self.clearance > .02) | (speed > .25)
        stance = enter.copy()
        for t in range(1, len(stance)):
            stance[t] |= stance[t - 1] & ~leave[t]
        for side, label in enumerate(("l", "r")):
            key = f"source_{label}_foot_sole_stick_active"
            if key in ref.contacts:
                stance[:, side] = ref.contacts[key]
        self.target = np.where(stance, 0, -1).astype(np.int32)
        if primary is not None:
            self.target[primary] = 1 + ref.scene["primary"]

    def sole_clearance(self, data):
        return (data.geom_xpos[self.geoms, 2] - self.radii).min(axis=1) - self.floor_z

    def accumulate(self, model, data, contact, frame, impulse, totals):
        a, b = contact.geom
        foot, surface = self.foot[a], self.surface[b]
        upward = -contact.frame[2]
        if foot < 0:
            foot, surface = self.foot[b], self.surface[a]
            upward = -upward
        if foot < 0 or surface < 0 or upward <= .5 or impulse <= 0:
            return
        bodies = model.geom_bodyid[[a, b]]
        velocity = data.cvel[bodies]
        lever = contact.pos - data.subtree_com[model.body_rootid[bodies]]
        va, vb = velocity[:, 3:] + np.cross(velocity[:, :3], lever)
        normal = contact.frame[:3]
        relative = va - vb
        speed = np.linalg.norm(relative - normal * (relative @ normal))
        totals[foot, 0] += impulse
        totals[foot, 1] += impulse * speed
        if surface == self.target[frame, foot]:
            totals[foot, 2] += impulse
            totals[foot, 3] += impulse * speed


def intended_swing_report(reference_swing, unloaded, clearance, reference_clearance):
    """Match air bouts one-to-one at temporal IoU >= 0.5. Missing swings score zero height."""
    def intervals(mask):
        edges = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(int)))
        return list(zip(edges[::2], edges[1::2]))

    wanted = intervals(reference_swing)
    actual = intervals(unloaded)
    candidates = []
    for i, (a, b) in enumerate(wanted):
        for j, (c, d) in enumerate(actual):
            overlap = min(b, d) - max(a, c)
            union = max(b, d) - min(a, c)
            if 2 * overlap >= union and (d < len(unloaded) or b == d == len(reference_swing)):
                candidates.append((overlap / union, i, j))
    matched, used = {}, set()
    for _, i, j in sorted(candidates, reverse=True):
        if i not in matched and j not in used:
            matched[i] = actual[j]
            used.add(j)
    peaks = []
    for i, (a, b) in enumerate(wanted):
        if i in matched:
            c, d = matched[i]
            peaks.append(float(100 * max(0., clearance[max(a,c):min(b,d)].max())))
        else:
            peaks.append(0.)
    unloaded_frames = int((reference_swing[:len(unloaded)] & unloaded).sum())
    return dict(expected=len(wanted), recalled=len(matched), missed=len(wanted)-len(matched),
                recall_fraction=len(matched)/len(wanted) if wanted else None,
                unloaded_fraction=unloaded_frames/int(reference_swing.sum()) if wanted else None,
                median_clearance_cm=float(np.median(peaks)) if wanted else None, peak_clearances_cm=peaks,
                reference_median_clearance_cm=float(np.median([100*reference_clearance[a:b].max()
                                                               for a,b in wanted])) if wanted else None)


def gait_report(impulses, clearance, schedule, dt):
    """Compare matched control intervals. Edge-truncated swings do not enter bout statistics."""
    def bouts(contact, height):
        transitions = np.diff(contact.astype(int))
        starts, ends = np.flatnonzero(transitions == -1) + 1, np.flatnonzero(transitions == 1) + 1
        ends = ends[ends > (starts[0] if len(starts) else len(contact))]
        swings = list(zip(starts, ends))
        return dict(touchdowns=int((transitions == 1).sum()),
                    short_swings=int(sum((b - a) * dt <= .1 + 1e-9 for a, b in swings)),
                    median_swing_clearance_cm=float(100*np.median([height[a:b].max() for a,b in swings]))
                    if swings else None)

    out = {}
    impulses = np.asarray(impulses)
    frames = np.minimum(np.arange(len(impulses)) + 1, len(schedule.target) - 1)
    for i, side in enumerate(("left", "right")):
        # 5 N average compressive load across a control interval.
        load = impulses[:, i, 0]
        down = load >= STANCE_LOAD_N * dt
        measured = bouts(down, clearance[:, i])
        measured["stance_sole_slip_cm_s"] = (float(100 * impulses[down, i, 1].sum() / load[down].sum())
                                               if down.any() else None)
        stance = schedule.target[frames, i] >= 0
        measured["intended_support_fraction"] = (float((impulses[stance, i, 2] >= STANCE_LOAD_N * dt).mean())
                                                if stance.any() else None)
        full_frames = np.minimum(np.arange(len(schedule.target)) + 1, len(schedule.target) - 1)
        intended = intended_swing_report(schedule.target[full_frames, i] < 0, ~down, clearance[:, i],
                                         schedule.clearance[full_frames, i])
        out[side] = dict(measured=measured, reference=bouts(stance, schedule.clearance[frames, i]),
                         intended_swings=intended)
    return out
