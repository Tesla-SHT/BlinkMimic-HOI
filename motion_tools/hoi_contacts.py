"""Reference contact intent and collision-surface targets shared by training and replay."""
import mujoco
import numpy as np
from scipy.spatial import ConvexHull, cKDTree

from motion_tools.hoi_control import HoiControl


LOAD_CHANNELS = ("primary_nonhand", "unintended_primary_nonhand", "unintended_fixture")


def digit_columns(ref, tracked, side):
    """Return annotated link and source digit column in thumb-to-pinky order."""
    prefix = "L_" if side == "left" else "R_"
    labels = ref.contacts.get("contact_target_link_names_"+side)
    names = tuple(labels[1:]) if labels is not None else tuple(n for n in tracked if n.startswith(prefix))
    digits = ("thumb","index","middle","ring","pinky")
    by_digit = {n.split("_")[1]: (n,j) for j,n in enumerate(names) if n.startswith(prefix)}
    if len(names) != 5 or set(by_digit) != set(digits):
        raise ValueError(f"Invalid digit target names for {side}: {names}")
    return [by_digit[digit] for digit in digits]


def standing_prefix(ref, dt=.02):
    """Require a sustained quiet start, then taper over the first moving half-second."""
    quiet = ((np.linalg.norm(ref.v, axis=1) < .025) & (np.linalg.norm(ref.w, axis=1) < .1)
             & (np.abs(ref.dq).max(axis=1) < .15))
    if hasattr(ref, "scene"):
        for linear, angular in zip(ref.scene["lin_vel"], ref.scene["ang_vel"], strict=True):
            quiet &= (np.linalg.norm(linear, axis=1) < .025) & (np.linalg.norm(angular, axis=1) < .1)
    moving = np.flatnonzero(~quiet)
    stop = moving[0] if len(moving) else len(quiet)
    if stop * dt < .25:
        return np.zeros(len(quiet), np.float32)
    fraction = np.clip((np.arange(len(quiet)) - stop) * dt / .5, 0., 1.)
    return (1. - fraction**2 * (3. - 2.*fraction)).astype(np.float32)


class ContactIntent:
    """Signed pair IDs identify robot link/object pairs across CPU and Warp.

    Positive IDs denote non-hand/primary contact. Negative IDs denote robot/fixture
    contact. Zero is unmonitored. Exemptions apply only to the named pair and frame.
    """
    def __init__(self, model, geometry, ref, contract, prefix="", measure_support=False):
        self.pairs = np.zeros((model.ngeom, model.ngeom), np.int32)
        masks = [np.zeros(len(ref.q), bool)]
        active = (model.geom_contype | model.geom_conaffinity) != 0
        columns = dict(digit_columns(ref, geometry.points[2:], "left")
                       + digit_columns(ref, geometry.points[2:], "right"))
        self.digit_names = list(columns)
        self.digit_by_geom = np.full(model.ngeom, -1, np.int32)
        for j,name in enumerate(self.digit_names):
            self.digit_by_geom[active & (model.geom_bodyid == model.body(prefix+name).id)] = j
        primary = ref.scene["primary"]
        pelvis = model.body(prefix+"pelvis").id
        for index in range(len(ref.scene["names"])):
            obj, = [b for b in range(1,model.nbody) if model.body_parentid[b] == 0
                    and model.body(b).name.startswith(f"object{index}_")]
            fixtures = np.flatnonzero(active & (model.body_rootid[model.geom_bodyid] == obj))
            for body in np.flatnonzero(model.body_rootid == model.body_rootid[pelvis]):
                link = model.body(body).name.removeprefix(prefix)
                hand = link.startswith(("L_", "R_"))
                if index == primary and hand:
                    continue
                geoms = np.flatnonzero(active & (model.geom_bodyid == body))
                if not len(geoms) or not len(fixtures):
                    continue
                label = len(masks) * (1 if index == primary else -1)
                self.pairs[np.ix_(geoms, fixtures)] = label
                self.pairs[np.ix_(fixtures, geoms)] = label
                mask = np.zeros(len(ref.q), bool)
                if hand:
                    side = "left" if link.startswith("L_") else "right"
                    truth = ref.contacts.get("contact_truth_"+side)
                    if truth is None:
                        mask |= ref.contacts["contact_activity_"+side][:,index] > 0
                    elif link in columns:
                        mask |= truth[:,index,columns[link]] > 0
                feet = ref.contacts.get("reference_primary_foot_contact")
                if index == primary and feet is not None and link in ("left_ankle_roll_link", "right_ankle_roll_link"):
                    mask |= feet[:,int(link.startswith("right"))]
                masks.append(mask)
        self.allowed = np.stack(masks, axis=1)
        data = mujoco.MjData(model)
        root = model.jnt_qposadr[model.body_jntadr[model.body(prefix+"pelvis").id]]
        names = contract["simulation_joint_names"]
        adr = [model.joint(prefix+n).qposadr[0] for n in names]
        angles = HoiControl(contract, names).expand(ref.q)
        margins = model.geom_margin.copy()
        groups = model.geom_group.copy()
        self.support = np.zeros((len(ref.q),3),bool)
        try:
            if measure_support:
                # Kinematic placements can leave a small clearance above a surface.
                model.geom_margin[geometry.group == -2] += .015
                model.geom_group[:] = np.where(active & (geometry.group>=14),5,0)
                ray_groups = np.array([0,0,0,0,0,1],np.uint8)
                hit = np.zeros(1,np.int32)
            for t in range(len(ref.q)):
                data.qpos[root:root+7] = np.r_[ref.p[t], ref.quat[t]]
                data.qpos[adr] = angles[t]
                if geometry.qadr is not None:
                    data.qpos[geometry.qadr:geometry.qadr+7] = np.r_[
                        ref.scene["pos"][primary,t], ref.scene["quat"][primary,t]]
                mujoco.mj_fwdPosition(model, data)
                contacts = data.contact
                pairs = contacts.geom[contacts.dist <= 0]
                ids = np.abs(self.pairs[pairs[:,0], pairs[:,1]])
                self.allowed[t, ids[ids != 0]] = True
                if measure_support:
                    a,b = geometry.group[contacts.geom].T
                    normal_z = contacts.frame[:,2]
                    for side in (b[(a==-2)&(normal_z<-.5)],a[(b==-2)&(normal_z>.5)]):
                        self.support[t,side[side>=14]-14] = True
                    if geometry.qadr is not None:
                        distance = mujoco.mj_ray(model,data,data.xpos[geometry.basket],np.array([0.,0.,-1.]),
                                                 ray_groups,1,-1,hit)
                        bottom = (geometry.vertices @ data.xmat[geometry.basket].reshape(3,3)[2]).min()
                        if distance >= 0 and abs(distance+bottom)<.03:
                            self.support[t,geometry.group[hit[0]]-14] = True
        finally:
            model.geom_margin[:] = margins
            model.geom_group[:] = groups

    def accumulate(self, output, label, frame, impulse):
        if label > 0:
            output[0] += impulse
        if label and not self.allowed[frame, abs(label)]:
            output[1 if label > 0 else 2] += impulse


def _collision_surface(model, data, body, spacing=.004):
    """Sample exposed convex collider faces in body coordinates, including seams of compound assets."""
    hulls, parts = [], []
    for gid in np.flatnonzero(((model.geom_contype | model.geom_conaffinity) != 0) & (model.geom_bodyid == body)):
        kind, size = model.geom_type[gid], model.geom_size[gid]
        if kind == mujoco.mjtGeom.mjGEOM_MESH:
            mesh = model.geom_dataid[gid]
            start = model.mesh_vertadr[mesh]
            vertices = model.mesh_vert[start:start+model.mesh_vertnum[mesh]]
        elif kind == mujoco.mjtGeom.mjGEOM_BOX:
            vertices = (2*np.indices((2,2,2)).reshape(3,-1).T-1)*size
        elif kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
            theta = np.arange(128)*np.pi/64
            ring = size[0]*np.column_stack((np.cos(theta), np.sin(theta)))
            vertices = np.vstack([np.column_stack((ring, np.full(len(ring), z))) for z in (-size[1], size[1])])
        else:
            raise ValueError(f"Unsupported contact-target collider {model.geom(gid).name}")
        vertices = ((vertices @ data.geom_xmat[gid].reshape(3,3).T + data.geom_xpos[gid]
                     - data.xpos[body]) @ data.xmat[body].reshape(3,3))
        hull = ConvexHull(vertices)
        cloud = []
        for a,b,c in vertices[hull.simplices]:
            rows = max(1, int(np.ceil(max(np.linalg.norm(b-a), np.linalg.norm(c-a))/spacing)))
            for row in range(rows+1):
                left, right = a+(b-a)*row/rows, a+(c-a)*row/rows
                cols = int(np.ceil(np.linalg.norm(left-right)/spacing))
                cloud.append(np.linspace(left, right, cols+1))
        parts.append(np.concatenate(cloud))
        hulls.append((vertices.min(0), vertices.max(0), np.unique(hull.equations.round(10),axis=0)))
    exposed = []
    for index, points in enumerate(parts):
        keep = np.ones(len(points), bool)
        for j,(lo,hi,planes) in enumerate(hulls):
            if j == index:
                continue
            candidates = np.flatnonzero(keep & ((points > lo) & (points < hi)).all(axis=1))
            for start in range(0,len(candidates),512):
                ix = candidates[start:start+512]
                keep[ix] = (points[ix] @ planes[:,:3].T + planes[:,3]).max(axis=1) >= -1e-6
        exposed.append(points[keep])
    return cKDTree(np.concatenate(exposed))


def grasp_sites(model, geometry, ref, tracked):
    """Pair an exposed object surface with a surface point on each annotated finger."""
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    primary = ref.scene["primary"]
    digits, targets, offsets, valid = [], [], [], []
    if not all("contact_target_pos_"+s+"_obj" in ref.contacts for s in ("left","right")):
        return None
    surface = _collision_surface(model, data, geometry.basket)
    from motion_tools.blink_reference import rotation_matrices
    rotation = rotation_matrices(ref.scene["quat"][primary])
    desired = ref.primary_hand_contacts()
    for h,side in enumerate(("left","right")):
        positions = ref.contacts["contact_target_pos_"+side+"_obj"][:,primary,1:]
        flags = ref.contacts["contact_target_valid_"+side][:,primary,1:].astype(bool) & desired[:,h,None]
        for name,j in digit_columns(ref, tracked, side):
            mask = flags[:,j]
            target = np.zeros((len(mask),3),np.float32)
            offset = np.zeros_like(target)
            if mask.any():
                target[mask] = surface.data[surface.query(positions[mask,j])[1]]
                world = ref.scene["pos"][primary,mask] + (rotation[mask] @ target[mask,:,None])[...,0]
                b = ref.body_names.index(name)
                local = ((world-ref.body_p[mask,b])[:,None,:] @ ref.body_R[mask,b])[:,0]
                tip = _collision_surface(model, data, model.body(name).id)
                offset[mask] = tip.data[tip.query(local)[1]]
            digits.append(name)
            targets.append(target)
            offsets.append(offset)
            valid.append(mask)
    return digits, np.stack(targets,1), np.stack(offsets,1), np.stack(valid,1)
