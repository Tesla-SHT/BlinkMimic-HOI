"""Shared nominal Blink MJCFs and name maps for training and deployment."""
from pathlib import Path
import json
import xml.etree.ElementTree as ET
import numpy as np
import mujoco

from motion_tools.blink_reference import permutation
from motion_tools.policy_bundle import BODY_PROFILE, HOI_PROFILE, canonical_profile


MODEL_XML = Path(__file__).resolve().parents[1] / "assets/robots/g1_29dof_no_hands/blink.xml"


HOI_DATA = MODEL_XML.parents[3] / "data/hoi"


def drive_contract(directory):
    """Robot and actuator properties for standalone training on one basket clip."""
    path = MODEL_XML.parents[1] / "g1_inspire_53dof/physical_drive.json"
    contract = json.loads(path.read_text())
    contract.pop("transfer_target_velocity_limits")
    with np.load(Path(directory) / "motion.npz", allow_pickle=False) as clip:
        contract["motion_frames"] = len(clip["joint_pos"])
    return contract


def flat_base_points(model, data, body):
    """Find one exterior mesh face that can support the rigid body's center of mass."""
    from scipy.spatial import ConvexHull

    if model.body_jntnum[model.body_rootid == body].sum() != 1:
        return None  # A single rigid support polygon cannot represent an articulated object.
    solid = np.flatnonzero((model.body_rootid[model.geom_bodyid] == body)
                           & ((model.geom_contype | model.geom_conaffinity) != 0))
    origin = data.xpos[body]
    rotation = data.xmat[body].reshape(3, 3)
    up = rotation.T @ (-model.opt.gravity / np.linalg.norm(model.opt.gravity))
    com = (data.subtree_com[body] - origin) @ rotation
    meshes, bounds = [], []
    for geom in solid:
        if model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_MESH:
            mesh = model.geom_dataid[geom]
            start = model.mesh_vertadr[mesh]
            vertices = model.mesh_vert[start:start + model.mesh_vertnum[mesh]]
            world = vertices @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom]
            meshes.append((world - origin) @ rotation)
        else:
            bounds.append(((data.geom_xpos[geom] - origin) @ rotation, model.geom_rbound[geom]))
    if not meshes:
        return None
    all_vertices = np.concatenate(meshes)
    for vertices in meshes:
        hull = ConvexHull(vertices)
        normal = hull.equations[np.argmin(hull.equations[:, :3] @ up), :3]
        if normal @ up > -.98:
            continue
        depth = vertices @ normal
        floor = depth.max()
        # The face must be exposed beneath the whole object, not the bottom of
        # a handle or a single leg. Ignore bevels narrower than 0.05 mm.
        if ((all_vertices @ normal).max() > floor + .00005
                or any(center @ normal + radius > floor + .00005 for center, radius in bounds)):
            continue
        face = vertices[depth >= floor - .00005]
        if len(face) < 4:
            continue
        axis = np.eye(3)[np.argmin(abs(normal))]
        x = axis - (axis @ normal) * normal
        x /= np.linalg.norm(x)
        plane = np.stack((x, np.cross(normal, x)), axis=1)
        xy = face @ plane
        polygon = ConvexHull(xy)
        equations = polygon.equations
        if np.max(equations[:, :2] @ (com @ plane) + equations[:, 2]) >= 0:
            continue
        center = xy[polygon.vertices].mean(axis=0)
        radius = -np.max(equations[:, :2] @ center + equations[:, 2])
        if radius < .01:
            continue
        # Keep all four spheres inside the footprint. Their lowest tangents
        # coincide with the measured face; the original grasp hull stays intact.
        sphere = min(.002, .05 * radius)
        offsets = np.array([[1., 0.], [-1., 0.], [0., 1.], [0., -1.]])
        points = (center + .88 * radius * offsets) @ plane.T + (floor - sphere) * normal
        return points, sphere
    return None


def add_planar_supports(root, model, object_bodies):
    from deploy.sim_env.object_scene import numbers

    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    world = root.find("worldbody")
    fixtures = [g for g in world.findall("geom") if g.get("type") == "plane"]
    moving = []
    for name in object_bodies:
        body = world.find(f"body[@name='{name}']")
        if model.body(name).jntnum[0]:
            moving.append(body)
        else:
            fixtures.extend(g for g in body.iter("geom")
                            if int(g.get("contype", "1")) or int(g.get("conaffinity", "1")))
    for body in moving:
        patch = flat_base_points(model, data, model.body(body.get("name")).id)
        if patch is None:
            continue
        points, radius = patch
        for i, pos in enumerate(points):
            name = f"{body.get('name')}_support_point_{i}"
            ET.SubElement(body, "geom", name=name, type="sphere", size=numbers([radius]),
                          pos=numbers(pos), contype="0", conaffinity="0", density="0", group="5",
                          rgba="0 0 0 0")
            for j, fixture in enumerate(fixtures):
                target = fixture.attrib.setdefault("name", f"support_surface_{j}")
                friction = np.fromstring(fixture.get("friction", root.find("default/geom").get("friction")), sep=" ")
                ET.SubElement(root.find("contact"), "pair", geom1=name, geom2=target, condim="4",
                              friction=numbers(friction[[0, 0, 1, 2, 2]]))


def build_hoi_xml(directory, output, *, objects=False, contract=None):
    from deploy.sim_env.object_scene import build_scene, numbers
    directory, output = Path(directory), Path(output)
    if contract is None:
        contract = drive_contract(directory)
    model, _, object_bodies = build_scene(directory / "robot.urdf", directory / "motion.npz", contract, output, include_objects=objects)
    tree = ET.parse(output / "scene.xml")
    root = tree.getroot()
    if objects:
        add_planar_supports(root, model, object_bodies)
        # Use torsional friction on all manipulated objects, including after release.
        for body_name in object_bodies:
            body = root.find(f"./worldbody/body[@name='{body_name}']")
            if body.find("freejoint") is None and body.find("joint[@type='free']") is None:
                continue
            for geom in body.iter("geom"):
                if geom.get("contype","1") != "0" or geom.get("conaffinity","1") != "0":
                    geom.set("condim","4")
    root.find("compiler").set("meshdir", "meshes")
    root.find("option").attrib.update(cone="pyramidal", iterations="10", ls_iterations="20",
                                      tolerance="1e-8", ccd_iterations="35" if objects else "50")
    for mesh in root.findall("./asset/mesh"):
        mesh.set("file", Path(mesh.get("file")).name)
    custom = ET.SubElement(root, "custom")
    for name, values in (("q0", contract["action_offset"]), ("alpha", contract["action_scale"]),
                         ("speed_limit", contract["joint_velocity_limits"]),
                         ("soft_range", np.ravel(contract["soft_joint_pos_limits"]))):
        ET.SubElement(custom, "numeric", name=name, data=" ".join(map(str, values)))
    for name, limits in zip(contract["simulation_joint_names"], contract["joint_pos_limits"], strict=True):
        root.find(f".//body/joint[@name='{name}']").set("range", numbers(limits))
    path = output / ("scene.xml" if objects else "robot.xml")
    tree.write(path, encoding="unicode")
    return path


def attach_hoi_objects(spec, scene_xml):
    """Attach the published ground and object subtrees beside the mjlab robot entity."""
    root = ET.parse(scene_xml).getroot()
    world = root.find("worldbody")
    for node in list(world):
        if node.tag != "geom" and not node.get("name", "").startswith("object"):
            world.remove(node)
    meshes = {g.get("mesh") for g in world.iter("geom")}
    asset = root.find("asset")
    for node in list(asset):
        if node.tag == "mesh" and node.get("name") not in meshes:
            asset.remove(node)
    for exclusion in root.findall("contact/exclude"):
        root.find("contact").remove(exclusion)
    for tag in ("actuator", "custom"):
        root.remove(root.find(tag))
    path = Path(scene_xml).with_name("objects.xml")
    ET.ElementTree(root).write(path, encoding="unicode")
    spec.attach(mujoco.MjSpec.from_file(str(path)), prefix="", frame=spec.worldbody.add_frame())


class BasketGeometry:
    """Shared geom-pair labels and collision-box vertices in link coordinates."""
    def __init__(self, model, tracked):
        import itertools
        self.points = ["L_hand_base_link", "R_hand_base_link",
                       *(n for n in tracked if n.startswith(("L_", "R_")))]
        if len(self.points) != 12:
            raise ValueError("Expected two palms and ten named fingertips")
        roots = [b for b in range(1, model.nbody) if model.body_parentid[b] == 0
                 and model.body(b).name.startswith("object")]
        dynamic = [b for b in roots if model.body_jntnum[b] and
                   model.jnt_type[model.body_jntadr[b]] == mujoco.mjtJoint.mjJNT_FREE]
        if len(dynamic) != 1 and (dynamic or len(roots) != 1):
            raise ValueError("Expected one free primary object or a single fixed task object")
        self.basket, = dynamic or roots
        supports = sorted(set(roots)-{self.basket}, key=lambda b: model.body(b).name)
        self.names = [model.body(b).name.split("_",1)[1] for b in (self.basket,*supports)]
        self.support_names = ["ground", *("cart" if n=="utility_cart" else n for n in self.names[1:])]
        self.support_names += ["table","cart"][len(supports):]
        rims_by_fixture = {}
        joint = model.body_jntadr[self.basket]
        if any(model.body_jntnum[b] for b in supports):
            raise ValueError("Expected fixed secondary supports")
        self.qadr = int(model.jnt_qposadr[joint]) if dynamic else None
        self.vadr = int(model.jnt_dofadr[joint]) if dynamic else None
        if not dynamic:
            self.support_names = ["ground", "left_foot", "right_foot"]
        # -2 basket, -1 irrelevant, 0..11 exact hand point, 12/13 hand, 14..16 supports.
        self.group = np.full(model.ngeom, -1, np.int32)
        self.point = self.group.copy()
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        vertices, heights = [], [0., None, None]
        signs = np.array(list(itertools.product((-1., 1.), repeat=3)))
        for g, body in enumerate(model.geom_bodyid):
            name = model.body(body).name.split("/")[-1]
            if not dynamic and name in ("left_ankle_roll_link", "right_ankle_roll_link"):
                self.group[g] = 15 + int(name.startswith("right"))
            if name.startswith(("L_", "R_")):
                self.group[g] = 12 + int(name.startswith("R_"))
                if name in self.points:
                    self.point[g] = self.points.index(name)
            if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE:
                self.group[g] = 14
            ancestor = body
            while ancestor and ancestor not in roots:
                ancestor = model.body_parentid[ancestor]
            if ancestor not in roots:
                continue
            category = -2 if ancestor == self.basket else 15 + supports.index(ancestor)
            self.group[g] = category
            if not (model.geom_contype[g] or model.geom_conaffinity[g]):
                continue
            if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
                local = model.geom_size[g]*signs
            elif model.geom_type[g] == mujoco.mjtGeom.mjGEOM_CYLINDER:
                radius, half_height = model.geom_size[g, :2]
                angles = 2*np.pi*np.arange(64)/64
                ring = radius*np.column_stack((np.cos(angles), np.sin(angles)))
                local = np.vstack([np.column_stack((ring, np.full(len(ring), z)))
                                   for z in (-half_height, half_height)])
            elif model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                mesh = model.geom_dataid[g]
                start = model.mesh_vertadr[mesh]
                local = model.mesh_vert[start:start+model.mesh_vertnum[mesh]]
            else:
                raise ValueError(f"Unsupported HOI collider {model.geom(g).name}")
            corners = data.geom_xpos[g] + local @ data.geom_xmat[g].reshape(3,3).T
            if ancestor == self.basket:
                vertices.extend((corners-data.xpos[ancestor]) @ data.xmat[ancestor].reshape(3,3))
            else:
                h = heights[category-14]
                heights[category-14] = max(-np.inf if h is None else h, corners[:,2].max())
                if "_rim_" in model.geom(g).name and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
                    rims_by_fixture.setdefault(ancestor,[]).append(g)
        self.vertices = np.array(vertices, dtype=np.float32)
        self.support_heights = heights
        openings = [ids for ids in rims_by_fixture.values() if len(ids)>=8]
        if len(openings) == 1:
            z = data.xmat[self.basket].reshape(3,3)[2]
            self.up = np.eye(3)[np.argmax(abs(z))]*np.sign(z[np.argmax(abs(z))])
            h = self.vertices @ self.up
            rim = self.vertices[h >= h.max()-.0015]
            self.mouth = (rim.max(0)+rim.min(0))/2
            rims = data.geom_xpos[openings[0]]
            self.bin_top = rims.mean(0)
            # Distance to the nearest inner edge of the 32 physical rim boxes.
            radius = np.linalg.norm(rims[:,:2]-self.bin_top[:2],axis=1)
            inward = []
            for g in openings[0]:
                radial = self.bin_top[:2]-data.geom_xpos[g,:2]
                radial = radial / np.linalg.norm(radial)
                inward.append(abs(radial @ data.geom_xmat[g].reshape(3,3)[:2]) @ model.geom_size[g])
            self.bin_radius = float((radius-np.array(inward)).min())


def named_drives(model, names, prefix=""):
    joints = np.array([model.joint(prefix+n).id for n in names])
    drives = np.array([model.actuator(prefix+n).id for n in names])
    if not np.array_equal(model.actuator_trnid[drives, 0], joints):
        raise ValueError("Actuator transmission differs from its named joint")
    return dict(joint=joints, actuator=drives, qpos=model.jnt_qposadr[joints],
                qvel=model.jnt_dofadr[joints], limits=model.jnt_range[joints])


def build_model(profile=BODY_PROFILE):
    profile = canonical_profile(profile)
    if profile == HOI_PROFILE:
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as temp:
            return mujoco.MjModel.from_xml_path(str(build_hoi_xml(HOI_DATA / "transfer_basket", temp)))
    if profile != BODY_PROFILE:
        raise ValueError(f"Unknown Blink profile {profile}")
    return mujoco.MjModel.from_xml_path(str(MODEL_XML))


def build_joint_maps(model, motion, contract):
    actor = list(contract["action_joint_names"])
    reference = list(contract["reference_joint_names"])
    source = list(motion["joint_names"])
    if contract.get("profile") == HOI_PROFILE:
        return dict(**named_drives(model, actor), source_to_actor=permutation(source, actor, 41),
                    source_to_reference=permutation(source, reference, 41),
                    reference_to_actor=permutation(reference, actor, 41))
    drives = [model.joint(int(j)).name for j in model.actuator_trnid[:, 0]]
    aids = permutation(drives, actor)
    joints = model.actuator_trnid[aids, 0]
    return dict(actuator=aids, qpos=model.jnt_qposadr[joints], qvel=model.jnt_dofadr[joints],
                limits=model.jnt_range[joints], source_to_actor=permutation(source, actor),
                source_to_reference=permutation(source, reference), reference_to_actor=permutation(reference, actor))
