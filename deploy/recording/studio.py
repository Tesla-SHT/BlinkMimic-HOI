"""Render recorded closed-loop poses with a tracking camera and H.264 video."""
from itertools import product
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

import numpy as np
import mujoco

from .overlay import ReferenceOverlay


def smooth_targets(xy, dt, seconds=0.75):
    # Zero-phase smoothing: small contact jitter does not swing the shot.
    result = np.asarray(xy, dtype=float).copy()
    alpha = 1-np.exp(-dt/seconds)
    for i in range(1, len(result)):
        result[i] = result[i-1] + alpha*(result[i]-result[i-1])
    for i in range(len(result)-2, -1, -1):
        result[i] = result[i+1] + alpha*(result[i]-result[i+1])
    return result


def studio_model(scene_path, width, height):
    """Give the recording its own model, lighting and floor material."""
    tree = ET.parse(scene_path)
    root = tree.getroot()
    root.find("compiler").set("meshdir", str(scene_path.parent / "meshes"))
    asset = root.find("asset")
    ET.SubElement(asset, "texture", name="studio_sky", type="skybox", builtin="gradient",
                  rgb1=".24 .32 .39", rgb2=".75 .80 .82", width="128", height="768")
    ET.SubElement(asset, "texture", name="studio_floor", type="2d", builtin="checker",
                  rgb1=".43 .49 .51", rgb2=".48 .54 .56", width="256", height="256")
    ET.SubElement(asset, "material", name="studio_mat", texture="studio_floor",
                  texrepeat="2 2", texuniform="true", reflectance=".04")
    plane = root.find("./worldbody/geom[@type='plane']")
    plane.attrib.update(material="studio_mat", rgba="1 1 1 1", group="2", size="0 0 .01")
    world = root.find("worldbody")
    if world.find("light") is None:
        ET.SubElement(world, "light", pos="0 0 4", dir="0 0 -1", directional="true")
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    model.vis.global_.offwidth, model.vis.global_.offheight = width, height
    model.vis.rgba.haze[:3] = [.48, .55, .60]
    model.vis.headlight.ambient[:] = .4
    model.vis.headlight.diffuse[:] = .68
    return model


def framing_distance(player, poses, targets, camera, aspect):
    """Fit the moving visual meshes of both trajectories with one fixed zoom."""
    model = player.model
    bodies = model.geom_bodyid
    ids = np.flatnonzero((model.body_weldid[bodies] != 0) & np.isin(model.geom_group, (1, 2)))
    bounds = model.geom_aabb[ids]
    signs = np.array(list(product((-1, 1), repeat=3)))
    corners = bounds[:, None, :3] + signs * bounds[:, None, 3:]
    az, el = np.deg2rad([camera.azimuth, camera.elevation])
    forward = np.array([np.cos(az) * np.cos(el), np.sin(az) * np.cos(el), np.sin(el)])
    right = np.array([np.sin(az), -np.cos(az), 0])
    up = np.cross(right, forward)
    # Keep at least 2.5% of the picture clear at each edge.
    tan_v = .95 * np.tan(np.deg2rad(model.vis.global_.fovy / 2))
    actual, reference = mujoco.MjData(model), mujoco.MjData(model)
    distance = 2.65
    for qpos, frame, target in zip(poses, player.states["reference_frame"], targets, strict=True):
        actual.qpos[:] = qpos
        player.set_reference_qpos(reference.qpos, frame)
        for data in (actual, reference):
            mujoco.mj_kinematics(model, data)
            points = (np.einsum("gij,gkj->gki", data.geom_xmat[ids].reshape(-1, 3, 3), corners)
                      + data.geom_xpos[ids, None, :]).reshape(-1, 3) - target
            # Required eye-to-target distance from the horizontal and vertical field of view.
            depth = np.maximum(abs(points @ right) / (aspect * tan_v), abs(points @ up) / tan_v)
            distance = max(distance, np.max(depth - points @ forward))
    return distance


def tracking_camera(player, poses, camera_offset, aspect):
    xy = poses[:, player.root_q:player.root_q+2]
    if player.geometry and player.geometry.qadr is not None:
        adr = player.geometry.qadr
        xy = .78 * xy + .22 * poses[:, adr:adr+2]
    targets = np.column_stack((smooth_targets(xy, player.dt, .35), np.full(len(poses), .78)))
    forward = player.ref.R[0, :, 0]
    camera = mujoco.MjvCamera()
    camera.azimuth = np.degrees(np.arctan2(forward[1], forward[0])) + camera_offset
    camera.elevation = -13
    camera.distance = framing_distance(player, poses, targets, camera, aspect)
    return camera, targets


def record(player, destination, width=640, height=360, *, camera_offset=143, reference_overlay=True):
    destination = Path(destination)
    if destination.suffix.lower() != ".mp4":
        raise ValueError("Recording requires an .mp4 filename")
    destination.parent.mkdir(parents=True, exist_ok=True)
    model = studio_model(player.scene_path, width, height)
    data = mujoco.MjData(model)
    overlay = ReferenceOverlay(model, player) if reference_overlay else None
    opt = mujoco.MjvOption()
    opt.geomgroup[:] = [0, 1, 1, 0, 0, 0]
    poses = np.asarray(player.states["qpos"])
    camera, targets = tracking_camera(player, poses, camera_offset, width / height)
    # Encoding into a temporary file keeps incomplete videos out of the gallery.
    with TemporaryDirectory(dir=destination.parent) as temp:
        partial = Path(temp) / "render.mp4"
        command = ["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                   "-s", f"{width}x{height}", "-r", str(round(1/player.dt)), "-i", "-",
                   "-an", "-c:v", "libx264", "-threads", "2", "-crf", "20", "-preset", "fast",
                   "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(partial)]
        with mujoco.Renderer(model, height=height, width=width, max_geom=2 * model.ngeom + 100) as renderer:
            with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
                for qpos, target, frame in zip(poses, targets, player.states["reference_frame"], strict=True):
                    data.qpos[:] = qpos
                    mujoco.mj_forward(model, data)
                    camera.lookat[:] = target
                    renderer.update_scene(data, camera=camera, scene_option=opt)
                    if overlay is not None:
                        overlay.append(frame, opt, renderer.scene)
                    encoder.stdin.write(renderer.render().tobytes())
                encoder.stdin.close()
                if encoder.wait():
                    raise RuntimeError("FFmpeg failed to encode the rollout")
        partial.replace(destination)
