"""Nominal CPU MuJoCo closed-loop playback of a schema 3 actor."""
from contextlib import contextmanager
import json
import threading
import time
from pathlib import Path

import mujoco
import numpy as np
import onnxruntime as ort

from deploy.utils.blink_policy import BlinkPolicy
from motion_tools.blink_model import BasketGeometry, HOI_PROFILE, build_joint_maps, named_drives
from motion_tools.blink_reference import basket_reference, load_lafan, load_hoi
from motion_tools.hoi_contacts import standing_prefix
from motion_tools.hoi_events import opening_stance_result
from motion_tools.hoi_gait import FootSupport, gait_report
from motion_tools.policy_bundle import load_bundle, validate_blink_io
from scripts.sim2sim.tracking_metrics import root_tracking_error, tracking_failed


class BlinkPolicyPlayer:
    def __init__(self, policy, output):
        policy = Path(policy).resolve()
        c = load_bundle(policy)
        self.dt = c["control_dt"]
        objects = c.get("scene_mode") == "object"
        self.scene_path = policy.parent / ("scene.xml" if objects else "robot.xml")
        self.model = mujoco.MjModel.from_xml_path(str(self.scene_path))
        self.geometry = BasketGeometry(self.model,c["tracked_body_names"]) if objects else None
        if not np.isclose(self.model.opt.timestep, c["physics_dt"]):
            raise ValueError("Physics timestep differs from bundle")
        self.substeps = round(self.dt / c["physics_dt"])
        self.data = mujoco.MjData(self.model)
        self.root_id = self.model.body("pelvis").id
        root_joint = self.model.body_jntadr[self.root_id]
        self.root_q = self.model.jnt_qposadr[root_joint]
        self.root_v = self.model.jnt_dofadr[root_joint]
        motion = policy.parent / "motion.npz"
        self.control = None
        if c["profile"] == HOI_PROFILE:
            from motion_tools.hoi_control import HoiControl, PayloadDrive
            self.ref = load_hoi(motion, c["action_joint_names"], c["command_velocity_joint_names"])
            if objects:
                self.basket = basket_reference(self.ref)
                primary = self.ref.scene["primary"]
                name = self.model.body(self.geometry.basket).name
                if not name.startswith(f"object{primary}_"):
                    raise ValueError("Scene model primary object differs from the motion")
                if self.geometry.qadr is not None:
                    # Portable URDF root links may all be called "object".
                    supports = [n for i,n in enumerate(self.ref.scene["names"]) if i != primary]
                    self.geometry.support_names[1:1+len(supports)] = [
                        "cart" if n == "utility_cart" else n for n in supports]
            self.control = HoiControl(c, c["simulation_joint_names"])
            if self.geometry:
                from motion_tools.hoi_contacts import ContactIntent
                self.contact_intent = ContactIntent(self.model, self.geometry, self.ref, c, measure_support=True)
                self.foot_support = FootSupport(self.model, self.ref, dt=self.dt)
            self.drive = PayloadDrive(self.model, c)
            self.sim_maps = named_drives(self.model, c["simulation_joint_names"])
            self.velocity = named_drives(self.model, c["velocity_obs_names"])["qvel"]
            self.torso = self.model.body("torso_link").id
            self.ref_torso = self.ref.body_names.index("torso_link")
            tips = [n for n in c["tracked_body_names"] if n.startswith(("L_", "R_"))]
            wrists = [("left" if n.startswith("L_") else "right")+"_wrist_yaw_link" for n in tips]
            self.tips, self.wrists = [[self.model.body(n).id for n in names] for names in (tips,wrists)]
            rt, rw = [[self.ref.body_names.index(n) for n in names] for names in (tips,wrists)]
            self.ref_tip = (self.ref.body_R[:,rw].swapaxes(-1,-2) @
                            (self.ref.body_p[:,rt]-self.ref.body_p[:,rw])[...,None])[...,0]
        else:
            self.ref = load_lafan(motion, c["action_joint_names"])
        with np.load(motion, allow_pickle=False) as archive:
            self.maps = build_joint_maps(self.model, archive, c)
            self.actor = BlinkPolicy(c["q0"], c["alpha"], archive["blink_goal"])
            self.opening_frames = int(np.count_nonzero(standing_prefix(self.ref, self.dt) == 1.))
            if self.opening_frames:
                ankles = ("left_ankle_roll_link", "right_ankle_roll_link")
                self.ankle_ids = [self.model.body(name).id for name in ankles]
                body_names = archive["body_names"].tolist()
                left, right = (body_names.index(name) for name in ankles)
                xy = archive["body_pos_w"][:self.opening_frames, :, :2]
                self.reference_ankle_spacing = np.linalg.norm(xy[:, left] - xy[:, right], axis=1)
                self.hip_roll_columns = [self.ref.names.index(side + "_hip_roll_joint") for side in ("left", "right")]
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        self.session = ort.InferenceSession(str(policy), sess_options=options, providers=["CPUExecutionProvider"])
        validate_blink_io(self.session, len(c["action_joint_names"]), objects)
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=False)
        self.reset()

    def state(self):
        m, d = self.maps, self.data
        R = d.xmat[self.root_id].reshape(3, 3)
        omega = R @ d.qvel[self.root_v+3:self.root_v+6]
        if self.control:
            state = (d.qpos[m["qpos"]], d.qvel[self.velocity], R, omega,
                     d.xpos[self.torso], d.xmat[self.torso].reshape(3,3))
            if self.geometry:
                b = self.geometry.basket
                state += (d.xpos[b], d.xmat[b].reshape(3,3))
            return state
        return d.qpos[m["qpos"]], d.qvel[m["qvel"]], R, omega

    def reference_pose(self, t):
        if self.control:
            pose = self.ref.body_p[t,self.ref_torso], self.ref.body_R[t,self.ref_torso]
            if self.geometry:
                pose += self.basket[0][t], self.basket[1][t]
            return pose
        return self.ref.R[t]

    def set_reference_qpos(self, qpos, frame):
        """Place the robot and its free object in the bundle's world frame."""
        r = self.ref
        qpos[self.root_q:self.root_q+7] = np.r_[r.p[frame], r.quat[frame]]
        joints, maps = r.q[frame], self.maps
        if self.control:
            joints, maps = self.control.expand(joints), self.sim_maps
        qpos[maps["qpos"]] = np.clip(joints, *maps["limits"].T)
        if self.geometry and self.geometry.qadr is not None:
            i, adr = r.scene["primary"], self.geometry.qadr
            qpos[adr:adr+7] = np.r_[r.scene["pos"][i, frame], r.scene["quat"][i, frame]]

    def reset(self):
        mujoco.mj_resetData(self.model, self.data)
        d, r, m = self.data, self.ref, self.maps
        self.set_reference_qpos(d.qpos, 0)
        d.qvel[self.root_v:self.root_v+6] = np.r_[r.v[0], r.R[0].T @ r.w[0]]
        if self.control:
            if self.geometry and self.geometry.qadr is not None:
                g = self.geometry
                _, R, v, w = self.basket
                d.qvel[g.vadr:g.vadr+6] = np.r_[v[0], R[0].T @ w[0]]
            sim = self.sim_maps
            d.qvel[sim["qvel"]] = r.dq[0][self.control.source]*self.control.factor
            self.configure_initial_pose()
            d.ctrl[sim["actuator"]] = d.qpos[sim["qpos"]]
            self.raw = (d.qpos[m["qpos"]]-self.control.offset)/self.control.scale
            self.model.actuator_biasprm[self.drive.gc_drives,0] = 0.
            self.model.actuator_forcerange[self.drive.aids] = np.column_stack((-self.drive.effort,self.drive.effort))
        else:
            d.qvel[m["qvel"]] = r.dq[0]
            d.ctrl[m["actuator"]] = d.qpos[m["qpos"]]
            self.raw = np.zeros(29, np.float32)
        mujoco.mj_forward(self.model, d)
        self.actor.reset_history(self.actor.observation(self.state(), self.raw, self.reference_pose(0)))
        self.records = []
        self.states = {k: [] for k in ("qpos", "qvel", "actions", "targets", "reference_frame")}
        if self.control:
            self.states["applied_actions"] = []
        if self.geometry:
            self.states["contact_impulse_Ns"] = []
            self.states["body_contact_impulse_Ns"] = []
            self.states["target_digit_impulse_Ns"] = []
            self.states["foot_support_impulses"] = []
            self.states["sole_clearance_m"] = []
        self.finished = False
        self.physics_failure = None

    def configure_initial_pose(self):
        """Evaluation may offset the initial pose before computing targets and history."""

    def physics_step(self):
        mujoco.mj_step(self.model, self.data)

    def basket_impulses(self, body_load=None, frame=0, digit_load=None, foot_load=None):
        d, g = self.data, self.geometry
        impulse = np.zeros(17)
        force = np.empty(6)
        pairs = d.contact.geom
        tags = g.group[pairs]
        involved = ((tags == -2).any(axis=1) & (tags >= 12).any(axis=1))
        labels = self.contact_intent.pairs[pairs[:,0],pairs[:,1]]
        feet = (self.foot_support.foot[pairs] >= 0).any(axis=1) if foot_load is not None else False
        for i in np.flatnonzero(involved | (labels != 0) | feet):
            other = pairs[i,1] if tags[i,0] == -2 else pairs[i,0]
            mujoco.mj_contactForce(self.model,d,i,force)
            normal = max(0.,force[0])*self.model.opt.timestep
            if foot_load is not None and feet[i]:
                self.foot_support.accumulate(self.model, d, d.contact[i], frame, normal, foot_load)
            if body_load is not None:
                self.contact_intent.accumulate(body_load, labels[i], frame, normal)
            if not involved[i]:
                continue
            impulse[g.group[other]] += normal
            if g.point[other] >= 0:
                impulse[g.point[other]] += normal
            digit = self.contact_intent.digit_by_geom[other]
            if digit_load is not None and digit >= 0:
                digit_load[digit] += normal
        return impulse

    def step(self, select_action=None):
        if self.physics_failure:
            raise RuntimeError("Reset playback after a physics failure")
        frame = len(self.records)
        try:
            return self._step(select_action)
        except (FloatingPointError,mujoco.FatalError) as error:
            if self.geometry:
                # Keep the prefix of completed control intervals, including the first failure index.
                del self.records[frame:]
                for values in self.states.values():
                    del values[frame:]
                self.physics_failure = dict(frame=frame,error=str(error))
                self.save()
            raise

    def _step(self, select_action):
        if self.finished:
            raise RuntimeError("Playback has ended")
        t = len(self.records)
        r, d = self.ref, self.data
        if t:
            self.actor.append_observation(self.state(), self.raw, self.reference_pose(t))
        inputs = self.actor.inputs(t)
        raw = self.session.run(["actions"], inputs)[0][0] if select_action is None else select_action(t,inputs)
        if self.control:
            active, self.raw = self.control.shape(raw, self.raw)
            targets = self.control.expand(active)
        else:
            self.raw = raw
            targets = self.actor.targets(self.raw)
        if not np.isfinite(targets).all():
            raise FloatingPointError(f"Nonfinite target at frame {t}")
        p = d.xpos[self.root_id]
        height, tilt = root_tracking_error(p, d.xquat[self.root_id], r.p[t], r.quat[t])
        self.records.append(dict(frame=t, pelvis_height=float(p[2]), tracking_failure=tracking_failed(height, tilt),
                                 root_height_error_m=height, root_up_axis_error_rad=tilt,
                                 anchor_position_error_m=float(np.linalg.norm(p-r.p[t])),
                                 joint_position_rmse_rad=float(np.sqrt(np.mean((d.qpos[self.maps["qpos"]]-r.q[t])**2)))))
        if t < self.opening_frames:
            left, right = d.xpos[self.ankle_ids, :2]
            hip = self.hip_roll_columns
            self.records[-1].update(
                ankle_spacing_error_m=float(np.linalg.norm(left - right) - self.reference_ankle_spacing[t]),
                hip_roll_error_rad=float(np.max(np.abs(d.qpos[self.maps["qpos"][hip]] - r.q[t, hip]))))
        if self.control:
            wrist_R = d.xmat[self.wrists].reshape(-1,3,3)
            tip = (wrist_R.swapaxes(-1,-2) @ (d.xpos[self.tips]-d.xpos[self.wrists])[...,None])[...,0]
            self.records[-1]["wrist_tip_error_m"] = float(np.linalg.norm(tip-self.ref_tip[t],axis=-1).mean())
            self.states["applied_actions"].append(self.raw.copy())
        if self.geometry:
            g = self.geometry
            ep = float(np.linalg.norm(d.xpos[g.basket]-self.basket[0][t]))
            er = float(np.arccos(np.clip(((d.xmat[g.basket].reshape(3,3)*self.basket[1][t]).sum()-1)/2,-1,1)))
            low = d.xpos[g.basket,2] + (g.vertices @ d.xmat[g.basket].reshape(3,3)[2]).min() < -.03
            row = self.records[-1]
            row.update(basket_position_error_m=ep, basket_orientation_error_rad=er, basket_position_w=d.xpos[g.basket].tolist(),
                       tracking_failure=bool(row["tracking_failure"] or ep > .3 or er > 2. or low))
            impulse = np.zeros(17)
            body_load = np.zeros(3)
            digit_load = np.zeros(10)
            foot_load = np.zeros((2, 4))
        for key, value in (("qpos", d.qpos.copy()), ("qvel", d.qvel.copy()), ("actions", raw),
                           ("targets", targets), ("reference_frame", t)):
            self.states[key].append(value)
        if self.control:
            d.ctrl[self.sim_maps["actuator"]] = targets
            for _ in range(self.substeps):
                mujoco.mj_kinematics(self.model, d)
                self.drive.apply(self.model.actuator_biasprm, self.model.actuator_forcerange,
                                 d.xipos, d.xanchor, d.xaxis, d.qvel)
                self.physics_step()
                if self.geometry:
                    impulse += self.basket_impulses(body_load, min(t+1,len(r.q)-1), digit_load, foot_load)
            if self.geometry:
                self.records[-1]["normal_impulse_Ns"] = impulse[12:].tolist()
                self.states["contact_impulse_Ns"].append(impulse)
                self.states["body_contact_impulse_Ns"].append(body_load)
                self.states["target_digit_impulse_Ns"].append(digit_load)
        else:
            d.ctrl[self.maps["actuator"]] = targets
            mujoco.mj_step(self.model, d, nstep=self.substeps)
        mujoco.mj_forward(self.model, d)
        if self.geometry:
            self.states["foot_support_impulses"].append(foot_load)
            self.states["sole_clearance_m"].append(self.foot_support.sole_clearance(d))
        if any(w.number for w in d.warning) or not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all():
            raise FloatingPointError(f"MuJoCo numerical warning at frame {t}")
        self.finished = len(self.records) == len(r.q)
        return self.records[-1]

    def report(self):
        failed = next((r["frame"] for r in self.records if r["tracking_failure"]), None)
        if self.physics_failure and failed is None:
            failed = self.physics_failure["frame"]
        low = next((r["frame"] for r in self.records if r["pelvis_height"] < .35), None)
        stance = opening_stance_result(self.opening_frames, self.records)
        metrics = {"opening_stance": stance}
        if self.geometry and self.states["foot_support_impulses"]:
            metrics["gait"] = gait_report(self.states["foot_support_impulses"], np.asarray(self.states["sole_clearance_m"]),
                                          self.foot_support, self.dt)
        if self.physics_failure:
            metrics["physics_failure"] = self.physics_failure
            if not self.records:
                return dict(**metrics, control_steps=0, expected_frames=len(self.ref.q), sequence_finished=False,
                            first_tracking_failure_frame=failed, physical_task_completed=False, tracked_fraction=0.)
        if self.control:
            metrics["mean_wrist_tip_error_m"] = float(np.mean([r["wrist_tip_error_m"] for r in self.records]))
            metrics["active_joint_rmse_rad"] = float(np.sqrt(np.mean(np.square([r["joint_position_rmse_rad"] for r in self.records]))))
        if self.geometry:
            for key,unit in (("position","m"),("orientation","rad")):
                field = f"basket_{key}_error_{unit}"
                values = [r[field] for r in self.records]
                metrics["mean_"+field] = float(np.mean(values))
                metrics["p95_"+field] = float(np.percentile(values,95))
            impulses = np.array([r["normal_impulse_Ns"] for r in self.records])
            left,right,ground,table,cart = (impulses > 0).T
            both = left | right
            from motion_tools.hoi_contacts import LOAD_CHANNELS
            loads = np.asarray(self.states["body_contact_impulse_Ns"])
            body_supported = loads[:,0] > 0
            metrics.update(body_contact_impulse_channels=list(LOAD_CHANNELS),
                           target_digit_contact_links=self.contact_intent.digit_names,
                           body_contact_frames=(loads>0).sum(axis=0).tolist(),
                           body_contact_total_Ns=loads.sum(axis=0).tolist())
            metrics.update(hand_basket_contact_frames=int(both.sum()), left_contact_frames=int(left.sum()),
                           right_contact_frames=int(right.sum()), off_ground_s=float((~ground).sum()*self.dt),
                           unsupported_hold_s=float((both & ~(ground|table|cart|body_supported)).sum()*self.dt))
            events = []
            for frame,mask in enumerate((impulses[:,2:] > 0)):
                support = "+".join(np.array(self.geometry.support_names)[mask]) or "unsupported"
                if not events or support != events[-1]["support"]:
                    events.append(dict(frame=frame,support=support))
            metrics["support_transitions"] = events
            positions = np.array([r["basket_position_w"] for r in self.records])
            intent = self.ref.primary_hand_contacts()
            released = np.maximum.accumulate(intent,axis=0) & ~intent
            actual_hands = np.column_stack((left,right))
            metrics["post_release_contact_frames"] = (actual_hands & released[:len(left)]).sum(axis=0).tolist()
            desired = intent[:len(left)]
            hand_only = (actual_hands & desired).any(axis=1) & ~(ground|table|cart|body_supported)
            supports = self.contact_intent.support
            transfers = []
            ends = [e["frame"] for e in events[1:]] + [len(both)]
            for i,(event,end) in enumerate(zip(events,ends,strict=True)):
                if i == 0 or event["support"] != "unsupported":
                    continue
                start = event["frame"]
                frames = int((both[start:end] & ~body_supported[start:end]).sum())
                landing = events[i+1]["support"] if i+1 < len(events) else "unsupported"
                displacement = positions[min(end,len(both)-1)]-positions[start]
                transfers.append(dict(departed=events[i-1]["support"], arrived=landing, first_frame=start,
                                      end_frame_exclusive=end, hand_contact_frames=frames,
                                      displacement_m=float(np.linalg.norm(displacement))))
            metrics["unsupported_intervals"] = transfers
            if self.geometry.qadr is None:
                metrics["right_foot_support_frames"] = int(cart.sum())
                metrics["left_foot_support_frames"] = int(table.sum())
                feet = self.ref.contacts.get("reference_primary_foot_contact")
                actual = np.column_stack((table, cart))
                carried = bool((feet[:len(actual)] & actual).any()) if feet is not None else bool(actual.any())
            elif hasattr(self.geometry,"bin_top") or (supports[:10,0].any() and supports[-10:,0].any()
                                                      and not intent[-10:].any()):
                from motion_tools.blink_reference import rotation_matrices
                from motion_tools.hoi_events import sequence_event
                q = self.geometry.qadr
                rotations = rotation_matrices(np.array(self.states["qpos"])[:,q+3:q+7])
                event = sequence_event(self.geometry,self.ref,positions,rotations,impulses,body_supported)
                metrics["task_event"] = event
                carried = event["passed"]
            else:
                # Check the ordered placements requested by the reference. Short
                # contacts at fixture edges do not constitute a settled placement.
                route = []
                for frame in range(4,len(supports)):
                    stable = np.flatnonzero(supports[frame-4:frame+1].all(0))
                    if len(stable)==1:
                        target = self.geometry.support_names[stable[0]]
                        if not route or route[-1]!=target:
                            route.append(target)
                expected = list(zip(route,route[1:]))
                for transfer in transfers:
                    pair = (transfer["departed"],transfer["arrived"])
                    if expected and pair==expected[0] and transfer["hand_contact_frames"]:
                        expected.pop(0)
                reference_z = self.basket[0][:len(left),2] - self.basket[0][0,2]
                peak = reference_z[desired.any(1)].max(initial=0.)
                lifted = peak<.03 or ((positions[:,2]-positions[0,2] >= .8*peak) & hand_only).any()
                ended = (released[-10:].all(0) if self.finished else np.zeros(2,bool))
                clean_release = not (actual_hands[-10:] & ended).any()
                placed = (not route or not supports[-10:].any() or
                          np.any((impulses[-10:,2:] > 0) & supports[-1]))
                carried = (not expected and hand_only.any() and lifted and clean_release and placed
                           and np.linalg.norm(positions[-1]-self.basket[0][-1])<=.05)
                metrics["reference_support_route"] = route
            if self.geometry.vadr is not None:
                from motion_tools.blink_reference import rotation_matrices
                from motion_tools.hoi_events import post_release_settling
                q, v = self.geometry.qadr, self.geometry.vadr
                settling = post_release_settling(
                    self.ref, supports, positions, rotation_matrices(np.asarray(self.states["qpos"])[:, q+3:q+7]),
                    np.asarray(self.states["qvel"])[:, v+3:v+6], impulses, body_supported)
                metrics["post_release_settling"] = settling
                if settling is not None:
                    carried = carried and settling["passed"]
                    if "task_event" in metrics:
                        metrics["task_event"]["passed"] = bool(carried)
            metrics["normal_impulse_channels"] = ["left_hand","right_hand",*self.geometry.support_names]
            metrics["trajectory_impulse_channels"] = [*self.geometry.points, *metrics["normal_impulse_channels"]]
            metrics["physical_task_completed"] = bool(self.finished and failed is None and carried) if carried is not None else None
            if stance is not None and not stance["passed"]:
                metrics["physical_task_completed"] = False
        return dict(**metrics, sequence_finished=self.finished, control_steps=len(self.records), expected_frames=len(self.ref.q),
                    first_tracking_failure_frame=failed, first_pelvis_below_035m_frame=low,
                    tracked_fraction=(len(self.records) if failed is None else failed) / len(self.ref.q),
                    mean_anchor_position_error_m=float(np.mean([r["anchor_position_error_m"] for r in self.records])),
                    mean_joint_position_rmse_rad=float(np.mean([r["joint_position_rmse_rad"] for r in self.records])))

    def save(self):
        states = dict(self.states)
        np.savez_compressed(self.output / "trajectory.npz", **states, dt=self.dt)
        for name, value in (("report", self.report()), ("trajectory", self.records)):
            (self.output / (name + ".json")).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


@contextmanager
def managed_viewer(model, data, **kwargs):
    """Wait for MuJoCo 3.8's daemon renderer to release GLFW before Python exits."""
    import mujoco.viewer

    before = set(threading.enumerate())
    viewer = mujoco.viewer.launch_passive(model, data, **kwargs)
    render_threads = [
        thread
        for thread in threading.enumerate()
        if thread not in before and "_launch_internal" in thread.name
    ]
    try:
        yield viewer
    finally:
        viewer.close()
        for thread in render_threads:
            thread.join(timeout=5.0)
            if thread.is_alive():
                raise RuntimeError("MuJoCo viewer did not finish shutting down")


def replay(policy, output, *, viewer=False, video=None, camera_offset=143, reference_overlay=True):
    if video is not None and Path(video).suffix.lower() != ".mp4":
        raise ValueError("Recording requires an .mp4 filename")
    player = BlinkPolicyPlayer(policy, output)
    if viewer:
        with managed_viewer(player.model, player.data) as window:
            window.opt.geomgroup[0] = 0
            window.cam.distance = 2.7
            window.cam.elevation = -15
            while window.is_running() and not player.finished:
                start = time.monotonic()
                with window.lock():
                    player.step()
                    window.cam.lookat[:] = player.data.xpos[player.root_id]
                window.sync()
                time.sleep(max(0., player.dt - (time.monotonic() - start)))
    else:
        while not player.finished:
            player.step()
    player.save()
    if video:
        from deploy.recording.studio import record
        record(player, video, camera_offset=camera_offset, reference_overlay=reference_overlay)
    report = player.report()
    return (report["sequence_finished"] and report["first_tracking_failure_frame"] is None
            and report["first_pelvis_below_035m_frame"] is None
            and report.get("physical_task_completed", True))
