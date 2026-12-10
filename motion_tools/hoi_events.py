"""Physical completion events for single-object manipulation sequences."""
import numpy as np


def opening_stance_result(expected_frames, records):
    """Assess only the full-strength quiet window. The moving fade is training-only."""
    if not expected_frames:
        return None
    window = records[:expected_frames]
    limit = .02
    heights = [abs(row["root_height_error_m"]) for row in window]
    first = next((i for i, height in enumerate(heights) if not height <= limit), None)
    return dict(expected_frames=expected_frames, measured_frames=len(window), limit_m=limit,
                peak_abs_pelvis_dz_m=max(heights, default=None), first_violation_frame=first,
                peak_abs_hip_roll_error_rad=max((row["hip_roll_error_rad"] for row in window), default=None),
                peak_abs_ankle_spacing_error_m=max((abs(row["ankle_spacing_error_m"]) for row in window), default=None),
                passed=len(window) == expected_frames and first is None)


def post_release_settling(ref, intended_support, positions, rotations, angular_velocity,
                          impulses, body_supported):
    """Evaluate a final half-second of rest only when the reference releases to rest."""
    window = 25  # physical HOI contract: 50 Hz
    primary = ref.scene["primary"]
    hands = ref.primary_hand_contacts().any(axis=1)
    if (len(hands) < window or not hands[:-window].any() or hands[-window:].any()
            or np.max(np.linalg.norm(ref.scene["lin_vel"][primary, -window:], axis=1)) > .025
            or np.max(np.linalg.norm(ref.scene["ang_vel"][primary, -window:], axis=1)) > .1):
        return None
    if len(positions) != len(hands):
        return dict(passed=False, complete=False)
    select = slice(-window, None)
    pos, rot = positions[select], rotations[select]
    spread = float(np.linalg.norm(pos[:, None] - pos, axis=-1).max())
    dots = np.einsum("ijk,ljk->il", rot, rot)
    angle = float(np.arccos(np.clip((dots - 1.) / 2., -1., 1.)).max())
    speed = float(np.sqrt(np.mean(np.sum(angular_velocity[select]**2, axis=1))))
    desired = intended_support[select]
    support = impulses[select, 2:] > 0
    supported = np.any(support & (desired | ~desired.any(axis=1, keepdims=True)), axis=1)
    free = not (impulses[select, :2].any() or body_supported[select].any())
    return dict(passed=bool(free and supported.all() and spread <= .01 and angle <= .05 and speed <= .1),
                complete=True, frames=window, clear=free, supported_frames=int(supported.sum()),
                displacement_m=spread, orientation_spread_rad=angle, rms_angular_velocity_rad_s=speed)


def sequence_event(geometry, ref, positions, rotations, impulses, body_supported=None):
    primary = ref.scene["primary"]
    rp = ref.scene["pos"][primary]
    n = len(positions)
    core = ref.padding["core_mask"][:n]
    hand = (impulses[:,:2] > 0).any(axis=1)
    body = np.zeros(n,bool) if body_supported is None else np.asarray(body_supported,bool)
    held = hand & ~body & ~(impulses[:,2:] > 0).any(axis=1)
    has_opening = hasattr(geometry,"bin_top")
    if not has_opening and np.linalg.norm(rp[-1,:2]-rp[0,:2]) > max(.05,np.ptp(rp[:,2])):
        direction = rp[-1,:2] - rp[0,:2]
        distance = np.linalg.norm(direction)
        if distance <= 0:
            raise ValueError("Chair reference has no horizontal carry")
        progress = (positions[:,:2] - positions[0,:2]) @ (direction / distance)
        ground = impulses[:,2] > 0
        carried = np.flatnonzero(core & held & (progress >= .8 * distance))
        # Bound the full range in the release window, including rotation.
        last = positions[-25:]
        spread = np.linalg.norm(last[:,None] - last[None,:], axis=-1).max()
        dots = np.einsum("ijk,ljk->il", rotations[-25:], rotations[-25:])
        angle = np.arccos(np.clip((dots - 1) / 2, -1, 1)).max()
        settled = bool(n >= 25 and ground[-25:].all() and not (hand|body)[-25:].any()
                       and spread <= .01 and angle <= .05)
        terminal_error = np.linalg.norm(positions[-1] - rp[-1])
        passed = bool(len(carried) and carried[0] < n - 25 and settled and terminal_error <= .05)
        return dict(event="carry_chair_place_release", passed=passed,
                    required_progress_m=float(.8 * distance), terminal_error_m=float(terminal_error),
                    carried_frame=int(carried[0]) if len(carried) else None, final_settled=settled,
                    final_spread_m=float(spread), final_rotation_range_rad=float(angle))
    if not has_opening:
        ground = impulses[:,2] > 0
        threshold = .8*(rp[:,2].max()-rp[0,2])
        lifted = np.flatnonzero(core & held & (positions[:,2]-rp[0,2] >= threshold))
        spread = np.linalg.norm(positions[-25:]-positions[-1],axis=-1).max()
        angle = np.arccos(np.clip(((rotations[-25:]*rotations[-1]).sum((1,2))-1)/2,-1,1)).max()
        settled = bool(n>=25 and ground[-25:].all() and not (hand|body)[-25:].any() and spread<=.01 and angle<=.05)
        success = bool(len(lifted) and ground[:lifted[0]].any() and lifted[0]<n-25 and settled)
        return dict(event="lift_place_release",passed=success,required_lift_m=float(threshold),
                    lifted_frame=int(lifted[0]) if len(lifted) else None,final_settled=settled,
                    final_spread_m=float(spread),final_rotation_range_rad=float(angle))
    from motion_tools.blink_reference import rotation_matrices
    ref_R = rotation_matrices(ref.scene["quat"][primary])
    threshold = .8*np.arccos(np.clip((ref_R @ geometry.up)[:,2],-1,1))[ref.padding["core_mask"]].max()
    tilt = np.arccos(np.clip((rotations @ geometry.up)[:,2],-1,1))
    mouth = positions+rotations @ geometry.mouth
    in_bin = (np.linalg.norm(mouth[:,:2]-geometry.bin_top[:2],axis=-1)<geometry.bin_radius) & (mouth[:,2]>geometry.bin_top[2])
    truth = ref.primary_hand_contacts()[:n].any(axis=1)
    rise = rp[:n,2]-rp[0,2]
    pickup = held & truth & (positions[:,2]-rp[0,2] >= .8*rise.max())
    pours = np.flatnonzero(core & truth & held & np.maximum.accumulate(pickup) & in_bin & (tilt>=threshold))
    distance = float(np.linalg.norm(positions[-1]-rp[-1]))
    released = not (hand|body)[-10:].any() if not truth[-10:].any() else True
    retracted = bool(len(pours) and pours[0]<n-1 and distance<=.05 and not in_bin[-1] and released)
    return dict(event="mug_over_bin_tilt_retract",passed=retracted,required_tilt_rad=float(threshold),
                pour_frame=int(pours[0]) if len(pours) else None,retracted=retracted,terminal_error_m=distance)
