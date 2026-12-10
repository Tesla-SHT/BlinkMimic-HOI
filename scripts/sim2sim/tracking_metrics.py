"""Reference-relative tracking guards for motions that can crouch or lie down."""
import numpy as np


def root_tracking_error(position, quaternion, reference_position, reference_quaternion):
    """Return signed height error and angle between actual/reference root up axes."""
    def up(q):
        q = np.asarray(q, dtype=float)
        q = q / np.linalg.norm(q)
        w, x, y, z = q
        return np.array([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x*x + y*y)])
    height = float(position[2] - reference_position[2])
    angle = float(np.arccos(np.clip(np.dot(up(quaternion), up(reference_quaternion)), -1, 1)))
    return height, angle


def tracking_failed(height_error, orientation_error):
    return bool(not np.isfinite([height_error, orientation_error]).all()
                or height_error < -0.25 or orientation_error > 1.2)
