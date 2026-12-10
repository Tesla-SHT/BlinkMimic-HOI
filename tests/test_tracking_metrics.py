import numpy as np
from scripts.sim2sim.tracking_metrics import root_tracking_error, tracking_failed


def test_expected_floor_motion_is_not_a_fall():
    lying = [np.sqrt(.5), np.sqrt(.5), 0, 0]
    error = root_tracking_error([0, 0, .08], lying, [0, 0, .07], lying)
    assert not tracking_failed(*error)


def test_unexpected_collapse_is_detected():
    assert tracking_failed(*root_tracking_error([0, 0, .2], [1, 0, 0, 0],
                                                [0, 0, .7], [1, 0, 0, 0]))
    assert tracking_failed(*root_tracking_error([0, 0, .7], [0, 1, 0, 0],
                                                [0, 0, .7], [1, 0, 0, 0]))


def test_heading_and_quaternion_sign_do_not_change_tilt_error():
    assert not tracking_failed(*root_tracking_error([0, 0, .7], [0, 0, 0, 1],
                                                    [0, 0, .7], [-1, 0, 0, 0]))
    assert tracking_failed(float('nan'), 0)
