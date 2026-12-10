import numpy as np
import pytest


@pytest.fixture(scope="session")
def body_clips(tmp_path_factory):
    """Project two shipped motions onto the 29-DoF body for backend parity tests."""
    from blinkmimic2.robot import get_robot
    from motion_tools.blink_model import HOI_DATA, build_model

    directory = tmp_path_factory.mktemp("body_clips")
    joints = get_robot("g1_29dof").joint_names
    model = build_model()
    bodies = {model.body(i).name for i in range(1, model.nbody)}
    paths = []
    for name in ("grab_stamp_s8", "walking_mixing_bowl_002"):
        with np.load(HOI_DATA / name / "motion.npz") as source:
            joint_ids = [source["joint_names"].tolist().index(j) for j in joints]
            body_ids = [i for i, b in enumerate(source["body_names"]) if b in bodies]
            path = directory / (name + ".npz")
            np.savez(path, fps=source["fps"], quaternion_order="wxyz",
                     joint_names=joints, joint_pos=source["joint_pos"][:, joint_ids],
                     body_names=source["body_names"][body_ids],
                     body_pos_w=source["body_pos_w"][:, body_ids],
                     body_quat_w=source["body_quat_w"][:, body_ids])
            paths.append(path)
    return paths


@pytest.fixture(scope="session")
def body_policy(tmp_path_factory, body_clips):
    from test_blink_export import tiny_export

    return tiny_export(tmp_path_factory.mktemp("body_policy") / "exported", body_clips[0])[2]
