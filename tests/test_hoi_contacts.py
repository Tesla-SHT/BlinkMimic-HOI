"""Exercise contact intent, surface targets and standing phases on the published assets."""
import json
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from motion_tools.blink_model import BasketGeometry, build_hoi_xml, drive_contract
from motion_tools.blink_reference import load_hoi
from motion_tools.hoi_contacts import ContactIntent, _collision_surface, grasp_sites, standing_prefix

ROOT = Path(__file__).resolve().parents[1]


def scene(task, tmp_path):
    row = json.loads((ROOT/"configs/sequences.json").read_text())[task]
    motion = ROOT/row["motion"]
    contract = drive_contract(motion.parent)
    from blinkmimic2.robot import get_robot
    contract["tracked_body_names"] = get_robot("g1_inspire_hoi",motion).tracked_bodies
    ref = load_hoi(motion, contract["action_joint_names"], contract["command_velocity_joint_names"])
    model = mujoco.MjModel.from_xml_path(str(build_hoi_xml(motion.parent,tmp_path,objects=True,contract=contract)))
    return model, BasketGeometry(model,contract["tracked_body_names"]), ref, contract


def geoms(model, body):
    return np.flatnonzero((model.geom_bodyid==body) & ((model.geom_contype|model.geom_conaffinity)!=0))


def test_static_transfer_prefix_and_immediately_moving_clip(tmp_path):
    _,_,ref,_ = scene("transfer_basket",tmp_path)
    weight = standing_prefix(ref)
    assert weight[0] == weight[80] == 1 and weight[160] == 0
    assert (np.diff(weight)<=0).all() and ((weight>0)&(weight<1)).any()
    moving = SimpleNamespace(v=np.ones_like(ref.v),w=ref.w,dq=ref.dq,scene=ref.scene)
    assert not standing_prefix(moving).any()


def test_opening_stance_penalty_strength_and_fade():
    import torch
    import yaml
    from blinkmimic2.warp_ppo import opening_stance_cost

    weight = yaml.safe_load((ROOT/"configs/training/blink_hoi_ppo.yaml").read_text())["stance_weight"]
    joint = torch.tensor([[.2, -.4]]).expand(3, -1)
    target = joint / 2
    root = torch.tensor([[.01, -.03, -.06]]).expand(3, -1)
    phase = torch.tensor([1., .5, 0.])
    cost = opening_stance_cost(phase, joint, target, root, torch.tensor([1., 1.25]))
    expected = (.2**2 + 1.25*.4**2) / 2 * (1 + .25/4) + 5*(.01**2 + .03**2) + 6.25*.06**2
    torch.testing.assert_close(cost, phase * expected)
    previous = 6 * ((joint.square() + .25*target.square()).mean(-1) + 5*root.square().sum(-1))
    assert 12 <= weight * cost[0] / previous[0] <= 15


def test_opening_acceptance_threshold_and_coverage():
    from motion_tools.hoi_events import opening_stance_result

    def frame(dz):
        return dict(root_height_error_m=dz, hip_roll_error_rad=.12, ankle_spacing_error_m=-.03)

    records = [frame(.02), frame(-.02), frame(.15)]
    assert opening_stance_result(0, records) is None
    result = opening_stance_result(2, records)
    assert result["passed"] and result["peak_abs_pelvis_dz_m"] == .02
    assert result["peak_abs_ankle_spacing_error_m"] == .03 and result["peak_abs_hip_roll_error_rad"] == .12
    assert not opening_stance_result(2, records[:1])["passed"]
    for dz in (-.02001, .02001):
        result = opening_stance_result(2, [frame(0), frame(dz)])
        assert not result["passed"] and result["first_violation_frame"] == 1


def test_loaded_hip_and_table_and_reference_exemptions(tmp_path):
    m,g,r,c = scene("grab_stamp_s8",tmp_path)
    intent = ContactIntent(m,g,r,c)
    stamp = geoms(m,g.basket)[0]
    table = geoms(m,m.body("object1_object").id)[0]
    hip = geoms(m,m.body("left_hip_roll_link").id)[0]
    torso = geoms(m,m.body("torso_link").id)[0]
    finger = geoms(m,m.body("R_pinky_intermediate").id)[0]
    assert intent.pairs[stamp,hip] == intent.pairs[hip,stamp] > 0
    assert intent.pairs[torso,table] < 0 and intent.pairs[stamp,finger] == 0
    out = np.zeros(3)
    intent.accumulate(out,intent.pairs[stamp,hip],0,1.)
    intent.accumulate(out,intent.pairs[table,torso],0,2.)
    np.testing.assert_equal(out,[1,1,2])
    assert intent.allowed[55,abs(intent.pairs[table,finger])]
    names,targets,offsets,valid = grasp_sites(m,g,r,c["tracked_body_names"])
    assert names[5] == "R_thumb_intermediate" and valid[:,5].any()
    assert names == intent.digit_names
    assert (intent.digit_by_geom[geoms(m,m.body("R_thumb_intermediate").id)] == 5).all()
    assert (intent.digit_by_geom[geoms(m,m.body("R_thumb_distal").id)] == -1).all()
    assert np.isfinite(offsets).all() and np.linalg.norm(offsets[valid],axis=1).max() > .005
    assert np.all(m.geom_condim[geoms(m,g.basket)] == 4)
    data=mujoco.MjData(m)
    mujoco.mj_forward(m,data)
    assert _collision_surface(m,data,g.basket).query(targets[valid])[0].max() < 1e-6


def test_compound_bowl_epa_allocation(tmp_path):
    from blinkmimic2.env import configure_epa_capacity
    from mujoco_warp._src import collision_convex
    m,g,_,_=scene("walking_mixing_bowl_002",tmp_path)
    assert len(geoms(m,g.basket))>1
    assert configure_epa_capacity(m.opt.ccd_iterations) == collision_convex.MJ_MAX_EPAHORIZON >= 76


@pytest.mark.parametrize("task,touchdowns", [("transfer_basket", (8,8)), ("lift_basket", (0,0)),
                                             ("walking_mixing_bowl_002", (7,7))])
def test_full_clip_foot_schedule(tmp_path, task, touchdowns):
    from motion_tools.hoi_gait import FootSupport
    m, g, ref, _ = scene(task, tmp_path)
    feet = FootSupport(m, ref)
    stance = feet.target >= 0
    if touchdowns is not None:
        np.testing.assert_array_equal((np.diff(stance.astype(int), axis=0) == 1).sum(0), touchdowns)
    if task == "lift_basket":
        np.testing.assert_array_equal(stance[:, 0], ref.contacts["source_l_foot_sole_stick_active"])


def test_gait_statistics_exclude_partial_swings():
    from motion_tools.hoi_gait import gait_report
    contact = np.array([0,1,0,0,1,1,0,0], bool)
    load = np.zeros((8,2,4))
    load[:,0] = contact[:,None] * np.array([1.,.04,1.,.04])
    z = np.zeros((8,2))
    z[2:4,0] = [.02,.03]
    target = np.where(load[:,:,0] > 0, 0, -1)
    ref = SimpleNamespace(target=np.vstack((target[0],target)), clearance=np.vstack((z[0],z)))
    row = gait_report(load,z,ref,.02)
    assert row["left"]["reference"]["touchdowns"] == row["left"]["measured"]["touchdowns"] == 2
    assert row["left"]["measured"]["short_swings"] == 1
    assert row["left"]["measured"]["median_swing_clearance_cm"] == 3.
    assert row["left"]["measured"]["stance_sole_slip_cm_s"] == 4.
    assert row["right"]["measured"]["median_swing_clearance_cm"] is None


def test_intended_swing_recall_includes_skipped_and_unreached_swings():
    from motion_tools.hoi_gait import intended_swing_report
    intended = np.array([0,1,1,0,1,1,0,1,1,0], bool)
    air = np.array([0,1,1,0,0,0,0], bool)
    z = np.array([0,.02,.04,0,.10,.10,0])
    r = intended_swing_report(intended, air, z, .05 * intended)
    assert (r["expected"], r["recalled"], r["missed"]) == (3, 1, 2)
    np.testing.assert_allclose(r["peak_clearances_cm"], [4., 0., 0.])
    assert r["median_clearance_cm"] == 0 and r["unloaded_fraction"] == 1/3
    empty = intended_swing_report(~np.ones_like(intended), air, z, .05 * intended)
    assert empty["expected"] == 0 and empty["recall_fraction"] is None


def test_reference_swing_bonus_load_height_and_fixture_stance():
    import torch
    from blinkmimic2.warp_ppo import reference_swing_bonus
    stance = torch.tensor([[False, True]]).repeat(4, 1)
    load = torch.tensor([[0.,0.], [.05,0.], [.1,0.], [0.,0.]])
    dz = torch.tensor([[0.,0.], [0.,0.], [0.,0.], [.025,0.]])
    reward = reference_swing_bonus(load, stance, dz)
    torch.testing.assert_close(reward[:3], torch.tensor([.5,.25,0.]))
    assert .25 < reward[3] < .5
    torch.testing.assert_close(reference_swing_bonus(load, torch.ones_like(stance), dz), torch.zeros(4))


def test_transition_tolerance_is_per_foot_and_clip():
    from motion_tools.hoi_gait import transition_window
    target = np.zeros((14, 2), dtype=int)
    target[6:, 0] = -1
    target[10:, 1] = 1  # direct transition from floor to fixture
    window = transition_window(target)
    np.testing.assert_array_equal(np.flatnonzero(window[:, 0]), np.arange(3, 10))
    np.testing.assert_array_equal(np.flatnonzero(window[:, 1]), np.arange(7, 14))
    assert not transition_window(target[-1:]).any()


def test_reference_sole_anchor_matches_scene(tmp_path):
    from motion_tools.hoi_gait import FootSupport, FEET
    model, _, ref, _ = scene("lift_basket", tmp_path)
    feet = FootSupport(model, ref)
    for i, name in enumerate(FEET):
        b = ref.body_names.index(name)
        positions = ref.body_p[:, b, None] + np.einsum(
            "tij,gj->tgi", ref.body_R[:, b], model.geom_pos[feet.geoms[i]])
        np.testing.assert_allclose(feet.center_xy[:, i], positions[..., :2].mean(1), atol=1e-6)
    assert (feet.target <= 0).all()


def test_chatter_pin_and_action_history():
    import torch
    from blinkmimic2.warp_ppo import gait_costs
    loaded = torch.tensor([[True, True]]).repeat(3, 1)
    allowed = torch.tensor([[False, True]]).repeat(3, 1)
    xy = torch.tensor([[[.05, 0.], [.40, 0.]]]).repeat(3, 1, 1)
    a = torch.ones(3, 12)
    costs = gait_costs(loaded, ~loaded, allowed, ~allowed, xy, 2*a, a, a, torch.arange(3))
    torch.testing.assert_close(costs[0], torch.tensor([0., .5, .5]))
    torch.testing.assert_close(costs[1], torch.full((3,), .25))
    torch.testing.assert_close(costs[2], torch.tensor([0., 0., 1.]))
    stable = gait_costs(loaded, loaded, allowed, ~allowed, 0*xy, 2*a, a, 0*a, torch.arange(3))
    assert all(torch.equal(cost, torch.zeros(3)) for cost in stable)


def test_gait_costs_replay_with_masked_resets_in_cuda_graph():
    import torch
    from blinkmimic2.warp_ppo import gait_costs
    if not torch.cuda.is_available():
        pytest.skip("CUDA graph requires a GPU")
    loaded = torch.ones(2, 2, dtype=torch.bool, device="cuda")
    previous = torch.zeros_like(loaded)
    allowed = torch.zeros_like(loaded)
    xy = torch.zeros(2, 2, 2, device="cuda")
    action = torch.ones(2, 12, device="cuda")
    prior = torch.zeros_like(action)
    steps = torch.tensor([0, 2], device="cuda")
    def costs():
        return gait_costs(loaded, previous, allowed, loaded, xy, action, prior, prior, steps)
    costs()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        chatter, pin, smooth = costs()
    graph.replay()
    torch.testing.assert_close(chatter, steps.gt(0).float())
    torch.testing.assert_close(smooth, steps.gt(0).float())
    previous.copy_(loaded)
    steps.zero_()
    xy.fill_(.04)
    graph.replay()
    assert all(torch.isfinite(cost).all() for cost in (chatter, pin, smooth))
    assert (pin > 0).all() and not chatter.any() and not smooth.any()


def test_foot_reward_wrong_surface_slip_and_low_swing():
    import torch
    from blinkmimic2.warp_ppo import foot_reward_terms
    impulses = torch.tensor([[[1.,.1,1.,.08],[0.,0.,0.,0.]],
                             [[1.,.1,0.,0.],[1.,0.,0.,0.]]])
    stance = torch.tensor([[True,False],[True,False]])
    dz = torch.tensor([[0.,0.],[0.,-.05]])
    contact, slip, swing = foot_reward_terms(impulses,stance,dz,1.)
    torch.testing.assert_close(contact,torch.tensor([.6,0.]))
    torch.testing.assert_close(slip,torch.tensor([-.1,0.]))
    assert swing[0] == 0 and -.3 < swing[1] < -.25


def test_cpu_warp_sole_contact_on_moving_support():
    import warp as wp
    from blinkmimic2.env import _sole_impulse
    from motion_tools.hoi_gait import FootSupport
    # A rolling left sole, a right sole moving with its support, a wrong-surface
    # right touchdown and a side-wall contact. Swap the pair order on the support.
    pairs = [[0,1],[3,2],[0,3],[0,1]]
    normals = [[0,0,1],[0,0,-1],[0,0,1],[1,0,0]]
    axes = np.zeros((4,3,3),np.float32)
    axes[:,0] = normals
    x = np.tile([.1,0.,0.],(4,1))
    v = np.zeros((4,6),np.float32)
    v[1,2] = 1.
    v[2:,3] = .3
    soles = FootSupport.__new__(FootSupport)
    soles.foot = np.array([-1,0,-1,1])
    soles.surface = np.array([0,-1,1,-1])
    soles.target = np.array([[0,1]])
    model = SimpleNamespace(geom_bodyid=np.arange(4),body_rootid=np.arange(4))
    data = SimpleNamespace(cvel=v,subtree_com=np.zeros((4,3)))
    totals = np.zeros((2,4))
    for pair,frame,pos in zip(pairs,axes,x):
        c = SimpleNamespace(geom=pair,frame=frame.ravel(),pos=pos)
        soles.accumulate(model,data,c,0,.1,totals)
    np.testing.assert_allclose(totals, [[.1,.01,.1,.01],[.2,.03,.1,0.]],atol=1e-7)
    def arr(a,dtype):
        return wp.array(a,dtype=dtype,device="cpu")
    forces = np.zeros((4,6),np.float32)
    forces[:,0] = 20.
    result = wp.zeros((1,2,4),device="cpu")
    wp.launch(_sole_impulse,dim=4,device="cpu",inputs=[
        arr([4],int),arr(pairs,wp.vec2i),arr([0]*4,int),arr(x,wp.vec3),arr(axes,wp.mat33),
        arr(forces,wp.spatial_vector),arr(soles.foot,int),arr(soles.surface,int),
        arr(model.geom_bodyid,int),arr(model.body_rootid,int),arr(v[None],wp.spatial_vector),
        arr(data.subtree_com[None],wp.vec3),arr([0],wp.int64),arr(soles.target,int),.005,result])
    np.testing.assert_allclose(result.numpy()[0],totals,atol=1e-7)


@pytest.mark.parametrize("task", ["walking_mixing_bowl_002", "grab_stamp_s8"])
def test_recovered_labels_survive_export(task,tmp_path):
    _,_,ref,_ = scene(task,tmp_path)
    row=json.loads((ROOT/"configs/sequences.json").read_text())[task]
    with np.load(ROOT/row["motion"]) as archive:
        assert "contact_target_link_names_right" not in archive
        exported=ref.export_arrays(archive)
    assert exported["contact_target_link_names_right"][1]=="R_thumb_intermediate"


def test_body_supported_lift_receives_no_lift_credit():
    import torch
    from blinkmimic2.warp_ppo import grasp_lift_scores
    tips=torch.zeros(2,2,5,3)
    contact=torch.zeros(2,17)
    contact[:,7:9]=1
    hand=torch.tensor([[False,True],[False,True]])
    rise=torch.full((2,),.08)
    _,_,lift=grasp_lift_scores(tips,tips,hand[:,:,None].expand(-1,-1,5),hand,contact,rise,rise,
                               torch.tensor([False,True]))
    torch.testing.assert_close(lift,torch.tensor([1.,0.]))
    # Legacy distal contacts feed the critic. Only impulses on the annotated
    # target links may satisfy the stage-4 grasp objective.
    selected=torch.zeros(2,10)
    selected[1,5:7]=1
    _,grip,lift=grasp_lift_scores(tips,tips,hand[:,:,None].expand(-1,-1,5),hand,contact,rise,rise,
                                  torch.zeros(2,dtype=torch.bool),selected)
    torch.testing.assert_close(grip,torch.tensor([0.,1.]))
    torch.testing.assert_close(lift,grip)


def test_object_motion_without_digit_annotations(tmp_path):
    m,g,ref,c=scene("omomo_suitcase_012",tmp_path)
    assert g.qadr is not None and ref.primary_hand_contacts().any()
    assert grasp_sites(m,g,ref,c["tracked_body_names"]) is None
