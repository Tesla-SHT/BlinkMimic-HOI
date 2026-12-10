"""Teacher-free data closure, likelihood math, GPU training and deployment checks."""
from argparse import Namespace
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch

from blinkmimic2 import warp_ppo
from blinkmimic2.networks import Policy, policy_kwargs
from blinkmimic2.robot import get_robot
from motion_tools.blink_model import HOI_PROFILE, HOI_DATA
from motion_tools.policy_bundle import sha256

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("requested,frames,expected", [(0, 950, 950), (-1, 239, 239), (300, 950, 300)])
def test_episode_cap(requested, frames, expected):
    assert warp_ppo.episode_cap(requested, frames) == expected


def test_warm_start_expands_each_normalized_frame(tmp_path):
    path = HOI_DATA / "transfer_basket/motion.npz"
    robot = get_robot(HOI_PROFILE, path)
    args = dict(robot=HOI_PROFILE, scene_mode="no_object", pi_ref_skip=True, hist=10,
                enc_hidden="16", dec_hidden="16", source_motion_sha256=sha256(path))
    old = Policy(126, 850, 41, enc_hidden=[16], dec_hidden=[16], **policy_kwargs(args, robot))
    for norm in (old.obs_norm, old.goal_norm):
        norm.mean.normal_()
        norm.var.uniform_(0.1, 2)
        norm.count.fill_(1000)
    checkpoint = tmp_path / "model.pt"
    torch.save(dict(args=args, pi=old.state_dict()), checkpoint)
    cfg = Namespace(init_from=str(checkpoint), source_motion_sha256=args["source_motion_sha256"])
    new = warp_ppo.actor_for(cfg, robot)
    hist, goal = torch.randn(32, 10, 153), torch.randn(32, 10, 94)
    torch.testing.assert_close(new(hist, goal.flatten(1)), old(hist[..., :126], goal[..., :85].flatten(1)),
                               rtol=0, atol=9.9e-6)
    assert not new.enc[0].weight.view(16, 10, 94)[:, :, 85:].any()
    assert not new.dec[0].weight[:, 32:].reshape(16, 10, 153)[:, :, 126:].any()
    torch.testing.assert_close(old.obs_norm.var, new.obs_norm.var[:126])
    torch.testing.assert_close(old.goal_norm.mean, new.goal_norm.mean.view(10,94)[:, :85].flatten())
    torch.testing.assert_close(old.obs_norm.count, new.obs_norm.count)
    args["scene_mode"] = "object"
    torch.save(dict(args=args, pi=old.state_dict()), checkpoint)
    with pytest.raises(ValueError, match="stage 3"):
        warp_ppo.actor_for(cfg, robot)


def test_gae_reset_boundaries_and_rollout_tail():
    reward = torch.ones(3, 2)
    value = torch.zeros_like(reward)
    successor = torch.tensor([[4., 4.], [8., 6.], [10., 10.]])
    term = torch.tensor([[False, False], [True, False], [False, False]])
    trunc = torch.tensor([[False, False], [False, True], [False, False]])
    adv, ret = warp_ppo.gae(reward, value, successor, term, trunc, 0.5, 0.8)
    expected = torch.tensor([[3.4, 4.6], [1., 4.], [6., 6.]])
    torch.testing.assert_close(adv, expected)
    torch.testing.assert_close(ret, expected)


def test_clipped_gaussian_and_value_gradients():
    adv = torch.tensor([1., -1., 1.])
    ratio = torch.tensor([1.5, .5, 1.05]).log().requires_grad_()
    value = torch.tensor([0., .4, -.4], requires_grad=True)
    pi, vf = warp_ppo.clipped_loss(ratio, adv, value, torch.zeros_like(value), adv, .2)
    torch.testing.assert_close(pi.detach(), torch.tensor(-(1.2-.8+1.05)/3))
    (pi + vf).backward()
    assert torch.isfinite(value.grad).all() and torch.isfinite(ratio.grad).all()
    assert ratio.grad[:2].abs().sum() == 0 and ratio.grad[2] < 0
    mu = torch.randn(4,41)
    log_std = torch.full((41,), -.5, requires_grad=True)
    x = torch.randn_like(mu)
    lp = warp_ppo.log_prob(x, mu, log_std)
    torch.testing.assert_close(lp, torch.distributions.Normal(mu,log_std.exp()).log_prob(x).sum(-1))
    lp.sum().backward()
    assert log_std.grad.isfinite().all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU MuJoCo Warp")
def test_two_updates_export_and_real_cpu_steps(tmp_path):
    run = tmp_path / "ppo"
    cmd = [sys.executable, "scripts/blink_hoi.py", "train", "transfer_basket", "--backend", "blinkmimic_ppo", "--",
           "--iterations", "2", "--num_envs", "32", "--warmup_steps", "6", "--init_from", "none", "--log_dir", str(run)]
    training = subprocess.run(cmd, check=True, stdout=subprocess.PIPE, text=True)
    assert "Warp constraint capacity: 1024 rows per world" in training.stdout
    args = json.loads((run / "args.json").read_text())
    with np.load(HOI_DATA / "transfer_basket/motion.npz") as motion:
        assert args["max_episode_steps"] == 0
        assert args["resolved_max_episode_steps"] == len(motion["joint_pos"])
    rows = list(csv.DictReader((run / "metrics.csv").open()))
    assert len(rows) == 2 and int(rows[-1]["steps"]) == 2*32*24
    bundle = run / "exported"
    manifest = json.loads((bundle / "bundle.json").read_text())
    assert manifest["schema_version"] == 3 and manifest["contract"]["scene_mode"] == "object"
    # Export checks CPU ORT against PyTorch and the zero-decoder reference skip at 2e-5.
    code = """
import sys
from pathlib import Path
import numpy as np
from deploy.sim_env.blink_player import BlinkPolicyPlayer
p = BlinkPolicyPlayer(Path(sys.argv[1])/'policy.onnx', sys.argv[2])
start = p.data.qpos[p.geometry.qadr:p.geometry.qadr+7].copy()
for _ in range(12):
    p.step()
assert np.isclose(p.data.time, 12*.02)
assert np.linalg.norm(start-p.data.qpos[p.geometry.qadr:p.geometry.qadr+7]) > 0
assert len(p.states['contact_impulse_Ns']) == 12
"""
    subprocess.run([os.environ.get("REPLAY_PYTHON", sys.executable), "-c", code, str(bundle), str(run/"replay")],
                   cwd=ROOT, check=True)
