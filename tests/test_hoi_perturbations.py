"""CPU/collector clock parity, episode isolation and actual impulse checks."""
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from blinkmimic2.hoi_dr import ObjectMeasurements
from deploy.sim_env.hoi_perturbations import ObjectCamera


def test_timestamped_measurement_parity_and_masked_reset():
    # Disable measurement noise and inject the same pose sequence into both
    # clocks. Pose errors/noise are added before the shared torso-relative MDP.
    cfg = SimpleNamespace(camera_pos_std=0.,camera_angle_deg=0.,camera_delay_min=.042,camera_delay_max=.042)
    env = SimpleNamespace(N=2,device="cpu")
    sensor = ObjectMeasurements(env,"S-delay",cfg)
    phase=.0131
    start=np.array([0.,0.,0.,1.,0.,0.,0.])
    cpu = ObjectCamera(dict(phase_s=phase,delay_s=.042,noise_seed=17),start)
    class ZeroNoise:
        def normal(self, mean, sigma, count):
            return np.zeros(count)
    cpu.rng=ZeroNoise()
    cpu.pending.clear()
    cpu.next_time=phase-4/30
    while cpu.next_time<0: cpu.sample(start[:3],Rotation.identity())
    cpu.read(0.)
    sensor.reset(torch.ones(2,dtype=torch.bool),torch.zeros(2,3),torch.eye(3).expand(2,3,3))
    sensor.next.fill_(phase)
    sensor.stamps[:]=phase-torch.arange(4,0,-1,dtype=torch.float64)/30
    before=start
    for i in range(200):
        t=(i+1)*.005
        after=np.r_[.3*t,0.,.2*t,np.roll(Rotation.from_rotvec([.7*t,-.2*t,.3*t]).as_quat(),1)]
        cpu.advance(i*.005,.005,before,after)
        q=lambda v: torch.tensor(v,dtype=torch.float32).expand(2,7)
        sensor.advance(torch.full((2,),i*.005,dtype=torch.float64),.005,q(before),q(after))
        if (i+1)%4==0:
            p,R=cpu.read(t)
            gp,gR=sensor.read(torch.full((2,),t,dtype=torch.float64))
            np.testing.assert_allclose(p,gp[1],atol=2e-7)
            np.testing.assert_allclose(R,gR[1],atol=2e-6)
        before=after
    buffers=(sensor.pos,sensor.rot,sensor.stamps,sensor.delay,sensor.next)
    originals=[v[1].clone() for v in buffers]
    sensor.reset(torch.tensor([True,False]),torch.ones(2,3),torch.eye(3).expand(2,3,3))
    for actual,expected in zip(buffers,originals):
        assert torch.equal(actual[1],expected)
    assert torch.all(sensor.pos[0]==1.)


def test_chair_event_requires_carry_and_stable_release_at_destination():
    from motion_tools.hoi_events import sequence_event

    positions = np.zeros((100, 3))
    positions[:75, 0] = np.linspace(0., 1., 75)
    positions[75:, 0] = 1.
    rotations = np.repeat(np.eye(3)[None], 100, axis=0)
    impulses = np.zeros((100, 5))
    impulses[:75, 0] = 1.
    impulses[75:, 2] = 1.
    geometry = SimpleNamespace(names=["low_chair"])
    ref = SimpleNamespace(scene={"primary": 0, "names": ["low_chair"], "pos": [positions.copy()]},
                          padding={"core_mask": np.arange(100) < 75})
    event = lambda: sequence_event(geometry, ref, positions, rotations, impulses)
    assert event()["passed"]
    impulses[:75, 2] = 1.
    assert not event()["passed"]
    impulses[:75, 2] = 0.
    impulses[-1, 0] = 1.
    assert not event()["passed"]
    impulses[-1, 0] = 0.
    rotations[-2] = Rotation.from_rotvec([0., .051, 0.]).as_matrix()
    assert not event()["passed"]
    rotations[-2] = np.eye(3)
    positions[-2, 1] = .011
    assert not event()["passed"]
    positions[-25:, 1] = .051
    assert not event()["passed"]
