"""Robot description shared by the motion library, FK, MDP and simulator.

Each robot lives in its own package ``blinkmimic2/<name>/`` whose ``<name>_constants.py`` defines
``SPEC``: the MJCF, joint/body names, actuators (an mjlab ``EntityCfg``) and the motion format.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from dataclasses import field
from typing import Callable

from mjlab.entity import EntityCfg

from .dr import DomainRandCfg
from .sensing import SensingCfg

@dataclass(frozen=True)
class RobotSpec:
    name: str
    mjcf_path: str
    """Robot MJCF; the simulated entity and the torch FK are both built from it."""
    joint_names: tuple[str, ...]
    """Independent policy axes in action order. The simulator can have additional driven hinges."""
    tracked_bodies: tuple[str, ...]
    """Bodies in the tracking reward; the first one is the root (anchor) body."""
    default_joint_pos: dict[str, float]
    """Regex -> nominal joint position; actions are offsets from it."""
    action_scale: dict[str, float]
    """Joint name -> action scale (rad per unit action)."""
    com_body: str
    """Body whose center of mass is randomized (part of the sim context xi)."""
    com_range: tuple[tuple[float, float], tuple[float, float], tuple[float, float]]
    robot_cfg: Callable[[], EntityCfg]
    dr: DomainRandCfg = field(default_factory=DomainRandCfg)
    """Simulator randomization (default: the paper's G1 setup)."""
    sensing: SensingCfg = field(default_factory=SensingCfg)
    """How the policy observation is sensed (default: true state plus Table A.1 noise)."""
    feet: tuple[str, ...] = ()
    njmax: int = 500
    nconmax: int = 128
    """MuJoCo-Warp constraint / contact capacity per world."""
    solver: tuple[int, int, float, int] = (100, 50, 1e-6, 35)
    """Newton solver iterations, line-search iterations, tolerance and CCD iterations."""

    sim_joint_names: tuple[str, ...] = ()
    reference_joint_names: tuple[str, ...] = ()
    velocity_obs_names: tuple[str, ...] = ()
    fk_validation_body_names: tuple[str, ...] = ()
    mimic: dict = field(default_factory=dict)
    physical: dict = field(default_factory=dict)

    def __post_init__(self):
        for name in ("sim_joint_names", "reference_joint_names", "velocity_obs_names"):
            if not getattr(self, name):
                object.__setattr__(self, name, self.joint_names)

    @property
    def action_joint_names(self):
        return self.joint_names

    @property
    def tracked_body_names(self):
        return self.tracked_bodies

    @property
    def num_joints(self) -> int:
        return len(self.sim_joint_names)

    def default_joint_pos_list(self) -> list[float]:
        out = []
        for name in self.joint_names:
            val = 0.0
            for pat, v in self.default_joint_pos.items():
                if re.fullmatch(pat, name):
                    val = v
            out.append(val)
        return out

    def action_scale_list(self) -> list[float]:
        return [self.action_scale[n] for n in self.joint_names]

    @property
    def has_action_delay(self) -> bool:
        """Whether any actuator delays its command (then s_{t+1} also depends on a_{t-1})."""
        art = self.robot_cfg().articulation
        return art is not None and any(act.delay_max_lag > 0 for act in art.actuators)


def get_robot(name: str, hoi_motion=None) -> RobotSpec:
    """Load ``blinkmimic2.<name>.<name>_constants.SPEC``."""
    from motion_tools.policy_bundle import canonical_profile, HOI_PROFILE
    name = canonical_profile(name)
    if name == HOI_PROFILE:
        from pathlib import Path
        from .g1_inspire_hoi import g1_inspire_hoi_constants as inspire
        if hoi_motion:
            return inspire.robot_spec(Path(hoi_motion).resolve().parent)
        return inspire.SPEC
    if name == "g1_29dof":
        from .g1_29dof.g1_29dof_constants import SPEC
        return SPEC
    raise ValueError(f"Unknown robot profile {name}")
