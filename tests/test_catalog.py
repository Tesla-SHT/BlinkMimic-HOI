import json

import pytest

from blinkmimic2.robot import get_robot
from motion_tools.policy_bundle import load_bundle, validate_v3
from scripts.blink_hoi import ROOT, catalog, check
from scripts.evaluate_hoi import SOURCES, TASK_SEEDS


@pytest.mark.parametrize("name", list(catalog()))
def test_catalog_sequence(name):
    row = catalog()[name]
    assert check(row) == load_bundle(ROOT / row["policy"])["motion_frames"]


def test_release_inventory():
    rows = catalog()
    assert len(rows) == 8
    assert set(rows) == TASK_SEEDS.keys()
    assert set(rows) == {p.name for p in (ROOT / "pretrained").iterdir()}
    assert set(rows) == {p.name for p in (ROOT / "data/hoi").iterdir()}
    assert set(rows) == {p.stem for p in (ROOT / "docs/media").glob("*.mp4")}
    assert (rows["transfer_basket"]["experiment"], rows["transfer_basket"]["update"]) == (14914, 4100)


@pytest.mark.parametrize("profile,alias", [
    ("g1_29dof", "dexweave_g1"), ("g1_inspire_hoi", "dexweave_g1_inspire_hoi"),
])
def test_original_robot_profiles(profile, alias, body_policy, body_clips):
    row = catalog()["transfer_basket"]
    policy = body_policy if profile == "g1_29dof" else ROOT / row["policy"]
    manifest = json.loads(policy.with_name("bundle.json").read_text())
    manifest["contract"]["profile"] = alias
    assert validate_v3(policy, manifest)["profile"] == profile
    motion = body_clips[0] if profile == "g1_29dof" else ROOT / row["motion"]
    assert get_robot(alias, motion).name == profile


def test_evaluator_source_closure():
    assert len(SOURCES) == len(set(SOURCES))
    assert all((ROOT / name).is_file() for name in SOURCES)
