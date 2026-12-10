"""Train, export and replay the BlinkMimic2-HOI sequence catalog."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from motion_tools.policy_bundle import load_bundle, sha256


def catalog():
    return json.loads((ROOT / "configs/sequences.json").read_text())


def check(row):
    from motion_tools.blink_reference import load_hoi, load_lafan

    motion = ROOT / row["motion"]
    policy = ROOT / row["policy"]
    for path, expected in ((motion, row["motion_sha256"]), (policy, row["policy_sha256"])):
        if not path.resolve().is_relative_to(ROOT) or sha256(path) != expected:
            raise ValueError(f"Catalog checksum mismatch at {path}")
    contract = load_bundle(policy)
    if contract["profile"] != row["profile"]:
        raise ValueError("Catalog and policy profiles differ")
    urdfs = [motion.with_name("robot.urdf")]
    if row["profile"] == "g1_inspire_hoi":
        ref = load_hoi(motion)
        urdfs.extend(motion.parent / f for f in ref.scene["urdf_paths"])
    else:
        load_lafan(motion, contract["action_joint_names"])
    for urdf in urdfs:
        for mesh in ET.parse(urdf).iter("mesh"):
            asset = (urdf.parent / mesh.attrib["filename"]).resolve()
            if not asset.is_relative_to(ROOT) or not asset.is_file():
                raise ValueError(f"Missing training mesh {asset}")
    return contract["motion_frames"]


def learner(cmd, name, row, args, extra):
    base = [sys.executable, "-m"]
    motion = ROOT / row["motion"]
    if cmd == "export":
        return base + ["blinkmimic2.export_onnx", str(args.checkpoint), str(args.output), "--motion", str(motion)]
    hoi = row["profile"] == "g1_inspire_hoi"
    ppo = args.backend in ("ppo", "blinkmimic_ppo")
    if ppo and not hoi:
        raise ValueError("Object-aware PPO requires an HOI sequence")
    module = "warp_ppo" if ppo else "train"
    preset = "blink_hoi_ppo" if ppo else ("blink_hoi" if hoi else "blink_lafan")
    output = args.output or Path("runs") / f"{name}-{module}"
    options = ["--hoi_motion" if hoi else "--lafan_motion", str(motion)]
    if not ppo:
        options += ["--robot", row["profile"], "--export_on_completion"]
        if hoi:
            options += ["--scene_mode", "no_object"]
    if args.init_from:
        options += ["--init_from", str(args.init_from)]
    return base + [f"blinkmimic2.{module}", "--preset", str(ROOT / f"configs/training/{preset}.yaml"),
                   "--log_dir", str(output), *options, *extra]


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    extra = []
    if "--" in argv:
        pos = argv.index("--")
        argv, extra = argv[:pos], argv[pos+1:]
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    subs.add_parser("list")
    for cmd in ("show", "check", "train", "export", "replay", "eval"):
        sub = subs.add_parser(cmd)
        sub.add_argument("sequence")
        if cmd in ("train", "export", "replay", "eval"):
            sub.add_argument("--output", type=Path, required=cmd == "export")
        if cmd in ("train", "export"):
            sub.add_argument("--dry-run", action="store_true")
        if cmd == "train":
            sub.add_argument("--backend", choices=("kinematic", "blinkmimic", "ppo", "blinkmimic_ppo"), default="kinematic")
            sub.add_argument("--init-from", type=Path)
        if cmd == "export":
            sub.add_argument("--checkpoint", required=True, type=Path)
        if cmd in ("replay", "eval"):
            sub.add_argument("--policy", type=Path)
        if cmd == "replay":
            sub.add_argument("--viewer", action="store_true")
            sub.add_argument("--record", type=Path, help="MP4 path, or a video directory for replay all")
            sub.add_argument("--reference-overlay", action=argparse.BooleanOptionalAction, default=True,
                             help="Draw the translucent blue reference in recorded videos (default: enabled)")
    args = parser.parse_args(argv)
    rows = catalog()
    cmd = args.command
    if extra and cmd != "train":
        parser.error("Only train accepts forwarded learner options")
    if cmd == "list":
        for name, row in rows.items():
            print(f"{name:24} {row['dataset']:8} {row['profile']}")
        return 0
    batch = args.sequence == "all"
    if batch and cmd not in ("replay", "check", "eval"):
        parser.error("Choose one sequence")
    if not batch and args.sequence not in rows:
        parser.error("Unknown sequence. Use list to see the catalog")
    if batch and getattr(args, "policy", None):
        parser.error("A custom policy requires a single sequence")
    if cmd == "eval" and not batch and rows[args.sequence]["profile"] == "g1_29dof":
        parser.error("Physical evaluation requires an HOI sequence")
    result = {}
    if cmd in ("replay", "eval"):
        output = args.output or Path("runs") / f"{cmd}-{args.sequence}-{datetime.now():%Y%m%d-%H%M%S-%f}"
    for name in (rows if batch else [args.sequence]):
        row = rows[name]
        if cmd == "show":
            print(json.dumps(row, indent=2))
        elif cmd == "check":
            print(f"{name}: {check(row)} frames, assets verified", flush=True)
        elif cmd in ("train", "export"):
            command = learner(cmd, name, row, args, extra)
            print(shlex.join(command), flush=True)
            if not args.dry_run:
                env = dict(os.environ)
                env["PYTHONPATH"] = os.pathsep.join([str(ROOT), str(ROOT/"backends/blinkmimic/src"), env.get("PYTHONPATH", "")])
                return subprocess.run(command, env=env).returncode
        else:
            policy = args.policy or ROOT / row["policy"]
            dest = output / name if batch else output
            if cmd == "eval":
                if row["profile"] != "g1_inspire_hoi":
                    continue
                from scripts.evaluate_hoi import nominal
                result[name] = nominal(name, policy, dest)
            else:
                from deploy.sim_env.blink_player import replay
                video = args.record / (name + ".mp4") if batch and args.record else args.record
                result[name] = replay(policy, dest, viewer=args.viewer, video=video,
                                      camera_offset=row.get("camera_offset_deg", 143),
                                      reference_overlay=args.reference_overlay)
            print(f"{name}: {'pass' if result[name] else 'failed'} ({dest})", flush=True)
    if result and batch:
        (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    return int(not all(result.values()))


if __name__ == "__main__":
    raise SystemExit(main())
