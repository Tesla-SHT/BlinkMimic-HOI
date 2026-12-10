"""Generate, freeze and evaluate the stratified physical HOI evaluation suite."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import time
import sys

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from deploy.sim_env.hoi_perturbations import PerturbedPlayer, offset_pose, penetration_depths
from motion_tools.policy_bundle import sha256


TASK_SEEDS = {"lift_basket": 0, "transfer_basket": 1, "lift_trash_can": 3,
              "omomo_suitcase_012": 5, "grab_stamp_s8": 6, "walking_mixing_bowl_002": 7,
              "shelf_vase_801": 8, "moving_shaking_bowl_299": 9}
STRATA = "IMSPX"
SOURCES = ("scripts/evaluate_hoi.py", "deploy/sim_env/hoi_perturbations.py", "deploy/sim_env/blink_player.py",
           "deploy/utils/blink_policy.py", "motion_tools/hoi_control.py", "motion_tools/blink_model.py",
           "motion_tools/blink_reference.py", "motion_tools/hoi_contacts.py", "motion_tools/hoi_events.py",
           "motion_tools/hoi_gait.py", "motion_tools/policy_bundle.py", "motion_tools/scene.py", "scripts/sim2sim/tracking_metrics.py")


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def write_initial(rng, amplitude):
    def draw(bound, count=None):
        return rng.uniform(-bound*amplitude, bound*amplitude, count)
    return dict(robot_xy=draw(.02, 2).tolist(), robot_yaw=draw(np.deg2rad(3.)),
                joints=draw(.015, 41).tolist(), object_xy=draw(.01, 2).tolist(),
                object_yaw=draw(np.deg2rad(2.)))


def feasible(depths, nominal):
    return all(depth <= nominal.get(pair, 0.) + 1e-8 for pair, depth in depths.items())


def make_case(task, seed, group, player, pose, nominal, push_frames):
    rng = np.random.Generator(np.random.PCG64([seed, TASK_SEEDS[task], STRATA.index(group)]))
    case = dict(id=f"{task}-{seed}", seed=seed, task=task, stratum=group)
    for rejects in range(100000):
        initial = write_initial(rng, 1. if group in "IX" else .5)
        player.data.qpos[:] = pose
        offset_pose(player, initial)
        mujoco.mj_forward(player.model, player.data)
        depths = penetration_depths(player.model, player.data)
        if feasible(depths, nominal):
            case.update(initial=initial, rejected_draws=rejects, initial_depth_m=depths)
            break
    else:
        raise ValueError(f"No feasible initial pose for {case['id']}")
    if group in "MX":
        case["material"] = dict(mass=rng.uniform(.8, 1.2), hand=rng.uniform(.7, 1.3),
                                support=rng.uniform(.7, 1.3))
    if group in "SX":
        case["camera"] = dict(phase_s=rng.uniform(0., 1/30), delay_s=rng.uniform(.02, .06),
                              noise_seed=int(rng.integers(0, 2**32)))
    if group in "PX":
        angle = rng.uniform(0., 2*np.pi)
        force = rng.uniform(10., 25.) * np.array([np.cos(angle), np.sin(angle), 0.])
        case["push"] = dict(frame=int(rng.choice(push_frames)), force_N=force.tolist(),
                            duration_s=.10, body="pelvis", point="body COM")
    return case


def motion_id(path):
    # The export repacks the NPZ. Identify its reference arrays independent of ZIP metadata.
    h = hashlib.sha256()
    with np.load(path) as archive:
        for key in sorted(archive.files):
            a = archive[key]
            h.update(repr((key, a.shape, a.dtype.str)).encode())
            h.update(a.tobytes())
    return h.hexdigest()


def nominal(task, policy, output):
    from tempfile import TemporaryDirectory
    policy, output = Path(policy), Path(output)
    case = dict(id=f"{task}-nominal", task=task, stratum="off")
    with TemporaryDirectory() as temp:
        baseline = PerturbedPlayer(policy, Path(temp) / "precheck", case)
        case["initial_depth_m"] = penetration_depths(baseline.model, baseline.data)
    output.mkdir(parents=True, exist_ok=False)
    result = rollout((policy, output, case))
    dump(output / "summary.json", dict(success=result["success"], policy_sha256=sha256(policy),
         evaluator={p: sha256(ROOT/p) for p in SOURCES}))
    return result["success"]


def generate(args):
    out = args.suite
    out.mkdir(parents=True, exist_ok=False)
    nominal = dict(id=args.task+"-nominal", task=args.task, stratum="off")
    p = PerturbedPlayer(args.policy, out/"precheck", nominal)
    initial = p.data.qpos.copy()
    nominal["initial_depth_m"] = penetration_depths(p.model, p.data)
    dump(out/"nominal.json", nominal)
    truth = p.ref.primary_hand_contacts().any(axis=-1)
    approach = np.convolve(truth.astype(int), np.ones(51, int), mode="full")[50:50+len(truth)] > 0
    push_frames = np.flatnonzero(approach & p.ref.padding["core_mask"] & (np.arange(len(truth)) < len(truth)-5))
    for name, base, count in (("dev", 81000, 5), ("holdout", 91000, 16)):
        with (out/(name+".jsonl")).open("x") as stream:
            for i in range(5*count):
                case = make_case(args.task, base+i, STRATA[i//count], p, initial, nominal["initial_depth_m"], push_frames)
                stream.write(json.dumps(case, allow_nan=False)+"\n")
    dump(out/"manifest.json", dict(task=args.task, mujoco=mujoco.__version__, numpy=np.__version__,
         motion_arrays=motion_id(args.policy.parent/"motion.npz"), scene=sha256(args.policy.parent/"scene.xml"),
         files={n: sha256(out/n) for n in ("nominal.json","dev.jsonl","holdout.jsonl")},
         evaluator={n: sha256(ROOT/n) for n in SOURCES}))


def read_manifest(args):
    manifest = json.loads((args.suite/"manifest.json").read_text())
    hashes = [(args.suite/n, h) for n, h in manifest["files"].items()]
    hashes += [(ROOT/n, h) for n, h in manifest["evaluator"].items()]
    hashes.append((args.policy.parent/"scene.xml", manifest["scene"]))
    if any(sha256(p) != h for p, h in hashes) or motion_id(args.policy.parent/"motion.npz") != manifest["motion_arrays"]:
        raise ValueError("Frozen evaluator, case values, reference or scene mismatch")
    if set(manifest["evaluator"]) != set(SOURCES):
        raise ValueError("Frozen evaluator source list mismatch")
    if manifest["task"] != args.task:
        raise ValueError("Frozen task mismatch")
    return sha256(args.suite/"manifest.json")


def outcome(report):
    failures = [report.get(key) for key in ("first_tracking_failure_frame", "first_pelvis_below_035m_frame")]
    stance = report.get("opening_stance")
    if stance is not None and not stance["passed"]:
        failures.append(stance["first_violation_frame"] if stance["first_violation_frame"] is not None
                        else stance["measured_frames"])
    if report.get("physics_failure"):
        failures.append(report["physics_failure"]["frame"])
    if not report["sequence_finished"]:
        failures.append(report["control_steps"])
    if not report["physical_task_completed"]:
        # A missing terminal hand-off is first decidable at the observation horizon.
        failures.append(max(0, report["expected_frames"]-1))
    failures = [f for f in failures if f is not None]
    return not failures, min(failures, default=None)


def rollout(job):
    policy, dest, case = job
    start = time.monotonic()
    dest = dest/case["id"]
    p = PerturbedPlayer(policy, dest, case)
    depths = penetration_depths(p.model, p.data)
    if depths != case["initial_depth_m"]:
        raise ValueError(f"Initial state readback mismatch in {dest}")
    try:
        while not p.finished:
            p.step()
    except (FloatingPointError, mujoco.FatalError):
        if p.physics_failure is None:
            raise
    report = p.report()
    success, failure = outcome(report)
    if case["stratum"] == "off":
        p.save()
    if failure is not None:
        sl = slice(max(0, failure-25), failure+26)
        np.savez_compressed(dest/"failure_window.npz", **{k: np.asarray(v[sl]) for k, v in p.states.items()})
    results = dict(id=case["id"], stratum=case["stratum"], success=success, first_failure_frame=failure,
                   report=report, initial_depth_m=depths, rejected_draws=case.get("rejected_draws", 0),
                   mass_kg=float(p.model.body_mass[p.geometry.basket]), inertia=p.model.body_inertia[p.geometry.basket].tolist(),
                   friction_min_max_count=p.friction_readback, impulse_Ns=p.impulse.tolist(),
                   push_points_w=p.applied_points, seconds=time.monotonic()-start)
    if p.records:
        errors = np.array([r["basket_position_error_m"] for r in p.records])
        core = errors[p.ref.padding["core_mask"][:len(errors)]]
        results.update(core_mean_m=float(np.mean(core)) if len(core) else None,
                       core_p95_m=float(np.percentile(core, 95)) if len(core) else None,
                       final_position_w=p.data.xpos[p.geometry.basket].tolist(),
                       contact_impulse_Ns=np.sum(p.states["contact_impulse_Ns"], axis=0).tolist())
    if p.camera:
        np.savez_compressed(dest/"sensor_clock.npz", control_and_exposure_s=p.camera.history)
    dump(dest/"case.json", results)
    return results


def interval(results):
    n = len(results)
    k = sum(r["success"] for r in results)
    z = 1.959963984540054
    center = (k + z*z/2)/(n + z*z)
    half = z*math.sqrt(k*(n-k)/n + z*z/4)/(n + z*z)
    return dict(success=k, total=n, wilson95=[max(0.,center-half), min(1.,center+half)])


def evaluate(args):
    identity = read_manifest(args)
    if args.split == "nominal":
        cases = [json.loads((args.suite/"nominal.json").read_text())]
    else:
        cases = [json.loads(line) for line in (args.suite/(args.split+".jsonl")).read_text().splitlines()]
    args.output.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    jobs = [(args.policy, args.output, c) for c in cases]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(rollout, jobs))
    summary = dict(manifest_sha256=identity, policy_sha256=sha256(args.policy), split=args.split,
                   **interval(results), strata={s: interval([r for r in results if r["stratum"] == s])
                   for s in sorted({r["stratum"] for r in results})}, seconds=time.monotonic()-start)
    dump(args.output/"summary.json", summary)
    print(json.dumps(summary), flush=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("nominal", "generate", "evaluate"))
    parser.add_argument("task", choices=TASK_SEEDS)
    parser.add_argument("--suite", type=Path)
    parser.add_argument("--policy", type=Path)
    parser.add_argument("--split", choices=("dev","holdout","nominal"), default="nominal")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.policy is None:
        args.policy = ROOT / "pretrained" / args.task / "policy.onnx"
    if args.action == "nominal":
        if not args.output:
            parser.error("Nominal evaluation requires --output")
        raise SystemExit(int(not nominal(args.task, args.policy, args.output)))
    if not args.suite:
        parser.error("Frozen suite operations require --suite")
    if args.action == "evaluate" and (not args.output or args.workers < 1):
        parser.error("Evaluation requires --output and positive --workers")
    if args.action == "generate":
        generate(args)
    else:
        summary = evaluate(args)
        if args.split == "nominal":
            raise SystemExit(int(summary["success"] != summary["total"]))
