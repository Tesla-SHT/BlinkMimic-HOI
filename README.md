# BlinkMimic-HOI

Eight human–object interaction policies control a Unitree G1 with Inspire hands in closed-loop MuJoCo simulation. Each policy follows a 50 Hz robot-space reference and generates the contacts that move the object.

![Eight simulated rollouts with reference overlays showing the stamp, walking bowl, basket lift, trash can, shelf vase, suitcase, shaking bowl and basket transfer](docs/media/teaser.gif)

BlinkMimic-HOI extends BlinkMimic 2 with an Inspire hand model, object-aware Warp PPO and a CPU evaluator for grasp, transport, release and settling. All bundled actors were trained teacher-free with this BlinkMimic backend and exported as schema-3 ONNX. Training runs on one NVIDIA GPU. Replay uses CPU MuJoCo and ONNX Runtime. The framework runs independently of Isaac Lab and RSL-RL. [BlinkMimic 2](https://github.com/jyl681/blinkmimic2)

## Demo video gallery and quantitative results

Each video overlays the simulated robot and object with their translucent blue reference poses. All eight nominal rollouts completed their full horizons, totaling **4,630 frames with zero falls or tracking failures**. Five passed the repository’s physical completion gate. The table reports mean pelvis and primary-object position errors over all frames, including padding. Checkpoint updates are shown against the scheduled training budget.

| Dataset | Sequence and full video | Frames | Physical completion | Pelvis (cm) | Object (cm) | Update / budget |
|---|---|---:|---|---:|---:|---:|
| GRAB | [Stamp lift, s8](docs/media/grab_stamp_s8.mp4) | 460 | Fail · released on table, above settling speed limit | 1.61 | 1.40 | 6,550 / 7,200 |
| HUMOTO | [Walk with mixing bowl](docs/media/walking_mixing_bowl_002.mp4) | 351 | Pass · carry while walking | 6.16 | 4.62 | 3,400 / 7,200 |
| HUMOTO | [Lift basket](docs/media/lift_basket.mp4) | 1,101 | Pass · lift from ground and hold | 3.74 | 2.56 | 5,200 / 7,200 |
| HUMOTO | [Lift trash can](docs/media/lift_trash_can.mp4) | 841 | Fail · released on ground, above settling speed limit | 3.49 | 2.94 | 1,750 / 7,200 |
| HUMOTO | [Rearrange shelf vase](docs/media/shelf_vase_801.mp4) | 341 | Pass · move vase and settle on shelf | 4.64 | 3.22 | 7,100 / 7,200 |
| OMOMO | [Suitcase 012](docs/media/omomo_suitcase_012.mp4) | 354 | Fail · released on ground, moved during settling | 5.26 | 3.76 | 5,750 / 7,200 |
| HUMOTO | [Move and shake bowl](docs/media/moving_shaking_bowl_299.mp4) | 232 | Pass · lift and return to table | 2.40 | 2.77 | 2,250 / 7,200 |
| HUMOTO | [Transfer basket](docs/media/transfer_basket.mp4) | 950 | Pass · cart → table → cart | 3.71 | 1.68 | 4,100 / 4,800 |

The first seven exports come from `m4_unified_r2b_all15_20261208/results/<sequence>/selected` in the training archive. The shaking-bowl run stopped at update 2,455 after a nonfinite training metric. Its selected checkpoint at update 2,250 completed the nominal rollout.

The transfer uses experiment **#14914**, update **4,100**, from `m4_unified_20261207/gait_ablation_20261208/round2/B/best`. Its terminal basket error was **1.25 cm**. The evaluator counted 11 left and 9 right touchdowns, with 2 left and 3 right short swings. The original ablation’s separate gait gate failed.

## Quick start

From the repository root on Linux, install the locked CPU environment with uv and Python 3.11. A normal Git clone includes the data, weights and geometry. The repository uses relative Git symlinks for shared meshes.

```bash
uv sync --frozen --python 3.11
uv run --frozen python scripts/blink_hoi.py list
uv run --frozen python scripts/blink_hoi.py show transfer_basket
uv run --frozen python scripts/blink_hoi.py check all
uv run --frozen python scripts/blink_hoi.py replay transfer_basket --output runs/basket
uv run --frozen python scripts/blink_hoi.py replay all --output runs/gallery
```

To watch interactively, add `--viewer` on a desktop with a display. For headless video, install FFmpeg with the libx264 encoder and an EGL graphics driver. Recordings include the reference overlay by default at 640 × 360 and 50 fps. Use `--no-reference-overlay` for the simulated rollout alone. [Recording details](docs/SIMULATION.md)

```bash
MUJOCO_GL=egl uv run --frozen python scripts/blink_hoi.py replay transfer_basket \
  --reference-overlay --output runs/basket-recording --record runs/basket-recording/basket.mp4
```

Each replay writes a trajectory and a JSON report. Choose a new output directory for each run. Batch replay also writes a per-sequence success summary and returns a failing exit status if any task misses its nominal gate.

## Reference Motion & Dataset Downloads

Our companion retargeting work, **DexWeave**, provides 2,070 HUMOTO and GRAB sequences (~12.9 GB) with G1+Inspire motion, object trajectories and finger contacts. All eight sequences linked under `data/` below are ready to use. [DexWeave paper](https://arxiv.org/abs/2609.34724) · [Project](https://dexweave.github.io/) · [Hugging Face dataset](https://huggingface.co/datasets/naichuan04/DexWeave)

| Dataset & Task | Bundled in this repo | Retargeted G1 Reference Data (Download) | Upstream Raw Motion & Object Meshes |
|---|---|---|---|
| **HUMOTO** / 41-DoF G1+Inspire HOI | [walking_mixing_bowl_002](data/hoi/walking_mixing_bowl_002), [lift_basket](data/hoi/lift_basket), [lift_trash_can](data/hoi/lift_trash_can), [shelf_vase_801](data/hoi/shelf_vase_801), [moving_shaking_bowl_299](data/hoi/moving_shaking_bowl_299), [transfer_basket](data/hoi/transfer_basket) | **735** retargeted 50 Hz sequences. Package the motion and pair it with matching object URDFs and meshes as shown below. [naichuan04/DexWeave](https://huggingface.co/datasets/naichuan04/DexWeave) | [HUMOTO full dataset and assets](https://github.com/adobe-research/humoto#accessing-the-full-dataset) |
| **GRAB** / 41-DoF G1+Inspire HOI | [grab_stamp_s8](data/hoi/grab_stamp_s8) | **1,335** retargeted 50 Hz sequences in the same DexWeave release. [naichuan04/DexWeave](https://huggingface.co/datasets/naichuan04/DexWeave) | [GRAB downloads](https://grab.is.tue.mpg.de/download.php) · [GRAB tools](https://github.com/otaheri/GRAB) · [SMPL-X models](https://smpl-x.is.tue.mpg.de/download.php) |
| **OMOMO** / 41-DoF G1+Inspire HOI | [omomo_suitcase_012](data/hoi/omomo_suitcase_012) | To prepare additional G1+Inspire motions, retarget raw OMOMO with [WU-CVGL/DexWeave](https://github.com/WU-CVGL/DexWeave). The separate 29-DoF G1 tracks require format conversion and Inspire hand motion. [OmniRetarget dataset](https://huggingface.co/datasets/omniretarget/OmniRetarget_Dataset) | [OMOMO motion and meshes](https://github.com/lijiaman/omomo_release#testing) · [InterMimic data](https://github.com/Sirui-Xu/InterMimic#data) |

### Download DexWeave Retargeted Dataset (HUMOTO + GRAB)

```bash
pip install -U huggingface_hub
if command -v hf >/dev/null; then
  hf download naichuan04/DexWeave --repo-type dataset --local-dir data/dexweave_hf
else
  huggingface-cli download naichuan04/DexWeave --repo-type dataset --local-dir data/dexweave_hf
fi
```

- **Robot motion.** Store `fps=50`, `joint_names`, `joint_pos` (radians), `body_names`, `body_pos_w` (metres) and `body_quat_w` (`quaternion_order="wxyz"`) in `motion.npz`. [Reference loader](motion_tools/blink_reference.py)
- **DexWeave motion files.** From each `*_opt.npz`, select the 41 independent joints by name from the 53 stored coordinates and compute all 54 world-frame body poses. Transpose the object tracks from time × object to object × time for `scene_object_pos` and `scene_object_quat`.
- **HOI scene.** Include object names, primary index, dynamic flags, hand contacts and core-frame bounds. Place `robot.urdf` and matching `object_*.urdf` files beside `motion.npz` with their referenced meshes. [Prepared example](data/hoi/transfer_basket) · [Scene format](motion_tools/scene.py)

## Training and ONNX export

The GPU environment is separate from CPU replay. The lockfile selects CUDA 12.8 PyTorch 2.9, Warp 1.16 and MuJoCo-Warp 3.11. Use Linux x86-64 and a compatible NVIDIA driver. The two-update commands below were exercised on an RTX 3090.

```bash
uv sync --project backends/blinkmimic --frozen --python 3.11
GPU_PY=backends/blinkmimic/.venv/bin/python
```

**Stage 3** learns tracking with a world model, imagined rollouts and a reference-conditioned actor. For Inspire clips the default trains the robot without objects. **Stage 4** initializes from the same clip’s Stage 3 checkpoint and uses PPO on simulated object contacts. The actor observes the robot and object at 50 Hz. Four physics substeps run per action.

```bash
"$GPU_PY" scripts/blink_hoi.py train transfer_basket --backend kinematic \
  --output runs/stage3 -- --iterations 2 --num_envs 32 --wm_batch 32 --pi_batch 32 --log_every 1

"$GPU_PY" scripts/blink_hoi.py train transfer_basket --backend ppo \
  --init-from runs/stage3/ckpt_000002.pt --output runs/stage4 \
  -- --iterations 2 --num_envs 32 --warmup_steps 6

"$GPU_PY" scripts/blink_hoi.py export transfer_basket \
  --checkpoint runs/stage4/ckpt_000002.pt --output runs/reexport
```

Both learners export on completion. The independent export command loads the checkpoint, checks Torch/ONNX action parity and writes a standalone directory with its own meshes. Pass `--policy runs/reexport/policy.onnx` to replay that actor. Two updates exercise the pipeline. The gallery uses the training budgets in the results table.

| Preset | Default use |
|---|---|
| [Inspire tracking](configs/training/blink_hoi.yaml) | `train transfer_basket` and other HOI clips. 1,024 environments and 2,000 updates for the no-object parent. |
| [Object-aware PPO](configs/training/blink_hoi_ppo.yaml) | `train transfer_basket --backend ppo`. 1,024 environments and 7,200 updates. Configures hand contact, object pose, foot support and optional perturbations. The checkpoint selections span several historical reward presets. |

Use `--dry-run` to print the resolved learner command. Pass learner overrides after `--`. The long-form backend names are `blinkmimic` and `blinkmimic_ppo`. Public robot profiles are `g1_29dof` and `g1_inspire_hoi`. Original profile identifiers remain readable in checkpoints and bundle contracts.

## Physical HOI evaluation

The evaluator checks every control frame for tracking failure and evaluates the requested interaction using MuJoCo contact impulses, object pose and support transitions. A quiet release calls for 25 final frames of continuous support and clear hands and body, with at most 1 cm of position spread, 0.05 rad of orientation spread and 0.10 rad/s RMS angular speed. The selected stamp, trash can and suitcase reached RMS angular speeds of 1.557, 0.209 and 0.610 rad/s in this window. The suitcase also exceeded both pose-spread limits.

```bash
uv run --frozen python scripts/evaluate_hoi.py nominal shelf_vase_801 --output runs/vase-eval
uv run --frozen python scripts/blink_hoi.py eval all --output runs/nominal

uv run --frozen python scripts/evaluate_hoi.py generate transfer_basket --suite runs/transfer-suite
uv run --frozen python scripts/evaluate_hoi.py evaluate transfer_basket \
  --suite runs/transfer-suite --split nominal --output runs/transfer-nominal
```

The frozen suite records hashes of the evaluator sources, reference arrays, scene and case files. Use `--split dev` for 25 perturbation cases or `--split holdout` for 80, covering initial pose, mass and friction, camera sensing, pushes and combined disturbances. Per-case reports retain the first failure frame and trajectory windows. Gallery numbers use the nominal split.

## Repository structure

| Path | Contents |
|---|---|
| [scripts](scripts) | Sequence CLI, evaluator and root tracking metrics |
| [configs](configs) | Sequence catalog, original experiment and checkpoint identities, training presets |
| [backends/blinkmimic](backends/blinkmimic) | Stage 3 world-model learner, Warp PPO, exporter and GPU lockfile |
| [motion_tools](motion_tools) | Named motion features, actuator maps, object contacts and bundle validation |
| [deploy](deploy) | CPU ONNX actor, MuJoCo player, perturbations and video recording |
| [assets/robots](assets/robots) · [data](data) · [pretrained](pretrained) | Shared geometry, training inputs and checksummed policies |
| [tests](tests) | Feature and actuator parity, contact metrics, GPU training and bundle portability |

## Citation and acknowledgements

Cite Haotian Shen (Tesla-SHT) for **BlinkMimic-HOI**. [Software citation](CITATION.cff)

The training backend in `backends/blinkmimic/` adapts Jiayu Li’s *BlinkMimic 2*. For the retargeted HUMOTO and GRAB motions, cite *DexWeave* by Naichuan Sun et al. (arXiv:2609.34724) and the original dataset for each motion you use. [BlinkMimic 2](https://github.com/jyl681/blinkmimic2) · [DexWeave paper](https://arxiv.org/abs/2609.34724)

BlinkMimic-HOI source code is MIT-licensed. Reference motions, robot and object geometry, and derived assets are subject to the applicable upstream terms. [Software license](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)
