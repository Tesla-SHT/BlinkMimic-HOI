# BlinkMimic2-HOI

BlinkMimic2-HOI trains teacher-free policies for a 41-DoF Unitree G1 with Inspire hands. Each policy follows a 50 Hz motion reference and uses simulated contacts to grasp, carry, and release objects.

![Eight closed-loop MuJoCo rollouts with the simulated robot and object overlaid on their translucent blue references](docs/media/teaser.gif)

- **Tracking.** All eight bundled policies complete their references in MuJoCo, with a mean world-frame object position error of **2.87 cm**.
- **Single-GPU training.** Kinematic pretraining and object-aware PPO take **0.81 h** on average for 4,800 PPO updates on an RTX 4090 with 1,024 parallel environments.
- **CPU replay.** Self-contained schema-3 ONNX bundles run in MuJoCo with ONNX Runtime and include the references needed to evaluate physical contacts and settling.

## Benchmark Comparison

The MuJoCo sim-to-sim benchmark measures completion using the bounds in DexWeave Appendix C.4. Body position error uses 24 links after anchor alignment. Object position error is measured in world coordinates.

| Method | Backend (reference) | Success (%) ↑ | Body Pos (cm) ↓ | Object Pos (cm) ↓ |
|---|---|---:|---:|---:|
| InterMimic | MuJoCo (SMPL-X) | 57.7 | 6.51 | 3.58 |
| Object MLP | MuJoCo (G1+Inspire) | 85.0 | 5.69 | 3.84 |
| DexWeave | MuJoCo (G1+Inspire) | 97.5 | 4.93 | 3.43 |
| **BlinkMimic2-HOI (Ours)** | MuJoCo (G1+Inspire) | **100.0** | **4.64** | **2.87** |

*The three baseline results come from DexWeave Table 3 (5 HOI tasks). BlinkMimic2-HOI averages all 8 bundled policies under the same MuJoCo metric definitions. The reference subsets differ across systems.* [DexWeave paper](https://arxiv.org/abs/2609.34724)

![MuJoCo completion and mean body and object position errors for the four methods](docs/media/error_analysis.png)

- BlinkMimic2-HOI completes **8/8** references from frame 0, covering **4,630 frames at 50 Hz**. Across all 54 bodies, the unaligned world-frame mean position error is **4.30 cm**.
- Wrist-relative fingertip error averages **4.13 mm**, and joint RMSE across the 41 active DoFs averages **7.8°**.

## Training Efficiency & Compute

Each BlinkMimic2-HOI run uses one GPU and 1,024 parallel environments. Total wall time includes kinematic pretraining and the full PPO budget. Train SPS (environment steps per second) is averaged by GPU, and peak VRAM is averaged across configurations.

| GPU | PPO budget (updates) | Total wall time, mean (min–max) | Train SPS | Peak VRAM |
|---|---:|---:|---:|---:|
| RTX 3090 | 7,200 (6 runs) | **2.09 h** (2.00–2.21 h) | 25.4k | 3.5 GB |
| RTX 4090 | 7,200 (5 runs) | **1.27 h** (1.17–1.43 h) | 46.3k | 3.5 GB |
| RTX 4090 | 4,800 (6 runs) | **0.81 h** (0.76–0.92 h) | 46.3k | 3.5 GB |

![BlinkMimic2-HOI training time by GPU and PPO budget, train and rollout throughput, and peak VRAM at 1,024 environments](docs/media/training_efficiency.png)

- **Pretraining.** The 2,000 kinematic world-model updates take **5.6 min** on average (3.5–6.7 min, about 0.09 h).
- **Object-aware PPO.** At 7,200 updates, PPO averages **120.1 min** (114.7–127.2 min) on the RTX 3090 and **70.7 min** (65.1–80.5 min) on the RTX 4090. At 4,800 updates, the RTX 4090 averages **43.5 min** (40.4–50.0 min). The six completed RTX 3090 runs reach the exported checkpoint in **1.39 h** on average.
- **Throughput.** The RTX 3090 averages **25.4k** train SPS (23.8k–26.7k) and **30.8k** physics rollout SPS (28.6k–32.3k). The RTX 4090 averages **46.3k** train SPS (38.2k–51.6k), **1.82×** the RTX 3090 rate, and **58.2k** physics rollout SPS.
- **Memory.** Peak VRAM spans **3.4–4.1 GB**. The 3.5 GB mean uses about 15% of a 24 GB GPU, and the measured range fits on consumer GPUs with 8 GB or more.

## Bundled Demos

The translucent blue robot and object show the reference motion in each MP4.

| Dataset | Rollout videos |
|---|---|
| HUMOTO | [Transfer basket](docs/media/transfer_basket.mp4) · [Lift basket](docs/media/lift_basket.mp4) · [Move and shake bowl](docs/media/moving_shaking_bowl_299.mp4) · [Walk with mixing bowl](docs/media/walking_mixing_bowl_002.mp4) · [Lift trash can](docs/media/lift_trash_can.mp4) · [Rearrange shelf vase](docs/media/shelf_vase_801.mp4) |
| GRAB | [Lift stamp](docs/media/grab_stamp_s8.mp4) |
| OMOMO | [Carry suitcase](docs/media/omomo_suitcase_012.mp4) |

## Quick Start

On Linux, use `uv` and Python 3.11 for CPU replay. The clone includes the policy bundles, references, and shared meshes. Preserve the relative Git symlinks when moving these assets.

```bash
git clone https://github.com/Tesla-SHT/BlinkMimic2-HOI.git
cd BlinkMimic2-HOI
uv sync --frozen --python 3.11

uv run --frozen python scripts/blink_hoi.py list
uv run --frozen python scripts/blink_hoi.py show transfer_basket
uv run --frozen python scripts/blink_hoi.py check all
uv run --frozen python scripts/blink_hoi.py replay transfer_basket --output runs/basket
uv run --frozen python scripts/blink_hoi.py replay all --output runs/gallery
```

Each replay writes `trajectory.npz`, `trajectory.json`, and `report.json` to a fresh output directory. Add `--viewer` to watch on a desktop. To record headlessly, use EGL and FFmpeg with `libx264`. The default 640 × 360, 50 fps recording includes the blue reference overlay. Use `--no-reference-overlay` to hide it. [Recording guide](docs/SIMULATION.md)

```bash
MUJOCO_GL=egl uv run --frozen python scripts/blink_hoi.py replay transfer_basket \
  --reference-overlay --output runs/basket-recording --record runs/basket-recording/basket.mp4
```

## Reference Motions & Dataset Downloads

The eight bundled references are ready for replay. DexWeave also provides 2,070 retargeted HUMOTO and GRAB sequences (about 12.9 GB) with 50 Hz G1+Inspire motion, object trajectories, and finger contacts. [Paper](https://arxiv.org/abs/2609.34724) · [Project](https://dexweave.github.io/) · [Hugging Face dataset](https://huggingface.co/datasets/naichuan04/DexWeave)

| Dataset | Bundled reference directories | Additional motions and assets |
|---|---|---|
| HUMOTO | [Transfer basket](data/hoi/transfer_basket) · [Lift basket](data/hoi/lift_basket) · [Shake bowl](data/hoi/moving_shaking_bowl_299) · [Walk with bowl](data/hoi/walking_mixing_bowl_002) · [Trash can](data/hoi/lift_trash_can) · [Shelf vase](data/hoi/shelf_vase_801) | 735 retargeted sequences in DexWeave. [HUMOTO motions and meshes](https://github.com/adobe-research/humoto#accessing-the-full-dataset) |
| GRAB | [Stamp lift](data/hoi/grab_stamp_s8) | 1,335 retargeted sequences in DexWeave. [GRAB downloads](https://grab.is.tue.mpg.de/download.php) · [GRAB tools](https://github.com/otaheri/GRAB) · [SMPL-X](https://smpl-x.is.tue.mpg.de/download.php) |
| OMOMO | [Suitcase](data/hoi/omomo_suitcase_012) | Use DexWeave to retarget raw OMOMO motions. The 29-DoF OmniRetarget tracks need Inspire hand retargeting. [DexWeave tools](https://github.com/WU-CVGL/DexWeave) · [OmniRetarget](https://huggingface.co/datasets/omniretarget/OmniRetarget_Dataset) · [OMOMO motions and meshes](https://github.com/lijiaman/omomo_release#testing) · [InterMimic data](https://github.com/Sirui-Xu/InterMimic#data) |

Download the DexWeave HUMOTO and GRAB references with the Hugging Face CLI.

```bash
pip install -U huggingface_hub
if command -v hf >/dev/null; then
  hf download naichuan04/DexWeave --repo-type dataset --local-dir data/dexweave_hf
else
  huggingface-cli download naichuan04/DexWeave --repo-type dataset --local-dir data/dexweave_hf
fi
```

- `motion.npz` stores `fps=50`, joint and body names, `joint_pos` (radians), `body_pos_w` (meters), and `body_quat_w` (`wxyz`). [Reference loader](motion_tools/blink_reference.py)
- To convert a DexWeave `*_opt.npz`, select the 41 independent joints by name from the 53 stored coordinates and compute all 54 world-frame body poses. Transpose `scene_object_pos` and `scene_object_quat` from time × object to object × time.
- Include object names, primary index, dynamic flags, hand contacts, and core-frame bounds in the scene. Place `robot.urdf`, `object_*.urdf`, and their meshes alongside `motion.npz`. [Example bundle](data/hoi/transfer_basket) · [Scene loader](motion_tools/scene.py)

<a id="training-and-onnx-export"></a>

## Training & ONNX Export

Install the separate GPU environment on Linux x86-64. The lockfile pins CUDA 12.8 PyTorch 2.9, Warp 1.16, and MuJoCo-Warp 3.11.

```bash
uv sync --project backends/blinkmimic --frozen --python 3.11
GPU_PY=backends/blinkmimic/.venv/bin/python
```

Training uses 50 Hz control with four physics substeps per action. Both presets default to 1,024 environments.

1. `train <seq> --backend kinematic` fits a reference-conditioned actor through imagined world-model rollouts without objects (2,000 updates). [Kinematic preset](configs/training/blink_hoi.yaml)
2. `train <seq> --backend ppo` starts from the kinematic checkpoint and optimizes the actor against physical contacts in MuJoCo-Warp (7,200 updates). [PPO preset](configs/training/blink_hoi_ppo.yaml)

Run a two-update smoke test of each stage, then export the PPO checkpoint.

```bash
"$GPU_PY" scripts/blink_hoi.py train transfer_basket --backend kinematic \
  --output runs/kinematic -- --iterations 2 --num_envs 32 --wm_batch 32 --pi_batch 32 --log_every 1

"$GPU_PY" scripts/blink_hoi.py train transfer_basket --backend ppo \
  --init-from runs/kinematic/ckpt_000002.pt --output runs/ppo \
  -- --iterations 2 --num_envs 32 --warmup_steps 6

"$GPU_PY" scripts/blink_hoi.py export transfer_basket \
  --checkpoint runs/ppo/ckpt_000002.pt --output runs/reexport
```

For full training, omit the learner overrides after `--` and set `--init-from` and `--checkpoint` to the resulting checkpoint paths. Use `--dry-run` to inspect the resolved command. The backend supports `g1_29dof` and `g1_inspire_hoi`, with object-aware PPO using the Inspire HOI profile.

Both stages export a bundle on completion. The standalone `export` command checks PyTorch and ONNX actions for parity. Pass `--policy runs/reexport/policy.onnx` to replay the exported actor.

## Physical HOI Evaluation

The CPU evaluator checks tracking on every control frame and uses contact impulses, object pose, and support transitions to assess physical completion. Five of the eight bundled policies pass this stricter test. For references that end in a release to rest, the object must stay supported and clear of the hands and body for the final 25 frames. Its position spread must be ≤ 1 cm, its angular spread ≤ 0.05 rad, and its RMS angular speed ≤ 0.10 rad/s.

```bash
# Nominal evaluation
uv run --frozen python scripts/evaluate_hoi.py nominal shelf_vase_801 --output runs/vase-eval
uv run --frozen python scripts/blink_hoi.py eval all --output runs/nominal

# Perturbation suite (nominal, dev=25 cases, holdout=80 cases)
uv run --frozen python scripts/evaluate_hoi.py generate transfer_basket --suite runs/transfer-suite
uv run --frozen python scripts/evaluate_hoi.py evaluate transfer_basket \
  --suite runs/transfer-suite --split nominal --output runs/transfer-nominal
```

Generated suites freeze the hashes of evaluator sources, reference arrays, scenes, and test cases. Use `--split dev` (25 cases) or `--split holdout` (80 cases) to evaluate initial pose offsets, mass and friction changes, delayed noisy sensing, external pushes, and combined disturbances.

## Repository Structure

| Path | Contents |
|---|---|
| [scripts](scripts) | Unified CLI, perturbation evaluator, and tracking metrics |
| [configs](configs) | Sequence catalog and training presets |
| [backends/blinkmimic](backends/blinkmimic) | Kinematic learner, MuJoCo-Warp PPO, ONNX exporter, and GPU lockfile |
| [motion_tools](motion_tools) | Motion features, actuator maps, contact metrics, and bundle validation |
| [deploy](deploy) | CPU ONNX actor, MuJoCo replay, perturbations, and video recording |
| [assets/robots](assets/robots) · [data](data) · [pretrained](pretrained) | Shared geometry, prepared HOI references, and checksummed ONNX policies |
| [tests](tests) | Feature and actuator parity, contact metrics, GPU smoke tests, and bundle portability |

## Citation & Acknowledgements

Cite Haotian Shen’s BlinkMimic2-HOI software release using the repository citation. [CITATION.cff](CITATION.cff) · [Repository](https://github.com/Tesla-SHT/BlinkMimic2-HOI)

The training backend adapts Jiayu Li’s BlinkMimic 2. For retargeted HUMOTO and GRAB motions, cite DexWeave (Naichuan Sun et al., 2026). Cite the upstream HUMOTO, GRAB, or OMOMO dataset for each motion you use. [BlinkMimic 2](https://github.com/jyl681/blinkmimic2) · [DexWeave](https://arxiv.org/abs/2609.34724)

BlinkMimic2-HOI code uses the MIT License. Reference motions, geometry, and derived assets retain their upstream terms. [MIT License](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)
