# Recording Sim2Sim showcases

With the CPU replay environment, FFmpeg and an EGL graphics driver installed, run this command from the repository root to record the gallery.

```sh
MUJOCO_GL=egl uv run --frozen python scripts/blink_hoi.py replay all \
  --reference-overlay --output runs/gallery --record runs/gallery-videos
```

For a single sequence, pass an MP4 filename to `--record`. Each run needs a fresh trajectory output directory. The recorder writes 640 × 360 H.264 video at 50 fps in `yuv420p`. Use `--no-reference-overlay` for an actual-only recording with the same camera and lighting.

The solid robot and object show the simulated state at the start of each control interval. The translucent blue meshes show the corresponding frame of the bundle’s `motion.npz` in the same world coordinates. Both poses coincide at reset. As tracking error develops, the two silhouettes separate.

The eight Inspire policies use the 41 reference angles and the bundle’s mimic mapping to pose all 53 joints, including the fingers. The moving object uses its recorded world position and wxyz orientation. Fixed supports and the floor appear once. The overlay is rendered after the rollout and applies only to recordings.
