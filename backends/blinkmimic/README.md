# BlinkMimic2-HOI training backend

The Stage 3 learner fits a world model and differentiates the tracking objective through imagined trajectories. Stage 4 trains the actor with PPO against contacts from MuJoCo-Warp. Both stages use the same joint names, control rate and reference features as CPU replay. See the [training guide](../../README.md#training-and-onnx-export).
