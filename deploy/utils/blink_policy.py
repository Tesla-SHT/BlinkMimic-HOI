"""CPU observation history, raw-action feedback and nominal position targets."""
import numpy as np

from motion_tools.blink_reference import rot6


class BlinkPolicy:
    def __init__(self, q0, alpha, goal):
        self.q0 = np.asarray(q0, np.float32)
        self.alpha = np.asarray(alpha, np.float32)
        self.goal = goal
        width = 153 if goal.shape[-1] == 94 else (126 if len(self.q0) == 41 else 99)
        self.history = np.empty((10, width), np.float32)

    def observation(self, state, raw_prev, ref_t):
        q, dq, R, omega_world, *torso = state
        if torso:
            p, tR, *obj = torso
            ref_p, ref_R, *ref_obj = ref_t
            fields = [q-self.q0, dq, R.T @ omega_world, -R[2], raw_prev,
                      tR.T @ (ref_p-p), rot6(tR.T @ ref_R)]
            if obj:
                def relative(pos, rot):
                    return np.r_[tR.T @ (pos-p), rot6(tR.T @ rot)]
                measured, reference = relative(*obj), relative(*ref_obj)
                fields += [measured,reference,measured-reference]
            return np.concatenate(fields).astype(np.float32)
        return np.concatenate((q - self.q0, dq, R.T @ omega_world, -R[2], raw_prev,
                               rot6(R.T @ ref_t))).astype(np.float32)

    def reset_history(self, obs0):
        self.history[:] = obs0

    def append_observation(self, state, raw_prev, ref_t):
        self.history[:-1] = self.history[1:]
        self.history[-1] = self.observation(state, raw_prev, ref_t)

    def inputs(self, frame):
        return {"hist": self.history[None], "goal": self.goal[frame:frame + 1]}

    def targets(self, raw_action):
        return self.q0 + self.alpha * raw_action
