"""CartPole interface. Both stop flags end a rollout. Only failure masks the TD target."""

import gymnasium as gym
import numpy as np

FEATURES = ["Position (m)", "Velocity (m/s)", "Angle (rad)", "Angular velocity (rad/s)"]


def make_env(render_mode=None):
    return gym.make("CartPole-v1", render_mode=render_mode)


def random_baseline(n=100):
    env = make_env()
    env.action_space.seed(123)
    scores = []
    observations = []
    for i in range(n):
        s, _ = env.reset(seed=800000 + i)
        total = 0
        while True:
            observations.append(s)
            s, r, end, limit, _ = env.step(env.action_space.sample())
            total += r
            if end or limit:
                break
        scores.append(total)
    env.close()
    return np.array(scores), np.array(observations)
