"""Evaluate a trained SAC / CAPS-SAC model under simulated outdoor sensor degradations."""
import argparse
from collections import deque
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
from stable_baselines3 import SAC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from train_sac import compute_fft_smoothness


class OutdoorSensorWrapper(gym.ObservationWrapper):
    """Simulate outdoor wearable sensor faults: Gaussian noise, packet dropout, and delay."""

    def __init__(self, env, noise_std=0.0, dropout_prob=0.0, delay_steps=0, seed=0):
        super().__init__(env)
        self.noise_std = float(noise_std)
        self.dropout_prob = float(dropout_prob)
        self.delay_steps = int(delay_steps)
        self.rng = np.random.default_rng(seed)
        self._last_obs = None
        self._delay_buf = deque(maxlen=self.delay_steps + 1)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._last_obs = obs.copy()
        self._delay_buf.clear()
        for _ in range(self.delay_steps + 1):
            self._delay_buf.append(obs.copy())
        return self._corrupt(obs), info

    def observation(self, obs):
        return self._corrupt(obs)

    def _corrupt(self, obs):
        cur = obs.copy()
        if self.dropout_prob > 0.0 and self._last_obs is not None:
            if self.rng.random() < self.dropout_prob:
                cur = self._last_obs.copy()
            else:
                self._last_obs = cur.copy()
        else:
            self._last_obs = cur.copy()

        self._delay_buf.append(cur)
        delayed = self._delay_buf[0].copy()

        if self.noise_std > 0.0:
            delayed = delayed + self.rng.normal(0.0, self.noise_std, size=delayed.shape)
        return delayed.astype(obs.dtype)


def eval_condition(model, env_id, noise_std=0.0, dropout_prob=0.0, delay_steps=0, n_episodes=10, base_seed=20000):
    base_env = gym.make(env_id)
    dt = float(getattr(base_env.unwrapped, "dt", 0.008))
    fs = 1.0 / dt
    env = OutdoorSensorWrapper(base_env, noise_std=noise_std, dropout_prob=dropout_prob, delay_steps=delay_steps, seed=base_seed)

    rets, lens, flucts, sms = [], [], [], []
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=base_seed + ep)
        done = False
        ep_ret, ep_len, acts = 0.0, 0, []
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            acts.append(action.copy())
            obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            ep_ret += float(reward)
            ep_len += 1
        acts = np.asarray(acts, dtype=np.float64)
        fluct = float(np.mean(np.linalg.norm(np.diff(acts, axis=0), axis=1))) if len(acts) >= 2 else 0.0
        sm = compute_fft_smoothness(acts, fs)
        rets.append(ep_ret)
        lens.append(ep_len)
        flucts.append(fluct)
        sms.append(sm)
    env.close()
    return np.mean(rets), np.mean(lens), np.mean(flucts), np.mean(sms)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--env", default="Walker2d-v4")
    parser.add_argument("--episodes", type=int, default=10)
    args = parser.parse_args()

    model = SAC.load(args.model, device="cpu")
    conditions = [
        ("Clean (nominal)", 0.0, 0.0, 0),
        ("Noise sigma=0.05", 0.05, 0.0, 0),
        ("Noise sigma=0.10", 0.10, 0.0, 0),
        ("Noise sigma=0.20", 0.20, 0.0, 0),
        ("Dropout p=0.10", 0.0, 0.10, 0),
        ("Dropout p=0.20", 0.0, 0.20, 0),
        ("Dropout p=0.30", 0.0, 0.30, 0),
        ("Delay d=1 step", 0.0, 0.0, 1),
        ("Delay d=2 steps", 0.0, 0.0, 2),
    ]
    print(f"\nEvaluating: {args.model}")
    print(f"{'Condition':<20} | {'Return':>8} | {'Length':>7} | {'Fluct':>7} | {'Sm*1e3':>7}")
    print("-" * 62)
    for name, ns, dp, dl in conditions:
        r, l, f, s = eval_condition(model, args.env, ns, dp, dl, n_episodes=args.episodes)
        print(f"{name:<20} | {r:8.1f} | {l:7.1f} | {f:7.4f} | {s*1e3:7.3f}")


if __name__ == "__main__":
    main()