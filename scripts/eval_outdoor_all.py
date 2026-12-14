"""Batch-evaluate all 5 seeds of baseline and caps_light across outdoor sensor degradation sweeps."""
from collections import deque
import csv
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
from stable_baselines3 import SAC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from train_sac import compute_fft_smoothness


class OutdoorSensorWrapper(gym.ObservationWrapper):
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


def eval_one_setting(model, env_id, noise_std, dropout_prob, delay_steps, n_episodes=20, base_seed=30000):
    base_env = gym.make(env_id)
    dt = float(getattr(base_env.unwrapped, "dt", 0.008))
    fs = 1.0 / dt
    env = OutdoorSensorWrapper(
        base_env, noise_std=noise_std, dropout_prob=dropout_prob, delay_steps=delay_steps, seed=base_seed
    )
    rets, lens, survis, flucts, sms, torques = [], [], [], [], [], []
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=base_seed + ep)
        done = False
        ep_ret, ep_len, acts = 0.0, 0, []
        terminated_flag = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            acts.append(action.copy())
            obs, reward, terminated, truncated, _ = env.step(action)
            terminated_flag = bool(terminated)
            done = terminated or truncated
            ep_ret += float(reward)
            ep_len += 1

        acts = np.asarray(acts, dtype=np.float64)
        fluct = float(np.mean(np.linalg.norm(np.diff(acts, axis=0), axis=1))) if len(acts) >= 2 else 0.0
        sm = compute_fft_smoothness(acts, fs)
        torque_sq = float(np.mean(np.sum(acts ** 2, axis=1)))
        rets.append(ep_ret)
        lens.append(ep_len)
        survis.append(0.0 if terminated_flag else 1.0)
        flucts.append(fluct)
        sms.append(sm)
        torques.append(torque_sq)
    env.close()
    return {
        "mean_return": float(np.mean(rets)),
        "mean_length": float(np.mean(lens)),
        "survival_rate": float(np.mean(survis)),
        "mean_fluct": float(np.mean(flucts)),
        "mean_sm_1e3": float(np.mean(sms) * 1e3),
        "mean_torque_sq": float(np.mean(torques)),
    }


def main():
    env_id = "Walker2d-v4"
    methods = [
        ("baseline", "Vanilla SAC"),
        ("dr_sac", "DR-SAC (sigma=0.05)"),
        ("caps_light", "CAPS-SAC (lambda=0.5)"),
    ]
    seeds = [0, 1, 2, 3, 4]
    n_episodes = 20

    # Define the 3 outdoor degradation suites (clean condition 0.0 is evaluated in each for clean plotting)
    sweeps = []
    for ns in [0.0, 0.025, 0.05, 0.075, 0.10, 0.15, 0.20]:
        sweeps.append(("noise", ns, ns, 0.0, 0))
    for dp in [0.0, 0.05, 0.10, 0.20, 0.30, 0.40]:
        sweeps.append(("dropout", dp, 0.0, dp, 0))
    for dl in [0, 1, 2, 3]:
        sweeps.append(("delay", float(dl), 0.0, 0.0, dl))

    rows = []
    total_models = len(methods) * len(seeds)
    idx = 0
    for cond_name, label in methods:
        for seed in seeds:
            idx += 1
            ckpt = ROOT / "checkpoints" / f"{cond_name}-seed{seed}" / "final_model.zip"
            print(f"[{idx}/{total_models}] Evaluating {ckpt.parent.name} ...", flush=True)
            model = SAC.load(ckpt, device="cpu")
            for suite, level, ns, dp, dl in sweeps:
                res = eval_one_setting(model, env_id, ns, dp, dl, n_episodes=n_episodes, base_seed=30000)
                rows.append({
                    "condition": cond_name,
                    "label": label,
                    "seed": seed,
                    "suite": suite,
                    "level": level,
                    "noise_std": ns,
                    "dropout_prob": dp,
                    "delay_steps": dl,
                    "n_episodes": n_episodes,
                    **res,
                })

    out_csv = ROOT / "results" / "raw" / "outdoor_eval_per_seed.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved raw per-seed outdoor evaluation to {out_csv.relative_to(ROOT)}")


if __name__ == "__main__":
    main()