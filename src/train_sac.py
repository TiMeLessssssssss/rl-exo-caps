"""Training entry point for Vanilla SAC, DR-SAC, and CAPS-SAC on MuJoCo Walker2d-v4."""
from pathlib import Path
import gymnasium as gym
import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

from caps_sac import CAPSSAC


class TrainObsNoiseWrapper(gym.ObservationWrapper):
    """Add i.i.d. Gaussian observation noise during training (Domain Randomization baseline)."""

    def __init__(self, env, noise_std: float, seed: int):
        super().__init__(env)
        self.noise_std = float(noise_std)
        self.rng = np.random.default_rng(seed)

    def observation(self, obs):
        return (obs + self.rng.normal(0.0, self.noise_std, size=obs.shape)).astype(obs.dtype)


def compute_fft_smoothness(actions: np.ndarray, fs: float) -> float:
    """Smoothness metric Sm from Mysore et al. (ICRA 2021), Eq. (4)."""
    T = actions.shape[0]
    if T < 4:
        return 0.0
    freqs = np.fft.rfftfreq(T, d=1.0 / fs)[1:]
    if len(freqs) == 0:
        return 0.0
    amps = (2.0 / T) * np.abs(np.fft.rfft(actions, axis=0))[1:, :]
    sm_per_dim = (2.0 / (len(freqs) * fs)) * np.sum(amps * freqs[:, None], axis=0)
    return float(np.mean(sm_per_dim))


def evaluate_policy_metrics(model, env_id: str, eval_seed: int, n_episodes: int = 10):
    """Evaluate deterministic policy return, survival length, action fluctuation, and FFT Sm."""
    eval_env = gym.make(env_id)
    dt = float(getattr(eval_env.unwrapped, "dt", 0.008))
    fs = 1.0 / dt

    returns, lengths, flucts, sms = [], [], [], []
    for ep in range(n_episodes):
        obs, _ = eval_env.reset(seed=eval_seed + ep)
        done = False
        ep_ret, ep_len = 0.0, 0
        actions = []
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            actions.append(action.copy())
            obs, reward, terminated, truncated, _ = eval_env.step(action)
            done = terminated or truncated
            ep_ret += float(reward)
            ep_len += 1

        acts = np.asarray(actions, dtype=np.float64)
        fluct = float(np.mean(np.linalg.norm(np.diff(acts, axis=0), axis=1))) if len(acts) >= 2 else 0.0
        sm = compute_fft_smoothness(acts, fs)

        returns.append(ep_ret)
        lengths.append(ep_len)
        flucts.append(fluct)
        sms.append(sm)

    eval_env.close()
    return float(np.mean(returns)), float(np.mean(lengths)), float(np.mean(flucts)), float(np.mean(sms))


class EvalAndCsvCallback(BaseCallback):
    def __init__(self, env_id: str, eval_freq: int, n_eval_episodes: int, total_timesteps: int, seed: int, log_fn):
        super().__init__(verbose=0)
        self.env_id = env_id
        self.eval_freq = eval_freq
        self.n_eval_episodes = n_eval_episodes
        self.total_timesteps = total_timesteps
        self.seed = seed
        self.log_fn = log_fn
        self.last_eval_step = 0

    def _on_step(self) -> bool:
        if self.num_timesteps - self.last_eval_step >= self.eval_freq or self.num_timesteps >= self.total_timesteps:
            self.last_eval_step = self.num_timesteps
            ret, elen, fluct, sm = evaluate_policy_metrics(
                self.model, self.env_id, eval_seed=10_000 + self.seed * 100, n_episodes=self.n_eval_episodes
            )
            self.log_fn(
                env_steps=int(self.num_timesteps),
                eval_return=ret,
                eval_len=elen,
                eval_fluct=fluct,
                eval_sm=sm,
            )
            if hasattr(self.log_fn, "flush"):
                self.log_fn.flush()
            print(
                f"[seed {self.seed}] step={self.num_timesteps}/{self.total_timesteps} | "
                f"return={ret:.1f} | len={elen:.1f} | fluct={fluct:.4f} | Sm*1e3={sm*1e3:.3f}",
                flush=True,
            )
        return True


def train(params: dict, seed: int, log):
    env_id = params["env_id"]
    total_timesteps = int(params["n_timesteps"])
    eval_freq = int(params.get("eval_freq", 10_000))
    n_eval_episodes = int(params.get("n_eval_episodes", 10))
    device = params.get("device", "cuda")
    train_noise_std = float(params.get("train_obs_noise_std", 0.0))

    raw_env = gym.make(env_id)
    if train_noise_std > 0.0:
        raw_env = TrainObsNoiseWrapper(raw_env, noise_std=train_noise_std, seed=50_000 + seed)
    train_env = Monitor(raw_env)
    train_env.reset(seed=seed)
    train_env.action_space.seed(seed)

    common_kwargs = dict(
        policy=params.get("policy", "MlpPolicy"),
        env=train_env,
        learning_rate=float(params.get("learning_rate", 3e-4)),
        buffer_size=int(params.get("buffer_size", 1_000_000)),
        learning_starts=int(params.get("learning_starts", 10_000)),
        batch_size=int(params.get("batch_size", 256)),
        tau=float(params.get("tau", 0.005)),
        gamma=float(params.get("gamma", 0.99)),
        train_freq=int(params.get("train_freq", 1)),
        gradient_steps=int(params.get("gradient_steps", 1)),
        ent_coef=params.get("ent_coef", "auto"),
        seed=seed,
        device=device,
        verbose=0,
    )

    if params.get("use_caps", False):
        model = CAPSSAC(
            **common_kwargs,
            lambda_t=float(params.get("lambda_t", 2.0)),
            lambda_s=float(params.get("lambda_s", 2.0)),
            caps_sigma=float(params.get("caps_sigma", 0.05)),
        )
    else:
        model = SAC(**common_kwargs)

    callback = EvalAndCsvCallback(
        env_id=env_id,
        eval_freq=eval_freq,
        n_eval_episodes=n_eval_episodes,
        total_timesteps=total_timesteps,
        seed=seed,
        log_fn=log,
    )
    model.learn(total_timesteps=total_timesteps, callback=callback)

    ckpt_dir = Path(params.get("checkpoint_dir", "checkpoints")) / f"{params['run_name']}-seed{seed}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.save(ckpt_dir / "final_model")
    train_env.close()