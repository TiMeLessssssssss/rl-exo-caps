"""CAPS-regularized Soft Actor-Critic (Mysore et al., ICRA 2021) built on SB3 2.9.2 SAC."""
import numpy as np
import torch as th
from torch.nn import functional as F
from stable_baselines3 import SAC
from stable_baselines3.common.utils import polyak_update


class CAPSSAC(SAC):
    """Subclass of SB3 SAC adding temporal (L_T) and spatial (L_S) CAPS regularization to actor_loss."""

    def __init__(self, *args, lambda_t: float = 2.0, lambda_s: float = 2.0, caps_sigma: float = 0.05, **kwargs):
        self.lambda_t = float(lambda_t)
        self.lambda_s = float(lambda_s)
        self.caps_sigma = float(caps_sigma)
        super().__init__(*args, **kwargs)

    def train(self, gradient_steps: int, batch_size: int = 64) -> None:
        self.policy.set_training_mode(True)
        optimizers = [self.actor.optimizer, self.critic.optimizer]
        if self.ent_coef_optimizer is not None:
            optimizers += [self.ent_coef_optimizer]
        self._update_learning_rate(optimizers)

        ent_coef_losses, ent_coefs = [], []
        actor_losses, critic_losses = [], []
        caps_t_losses, caps_s_losses = [], []

        for gradient_step in range(gradient_steps):
            replay_data = self.replay_buffer.sample(batch_size, env=self._vec_normalize_env)
            discounts = replay_data.discounts if replay_data.discounts is not None else self.gamma

            if self.use_sde:
                self.actor.reset_noise()

            actions_pi, log_prob = self.actor.action_log_prob(replay_data.observations)
            log_prob = log_prob.reshape(-1, 1)

            ent_coef_loss = None
            if self.ent_coef_optimizer is not None and self.log_ent_coef is not None:
                ent_coef = th.exp(self.log_ent_coef.detach())
                assert isinstance(self.target_entropy, float)
                ent_coef_loss = -(self.log_ent_coef * (log_prob + self.target_entropy).detach()).mean()
                ent_coef_losses.append(ent_coef_loss.item())
            else:
                ent_coef = self.ent_coef_tensor

            ent_coefs.append(ent_coef.item())

            if ent_coef_loss is not None and self.ent_coef_optimizer is not None:
                self.ent_coef_optimizer.zero_grad()
                ent_coef_loss.backward()
                self.ent_coef_optimizer.step()

            with th.no_grad():
                next_actions, next_log_prob = self.actor.action_log_prob(replay_data.next_observations)
                next_q_values = th.cat(self.critic_target(replay_data.next_observations, next_actions), dim=1)
                next_q_values, _ = th.min(next_q_values, dim=1, keepdim=True)
                next_q_values = next_q_values - ent_coef * next_log_prob.reshape(-1, 1)
                target_q_values = replay_data.rewards + (1 - replay_data.dones) * discounts * next_q_values

            current_q_values = self.critic(replay_data.observations, replay_data.actions)
            critic_loss = 0.5 * sum(F.mse_loss(current_q, target_q_values) for current_q in current_q_values)
            critic_losses.append(critic_loss.item())

            self.critic.optimizer.zero_grad()
            critic_loss.backward()
            self.critic.optimizer.step()

            q_values_pi = th.cat(self.critic(replay_data.observations, actions_pi), dim=1)
            min_qf_pi, _ = th.min(q_values_pi, dim=1, keepdim=True)
            actor_loss = (ent_coef * log_prob - min_qf_pi).mean()

            # --- Personal contribution: CAPS temporal + spatial regularization ---
            mu_t = self.actor(replay_data.observations, deterministic=True)
            loss_t_val = 0.0
            loss_s_val = 0.0

            if self.lambda_t > 0.0:
                mu_next = self.actor(replay_data.next_observations, deterministic=True)
                not_done = 1.0 - replay_data.dones.squeeze(-1)
                dist_t = th.sqrt(((mu_t - mu_next) ** 2).sum(dim=-1) + 1e-8)
                loss_t = (dist_t * not_done).sum() / th.clamp(not_done.sum(), min=1.0)
                actor_loss = actor_loss + self.lambda_t * loss_t
                loss_t_val = float(loss_t.item())

            if self.lambda_s > 0.0:
                obs_noisy = replay_data.observations + th.randn_like(replay_data.observations) * self.caps_sigma
                mu_noisy = self.actor(obs_noisy, deterministic=True)
                dist_s = th.sqrt(((mu_t - mu_noisy) ** 2).sum(dim=-1) + 1e-8)
                loss_s = dist_s.mean()
                actor_loss = actor_loss + self.lambda_s * loss_s
                loss_s_val = float(loss_s.item())

            caps_t_losses.append(loss_t_val)
            caps_s_losses.append(loss_s_val)
            actor_losses.append(actor_loss.item())

            self.actor.optimizer.zero_grad()
            actor_loss.backward()
            self.actor.optimizer.step()

            if gradient_step % self.target_update_interval == 0:
                polyak_update(self.critic.parameters(), self.critic_target.parameters(), self.tau)
                polyak_update(self.batch_norm_stats, self.batch_norm_stats_target, 1.0)

        self._n_updates += gradient_steps
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/ent_coef", np.mean(ent_coefs))
        self.logger.record("train/actor_loss", np.mean(actor_losses))
        self.logger.record("train/critic_loss", np.mean(critic_losses))
        self.logger.record("train/caps_t_loss", np.mean(caps_t_losses))
        self.logger.record("train/caps_s_loss", np.mean(caps_s_losses))
        if len(ent_coef_losses) > 0:
            self.logger.record("train/ent_coef_loss", np.mean(ent_coef_losses))