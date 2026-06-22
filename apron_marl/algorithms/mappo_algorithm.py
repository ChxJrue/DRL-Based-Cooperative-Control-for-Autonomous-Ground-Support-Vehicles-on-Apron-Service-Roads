# algorithms/mappo_algorithm.py → 完整替换

import os
import torch
import torch.nn as nn
import numpy as np
from typing import Dict, Tuple

from algorithms.actor import Actor
from algorithms.critic import Critic
from utils.util import check_array, huber_loss


class SAMAPPO:
    """
    简化版SA-MAPPO
    去掉Lagrangian，用固定安全惩罚权重
    训练稳定后可以再加回来
    """

    def __init__(self, args):
        self.args = args
        self.device = args.device
        self.clip_param = args.clip_param
        self.ppo_epoch = args.ppo_epoch
        self.num_mini_batch = args.num_mini_batch
        self.entropy_coef = args.entropy_coef
        self.value_loss_coef = args.value_loss_coef
        self.max_grad_norm = args.max_grad_norm
        self.use_clipped_value_loss = args.use_clipped_value_loss
        self.use_huber_loss = args.use_huber_loss
        self.huber_delta = args.huber_delta

        self.actor = Actor(args, args.obs_dim, args.act_dim).to(self.device)
        self.critic = Critic(args, args.share_obs_dim).to(self.device)

        self.actor_optimizer = torch.optim.Adam(
            self.actor.parameters(), lr=args.lr, eps=1e-5
        )
        self.critic_optimizer = torch.optim.Adam(
            self.critic.parameters(), lr=args.critic_lr, eps=1e-5
        )

    def get_actions(self, obs: np.ndarray,
                    deterministic: bool = False) -> Tuple[np.ndarray, np.ndarray]:
        obs_tensor = check_array(obs, self.device)
        with torch.no_grad():
            actions, action_log_probs = self.actor(obs_tensor, deterministic)
        return actions.cpu().numpy(), action_log_probs.cpu().numpy()

    def get_values(self, share_obs: np.ndarray) -> np.ndarray:
        share_obs_tensor = check_array(share_obs, self.device)
        with torch.no_grad():
            values = self.critic(share_obs_tensor)
        return values.cpu().numpy()

    def train_step(self, buffer) -> Dict[str, float]:
        # 计算next_value
        next_share_obs = check_array(
            buffer.share_obs[-1].reshape(-1, buffer.share_obs.shape[-1]),
            self.device
        )
        with torch.no_grad():
            next_values = self.critic(next_share_obs).cpu().numpy()
        next_values = next_values.reshape(buffer.n_envs, buffer.max_agents, 1)

        buffer.compute_returns_and_advantages(next_values)

        train_info = {
            'policy_loss': 0, 'value_loss': 0, 'entropy': 0,
            'approx_kl': 0, 'clip_fraction': 0,
        }
        update_count = 0

        for epoch in range(self.ppo_epoch):
            for batch in buffer.feed_forward_generator(self.num_mini_batch):
                info = self._update_single_batch(batch)
                for k in train_info:
                    train_info[k] += info.get(k, 0)
                update_count += 1

        for k in train_info:
            train_info[k] /= max(update_count, 1)

        return train_info

    def _update_single_batch(self, batch: Dict) -> Dict[str, float]:
        obs = check_array(batch['obs'], self.device)
        share_obs = check_array(batch['share_obs'], self.device)
        actions = check_array(batch['actions'], self.device)
        old_log_probs = check_array(batch['old_action_log_probs'], self.device)
        old_values = check_array(batch['old_value_preds'], self.device)
        returns = check_array(batch['returns'], self.device)
        advantages = check_array(batch['advantages'], self.device)

        # === Actor ===
        new_log_probs, entropy = self.actor.evaluate_actions(obs, actions)
        ratio = torch.exp(new_log_probs - old_log_probs)
        ratio = torch.clamp(ratio, 0.01, 20.0)  # 防止极端值

        surr1 = ratio * advantages
        surr2 = torch.clamp(ratio, 1 - self.clip_param, 1 + self.clip_param) * advantages

        policy_loss = -torch.min(surr1, surr2).mean()
        entropy_loss = -entropy.mean()

        actor_loss = policy_loss + self.entropy_coef * entropy_loss

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
        self.actor_optimizer.step()

        # === Critic ===
        values = self.critic(share_obs)

        if self.use_clipped_value_loss:
            values_clipped = old_values + torch.clamp(
                values - old_values, -self.clip_param, self.clip_param)
            if self.use_huber_loss:
                loss1 = huber_loss(returns - values, self.huber_delta)
                loss2 = huber_loss(returns - values_clipped, self.huber_delta)
            else:
                loss1 = (returns - values) ** 2
                loss2 = (returns - values_clipped) ** 2
            value_loss = torch.max(loss1, loss2).mean()
        else:
            value_loss = ((returns - values) ** 2).mean()

        value_loss = value_loss * self.value_loss_coef

        self.critic_optimizer.zero_grad()
        value_loss.backward()
        nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
        self.critic_optimizer.step()

        with torch.no_grad():
            approx_kl = (old_log_probs - new_log_probs).mean().item()
            clip_frac = ((ratio - 1).abs() > self.clip_param).float().mean().item()

        return {
            'policy_loss': policy_loss.item(),
            'value_loss': value_loss.item(),
            'entropy': -entropy_loss.item(),
            'approx_kl': approx_kl,
            'clip_fraction': clip_frac,
        }

    def save(self, save_dir: str, episode: int):
        os.makedirs(save_dir, exist_ok=True)
        state = {
            'actor': self.actor.state_dict(),
            'critic': self.critic.state_dict(),
            'actor_optimizer': self.actor_optimizer.state_dict(),
            'critic_optimizer': self.critic_optimizer.state_dict(),
            'episode': episode,
        }
        torch.save(state, os.path.join(save_dir, f'model_ep{episode}.pt'))
        torch.save(state, os.path.join(save_dir, 'model_latest.pt'))

    def load(self, model_path: str):
        checkpoint = torch.load(model_path, map_location=self.device)
        self.actor.load_state_dict(checkpoint['actor'])
        self.critic.load_state_dict(checkpoint['critic'])
        if 'actor_optimizer' in checkpoint:
            self.actor_optimizer.load_state_dict(checkpoint['actor_optimizer'])
        if 'critic_optimizer' in checkpoint:
            self.critic_optimizer.load_state_dict(checkpoint['critic_optimizer'])
        ep = checkpoint.get('episode', 0)
        print(f"Loaded model from {model_path}, episode={ep}")
        return ep
