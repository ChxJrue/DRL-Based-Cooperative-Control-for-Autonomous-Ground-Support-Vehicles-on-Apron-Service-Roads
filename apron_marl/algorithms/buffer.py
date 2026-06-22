"""
多智能体共享经验缓冲区
支持动态智能体数量(通过active_mask实现padding)
"""

import numpy as np
import torch
from typing import Generator


class SharedReplayBuffer:
    """
    修复后的缓冲区
    关键改动:
    1. GAE计算时正确处理active_mask
    2. mini-batch生成时只采样活跃样本
    3. safety_cost直接存储
    """

    def __init__(self, args):
        self.buffer_size = args.buffer_size
        self.n_envs = args.n_rollout_threads
        self.max_agents = args.max_num_agents
        self.obs_dim = args.obs_dim
        self.share_obs_dim = args.share_obs_dim
        self.act_dim = args.act_dim
        self.gamma = args.gamma
        self.gae_lambda = args.gae_lambda

        T = self.buffer_size
        N = self.n_envs
        M = self.max_agents

        self.obs = np.zeros((T + 1, N, M, self.obs_dim), dtype=np.float32)
        self.share_obs = np.zeros((T + 1, N, M, self.share_obs_dim), dtype=np.float32)
        self.actions = np.zeros((T, N, M, self.act_dim), dtype=np.float32)
        self.action_log_probs = np.zeros((T, N, M, 1), dtype=np.float32)
        self.value_preds = np.zeros((T + 1, N, M, 1), dtype=np.float32)
        self.returns = np.zeros((T, N, M, 1), dtype=np.float32)
        self.advantages = np.zeros((T, N, M, 1), dtype=np.float32)
        self.rewards = np.zeros((T, N, M, 1), dtype=np.float32)
        self.masks = np.ones((T + 1, N, M, 1), dtype=np.float32)
        self.active_masks = np.zeros((T + 1, N, M, 1), dtype=np.float32)
        self.safety_costs = np.zeros((T, N, M, 1), dtype=np.float32)

        self.step = 0

    def insert(self, obs, share_obs, actions, action_log_probs,
               value_preds, rewards, masks, active_masks,
               safety_costs=None):
        t = self.step
        self.obs[t + 1] = obs
        self.share_obs[t + 1] = share_obs
        self.actions[t] = actions
        self.action_log_probs[t] = action_log_probs
        self.value_preds[t] = value_preds
        self.rewards[t] = rewards
        self.masks[t + 1] = masks
        self.active_masks[t + 1] = active_masks
        if safety_costs is not None:
            self.safety_costs[t] = safety_costs
        self.step = (self.step + 1) % self.buffer_size

    def after_update(self):
        self.obs[0] = self.obs[-1].copy()
        self.share_obs[0] = self.share_obs[-1].copy()
        self.masks[0] = self.masks[-1].copy()
        self.active_masks[0] = self.active_masks[-1].copy()
        self.step = 0

    def compute_returns_and_advantages(self, next_value):
        self.value_preds[-1] = next_value

        # 对奖励做running normalization
        active_rewards = self.rewards[self.active_masks[:-1] > 0.5]
        if len(active_rewards) > 1:
            r_mean = active_rewards.mean()
            r_std = active_rewards.std() + 1e-8
            normalized_rewards = (self.rewards - r_mean) / r_std
        else:
            normalized_rewards = self.rewards

        T = self.buffer_size
        gae = np.zeros_like(self.rewards[0])

        for t in reversed(range(T)):
            curr_active = self.active_masks[t] if t > 0 else self.active_masks[0]

            delta = (normalized_rewards[t]  # 用归一化奖励
                     + self.gamma * self.value_preds[t + 1] * self.masks[t + 1]
                     - self.value_preds[t])
            gae = delta + self.gamma * self.gae_lambda * self.masks[t + 1] * gae
            gae = gae * curr_active
            self.advantages[t] = gae
            self.returns[t] = gae + self.value_preds[t]

        # 标准化advantages
        active_flat = self.active_masks[:-1].reshape(-1)
        adv_flat = self.advantages.reshape(-1)
        active_indices = np.where(active_flat > 0.5)[0]
        if len(active_indices) > 1:
            active_advs = adv_flat[active_indices]
            mean = active_advs.mean()
            std = active_advs.std() + 1e-8
            self.advantages = (self.advantages - mean) / std * self.active_masks[:-1]

    def feed_forward_generator(self, num_mini_batch: int) -> Generator:
        """
        修复: 只从活跃样本中采样
        """
        T, N, M = self.buffer_size, self.n_envs, self.max_agents

        # 展平
        obs_flat = self.obs[:-1].reshape(-1, self.obs_dim)
        share_obs_flat = self.share_obs[:-1].reshape(-1, self.share_obs_dim)
        actions_flat = self.actions.reshape(-1, self.act_dim)
        log_probs_flat = self.action_log_probs.reshape(-1, 1)
        values_flat = self.value_preds[:-1].reshape(-1, 1)
        returns_flat = self.returns.reshape(-1, 1)
        advantages_flat = self.advantages.reshape(-1, 1)
        active_flat = self.active_masks[:-1].reshape(-1, 1)
        safety_flat = self.safety_costs.reshape(-1, 1)

        # 只取活跃样本的索引
        active_indices = np.where(active_flat.squeeze() > 0.5)[0]

        if len(active_indices) < num_mini_batch:
            # 太少活跃样本，使用全部
            active_indices = np.arange(len(obs_flat))

        # 打乱活跃索引
        np.random.shuffle(active_indices)

        # 计算mini-batch大小
        total_active = len(active_indices)
        mini_batch_size = max(total_active // num_mini_batch, 64)

        for start in range(0, total_active, mini_batch_size):
            end = min(start + mini_batch_size, total_active)
            batch_idx = active_indices[start:end]

            if len(batch_idx) == 0:
                continue

            batch = {
                'obs': obs_flat[batch_idx],
                'share_obs': share_obs_flat[batch_idx],
                'actions': actions_flat[batch_idx],
                'old_action_log_probs': log_probs_flat[batch_idx],
                'old_value_preds': values_flat[batch_idx],
                'returns': returns_flat[batch_idx],
                'advantages': advantages_flat[batch_idx],
                'active_masks': active_flat[batch_idx],
                'safety_costs': safety_flat[batch_idx],
            }
            yield batch

    def init_first_step(self, obs, share_obs, active_masks):
        self.obs[0] = obs
        self.share_obs[0] = share_obs
        self.active_masks[0] = active_masks
        self.step = 0
