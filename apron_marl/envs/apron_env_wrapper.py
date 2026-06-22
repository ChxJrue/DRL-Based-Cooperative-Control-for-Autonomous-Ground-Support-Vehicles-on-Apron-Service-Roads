"""
ApronEnvWrapper: 适配on-policy框架的环境包装器
处理多线程环境的并行采样，维度对齐与padding
"""

import numpy as np
from typing import Tuple
from envs.apron_env import ApronIntersectionEnv


class ApronEnvWrapper:
    """
    包装ApronIntersectionEnv以支持:
    1. 多线程并行 (n_rollout_threads个环境实例)
    2. 统一数组维度 (padding到max_num_agents)
    3. 标准化接口
    """

    def __init__(self, args, n_envs: int = 1):
        self.args = args
        self.n_envs = n_envs
        self.max_num_agents = args.max_num_agents

        # 创建环境实例
        self.envs = [ApronIntersectionEnv(args) for _ in range(n_envs)]

        # 维度
        self.obs_dim = args.obs_dim
        self.share_obs_dim = args.share_obs_dim
        self.act_dim = args.act_dim

    def reset(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        重置所有环境
        Returns:
            obs:         (n_envs, max_agents, obs_dim)
            share_obs:   (n_envs, max_agents, share_obs_dim)
            active_mask: (n_envs, max_agents, 1)
        """
        obs_all = np.zeros((self.n_envs, self.max_num_agents, self.obs_dim),
                           dtype=np.float32)
        share_obs_all = np.zeros((self.n_envs, self.max_num_agents,
                                  self.share_obs_dim), dtype=np.float32)
        active_mask_all = np.zeros((self.n_envs, self.max_num_agents, 1),
                                   dtype=np.float32)

        for e in range(self.n_envs):
            obs, share_obs, active_mask = self.envs[e].reset()
            obs_all[e] = obs
            share_obs_all[e] = share_obs
            active_mask_all[e] = active_mask

        return obs_all, share_obs_all, active_mask_all

    def step(self, actions: np.ndarray):
        obs_all = np.zeros((self.n_envs, self.max_num_agents, self.obs_dim), dtype=np.float32)
        share_obs_all = np.zeros((self.n_envs, self.max_num_agents, self.share_obs_dim), dtype=np.float32)
        rewards_all = np.zeros((self.n_envs, self.max_num_agents, 1), dtype=np.float32)
        dones_all = np.zeros((self.n_envs, self.max_num_agents, 1), dtype=np.float32)
        active_mask_all = np.zeros((self.n_envs, self.max_num_agents, 1), dtype=np.float32)
        infos_all = []

        for e in range(self.n_envs):
            obs, share_obs, rewards, dones, active_mask, infos = \
                self.envs[e].step(actions[e])

            if infos.get('episode_done', False):
                # episode结束, 重置环境
                end_info = infos.copy()  # 保存结束时的info
                obs, share_obs, active_mask = self.envs[e].reset()
                dones[:] = 1.0
                # 保留safety_costs在info中
                infos = end_info

            obs_all[e] = obs
            share_obs_all[e] = share_obs
            rewards_all[e] = rewards
            dones_all[e] = dones
            active_mask_all[e] = active_mask

            # 确保info中有safety_costs
            if 'safety_costs' not in infos:
                infos['safety_costs'] = np.zeros((self.max_num_agents, 1), dtype=np.float32)
            infos_all.append(infos)

        return obs_all, share_obs_all, rewards_all, dones_all, active_mask_all, infos_all

    def seed(self, seed: int):
        for i, env in enumerate(self.envs):
            env.seed(seed + i * 1000)

    def close(self):
        pass

    def get_vehicle_states(self, env_idx: int = 0) -> list:
        """获取指定环境实例的车辆状态"""
        return self.envs[env_idx].get_vehicle_states()
