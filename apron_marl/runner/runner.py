"""
Runner: 训练主循环
负责环境交互、数据收集、训练、日志记录、模型保存、评估
"""

import os
import time
import numpy as np
import torch
from typing import Dict, Optional
from torch.utils.tensorboard import SummaryWriter

from envs.apron_env_wrapper import ApronEnvWrapper
from algorithms.mappo_algorithm import SAMAPPO
from algorithms.buffer import SharedReplayBuffer


class Runner:
    """训练Runner"""

    def __init__(self, args):
        self.args = args
        self.device = args.device

        # 设置随机种子
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        if args.cuda:
            torch.cuda.manual_seed_all(args.seed)

        # 创建环境
        self.envs = ApronEnvWrapper(args, n_envs=args.n_rollout_threads)
        self.envs.seed(args.seed)

        # 评估环境
        if args.use_eval:
            self.eval_envs = ApronEnvWrapper(args, n_envs=1)
            self.eval_envs.seed(args.seed + 10000)
        else:
            self.eval_envs = None

        # 创建算法
        self.algorithm = SAMAPPO(args)

        # 加载已有模型
        if args.load_model is not None:
            self.start_episode = self.algorithm.load(args.load_model)
        else:
            self.start_episode = 0

        # 创建Buffer
        self.buffer = SharedReplayBuffer(args)

        # 日志
        self.run_dir = os.path.join(
            args.log_dir, args.experiment_name,
            f"seed{args.seed}_{time.strftime('%Y%m%d_%H%M%S')}"
        )
        os.makedirs(self.run_dir, exist_ok=True)
        self.writer = SummaryWriter(self.run_dir)

        # 统计
        self.total_episodes = 0
        self.total_steps = 0
        self.best_eval_reward = -float('inf')

        # 训练历史(用于绘图)
        self.train_history = {
            'episode': [], 'reward': [], 'collision_rate': [],
            'goal_rate': [], 'policy_loss': [],
            'value_loss': [], 'entropy': [], 'avg_travel_time': [],
        }

    def run(self):
        print("=" * 60)
        print(f"SA-MAPPO Training on Apron Intersection")
        print(f"Device: {self.device}")
        print(f"Max agents: {self.args.max_num_agents}")
        print(f"Obs dim: {self.args.obs_dim}")
        print(f"Share obs dim: {self.args.share_obs_dim}")
        print(f"Total env steps: {self.args.num_env_steps}")
        print("=" * 60)

        obs, share_obs, active_mask = self.envs.reset()
        self.buffer.init_first_step(obs, share_obs, active_mask)

        num_episodes = self.args.num_env_steps // (
            self.args.episode_length * self.args.n_rollout_threads)

        start_time = time.time()

        for episode in range(self.start_episode, num_episodes):
            episode_rewards = []
            episode_infos = []

            for step in range(self.args.episode_length):
                obs_batch = self.buffer.obs[step]
                share_obs_batch = self.buffer.share_obs[step]

                N, M = obs_batch.shape[:2]
                obs_flat = obs_batch.reshape(N * M, -1)
                share_flat = share_obs_batch.reshape(N * M, -1)

                actions_flat, log_probs_flat = self.algorithm.get_actions(obs_flat)
                values_flat = self.algorithm.get_values(share_flat)

                actions = actions_flat.reshape(N, M, self.args.act_dim)
                log_probs = log_probs_flat.reshape(N, M, 1)
                values = values_flat.reshape(N, M, 1)

                next_obs, next_share_obs, rewards, dones, next_active, infos = \
                    self.envs.step(actions)

                # 修复: 从env直接获取safety_cost
                safety_costs = np.zeros((N, M, 1), dtype=np.float32)
                for e in range(N):
                    if isinstance(infos[e], dict):
                        sc = infos[e].get('safety_costs', None)
                        if sc is not None:
                            safety_costs[e] = sc

                masks = 1.0 - dones

                self.buffer.insert(
                    next_obs, next_share_obs, actions, log_probs,
                    values, rewards, masks, next_active, safety_costs
                )

                episode_rewards.append(rewards)
                episode_infos.extend(infos if isinstance(infos, list) else [infos])
                self.total_steps += self.args.n_rollout_threads

            # PPO训练
            train_info = self.algorithm.train_step(self.buffer)
            self.buffer.after_update()

            # 统计
            self.total_episodes += 1
            mean_reward = np.array(episode_rewards).sum(axis=0).mean()

            last_infos = episode_infos[-self.args.n_rollout_threads:]
            collision_count = 0
            goal_count = 0
            total_spawned = 0
            travel_times = []

            for info in last_infos:
                if isinstance(info, dict):
                    ep = info.get('episode_info', {})
                    collision_count += ep.get('collisions', 0)
                    goal_count += ep.get('goals_reached', 0)
                    total_spawned += ep.get('total_spawned', 1)
                    travel_times.extend(ep.get('completed_travel_times', []))

            total_spawned = max(total_spawned, 1)
            collision_rate = collision_count / total_spawned
            non_collision = max(total_spawned - collision_count, 1)
            completion_rate = goal_count / non_collision
            avg_travel_time = np.mean(travel_times) if travel_times else 0.0

            # 日志
            if episode % self.args.log_interval == 0:
                elapsed = time.time() - start_time
                fps = self.total_steps / max(elapsed, 1)

                print(f"\n[Ep {episode}/{num_episodes}] "
                      f"Steps: {self.total_steps:>8d} | "
                      f"FPS: {fps:.0f} | "
                      f"R: {mean_reward:>7.2f} | "
                      f"Col: {collision_rate:.1%} | "
                      f"Done: {completion_rate:.1%} | "
                      f"Time: {avg_travel_time:.0f} | "
                      f"Spawned: {total_spawned} | "
                      f"PiL: {train_info['policy_loss']:.4f} | "
                      f"VL: {train_info['value_loss']:.4f} | "
                      f"Ent: {train_info['entropy']:.3f}")

            # TensorBoard
            self.writer.add_scalar('train/reward', mean_reward, episode)
            self.writer.add_scalar('train/collision_rate', collision_rate, episode)
            self.writer.add_scalar('train/goal_rate', completion_rate, episode)
            self.writer.add_scalar('train/policy_loss',
                                   train_info['policy_loss'], episode)
            self.writer.add_scalar('train/value_loss',
                                   train_info['value_loss'], episode)
            self.writer.add_scalar('train/entropy',
                                   train_info['entropy'], episode)
            self.writer.add_scalar('train/approx_kl',
                                   train_info['approx_kl'], episode)
            self.writer.add_scalar('train/clip_fraction',
                                   train_info['clip_fraction'], episode)
            if getattr(self.args, 'use_safety_layer', False) and 'safety_loss' in train_info:
                self.writer.add_scalar('train/safety_loss',
                                       train_info['safety_loss'], episode)
                self.writer.add_scalar('train/lagrangian',
                                       train_info['lagrangian'], episode)
                self.writer.add_scalar('train/avg_safety_cost',
                                       train_info['avg_safety_cost'], episode)

            # 记录
            self.train_history['episode'].append(episode)
            self.train_history['reward'].append(float(mean_reward))
            self.train_history['collision_rate'].append(float(collision_rate))
            self.train_history['goal_rate'].append(float(completion_rate))
            self.train_history['policy_loss'].append(float(train_info['policy_loss']))
            self.train_history['value_loss'].append(float(train_info['value_loss']))
            self.train_history['entropy'].append(float(train_info['entropy']))
            self.train_history['avg_travel_time'].append(float(avg_travel_time))

            # 保存
            if episode % self.args.save_interval == 0 and episode > 0:
                self.algorithm.save(self.args.model_dir, episode)
                self._save_train_history()
                print(f"  -> Model saved at episode {episode}")

            # 评估
            if self.args.use_eval and episode % self.args.eval_interval == 0 and episode > 0:
                eval_info = self.evaluate()
                self.writer.add_scalar('eval/reward',
                                       eval_info['reward'], episode)
                self.writer.add_scalar('eval/collision_rate',
                                       eval_info['collision_rate'], episode)
                self.writer.add_scalar('eval/goal_rate',
                                       eval_info['goal_rate'], episode)
                print(f"  [Eval] Reward: {eval_info['reward']:.2f} | "
                      f"Collision: {eval_info['collision_rate']:.1%} | "
                      f"Goal: {eval_info['goal_rate']:.1%}")

                if eval_info['reward'] > self.best_eval_reward:
                    self.best_eval_reward = eval_info['reward']
                    self.algorithm.save(
                        os.path.join(self.args.model_dir, 'best'), episode)
                    print(f"  -> New best model!")

        self.algorithm.save(self.args.model_dir, num_episodes)
        self._save_train_history()
        self.writer.close()
        print("\nTraining complete!")

    def evaluate(self, num_episodes: Optional[int] = None,
                 save_trajectories: bool = False) -> Dict:
        """评估当前策略"""
        if num_episodes is None:
            num_episodes = self.args.eval_episodes

        eval_env = self.eval_envs if self.eval_envs is not None else ApronEnvWrapper(self.args, n_envs=1)

        all_rewards = []
        all_collisions = []
        all_goals = []
        all_spawned = []
        all_trajectories = []

        for ep in range(num_episodes):
            obs, share_obs, active_mask = eval_env.reset()
            episode_reward = 0
            episode_trajectories = {i: [] for i in range(self.args.max_num_agents)}

            for step in range(self.args.episode_length):
                obs_flat = obs.reshape(-1, self.args.obs_dim)
                actions, _ = self.algorithm.get_actions(obs_flat, deterministic=True)
                actions = actions.reshape(1, self.args.max_num_agents, self.args.act_dim)

                obs, share_obs, rewards, dones, active_mask, infos = \
                    eval_env.step(actions)

                episode_reward += rewards.sum()

                # 记录轨迹
                if save_trajectories:
                    states = eval_env.get_vehicle_states(0)
                    for i, s in enumerate(states):
                        if s is not None and s['active']:
                            episode_trajectories[i].append({
                                'step': step,
                                'pos': s['pos'].copy(),
                                'heading': s['heading'],
                                'speed': s['speed'],
                            })

            # episode统计
            info = infos[0] if infos else {}
            ep_info = info.get('episode_info', {})
            all_rewards.append(episode_reward)
            all_collisions.append(ep_info.get('collisions', 0))
            all_goals.append(ep_info.get('goals_reached', 0))
            all_spawned.append(max(ep_info.get('total_agents', ep_info.get('total_spawned', 1)), 1))

            if save_trajectories:
                all_trajectories.append(episode_trajectories)

        total_agents = sum(all_spawned)
        total_col = sum(all_collisions)
        total_goals = sum(all_goals)
        non_col = max(total_agents - total_col, 1)

        result = {
            'reward': np.mean(all_rewards),
            'collision_rate': total_col / max(total_agents, 1),
            'goal_rate': total_goals / non_col,
            'reward_std': np.std(all_rewards),
        }

        if save_trajectories:
            result['trajectories'] = all_trajectories

        return result

    def _save_train_history(self):
        """保存训练历史"""
        import json
        path = os.path.join(self.run_dir, 'train_history.json')
        # Convert numpy types to python types
        history = {}
        for k, v in self.train_history.items():
            history[k] = [float(x) if isinstance(x, (np.floating, float))
                          else int(x) for x in v]
        with open(path, 'w') as f:
            json.dump(history, f)
