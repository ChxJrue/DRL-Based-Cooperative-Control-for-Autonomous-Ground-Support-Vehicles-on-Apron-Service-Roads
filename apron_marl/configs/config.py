"""全局配置：超参数、环境参数、网络参数"""

import argparse
import torch
import os


def get_config():
    parser = argparse.ArgumentParser(description="SA-MAPPO for Apron Intersection")

    # === 环境参数 ===
    parser.add_argument("--scenario_name", type=str, default="apron_intersection")
    parser.add_argument("--max_num_agents", type=int, default=15,
                        help="最大智能体数量")
    parser.add_argument("--road_width_main", type=float, default=16.0,
                        help="主干道宽度")
    parser.add_argument("--road_width_branch", type=float, default=10.0,
                        help="支路宽度")
    parser.add_argument("--road_length", type=float, default=80.0,
                        help="路段长度")
    parser.add_argument("--bottom_length", type=float, default=20.0,
                        help="下方主路长度")
    parser.add_argument("--vehicle_length", type=float, default=5.0)
    parser.add_argument("--vehicle_width", type=float, default=2.0)
    parser.add_argument("--max_speed", type=float, default=8.0,
                        help="最大速度 m/s")
    parser.add_argument("--dt", type=float, default=0.2, help="仿真步长")
    parser.add_argument("--episode_length", type=int, default=500,
                        help="单episode最大步数")
    parser.add_argument("--spawn_interval", type=int, default=25,
                        help="新车生成间隔步数")
    parser.add_argument("--min_agents", type=int, default=2)
    parser.add_argument("--max_spawn_agents", type=int, default=3,
                        help="初始生成数量上限")
    parser.add_argument("--collision_dist", type=float, default=3.5)
    parser.add_argument("--goal_dist", type=float, default=5.0,
                        help="到达目标阈值")
    parser.add_argument("--num_agents_per_episode", type=int, default=3)
    parser.add_argument("--safety_margin", type=float, default=8.0,
                        help="安全约束距离")

    # === 路径规划参数 ===
    parser.add_argument("--path_resolution", type=float, default=1.0,
                        help="路径点间距")
    parser.add_argument("--num_path_points", type=int, default=60,
                        help="路径点数量(固定长度)")

    # === 观测/动作维度 ===
    parser.add_argument("--obs_dim", type=int, default=None, help="自动计算")
    parser.add_argument("--share_obs_dim", type=int, default=None)
    parser.add_argument("--act_dim", type=int, default=2,
                        help="[纵向加速度, 横向偏移]")

    # === 算法参数 ===
    parser.add_argument("--algorithm_name", type=str, default="sa_mappo")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--critic_lr", type=float, default=5e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae_lambda", type=float, default=0.95)
    parser.add_argument("--clip_param", type=float, default=0.2)
    parser.add_argument("--entropy_coef", type=float, default=0.005)
    parser.add_argument("--value_loss_coef", type=float, default=0.5)
    parser.add_argument("--max_grad_norm", type=float, default=0.5)
    parser.add_argument("--ppo_epoch", type=int, default=5)
    parser.add_argument("--num_mini_batch", type=int, default=2)
    parser.add_argument("--huber_delta", type=float, default=10.0)
    parser.add_argument("--use_huber_loss", action="store_true", default=True)
    parser.add_argument("--use_clipped_value_loss", action="store_true", default=True)
    parser.add_argument("--path_attention_heads", type=int, default=4)
    parser.add_argument("--use_path_attention", action="store_true", default=False)
    parser.add_argument("--use_safety_layer", action="store_true", default=False)

    # === 网络参数 ===
    parser.add_argument("--hidden_size", type=int, default=128)
    parser.add_argument("--num_layers", type=int, default=2)
    parser.add_argument("--use_feature_normalization", action="store_true", default=True)
    parser.add_argument("--use_orthogonal", action="store_true", default=True)
    parser.add_argument("--gain", type=float, default=0.01)
    parser.add_argument("--std_init", type=float, default=0.3)

    # === 训练参数 ===
    parser.add_argument("--num_env_steps", type=int, default=8_000_000)
    parser.add_argument("--n_rollout_threads", type=int, default=4,
                        help="并行环境数")
    parser.add_argument("--buffer_size", type=int, default=500,
                        help="等于episode_length")
    parser.add_argument("--log_interval", type=int, default=5)
    parser.add_argument("--save_interval", type=int, default=50)
    parser.add_argument("--eval_interval", type=int, default=25)
    parser.add_argument("--eval_episodes", type=int, default=10)
    parser.add_argument("--use_eval", action="store_true", default=True)

    # === 路径 ===
    parser.add_argument("--model_dir", type=str, default="./results/models")
    parser.add_argument("--log_dir", type=str, default="./results/logs")
    parser.add_argument("--save_dir", type=str, default="./results/saved")
    parser.add_argument("--run_dir", type=str, default=None)
    parser.add_argument("--experiment_name", type=str, default="sa_mappo_apron")

    # === 设备 ===
    parser.add_argument("--cuda", action="store_true", default=True)
    parser.add_argument("--cuda_deterministic", action="store_true", default=False)
    parser.add_argument("--seed", type=int, default=1)

    # === 模式 ===
    parser.add_argument("--mode", type=str, default="train",
                        choices=["train", "eval", "ablation", "compare", "visualize"])
    parser.add_argument("--load_model", type=str, default=None,
                        help="加载模型路径")

    args = parser.parse_args()
    args.buffer_size = args.episode_length
    args.device = torch.device(
        "cuda:0" if args.cuda and torch.cuda.is_available() else "cpu"
    )
    os.makedirs(args.model_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)
    os.makedirs(args.save_dir, exist_ok=True)

    return args
