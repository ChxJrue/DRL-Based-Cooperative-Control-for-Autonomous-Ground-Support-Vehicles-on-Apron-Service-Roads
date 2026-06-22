"""
Actor策略网络
创新: 路径注意力机制(Path-Attention) + 安全约束层(Safety Layer)
输入各智能体观测, 输出连续动作分布
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal
from utils.util import init, get_init_method


class PathAttentionModule(nn.Module):
    """
    路径注意力模块 (创新点)
    对路径信息使用multi-head attention, 使agent关注路径中的关键点
    """

    def __init__(self, path_dim: int, hidden_dim: int, num_heads: int = 4):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads

        self.query = nn.Linear(hidden_dim, hidden_dim)
        self.key = nn.Linear(path_dim, hidden_dim)
        self.value = nn.Linear(path_dim, hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)

        self.layer_norm = nn.LayerNorm(hidden_dim)

    def forward(self, ego_feat: torch.Tensor,
                path_feat: torch.Tensor) -> torch.Tensor:
        """
        Args:
            ego_feat: (batch, hidden_dim) 自身特征(作为query)
            path_feat: (batch, K, path_dim) K个路径点特征
        Returns:
            attended: (batch, hidden_dim)
        """
        B = ego_feat.shape[0]

        Q = self.query(ego_feat).unsqueeze(1)  # (B, 1, H)
        K = self.key(path_feat)  # (B, K, H)
        V = self.value(path_feat)  # (B, K, H)

        # Reshape for multi-head
        Q = Q.view(B, 1, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(B, -1, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(B, -1, self.num_heads, self.head_dim).transpose(1, 2)

        # Attention
        scores = torch.matmul(Q, K.transpose(-2, -1)) / (self.head_dim ** 0.5)
        attn = F.softmax(scores, dim=-1)
        context = torch.matmul(attn, V)  # (B, heads, 1, head_dim)

        context = context.transpose(1, 2).contiguous().view(B, -1)
        output = self.out_proj(context)
        output = self.layer_norm(output + ego_feat)

        return output


class SafetyLayer(nn.Module):
    """
    安全约束层 (创新点)
    学习一个安全映射, 将可能不安全的动作投影到安全集合内
    """

    def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim + act_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, act_dim),
            nn.Tanh()
        )
        self.residual_gate = nn.Sequential(
            nn.Linear(obs_dim, 1),
            nn.Sigmoid()
        )

    def forward(self, obs: torch.Tensor, raw_action: torch.Tensor) -> torch.Tensor:
        """
        Args:
            obs: (batch, obs_dim)
            raw_action: (batch, act_dim)
        Returns:
            safe_action: (batch, act_dim)
        """
        correction = self.net(torch.cat([obs, raw_action], dim=-1))
        gate = self.residual_gate(obs)  # 安全门控, 越危险修正越大
        safe_action = raw_action + gate * correction
        safe_action = torch.clamp(safe_action, -1.0, 1.0)
        return safe_action


# algorithms/actor.py → 修改 __init__，去掉 path_attention（观测中已无路径点）

class Actor(nn.Module):
    def __init__(self, args, obs_dim, act_dim):
        super().__init__()
        self.hidden_size = args.hidden_size
        init_method = get_init_method(args.use_orthogonal)

        def init_(m):
            return init(m, init_method, lambda x: nn.init.constant_(x, 0))

        self.feature_norm = nn.LayerNorm(obs_dim)
        self.backbone = nn.Sequential(
            init_(nn.Linear(obs_dim, self.hidden_size)),
            nn.ReLU(),
            nn.LayerNorm(self.hidden_size),
            init_(nn.Linear(self.hidden_size, self.hidden_size)),
            nn.ReLU(),
            nn.LayerNorm(self.hidden_size),
        )
        self.mean_head = nn.Sequential(
            init_(nn.Linear(self.hidden_size, self.hidden_size // 2)),
            nn.ReLU(),
            init_(nn.Linear(self.hidden_size // 2, act_dim)),
            nn.Tanh()
        )

        self.log_std = nn.Parameter(torch.full((act_dim,), np.log(0.3)))
        self.LOG_STD_MIN = np.log(0.05)
        self.LOG_STD_MAX = np.log(0.5)

    def forward(self, obs, deterministic=False):
        x = self.feature_norm(obs)
        x = self.backbone(x)
        mean = self.mean_head(x)

        log_std = torch.clamp(self.log_std, self.LOG_STD_MIN, self.LOG_STD_MAX)
        std = torch.exp(log_std).expand_as(mean)
        dist = Normal(mean, std)

        actions = mean if deterministic else dist.rsample()
        actions = torch.clamp(actions, -1.0, 1.0)
        log_probs = dist.log_prob(actions).sum(-1, keepdim=True)
        return actions, log_probs

    def evaluate_actions(self, obs, actions):
        x = self.feature_norm(obs)
        x = self.backbone(x)
        mean = self.mean_head(x)

        log_std = torch.clamp(self.log_std, self.LOG_STD_MIN, self.LOG_STD_MAX)
        std = torch.exp(log_std).expand_as(mean)
        dist = Normal(mean, std)

        log_probs = dist.log_prob(actions).sum(-1, keepdim=True)
        entropy = dist.entropy().sum(-1, keepdim=True)
        return log_probs, entropy
