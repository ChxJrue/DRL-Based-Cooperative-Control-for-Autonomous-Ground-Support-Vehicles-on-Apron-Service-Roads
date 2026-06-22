"""
Critic价值网络
接收共享观测(包含全局状态), 输出每个agent的价值估计
"""

import torch
import torch.nn as nn
from typing import Tuple
from utils.util import init, get_init_method


class AgentAttentionBlock(nn.Module):
    """
    Agent间注意力模块
    让Critic感知所有agent的交互关系
    """

    def __init__(self, hidden_dim: int, num_heads: int = 4):
        super().__init__()
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            batch_first=True
        )
        self.layer_norm = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.ReLU(),
            nn.Linear(hidden_dim * 2, hidden_dim)
        )
        self.layer_norm2 = nn.LayerNorm(hidden_dim)

    def forward(self, x: torch.Tensor,
                mask: torch.Tensor = None) -> torch.Tensor:
        """
        Args:
            x: (batch, hidden_dim) 但需要reshape成 (B/M, M, hidden_dim)
            mask: key_padding_mask
        """
        attended, _ = self.attention(x, x, x, key_padding_mask=mask)
        x = self.layer_norm(x + attended)
        x = self.layer_norm2(x + self.ffn(x))
        return x


class Critic(nn.Module):
    """
    集中式Critic网络

    输入: 共享观测 (包含个体obs + 全局状态)
    输出: 价值估计 V(s)
    """

    def __init__(self, args, share_obs_dim: int):
        super().__init__()
        self.args = args
        self.share_obs_dim = share_obs_dim
        self.hidden_size = args.hidden_size

        init_method = get_init_method(args.use_orthogonal)

        def init_(m):
            return init(m, init_method, lambda x: nn.init.constant_(x, 0))

        # 特征标准化
        if args.use_feature_normalization:
            self.feature_norm = nn.LayerNorm(share_obs_dim)
        else:
            self.feature_norm = None

        # 主干网络
        layers = []
        input_dim = share_obs_dim
        for _ in range(args.num_layers):
            layers.extend([
                init_(nn.Linear(input_dim, self.hidden_size)),
                nn.ReLU(),
                nn.LayerNorm(self.hidden_size),
            ])
            input_dim = self.hidden_size

        self.backbone = nn.Sequential(*layers)

        # 价值头
        self.value_head = nn.Sequential(
            init_(nn.Linear(self.hidden_size, self.hidden_size // 2)),
            nn.ReLU(),
            init_(nn.Linear(self.hidden_size // 2, 1))
        )

        # 安全价值头 (创新: 估计安全代价的价值)
        if args.use_safety_layer:
            self.safety_value_head = nn.Sequential(
                init_(nn.Linear(self.hidden_size, self.hidden_size // 2)),
                nn.ReLU(),
                init_(nn.Linear(self.hidden_size // 2, 1))
            )
        else:
            self.safety_value_head = None

    def forward(self, share_obs: torch.Tensor) -> torch.Tensor:
        """
        Args:
            share_obs: (batch, share_obs_dim)
        Returns:
            values: (batch, 1)
        """
        if self.feature_norm is not None:
            share_obs = self.feature_norm(share_obs)

        features = self.backbone(share_obs)
        values = self.value_head(features)

        return values

    def get_safety_value(self, share_obs: torch.Tensor) -> torch.Tensor:
        """获取安全代价价值估计"""
        if self.safety_value_head is None:
            return torch.zeros(share_obs.shape[0], 1, device=share_obs.device)

        if self.feature_norm is not None:
            share_obs = self.feature_norm(share_obs)

        features = self.backbone(share_obs)
        safety_values = self.safety_value_head(features)
        return safety_values
