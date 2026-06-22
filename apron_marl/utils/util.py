"""通用工具函数"""

import torch
import torch.nn as nn
import numpy as np
from typing import Optional


def init(module: nn.Module, weight_init, bias_init, gain: float = 1.0):
    """初始化网络权重和偏置"""
    weight_init(module.weight.data, gain=gain)
    if module.bias is not None:
        bias_init(module.bias.data)
    return module


def get_init_method(use_orthogonal: bool):
    """获取初始化方法"""
    if use_orthogonal:
        init_method = nn.init.orthogonal_
    else:
        init_method = nn.init.xavier_uniform_
    return init_method


def check_array(x, device: torch.device):
    """将numpy数组转为torch tensor"""
    if isinstance(x, np.ndarray):
        x = torch.from_numpy(x).float().to(device)
    return x


def huber_loss(error: torch.Tensor, delta: float = 10.0) -> torch.Tensor:
    """Huber损失"""
    cond = (error.abs() <= delta).float()
    loss = cond * (error ** 2) * 0.5 + (1 - cond) * delta * (error.abs() - 0.5 * delta)
    return loss


def compute_gae(rewards, value_preds, masks, active_masks, gamma, gae_lambda):
    """
    计算GAE优势函数
    Args:
        rewards:     (T, N, max_agents, 1)
        value_preds: (T+1, N, max_agents, 1)
        masks:       (T, N, max_agents, 1) episode结束mask
        active_masks:(T, N, max_agents, 1) 智能体活跃mask
        gamma, gae_lambda: GAE参数
    Returns:
        returns:    (T, N, max_agents, 1)
        advantages: (T, N, max_agents, 1)
    """
    T = rewards.shape[0]
    advantages = np.zeros_like(rewards)
    last_gae = 0

    for t in reversed(range(T)):
        delta = (rewards[t]
                 + gamma * value_preds[t + 1] * masks[t]
                 - value_preds[t])
        last_gae = delta + gamma * gae_lambda * masks[t] * last_gae
        last_gae = last_gae * active_masks[t]  # 非活跃agent优势为0
        advantages[t] = last_gae

    returns = advantages + value_preds[:-1]
    return returns, advantages


def normalize(x: np.ndarray, active_mask: Optional[np.ndarray] = None) -> np.ndarray:
    """标准化(仅对活跃部分)"""
    if active_mask is not None:
        valid = x[active_mask.astype(bool).squeeze(-1)]
        if len(valid) > 1:
            mean, std = valid.mean(), valid.std() + 1e-8
            x = (x - mean) / std * active_mask
    else:
        if x.std() > 1e-8:
            x = (x - x.mean()) / (x.std() + 1e-8)
    return x
