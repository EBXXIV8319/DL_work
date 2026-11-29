from math import prod

import torch
import torch.nn as nn


class LayerNormFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, eps):
        centered = x - x.mean(dim=-1, keepdim=True)
        variance = centered.square().mean(dim=-1, keepdim=True)
        inverse_std = (variance + eps).rsqrt()
        normalized = centered * inverse_std

        ctx.save_for_backward(normalized, inverse_std, weight)
        return normalized * weight + bias

    @staticmethod
    def backward(ctx, grad_output):
        normalized, inverse_std, weight = ctx.saved_tensors
        grad_input = grad_weight = grad_bias = None

        if ctx.needs_input_grad[0]:
            grad_normalized = grad_output * weight
            grad_mean = grad_normalized.mean(dim=-1, keepdim=True)
            grad_projection = (grad_normalized * normalized).mean(dim=-1, keepdim=True)
            grad_input = inverse_std * (grad_normalized - grad_mean - normalized * grad_projection)

        batch = prod(grad_output.shape[:-1])
        if ctx.needs_input_grad[1]:
            grad_weight = (grad_output * normalized).reshape(batch, weight.numel()).sum(dim=0)
        if ctx.needs_input_grad[2]:
            grad_bias = grad_output.reshape(batch, weight.numel()).sum(dim=0)
        return grad_input, grad_weight, grad_bias, None


class LayerNorm(nn.Module):
    """沿最后一个维度归一化，并学习该维度的缩放与偏置。"""

    def __init__(self, width, eps=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.bias = nn.Parameter(torch.zeros(width))
        self.eps = eps

    def forward(self, x):
        return LayerNormFunction.apply(x, self.weight, self.bias, self.eps)


class ChannelLayerNorm(nn.Module):
    """在 CNN 的每个像素位置沿通道归一化。"""

    def __init__(self, channels):
        super().__init__()
        self.norm = LayerNorm(channels)

    def forward(self, x):
        return self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
