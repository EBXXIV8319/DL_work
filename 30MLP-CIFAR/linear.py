from math import prod

import torch
import torch.nn as nn
import torch.nn.functional as F


class LinearFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias):
        ctx.save_for_backward(x, weight)
        return x @ weight.T + bias

    @staticmethod
    def backward(ctx, grad_output):
        x, weight = ctx.saved_tensors
        grad_input = grad_weight = grad_bias = None

        if ctx.needs_input_grad[0]:
            grad_input = grad_output @ weight
        if ctx.needs_input_grad[1] or ctx.needs_input_grad[2]:
            batch = prod(x.shape[:-1])
            dy = grad_output.reshape(batch, weight.shape[0])
            if ctx.needs_input_grad[1]:
                grad_weight = dy.T @ x.reshape(batch, weight.shape[1])
            if ctx.needs_input_grad[2]:
                grad_bias = dy.sum(dim=0)
        return grad_input, grad_weight, grad_bias


class Linear(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features))
        nn.init.trunc_normal_(self.weight, std=0.02)

    def forward(self, x):
        return LinearFunction.apply(x, self.weight, self.bias)


class FeedForward(nn.Module):
    def __init__(self, width, hidden_width):
        super().__init__()
        self.fc1 = Linear(width, hidden_width)
        self.fc2 = Linear(hidden_width, width)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class PatchEmbedding(nn.Module):
    """将 32×32 的 RGB 图像划为 64 个 4×4 图块。"""

    def __init__(self, width):
        super().__init__()
        self.projection = Linear(3 * 4 * 4, width)

    def forward(self, x):
        batch = x.shape[0]
        x = x.reshape(batch, 3, 8, 4, 8, 4)
        patches = x.permute(0, 2, 4, 1, 3, 5).reshape(batch, 64, 48)
        return self.projection(patches)
