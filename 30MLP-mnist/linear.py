import torch
import torch.nn as nn
import torch.nn.functional as F


class LinearFunc(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias):
        ctx.save_for_backward(x, weight)
        return x @ weight.T + bias

    @staticmethod
    def backward(ctx, grad_output):
        x, weight = ctx.saved_tensors
        grad_input = grad_weight = grad_bias = None

        # Y = X W^T + b，X 和 Y 的首维都是 batch。
        if ctx.needs_input_grad[0]:
            grad_input = grad_output @ weight
        if ctx.needs_input_grad[1]:
            grad_weight = grad_output.T @ x
        if ctx.needs_input_grad[2]:
            grad_bias = grad_output.sum(dim=0)
        return grad_input, grad_weight, grad_bias


class Linear(nn.Module):
    """接收形状为 (batch_size, in_features) 的二维张量。"""

    def __init__(self, in_features, out_features, *, nonlinearity="linear"):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features))
        nn.init.kaiming_uniform_(self.weight, nonlinearity=nonlinearity)

    def forward(self, x):
        return LinearFunc.apply(x, self.weight, self.bias)


class ResidualBlock(nn.Module):
    def __init__(self, width, scale):
        super().__init__()
        self.fc1 = Linear(width, width, nonlinearity="relu")
        self.fc2 = Linear(width, width)
        self.scale = scale

    def forward(self, x):
        residual = self.fc2(F.relu(self.fc1(x)))
        return x + self.scale * residual


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.width = 128
        self.residual_scale = 0.1

        self.input_layer = Linear(28 * 28, self.width, nonlinearity="relu")
        self.blocks = nn.Sequential(*(
            ResidualBlock(self.width, self.residual_scale) for _ in range(15)
        ))
        self.output_layer = Linear(self.width, 10)

    def forward(self, x: torch.Tensor):
        x = F.relu(self.input_layer(x.flatten(start_dim=1)))
        x = self.blocks(x)
        return self.output_layer(x)
