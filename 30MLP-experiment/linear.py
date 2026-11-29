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

    def __init__(self, in_features, out_features, *, initialization, nonlinearity="linear"):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features))
        if initialization == "kaiming_uniform":
            nn.init.kaiming_uniform_(self.weight, nonlinearity=nonlinearity)
        elif initialization == "xavier_uniform":
            nn.init.xavier_uniform_(self.weight, gain=1.0)
        else:
            raise ValueError(f"Unknown initialization: {initialization}")

    def forward(self, x):
        return LinearFunc.apply(x, self.weight, self.bias)


class ResidualBlock(nn.Module):
    def __init__(self, width, scale, *, initialization, activate):
        super().__init__()
        self.fc1 = Linear(width, width, initialization=initialization, nonlinearity="relu")
        self.fc2 = Linear(width, width, initialization=initialization)
        self.scale = scale
        self.activate = activate

    def forward(self, x):
        residual = self.fc2(self.activate(self.fc1(x)))
        return x + self.scale * residual


class Net(nn.Module):
    def __init__(self, *, initialization, activation):
        super().__init__()
        self.width = 128
        self.residual_scale = 0.1
        self.activate = {"relu": F.relu, "gelu": F.gelu}[activation]

        # 激活函数对照组沿用基线的初始化增益。
        self.input_layer = Linear(
            28 * 28, self.width, initialization=initialization, nonlinearity="relu",
        )
        self.blocks = nn.Sequential(*(
            ResidualBlock(
                self.width, self.residual_scale,
                initialization=initialization, activate=self.activate,
            )
            for _ in range(15)
        ))
        self.output_layer = Linear(self.width, 10, initialization=initialization)

    def forward(self, x: torch.Tensor):
        x = self.activate(self.input_layer(x.flatten(start_dim=1)))
        x = self.blocks(x)
        return self.output_layer(x)
