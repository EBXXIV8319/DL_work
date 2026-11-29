import torch

from linear import LinearFunction
from normalization import LayerNormFunction


if __name__ == "__main__":
    x = torch.randn(2, 3, 4, dtype=torch.double, requires_grad=True)
    weight = torch.randn(5, 4, dtype=torch.double, requires_grad=True)
    bias = torch.randn(5, dtype=torch.double, requires_grad=True)
    print("Linear gradient check:", torch.autograd.gradcheck(LinearFunction.apply, (x, weight, bias)))

    scale = torch.randn(4, dtype=torch.double, requires_grad=True)
    offset = torch.randn(4, dtype=torch.double, requires_grad=True)
    print(
        "LayerNorm gradient check:",
        torch.autograd.gradcheck(LayerNormFunction.apply, (x, scale, offset, 1e-5)),
    )
