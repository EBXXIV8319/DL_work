import torch
from linear import LinearFunc

if __name__ == "__main__":

    x = torch.randn(5, 4, dtype=torch.double, requires_grad=True)
    weight = torch.randn(3, 4, dtype=torch.double, requires_grad=True)
    bias = torch.randn(3, dtype=torch.double, requires_grad=True)

    result = torch.autograd.gradcheck(
        LinearFunc.apply,(x, weight, bias)
    )

    print("Gradient check:", result)