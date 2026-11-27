import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class LinearFunc(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,weight,bias):
        ctx.save_for_backward(x,weight) #保存反向传播需要的张量
        return F.linear(x,weight,bias)

    @staticmethod
    def backward(ctx,grad_output):
        x,weight = ctx.saved_tensors    #取出之前保存的张量

        grad_input = grad_weight = grad_bias = None  #清空梯度

        if ctx.needs_input_grad[0]:     #与 forward() 中除 ctx 之外的输入参数一一对应
            # L/X = L/Y @ W
            grad_input = grad_output @ weight

        if ctx.needs_input_grad[1]:
            # L/W = (L/W).T.T = (X.T @ L/Y).T = (L/Y).T @ X
            grad_weight = grad_output.T @ x

        if ctx.needs_input_grad[2]:
            # B按batch_size广播后偏置Y,梯度要对batch维求和
            # L/B = (L/Y).sum(dim=0)
            grad_bias = grad_output.sum(dim=0)

        return grad_input,grad_weight,grad_bias

class Linear(nn.Module):
    def __init__(self,in_features,out_features):
        super().__init__()

        self.in_features = in_features
        self.out_features = out_features

        #Y = X@W.T + b
        self.weight = nn.Parameter(
            torch.empty((out_features,in_features))
        )
        self.bias = nn.Parameter(
            torch.empty(out_features)
        )

        # init parameters
        bound = 1 / math.sqrt(in_features)
        nn.init.uniform_(self.weight,-bound,bound)
        nn.init.uniform_(self.bias,-bound,bound)

    def forward(self,x):
        return LinearFunc.apply(x,self.weight,self.bias)

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = Linear(28*28,128)
        self.fc2 = Linear(128,128)
        self.fc3 = Linear(128,128)
        self.fc4 = Linear(128,128)
        self.fc5 = Linear(128,128)
        self.fc6 = Linear(128,128)
        self.fc7 = Linear(128,128)
        self.fc8 = Linear(128,10)
    def forward(self,x:torch.tensor):
        #[B,1,28,28]
        x = x.flatten(start_dim=1) #压平,[B,28*28]
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        x = F.relu(self.fc4(x))
        x = F.relu(self.fc5(x))
        x = F.relu(self.fc6(x))
        x = F.relu(self.fc7(x))
        x = self.fc8(x) #[B,10]
        return x