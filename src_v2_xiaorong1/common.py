# common.py

import torch
import torch.nn as nn


class Swish(nn.Module):
    def __init__(self):
        super().__init__()
        self.beta = nn.Parameter(torch.tensor(1.0))

    def forward(self, x):
        return x * torch.sigmoid(self.beta * x)


NONLINEARITIES = {
    "tanh": nn.Tanh(),
    "relu": nn.ReLU(),
    "softplus": nn.Softplus(),
    "elu": nn.ELU(),
    "swish": Swish(),
    "silu": nn.SiLU(),
}


class MLP(nn.Module):
    """
    多层感知机：
    - 支持 LayerNorm / BatchNorm
    - 支持 act_last
    - 支持不同输入输出维度，但中间隐层统一 hidden_dim
    """

    def __init__(self, in_dim, out_dim, hidden_dim,
                 num_layer=2, norm='layer', act_fn='relu', act_last=False):
        super().__init__()

        layers = []

        for i in range(num_layer):
            if i == 0:
                dim_in = in_dim
                dim_out = hidden_dim if num_layer > 1 else out_dim
            elif i == num_layer - 1:
                dim_in = hidden_dim
                dim_out = out_dim
            else:
                dim_in = hidden_dim
                dim_out = hidden_dim

            layers.append(nn.Linear(dim_in, dim_out))

            is_last = (i == num_layer - 1)

            # 中间层 + 最后一层（如果 act_last=True） 才加 norm/act
            if (not is_last) or act_last:
                if norm == "layer":
                    layers.append(nn.LayerNorm(dim_out))
                elif norm == "batch":
                    layers.append(nn.BatchNorm1d(dim_out))

                layers.append(NONLINEARITIES[act_fn])

        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)
