"""Fig. 1 fully convolutional network and measurement-domain objective."""
import torch
from torch import nn
from torch.nn import functional as F


def project_voltage(x):
    return F.pad(x.reshape(-1, 1, 16, 13), (1, 2))


def conv_pair(a, b):
    return nn.Sequential(
        nn.Conv2d(a, b, 3, padding=1),
        nn.BatchNorm2d(b),
        nn.ReLU(),
        nn.Conv2d(b, b, 3, padding=1),
        nn.BatchNorm2d(b),
        nn.ReLU(),
    )


class SULEIT(nn.Module):
    def __init__(self, widths=(64, 128, 256, 512, 32)):
        super().__init__()
        a, b, c, d, o = widths
        self.encoder = nn.ModuleList(
            [conv_pair(1, a), conv_pair(a, b), conv_pair(b, c), conv_pair(c, d)]
        )
        self.decoder = nn.ModuleList(
            [conv_pair(d + c, c), conv_pair(c + b, b), conv_pair(b + a, a), conv_pair(a, o)]
        )
        self.shortcut = nn.Conv2d(1, a, 3, padding=1)
        self.residual = conv_pair(a, o)
        self.output = nn.Conv2d(o, 1, 1)
        for layer in self.modules():
            if isinstance(layer, nn.Conv2d):
                nn.init.normal_(layer.weight, 0, 0.01)
                nn.init.normal_(layer.bias, 0, 0.01)

    @staticmethod
    def upsample(x):
        return F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)

    def forward(self, voltage):
        v = project_voltage(voltage)
        skip = []
        x = v
        for k, layer in enumerate(self.encoder):
            x = layer(F.max_pool2d(x, 2) if k else x)
            skip.append(x)
        for layer, high in zip(self.decoder, reversed(skip[:-1])):
            x = layer(torch.cat((self.upsample(x), high), dim=1))
        x = self.decoder[-1](self.upsample(x))
        y = self.output(x + self.residual(self.upsample(self.shortcut(v))))
        return y[:, 0]


def loss_function(pred, voltage, matrix, alpha, objective):
    output = pred.flatten(1) @ matrix.T
    difference = output - voltage
    if objective == "mse":
        return difference.square().mean()
    return difference.abs().mean() + (alpha * output.abs().mean() if objective == "full" else 0)
