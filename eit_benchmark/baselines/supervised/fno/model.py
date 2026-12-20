import torch
from torch import nn
from torch.nn import functional as F


class FourierLayer(nn.Module):
    """Mix low frequencies on both sides of the first Fourier axis."""

    def __init__(self, width=12, modes=5):
        super().__init__()
        self.local = nn.Conv2d(width, width, 1)
        self.modes = modes
        self.weights = nn.Parameter(torch.randn(2, width, width, modes, modes, 2) / width)

    def forward(self, x):
        spectrum = torch.fft.rfft2(x, norm="ortho")
        out = torch.zeros_like(spectrum)
        m = self.modes
        for i, band in enumerate((slice(0, m), slice(-m, None))):
            w = torch.view_as_complex(self.weights[i])
            out[:, :, band, :m] = torch.einsum("bihw,iohw->bohw", spectrum[:, :, band, :m], w)
        global_part = torch.fft.irfft2(out, s=x.shape[-2:], norm="ortho")
        return F.silu(self.local(x) + global_part)


def fourier_model():
    return nn.Sequential(
        nn.Conv2d(3, 12, 1),
        FourierLayer(),
        FourierLayer(),
        FourierLayer(),
        nn.Conv2d(12, 24, 1),
        nn.SiLU(),
        nn.Conv2d(24, 1, 1),
    )
