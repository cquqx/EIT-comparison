"""NASDIP architecture search with a NOSER spectrum and voltage-only fitting."""
import numpy as np
import torch
from matplotlib.tri import Triangulation
from torch import nn
from torch.nn import functional as F

from eit_benchmark.baselines.regularization import noser
from eit_benchmark.common.nodal import NodalProblem

IMAGE_SIZE = 128
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
FREQ_LOW = 0.035
FREQ_HIGH = 0.30
CHANNELS = (8, 16, 32, 64, 128)
UPSAMPLE_MODES = ("bilinear", "bicubic", "nearest", "pixelshuffle")
FEATURE_OPS = ("conv", "depthwise", "separable", "identity")
KERNELS = (1, 3, 5, 7)
DILATIONS = (1, 2)
ACTIVATIONS = ("relu", "leaky_relu", "selu", "identity")


def activation(name):
    return {
        "relu": nn.ReLU(inplace=True),
        "leaky_relu": nn.LeakyReLU(0.2, inplace=True),
        "selu": nn.SELU(inplace=True),
        "identity": nn.Identity(),
    }[name]


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, x):
        return self.layers(x)


class FeatureTransform(nn.Module):
    def __init__(self, in_channels, out_channels, spec):
        super().__init__()
        op, kernel, dilation, act = (
            spec["op"],
            spec["kernel"],
            spec["dilation"],
            spec["activation"],
        )
        padding = dilation * (kernel - 1) // 2
        if op == "conv":
            layers = [
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel,
                    padding=padding,
                    dilation=dilation,
                    bias=False,
                )
            ]
        elif op == "depthwise":
            layers = [
                nn.Conv2d(
                    in_channels,
                    in_channels,
                    kernel,
                    padding=padding,
                    dilation=dilation,
                    groups=in_channels,
                    bias=False,
                ),
                nn.Conv2d(in_channels, out_channels, 1, bias=False),
            ]
        elif op == "separable":
            layers = [
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    (1, kernel),
                    padding=(0, padding),
                    dilation=(1, dilation),
                    bias=False,
                ),
                nn.Conv2d(
                    out_channels,
                    out_channels,
                    (kernel, 1),
                    padding=(padding, 0),
                    dilation=(dilation, 1),
                    bias=False,
                ),
            ]
        elif op == "identity":
            layers = [
                nn.Identity()
                if in_channels == out_channels
                else nn.Conv2d(in_channels, out_channels, 1, bias=False)
            ]
        else:
            raise ValueError(op)
        if op != "identity":
            layers.append(nn.BatchNorm2d(out_channels))
        layers.append(activation(act))
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)


class UpsampleCell(nn.Module):
    def __init__(self, in_channels, out_channels, spec):
        super().__init__()
        self.mode = spec["upsample"]
        self.to_shuffle = (
            nn.Conv2d(in_channels, 4 * in_channels, 1) if self.mode == "pixelshuffle" else None
        )
        self.transform = FeatureTransform(in_channels, out_channels, spec)

    def forward(self, x, size):
        if self.mode == "pixelshuffle":
            x = F.pixel_shuffle(self.to_shuffle(x), 2)
            if x.shape[-2:] != size:
                x = F.interpolate(x, size=size, mode="nearest")
        else:
            kwargs = {"align_corners": False} if self.mode in ("bilinear", "bicubic") else {}
            x = F.interpolate(x, size=size, mode=self.mode, **kwargs)
        return self.transform(x)


class NASDIP(nn.Module):
    def __init__(self, architecture):
        super().__init__()
        self.encoder = nn.ModuleList()
        in_channels = 1
        for width in CHANNELS:
            self.encoder.append(ConvBlock(in_channels, width, stride=2))
            in_channels = width
        self.decoder = nn.ModuleList()
        decoder_in = CHANNELS[-1]
        encoder_for_decoder = (4, 3, 2, 1, 0)
        decoder_widths = (128, 64, 32, 16, 8)
        for stage, (enc_index, out_channels) in enumerate(zip(encoder_for_decoder, decoder_widths)):
            linked = [i for i in range(5) if architecture["skip"][i][stage]]
            self.decoder.append(
                UpsampleCell(
                    decoder_in + sum(CHANNELS[i] for i in linked),
                    out_channels,
                    architecture["cells"][stage],
                )
            )
            decoder_in = out_channels
        self.skip_map = architecture["skip"]
        self.output = nn.Conv2d(CHANNELS[0], 1, 3, padding=1)

    def forward(self, z):
        features = []
        x = z
        for layer in self.encoder:
            x = layer(x)
            features.append(x)
        target_sizes = (
            features[3].shape[-2:],
            features[2].shape[-2:],
            features[1].shape[-2:],
            features[0].shape[-2:],
            z.shape[-2:],
        )
        for stage, cell in enumerate(self.decoder):
            size = target_sizes[stage]
            incoming = [F.interpolate(x, size=size, mode="bilinear", align_corners=False)]
            for i, feature in enumerate(features):
                if self.skip_map[i][stage]:
                    incoming.append(
                        F.interpolate(feature, size=size, mode="bilinear", align_corners=False)
                    )
            x = cell(torch.cat(incoming, dim=1), size)
        return self.output(x)


def sample_architecture(seed):
    rng = np.random.default_rng(seed)
    cells = []
    for _ in range(5):
        cells.append(
            {
                "upsample": str(rng.choice(UPSAMPLE_MODES)),
                "op": str(rng.choice(FEATURE_OPS)),
                "kernel": int(rng.choice(KERNELS)),
                "dilation": int(rng.choice(DILATIONS)),
                "activation": str(rng.choice(ACTIVATIONS)),
            }
        )
    skip = rng.random((5, 5)) < 0.3
    for stage in range(5):
        if not skip[:, stage].any():
            skip[int(rng.integers(0, 5)), stage] = True
    return {"cells": cells, "skip": skip.astype(int).tolist()}


def make_model_input(architecture, seed):
    torch.manual_seed(seed)
    model = NASDIP(architecture).to(device=DEVICE, dtype=torch.float32)
    generator = torch.Generator(device="cpu").manual_seed(seed + 1)
    z = (0.1 * torch.rand((1, 1, IMAGE_SIZE, IMAGE_SIZE), generator=generator)).to(
        device=DEVICE, dtype=torch.float32
    )
    return model, z


def psd_db_strip_mse(candidate, reference, background):
    yy, xx = np.meshgrid(
        np.fft.fftshift(np.fft.fftfreq(IMAGE_SIZE)),
        np.fft.fftshift(np.fft.fftfreq(IMAGE_SIZE)),
        indexing="ij",
    )
    radius = np.sqrt(xx * xx + yy * yy)
    band = (radius >= FREQ_LOW) & (radius <= FREQ_HIGH)
    circle = np.linspace(-1.0, 1.0, IMAGE_SIZE)
    gx, gy = np.meshgrid(circle, circle)
    inside = gx * gx + gy * gy <= 1.0

    def db_psd(image):
        image = np.asarray(image, dtype=np.float64)
        image = np.where(inside, image, background)
        spectrum = np.fft.fftshift(np.fft.fft2(image))
        psd = np.abs(spectrum) ** 2 / float(IMAGE_SIZE**4)
        return 10.0 * np.log10(psd + 1e-14)

    a, b = db_psd(candidate), db_psd(reference)
    return float(np.mean((a[band] - b[band]) ** 2))


def reference_image(frame, reference):
    """Evaluate the piecewise constant NOSER reconstruction on the search grid."""
    axis = np.linspace(-1.0, 1.0, IMAGE_SIZE)
    x, y = np.meshgrid(axis, axis)
    mesh = Triangulation(*frame["unit"].T, frame["tri"])
    element = mesh.get_trifinder()(x, y)
    values = reference["conductivity"]
    return np.where(element >= 0, values[element], frame["bg"])


def search(reference, bg):
    candidates = []
    for index in range(64):
        seed = 20240923 + 100000 + index
        architecture = sample_architecture(seed + 17)
        model, z = make_model_input(architecture, seed)
        model.eval()
        with torch.no_grad():
            image = (2.0 * bg * model(z).sigmoid()).squeeze().cpu().numpy()
        score = psd_db_strip_mse(image, reference, bg)
        candidates.append((score, seed, architecture))
    return sorted(candidates, key=lambda item: item[0])[:10]


def fit(problem, seed, architecture):
    model, z = make_model_input(architecture, seed)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    grid = problem.coords.float().reshape(1, -1, 1, 2)

    def predict():
        image = 2.0 * problem.frame["bg"] * model(z).sigmoid()
        return (
            F.grid_sample(image, grid, mode="bilinear", padding_mode="border", align_corners=True)
            .reshape(-1)
            .double()
        )

    for step in range(4000):
        opt.zero_grad(set_to_none=True)
        sigma = predict()
        loss = problem.residual(sigma).square().sum() + 0.001 * problem.tv(sigma)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite NASDIP objective")
        loss.backward()
        opt.step()
    with torch.no_grad():
        return predict()


def reconstruct_from_noser(frame, reference):
    problem = NodalProblem(frame, DEVICE)
    matches = search(reference_image(frame, reference), frame["bg"])
    estimates = []
    for i, (_, seed, architecture) in enumerate(matches, 1):
        print(f"NASDIP {i}/{len(matches)}", flush=True)
        estimates.append(fit(problem, seed, architecture))
    return problem.result(torch.stack(estimates).mean(0))


def reconstruct(frame):
    return reconstruct_from_noser(frame, noser.reconstruct(frame))
