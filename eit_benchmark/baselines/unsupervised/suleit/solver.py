"""SULEIT training, voltage prediction and reconstruction."""
from copy import deepcopy

import numpy as np
import torch

from .data import measurements, training_data
from .model import SULEIT, loss_function
from .refine import Problem, solve


def train(problem):
    samples, A, scales, mask = training_data(problem)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(2025)
    model = SULEIT().to(device)
    train_x, valid_x = torch.as_tensor(samples, device=device).split((1536, 192))
    A = torch.as_tensor(A, device=device)
    mask = torch.as_tensor(mask, device=device)
    epochs = 25
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4, weight_decay=1e-5)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs - 1, eta_min=3e-5)
    best_score = np.inf
    for epoch in range(epochs):
        model.train()
        for indices in torch.randperm(len(train_x), device=device).split(32):
            x = train_x[indices]
            optimizer.zero_grad(set_to_none=True)
            pred = model(x) * mask
            loss = loss_function(pred, x, A, 0.01, "full")
            loss.backward()
            optimizer.step()
        if epoch + 1 < epochs:
            schedule.step()
        model.eval()
        with torch.inference_mode():
            estimate = torch.cat([model(x) * mask for x in valid_x.split(32)])
            score = loss_function(estimate, valid_x, A, 0.01, "full").item()
        if not np.isfinite(score):
            raise FloatingPointError("Non-finite SULEIT validation loss")
        if score < best_score:
            best_score = score
            best = deepcopy(model.state_dict())
        if (epoch + 1) % 5 == 0:
            print(f"SULEIT {epoch+1}/{epochs} validation loss {score:.6g}", flush=True)
    model.load_state_dict(best)
    return model, scales, mask


def reconstruct(frame):
    adjacent, difference = measurements(frame)
    problem = Problem(frame, adjacent)
    target = problem.select(difference)
    if np.any(target):
        model, scales, mask = train(problem)
        voltage = torch.as_tensor(target / scales, dtype=torch.float32, device=mask.device)
        with torch.inference_mode():
            delta = (model(voltage[None])[0] * mask).cpu().numpy()
        values = solve(problem, target, delta)[problem.mask]
    else:
        values = np.full(problem.mask.sum(), problem.bg)
    return dict(xy=problem.xy[problem.mask] * frame["R"], conductivity=values, sampling="pixel")
