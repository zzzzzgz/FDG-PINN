"""Adam-stage loss balancers for the FDG-PINN comparison."""
import torch
from torch import nn


class Balancer(nn.Module):
    def __init__(self, mode, size, shared_weight, *, device, dtype):
        super().__init__()
        self.mode = mode
        self.register_buffer("initial", torch.zeros(size, device=device, dtype=dtype))
        # Do not register the model parameter as a parameter of the balancer.
        self.shared = (shared_weight,)
        start = 1.0 if mode == "gradnorm" else 0.0
        self.weights_or_logits = nn.Parameter(torch.full_like(self.initial, start))
        self.opt = torch.optim.Adam(
            [self.weights_or_logits],
            lr=0.001 if mode == "gradnorm" else 0.025,
            weight_decay=0 if mode == "gradnorm" else 1e-5,
        )
        self.frozen = None

    def coefficients(self, losses):
        if self.frozen is not None:
            return self.frozen
        if self.mode == "gradnorm":
            return self.weights_or_logits.detach()
        ratio = self.weights_or_logits.detach().softmax(0) / (losses.detach() + 1e-8)
        return ratio / ratio.sum()

    def before_adam(self, losses):
        if self.mode != "gradnorm":
            return
        if not self.initial.any():
            self.initial.copy_(losses.detach().clamp_min(1e-12))
        norms = torch.stack([
            torch.autograd.grad(loss, self.shared, retain_graph=True)[0].detach().norm()
            for loss in losses
        ])
        g = self.weights_or_logits * norms
        rates = losses.detach() / self.initial
        target = g.detach().mean() * (rates / rates.mean().clamp_min(1e-12)) ** 1.5
        self.opt.zero_grad(set_to_none=True)
        (g - target).abs().sum().backward()
        self.opt.step()
        with torch.no_grad():
            self.weights_or_logits.clamp_(min=1e-8)
            self.weights_or_logits.mul_(self.initial.numel() / self.weights_or_logits.sum())

    def after_adam(self, before, after):
        if self.mode != "famo":
            return
        delta = (before.detach() + 1e-8).log() - (after.detach() + 1e-8).log()
        self.opt.zero_grad(set_to_none=True)
        (self.weights_or_logits.softmax(0) * delta).sum().backward()
        self.opt.step()

    def freeze(self, losses):
        self.frozen = None
        self.frozen = self.coefficients(losses).clone()
