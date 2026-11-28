"""Hurdle VAE for RNA expression and a continuous-time latent flow."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class ResidualMLP(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width)
        )

    def forward(self, x):
        return x + self.net(x)


class VAE(nn.Module):
    def __init__(self, n_genes, hidden, latent):
        super().__init__()
        self.n_genes = n_genes
        self.latent_dim = latent
        self.encoder_input = nn.Linear(n_genes, hidden)
        self.encoder_norm = nn.LayerNorm(hidden)
        self.encoder_stats = nn.Linear(3, hidden)
        self.encoder_body = ResidualMLP(hidden)
        self.posterior_mean = nn.Linear(hidden, latent)
        self.posterior_logvar = nn.Linear(hidden, latent)
        nn.init.normal_(self.posterior_logvar.weight, std=0.005)
        nn.init.constant_(self.posterior_logvar.bias, -1.5)

        self.decoder = nn.Sequential(nn.Linear(latent, hidden), nn.SiLU(), ResidualMLP(hidden))
        self.detection = nn.Linear(hidden, n_genes)
        amount_rank = min(128, hidden)
        self.amount_features = nn.Sequential(nn.Linear(hidden, amount_rank), nn.SiLU())
        self.amount = nn.Linear(amount_rank, n_genes)
        self.cv_logits = nn.Parameter(torch.zeros(1, n_genes))
        self.register_buffer("observed", torch.ones(1, n_genes, dtype=torch.bool))
        nn.init.normal_(self.detection.weight, std=0.005)
        nn.init.normal_(self.amount.weight, std=0.005)

    @torch.no_grad()
    def initialize_gene_stats(self, prevalence, positive_mean, positive_cv):
        """Initialize the hurdle intercepts from training rows in log-expression units."""
        p, mean, cv = [
            torch.as_tensor(value, dtype=torch.float32, device=self.detection.bias.device).reshape(-1)
            for value in (prevalence, positive_mean, positive_cv)
        ]
        if any(value.numel() != self.n_genes for value in (p, mean, cv)):
            raise ValueError("Expected one training statistic per gene")
        if not torch.isfinite(p).all() or not ((p >= 0) & (p <= 1.00001)).all():
            raise ValueError("Invalid detection frequencies")
        self.observed.copy_(p[None, :] > 0)
        self.detection.bias.copy_(torch.logit(p.clamp(1e-5, 1.0 - 1e-5)))
        mean = torch.where((p > 0) & torch.isfinite(mean), mean, 1.0).clamp(0.025, 15.0)
        # Invert the softplus after accounting for the floor in decode().
        mean = mean - 0.001
        self.amount.bias.copy_(mean + torch.log(-torch.expm1(-mean)))
        cv = torch.nan_to_num(cv, nan=0.55, posinf=1.49, neginf=0.19).clamp(0.181, 1.499)
        self.cv_logits.copy_(torch.logit((cv - 0.18) / (1.5 - 0.18))[None, :])

    def encode(self, x):
        # Supply per-cell statistics alongside the layer-normalized expression.
        stats = torch.stack(
            (x.mean(-1) * 8.0, x.square().mean(-1) * 4.0, (x > 0).float().mean(-1) * 8.0),
            dim=-1,
        )
        h = self.encoder_body(F.silu(self.encoder_norm(self.encoder_input(x)) + self.encoder_stats(stats)))
        return self.posterior_mean(h), self.posterior_logvar(h).clamp(-10.0, 3.0)

    def decode(self, z):
        """Return detection logits, conditional expression means and gene-specific CV."""
        h = self.decoder(z)
        logits = self.detection(h).masked_fill(~self.observed, -80.0)
        mean = F.softplus(self.amount(self.amount_features(h)).float()) + 0.001
        cv = 0.18 + (1.5 - 0.18) * self.cv_logits.sigmoid()
        return logits.float(), mean, cv

    def forward(self, x, sample=True):
        mu, logvar = self.encode(x)
        z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu) if sample else mu
        return self.decode(z), mu, logvar


def recon_loss(x, params, mu, logvar, beta=0.001):
    logits, mean, cv = params
    detected = (x > 0).to(logits.dtype)
    detect = F.binary_cross_entropy_with_logits(logits, detected)
    # Conditional Gamma likelihood, averaged over the whole matrix after masking zeros.
    shape = cv.square().reciprocal()
    nll = (
        shape * (x / mean + mean.log() - shape.log())
        + torch.lgamma(shape)
        - (shape - 1.0) * x.clamp_min(1e-8).log()
    )
    amount = (detected * nll).mean()
    expected = logits.sigmoid() * mean
    moment = (expected.mean(0) - x.mean(0)).abs().mean() + (expected.mean(1) - x.mean(1)).abs().mean()
    recon = detect + amount + 0.25 * moment
    kl = 0.5 * (mu.float().square() + logvar.float().exp() - 1.0 - logvar.float()).mean()
    return dict(loss=recon + beta * kl, recon=recon, kl=kl, detect=detect, amount=amount, moment=moment)


@torch.no_grad()
def draw(params, generator=None):
    """Sample detection and positive expression with the same random generator."""
    logits, mean, cv = params
    detected = torch.bernoulli(logits.sigmoid(), generator=generator).nonzero(as_tuple=True)
    shape = cv[0, detected[1]].square().reciprocal()
    # torch.distributions.Gamma.sample() does not accept a generator.
    gamma = torch._standard_gamma(shape, generator=generator)
    result = torch.zeros_like(mean)
    result[detected] = (gamma / shape) * mean[detected]
    return result


class Flow(nn.Module):
    def __init__(self, latent, hidden):
        super().__init__()
        self.register_buffer("frequencies", torch.tensor([0.5, 1.0, 2.0, 4.0]) * math.pi)
        self.entry = nn.Linear(latent + 9, hidden)
        self.field = nn.Sequential(
            ResidualMLP(hidden), ResidualMLP(hidden), nn.SiLU(), nn.Linear(hidden, latent)
        )
        nn.init.normal_(self.field[-1].weight, std=0.001)
        nn.init.zeros_(self.field[-1].bias)

    @staticmethod
    def times(t, z):
        return torch.as_tensor(t, dtype=z.dtype, device=z.device).reshape(-1, 1).expand(len(z), 1)

    def forward(self, z, t):
        day = (self.times(t, z) - 12.5) / 4.0
        phase = day * self.frequencies
        features = torch.cat((z, day, phase.sin(), phase.cos()), dim=1)
        return self.field(F.silu(self.entry(features)))

    def integrate(self, z, t0, t1, steps=4):
        """Integrate the field with midpoint RK2 in units of embryonic days."""
        if steps < 1:
            raise ValueError("RK2 requires at least one step")
        t = self.times(t0, z)
        dt = (self.times(t1, z) - t) / steps
        for _ in range(steps):
            middle = z + 0.5 * dt * self(z, t)
            z = z + dt * self(middle, t + 0.5 * dt)
            t = t + dt
        return z
