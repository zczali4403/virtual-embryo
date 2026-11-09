"""Velocity field, exact minibatch OT coupling and RK4 integration."""
import math

from scipy.optimize import linear_sum_assignment
import torch
from torch import nn

METHOD = 'adjacent_stage_exact_minibatch_ot_cfm_v1'

def exact_ot_pair(x0, x1):
    """Solve a discrete OT assignment, then gather endpoints with gradients."""
    if x0.shape != x1.shape or x0.ndim != 2 or not len(x0):
        raise ValueError('Exact OT needs equal nonempty endpoint minibatches')
    with torch.no_grad():
        cost = (x0.square().sum(1)[:, None]+x1.square().sum(1)[None, :]-2*x0@x1.T).clamp_min(0)
        _, column = linear_sum_assignment(cost.cpu().numpy())
        permutation = torch.as_tensor(column, device=x1.device, dtype=torch.long)
        value = cost[torch.arange(len(x0), device=x0.device), permutation].mean()
    return x1[permutation], permutation, value


def conditional_path(x0, x1, s, t0, t1, noise=None, sigma=0.):
    dt = t1-t0
    if dt <= 0:
        raise ValueError('Training intervals must move forward in time')
    x = (1-s)*x0+s*x1
    if sigma:
        x = x+sigma*noise
    return x, t0+s*dt, (x1-x0)/dt


class VelocityField(nn.Module):
    def __init__(self, latent, hidden=256, depth=4, time_min=0., time_max=26.):
        super().__init__()
        self.architecture = dict(latent=latent, hidden=hidden, depth=depth, time_min=time_min, time_max=time_max)
        self.register_buffer('time_center', torch.tensor((time_min+time_max)/2))
        self.register_buffer('time_scale', torch.tensor(max((time_max-time_min)/2, 1.)))
        self.register_buffer('frequencies', torch.tensor([1., 2., 4., 8.]))
        self.input = nn.Linear(latent+9, hidden)
        self.blocks = nn.ModuleList([nn.Sequential(nn.LayerNorm(hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, hidden)) for _ in range(depth)])
        self.output = nn.Linear(hidden, latent)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)
    def forward(self, z, t):
        t = torch.as_tensor(t, dtype=z.dtype, device=z.device)
        if t.ndim == 0:
            t = t.expand(len(z))
        t = t.reshape(-1, 1)
        t = (t-self.time_center)/self.time_scale
        phase = math.pi*t*self.frequencies[None, :]
        h = self.input(torch.cat((z, t, phase.sin(), phase.cos()), dim=1))
        for block in self.blocks:
            h = h+.5*block(h)
        return self.output(torch.nn.functional.silu(h))


@torch.no_grad()
def rollout(field, x, t0, t1, steps_per_unit):
    steps = max(1, math.ceil(abs(t1-t0)*steps_per_unit))
    h = (t1-t0)/steps
    z = x.clone()
    for i in range(steps):
        t = t0+i*h
        k1 = field(z, t)
        k2 = field(z+h*k1/2, t+h/2)
        k3 = field(z+h*k2/2, t+h/2)
        k4 = field(z+h*k3, t+h)
        z = z+h*(k1+2*k2+2*k3+k4)/6
    if not torch.isfinite(z).all():
        raise RuntimeError('Nonfinite ODE rollout; no clipping was applied')
    return z

