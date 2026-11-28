"""Translate nuclear RNA into MERFISH molecule counts on a shared, ordered panel.

Train the MERFISH VAE first, then freeze its encoder and decoder and fit the RNA
encoder to unpaired MERFISH neighbors. Calibrate sampled depths and gene detection
against measured cells of comparable lineage composition before drawing counts.
"""

import numpy as np
import torch
from scipy.special import gammaln
from torch import nn
from torch.nn import functional as F


def panel_log(counts):
    """Library-normalize dense, linear-scale panel counts and apply log1p."""
    depth = counts.sum(1, keepdims=True)
    return np.log1p(counts * (10000.0 / np.maximum(depth, 1e-8)))


def _block(inputs, outputs):
    return nn.Sequential(nn.Linear(inputs, outputs), nn.LayerNorm(outputs), nn.SiLU())


class Encoder(nn.Module):
    def __init__(self, n_genes, latent):
        super().__init__()
        self.hidden = nn.Sequential(_block(n_genes, 256), _block(256, 160))
        self.posterior = nn.Linear(160, 2 * latent)

    def forward(self, expression):
        mean, logvar = self.posterior(self.hidden(expression)).chunk(2, dim=1)
        return mean, logvar.clamp(-6, 3)


class Translator(nn.Module):
    def __init__(self, n_genes, latent=32):
        super().__init__()
        self.fish = Encoder(n_genes, latent)
        self.rna = Encoder(n_genes, latent)
        self.decoder = nn.Sequential(_block(latent, 160), _block(160, 256))
        self.logits = nn.Linear(256, n_genes)
        self.depth = nn.Linear(256, 2)
        self.rna_reconstruction = nn.Sequential(_block(latent, 160), nn.Linear(160, n_genes))

    def decode(self, latent):
        features = self.decoder(latent)
        log_depth, log_sd = self.depth(features).unbind(1)
        return self.logits(features), 4.05 + log_depth, log_sd.clamp(-2.8, 0.3)

    def freeze_merfish(self):
        """Keep the learned target space fixed while fitting the RNA encoder."""
        for module in (self.fish, self.decoder, self.logits, self.depth):
            module.requires_grad_(False)


def _count_loss(logits, log_depth, log_sd, counts):
    depth = counts.sum(1)
    profile = counts / depth[:, None]
    gene_loss = -(profile * logits.log_softmax(1)).sum(1).mean()
    residual = (depth.log() - log_depth) * (-log_sd).exp()
    depth_loss = (0.5 * residual.square() + log_sd).mean()
    return gene_loss + 0.08 * depth_loss


def merfish_loss(model, panel_expression, counts, kl_weight):
    """Fit measured positive-depth cells with log-normal depth and gene proportions.

    Supply panel-normalized log expression as input and raw molecule counts as
    the target. Increase the KL weight linearly to 0.012 over the first eight epochs.
    """
    mean, logvar = model.fish(panel_expression)
    latent = mean + torch.randn_like(mean) * (0.5 * logvar).exp()
    kl = 0.5 * (mean.square() + logvar.exp() - logvar - 1).sum(1).mean()
    return _count_loss(*model.decode(latent), counts) + kl_weight * kl


@torch.no_grad()
def neighbor_targets(model, merfish_expression, neighbors, batch_size=1024):
    """Moment-match the mixture of MERFISH posteriors for each RNA cell's neighbors."""
    encoded = [model.fish(batch) for batch in merfish_expression.split(batch_size)]
    means = torch.cat([mean for mean, _ in encoded])[neighbors]
    variances = torch.cat([logvar.exp() for _, logvar in encoded])[neighbors]
    target_mean = means.mean(1)
    target_var = (variances + means.square()).mean(1) - target_mean.square()
    return target_mean, target_var.clamp_min(1e-4)


def rna_loss(model, panel_expression, target_mean, target_var, neighbors, merfish_counts):
    """Fit one RNA batch to its reference posteriors, neighbor counts and RNA input.

    Call model.freeze_merfish() before this training phase. neighbors indexes the
    full merfish_counts matrix and has one row per RNA cell in this batch.
    """
    masked = panel_expression * (torch.rand_like(panel_expression) >= 0.08)
    mean, logvar = model.rna(masked)
    kl = 0.5 * (logvar - target_var.log()
                + (target_var + (mean - target_mean).square()) * (-logvar).exp() - 1)
    rows = torch.arange(len(mean), device=mean.device)
    columns = torch.randint(neighbors.shape[1], (len(rows),), device=mean.device)
    cross = _count_loss(*model.decode(mean), merfish_counts[neighbors[rows, columns]])
    reconstruction = F.smooth_l1_loss(model.rna_reconstruction(mean), panel_expression)
    return 1.8 * kl.mean() + 0.45 * cross + 0.22 * reconstruction


@torch.inference_mode()
def sample_parameters(model, rna_log_expression, depth_range, rng, *, batch_size=512):
    """Draw gene probabilities and library depths for each log1p RNA profile.

    Use shared panel columns in model order and the training MERFISH depth range.
    RNA is renormalized within the panel after reversing the input log transform.
    """
    device = next(model.parameters()).device
    expression = panel_log(np.expm1(rna_log_expression))
    probabilities, depths = [], []
    n_batches = max(1, (len(expression) + batch_size - 1) // batch_size)
    for batch in np.array_split(expression, n_batches):
        mean, logvar = model.rna(torch.as_tensor(batch, dtype=torch.float32, device=device))
        noise = torch.as_tensor(rng.standard_normal(tuple(mean.shape)), dtype=mean.dtype, device=device)
        logits, log_depth, log_sd = model.decode(mean + noise * (0.5 * logvar).exp())
        prob = logits.softmax(1).cpu().numpy().astype(np.float64)
        probabilities.append(prob / prob.sum(1, keepdims=True))
        draw = log_depth.cpu().numpy() + rng.standard_normal(len(batch)) * log_sd.exp().cpu().numpy()
        depths.append(np.clip(np.rint(np.exp(draw)), *depth_range).astype(int))
    return np.concatenate(probabilities), np.concatenate(depths)


def calibrate_counts(probabilities, depths, reference_counts):
    """Match depth quantiles and fit Dirichlet concentration to measured gene detection.

    Use samples balanced across compatible lineages in both assays. The calibration
    uses marginal detection rates and average detected genes, with no cell pairing.
    """
    quantiles = np.linspace(0, 1, 151)
    source_depth, first = np.unique(np.quantile(depths, quantiles), return_index=True)
    measured_depth = np.quantile(reference_counts.sum(1), quantiles)[first]
    totals = np.rint(np.interp(depths, source_depth, measured_depth))[:, None]
    observed = (reference_counts > 0).mean(0)
    detected_per_cell = (reference_counts > 0).sum(1).mean()
    best_loss = np.inf
    best_strength = None
    for strength in (8, 12, 18, 25, 35, 50, 70, 100, 150, 250, 500, 1000, 1e6):
        remaining = strength * (1 - probabilities)
        log_zero = (gammaln(remaining + totals) - gammaln(remaining)
                    + gammaln(strength) - gammaln(strength + totals))
        detection = -np.expm1(np.minimum(log_zero, 0.0))
        loss = (np.abs(detection.mean(0) - observed).mean()
                + abs(detection.sum(1).mean() - detected_per_cell) / len(observed))
        if loss < best_loss:
            best_loss, best_strength = loss, strength
    return source_depth, measured_depth, best_strength


def sample_counts(probabilities, depths, calibration, rng):
    """Draw one Dirichlet-multinomial molecule-count vector per RNA profile."""
    source_depth, measured_depth, strength = calibration
    totals = np.rint(np.interp(depths, source_depth, measured_depth)).astype(int)
    counts = [rng.multinomial(total, rng.dirichlet(strength * prob))
              for total, prob in zip(totals, probabilities)]
    return np.asarray(counts, dtype=np.int64).reshape(probabilities.shape)
