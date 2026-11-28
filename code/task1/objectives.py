"""Joint VAE and flow objective for adjacent expression populations."""

import torch
from torch.nn import functional as F

from model import recon_loss
from transport import conditional_path, exact_ot_pair


def covariance(values):
    centered = values - values.mean(0)
    return centered.T @ centered / len(values)


@torch.no_grad()
def reference_moments(expression, genes, loadings):
    """Summarize all destination profiles with the selected genes and PCA loadings."""
    pcs = expression[:, genes] @ loadings
    return ((expression > 0).to(expression.dtype).mean(0), expression.mean(0),
            expression.square().mean(0), pcs.mean(0), covariance(pcs))


def predicted_moments(params, genes, loadings):
    """Compute the same moments analytically under the hurdle decoder."""
    logits, amount, cv = params
    detection = logits.sigmoid()
    mean = detection * amount
    second = mean * amount * (1 + cv.square())
    pcs = mean[:, genes] @ loadings
    # Add within-cell expression variance to covariance between decoded cell means.
    variance = (second[:, genes] - mean[:, genes].square()).mean(0).clamp_min(0)
    pc_cov = covariance(pcs) + loadings.T @ (variance[:, None] * loadings)
    return detection.mean(0), mean.mean(0), second.mean(0), pcs.mean(0), pc_cov


def population_loss(predicted, reference):
    detection, mean, second, pc_mean, pc_cov = predicted
    ref_detection, ref_mean, ref_second, ref_pc_mean, ref_pc_cov = reference
    gene_error = ((mean - ref_mean).square() / (0.04 + ref_mean)).mean()
    detection_error = ((detection - ref_detection).square() / (0.04 + ref_detection)).mean()
    rms_error = ((second + 0.001).sqrt() - (ref_second + 0.001).sqrt()).square().mean()
    pc_error = F.smooth_l1_loss(pc_mean, ref_pc_mean) + F.smooth_l1_loss(pc_cov, ref_pc_cov)
    return 10.0 * gene_error + 2.0 * detection_error + 3.0 * rms_error + 0.14 * pc_error


def joint_loss(vae, flow, source, target, *, source_day, target_day, center, scale,
               genes, loadings, reference):
    """Evaluate one interval using equal minibatches and full destination reference moments.

    center and scale standardize the VAE posterior means. Each row of loadings
    corresponds to one entry in genes. Use the same projection for reference_moments.
    """
    if source.shape != target.shape or source.ndim != 2 or len(source) < 2:
        raise ValueError("Expected equal cell-by-gene minibatches with at least two cells")
    expression = torch.cat((source, target))
    params, mu, logvar = vae(expression)
    reconstruction = recon_loss(expression, params, mu, logvar, beta=0.003)["loss"]

    z0, z1 = ((mu - center) / scale).chunk(2)
    matched = exact_ot_pair(z0.detach(), z1.detach())
    fraction = torch.rand((len(source), 1), device=source.device)
    position, day, target_velocity = conditional_path(z0.detach(), matched, fraction, source_day, target_day)
    velocity = F.mse_loss(flow(position, day), target_velocity)

    endpoint = flow.integrate(z0, source_day, target_day, steps=4)
    latent = F.mse_loss(endpoint, matched) + 0.5 * F.mse_loss(endpoint.std(0), z1.detach().std(0))
    decoded = vae.decode(endpoint * scale + center)
    population = population_loss(predicted_moments(decoded, genes, loadings), reference)
    total = reconstruction + 0.32 * velocity + 0.12 * latent + population
    return dict(loss=total, reconstruction=reconstruction, velocity=velocity, latent=latent, population=population)
