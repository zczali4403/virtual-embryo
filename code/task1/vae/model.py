"""Batch-conditioned hurdle VAE, reconstruction loss, and expression sampling.

Shared by VAE pretraining, joint optimization and expression prediction. Model state
keys and architecture fields remain compatible with existing checkpoints.
"""
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class ConditionalBlock(nn.Module):
    def __init__(self, inputs, outputs, batches, dropout):
        super().__init__()
        self.linear = nn.Linear(inputs + batches, outputs)
        self.norm = nn.LayerNorm(outputs)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, batch):
        return self.dropout(F.silu(self.norm(self.linear(torch.cat((x, batch), dim=-1)))))

MODEL_TYPE = 'hurdle_lognormal_cp10k_v1'
MSE_MODEL_TYPE = 'hurdle_positive_mse_logcp10k_v1'


def inverse_sigmoid(value):
    value = value.clamp(1e-6, 1 - 1e-6)
    return torch.logit(value)


class HurdleVAE(nn.Module):
    def __init__(self, genes, batches=3, latent=128, hidden=256, dropout=.1,
                 min_scale=.05, max_scale=2., min_log_positive=-12., max_log_positive=math.log(10000.),
                 positive_loss='nll'):
        super().__init__()
        if positive_loss not in ('nll', 'mse'):
            raise ValueError('Unknown positive-expression objective')
        self.positive_loss = positive_loss
        self.model_type = MSE_MODEL_TYPE if positive_loss == 'mse' else MODEL_TYPE
        if not 0 < min_scale < max_scale or min_log_positive >= max_log_positive:
            raise ValueError('Invalid positive-distribution parameter bounds')
        self.architecture = dict(genes=genes, batches=batches, latent=latent, hidden=hidden,
                                 dropout=dropout, min_scale=min_scale, max_scale=max_scale,
                                 min_log_positive=min_log_positive, max_log_positive=max_log_positive)
        # Omit the default field to keep old checkpoint architecture/resume exact.
        if positive_loss != 'nll':
            self.architecture['positive_loss'] = positive_loss
        inner = hidden // 2
        self.encoder1 = ConditionalBlock(genes, hidden, batches, dropout)
        self.encoder2 = ConditionalBlock(hidden, inner, batches, dropout)
        self.mean = nn.Linear(inner, latent)
        self.logvar = nn.Linear(inner, latent)
        self.decoder1 = ConditionalBlock(latent, inner, batches, 0.)
        self.decoder2 = ConditionalBlock(inner, hidden, batches, 0.)
        self.detection_head = nn.Linear(hidden + batches, genes)
        self.positive_head = nn.Linear(hidden + batches, genes)
        self.detection_intercept = nn.Parameter(torch.zeros(batches, genes))
        self.positive_intercept = nn.Parameter(torch.zeros(batches, genes))
        if positive_loss == 'nll':
            self.scale_logits = nn.Parameter(torch.zeros(batches, genes))
        else:
            # MSE estimates a point value, not a positive-amount distribution.
            # Retain a buffer with the old key, but no unidentified trainable scale.
            self.register_buffer('scale_logits', torch.zeros(batches, genes))
        self.register_buffer('observed_gene_mask', torch.ones(batches, genes, dtype=torch.bool))
        for layer in (self.detection_head, self.positive_head):
            nn.init.normal_(layer.weight, std=.01)
            nn.init.zeros_(layer.bias)

    def batch_vector(self, batch):
        return F.one_hot(batch, self.architecture['batches']).to(self.mean.weight.dtype)

    def encode(self, x, batch):
        b = self.batch_vector(batch)
        h = self.encoder2(self.encoder1(x, b), b)
        return self.mean(h), self.logvar(h).clamp(-12., 8.)

    def decode_parameters(self, z, batch):
        b = self.batch_vector(batch)
        h = self.decoder2(self.decoder1(z, b), b)
        h = torch.cat((h, b), dim=1)
        logits = self.detection_head(h) + self.detection_intercept[batch]
        raw_location = self.positive_head(h) + self.positive_intercept[batch]
        a = self.architecture
        location = a['min_log_positive'] + (a['max_log_positive'] - a['min_log_positive']) * raw_location.sigmoid()
        scale = (a['min_scale'] + (a['max_scale'] - a['min_scale']) * self.scale_logits[batch].sigmoid()
                 if self.positive_loss == 'nll' else torch.zeros_like(location))
        return logits, location, scale

    def forward(self, x, batch):
        mean, logvar = self.encode(x, batch)
        z = mean + torch.exp(.5 * logvar) * torch.randn_like(mean)
        return self.decode_parameters(z, batch), mean, logvar

    @torch.no_grad()
    def initialize_intercepts(self, detection_probability, positive_log_location, positive_log_scale):
        a = self.architecture
        self.detection_intercept.copy_(torch.logit(detection_probability.clamp(1e-6, 1 - 1e-6)))
        self.positive_intercept.copy_(inverse_sigmoid(
            (positive_log_location - a['min_log_positive']) / (a['max_log_positive'] - a['min_log_positive'])))
        if self.positive_loss == 'nll':
            self.scale_logits.copy_(inverse_sigmoid(
                (positive_log_scale - a['min_scale']) / (a['max_scale'] - a['min_scale'])))

    @torch.no_grad()
    def sample(self, z, batch, *, target_sum=10000., generator=None):
        """One posterior-predictive observation at supplied z, not a mean.

        For an external subpanel, pass its retained linear mass as target_sum.
        All-zero Bernoulli supports are rejected/resampled, never silently filled
        with a highest-probability gene. Official outputs use all 32,285 genes.
        """
        parameters = self.decode_parameters(z, batch)
        return sample_observation(parameters, self.observed_gene_mask[batch], target_sum, generator,
                                  positive_noise=self.positive_loss == 'nll')


def sample_observation(parameters, measured_mask, target_sum=10000., generator=None, *, positive_noise=True):
    logits, location, scale = parameters
    probability = logits.sigmoid()
    support = (torch.rand(probability.shape, generator=generator, device=probability.device) < probability) & measured_mask
    for _ in range(64):
        empty = ~support.any(dim=1)
        if not empty.any():
            break
        support[empty] = (torch.rand(probability[empty].shape, generator=generator, device=probability.device)
                          < probability[empty]) & measured_mask[empty]
    if not support.any(dim=1).all():
        raise RuntimeError('Repeatedly sampled empty cells; detection probabilities require diagnosis')
    positive_log_weights = (location + scale * torch.randn(location.shape, generator=generator, device=location.device)
                            if positive_noise else location)
    positive_log_weights = positive_log_weights.masked_fill(~support, -torch.inf)
    budget = torch.as_tensor(target_sum, dtype=location.dtype, device=location.device)
    if budget.ndim == 0:
        budget = budget.expand(len(location))
    if budget.shape != (len(location),) or not torch.isfinite(budget).all() or (budget <= 0).any():
        raise ValueError('target_sum must be positive and finite for every cell')
    linear = positive_log_weights.softmax(dim=1) * budget[:, None]
    sampled = torch.log1p(linear)
    if not torch.isfinite(sampled).all() or not torch.equal(sampled > 0, support):
        raise RuntimeError('Sampling lost the Bernoulli zero pattern or produced invalid values')
    return sampled


def loss_components(x, parameters, mean, logvar, measured_mask, beta, *, mass_weight=.05, composition_weight=.1,
                    positive_loss='nll'):
    """Detection BCE + positive NLL/MSE + KL + mass/composition calibration.

    Positive reconstruction is evaluated at TRUE detected entries, not the model's
    predicted mask. Composition calibration also uses true support at training
    time; generation uses sampled support. The normalized draw is not claimed
    to have an exact independent-gene likelihood after budget normalization.
    """
    logits, location, scale = parameters
    detected = (x > 0) & measured_mask
    measured = measured_mask.sum(1).clamp_min(1)
    positives = detected.sum(1).clamp_min(1)
    probability = logits.sigmoid()
    detection = (F.binary_cross_entropy_with_logits(logits, detected.to(x.dtype), reduction='none') * measured_mask).sum(1) / measured
    linear = torch.expm1(x.masked_fill(~measured_mask, 0))
    if positive_loss == 'nll':
        positive_log = linear.clamp_min(1e-8).log()
        # Jacobian: d log(expm1(x))/dx = exp(x)/expm1(x).
        positive_error = (.5 * ((positive_log - location) / scale).square() + scale.log()
                          + .5 * math.log(2 * math.pi) + positive_log - x)
    elif positive_loss == 'mse':
        # location is a bounded log-linear positive weight. softplus(location)
        # = log1p(exp(location)) expresses it on the SAME scale as the input x.
        # Use true support, never threshold/model-predicted support in training.
        positive_error = (F.softplus(location) - x).square()
        if torch.count_nonzero(scale):
            raise ValueError('MSE positive head must have zero observation-noise scale')
    else:
        raise ValueError('Unknown positive-expression objective')
    positive = (positive_error * detected).sum(1) / measured
    conditional_positive = (positive_error * detected).sum(1) / positives
    target_mass = linear.sum(1)
    if (target_mass <= 0).any():
        raise ValueError('Training cells must have measured positive expression')
    expected_linear = probability * torch.exp(location + .5 * scale.square())
    predicted_mass = (expected_linear * measured_mask).sum(1)
    mass = F.smooth_l1_loss(predicted_mass.clamp_min(1e-8).log(), target_mass.log(), reduction='none')
    # Relative positive levels and CP10K scaling are calibrated during training,
    # rather than introducing a gene cutoff and new normalization only at export.
    positive_weights = (location + .5 * scale.square()).masked_fill(~detected, -torch.inf).softmax(1)
    conditional_x = torch.log1p(positive_weights * target_mass[:, None])
    composition = ((conditional_x - x).square() * detected).sum(1) / positives
    kl = .5 * (mean.square() + logvar.exp() - 1 - logvar).sum(1)
    kl_term = beta * kl / measured
    total = detection + positive + kl_term + mass_weight * mass + composition_weight * composition
    brier = ((probability - detected.to(x.dtype)).square() * measured_mask).sum(1) / measured
    return dict(loss=total, detection_bce=detection,
                **{f'positive_{positive_loss}': positive, f'positive_{positive_loss}_per_detected': conditional_positive},
                kl=kl, kl_term=kl_term,
                mass_loss=mass, composition_mse=composition, brier=brier,
                expected_detected=(probability * measured_mask).sum(1), actual_detected=detected.sum(1).to(x.dtype))


class OrdinalStageHead(nn.Module):
    """P(stage > threshold); ordered thresholds prevent crossing probabilities."""
    def __init__(self, latent, levels):
        super().__init__()
        if levels < 2:
            raise ValueError('Ordinal supervision requires at least two stages')
        self.score = nn.Linear(latent, 1)
        self.gaps = nn.Parameter(torch.zeros(levels - 2))
        self.levels = levels

    def forward(self, z):
        thresholds = torch.cat([self.gaps.new_zeros(1), F.softplus(self.gaps).cumsum(0)])
        thresholds = thresholds - thresholds.mean()
        return self.score(z) - thresholds[None, :]

    def loss(self, z, rank):
        logits = self(z)
        target = rank[:, None] > torch.arange(self.levels - 1, device=z.device)[None, :]
        return F.binary_cross_entropy_with_logits(logits, target.to(z.dtype), reduction='none').mean(1)


def sample_graph_pairs(graph, indices, rng, positives):
    """Sample neighbors with unbiased degree*w/sum(w) importance weights."""
    positions, partners, weights = [], [], []
    for local, cell in enumerate(indices):
        lo, hi = graph.indptr[cell:cell+2]
        if hi == lo:
            continue
        chosen = rng.integers(lo, hi, size=positives)
        positions.extend([local]*positives)
        partners.extend(graph.indices[chosen])
        weights.extend((hi-lo)*graph.data[chosen]/graph.data[lo:hi].sum())
    unique, inverse = np.unique(np.asarray(partners, dtype=np.int64), return_inverse=True)
    return dict(positions=np.asarray(positions, dtype=np.int64), unique=unique,
                inverse=inverse, weights=np.asarray(weights, dtype=np.float32)/positives)


def contrastive_from_means(means, positive_mean, pairs, graph, indices, temperature):
    """Weighted pairwise InfoNCE, excluding every graph neighbor from negatives."""
    result = means.sum(1)*0
    if not len(pairs['unique']):
        return result
    device = means.device
    z = F.normalize(means, dim=1)
    zp = F.normalize(positive_mean, dim=1)[torch.as_tensor(pairs['inverse'], device=device)]
    pos_idx = torch.as_tensor(pairs['positions'], device=device)
    positive_sim = (z[pos_idx]*zp).sum(1)/temperature
    negative_sim = (z @ F.normalize(means, dim=1).T)/temperature
    forbidden = ((graph[indices][:, indices].toarray() > 0)
                 | (indices[:, None] == indices[None, :]))
    negative_sim = negative_sim.masked_fill(torch.as_tensor(forbidden, device=device), -torch.inf)
    has_negative = torch.as_tensor((~forbidden).any(1), device=device)
    # Avoid an all-infinite logsumexp backward for a fully connected batch.
    negative_sim = torch.where(has_negative[:, None], negative_sim, torch.zeros_like(negative_sim))
    neg_logsum = torch.logsumexp(negative_sim, dim=1)[pos_idx]
    losses = torch.logaddexp(positive_sim, neg_logsum) - positive_sim
    losses = torch.where(has_negative[pos_idx], losses, torch.zeros_like(losses))
    losses = losses * torch.as_tensor(pairs['weights'], dtype=means.dtype, device=device)
    return result.index_add(0, pos_idx, losses)


def graph_contrastive_loss(model, x, batches, indices, means, graph, rng, temperature, positives):
    pairs = sample_graph_pairs(graph, indices, rng, positives)
    if not len(pairs['unique']):
        return means.sum(1)*0
    positive_mean, _ = model.encode(x[pairs['unique']].to(means.device), batches[pairs['unique']].to(means.device))
    return contrastive_from_means(means, positive_mean, pairs, graph, indices, temperature)

