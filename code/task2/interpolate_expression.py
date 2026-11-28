"""Spatial graph encoding and transport-based sampling of measured expression profiles."""

import numpy as np
import torch
from scipy import sparse
from scipy.spatial.distance import cdist
from sklearn.neighbors import NearestNeighbors
from torch import nn


def align_stage(coordinates, anterior, posterior, landmark_masks, reference_centroids=None):
    """Align the in-plane anatomical axis and return unit-RMS coordinates and tissue centroids.

    Use the reference stage's returned centroids to resolve the orientation of other
    stages. Order the tissue masks consistently across stages.
    """
    points = np.asarray(coordinates, dtype=float)
    axis = points[anterior].mean(0) - points[posterior].mean(0)
    axis[2] = 0
    normal = np.array([0.0, 0.0, 1.0])
    axis /= np.linalg.norm(axis)
    rotation = np.column_stack((axis, np.cross(normal, axis), normal))
    centered = points - points.mean(0)
    radius = np.sqrt(np.mean(np.sum(centered**2, axis=1)))
    aligned = centered @ rotation / radius
    centroids = np.stack([aligned[mask].mean(0) for mask in landmark_masks])
    if reference_centroids is not None:
        signs = np.array([[1, 1, 1], [1, -1, -1]])
        distances = np.linalg.norm(centroids * signs[:, None] - reference_centroids, axis=2)
        orientation = signs[np.argmin(np.median(distances, axis=1))]
        aligned *= orientation
        centroids *= orientation
    return aligned, centroids


def spatial_neighbors(coordinates, n_neighbors=15):
    """Return each support cell's nearest other cells, ordered by spatial distance."""
    model = NearestNeighbors(n_neighbors=n_neighbors).fit(coordinates)
    return model.kneighbors(return_distance=False)


class SpatialGraphAutoencoder(nn.Module):
    def __init__(self, n_genes, hidden=64, latent=32):
        super().__init__()
        self.input = nn.Sequential(nn.Linear(n_genes + 3, hidden), nn.GELU(), nn.Linear(hidden, hidden))
        self.query = nn.Linear(hidden, hidden, bias=False)
        self.key = nn.Linear(hidden, hidden, bias=False)
        self.encoder = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.GELU(), nn.Linear(hidden, latent))
        self.decoder = nn.Sequential(nn.Linear(latent + 1, 128), nn.GELU(), nn.Linear(128, 128), nn.GELU())
        self.expression = nn.Linear(128, n_genes)
        self.geometry = nn.Linear(128, 3)

    def encode(self, expression, coordinates, neighbors):
        features = self.input(torch.cat((expression, coordinates), dim=1))
        similarity = (self.query(features)[:, None] * self.key(features)[neighbors]).sum(-1)
        weights = (similarity / features.shape[1]**0.5).softmax(dim=1)
        context = (weights[..., None] * features[neighbors]).sum(1)
        return self.encoder(torch.cat((features, context), dim=1))

    def decode(self, latent, time):
        features = self.decoder(torch.cat((latent, time), dim=1))
        return self.expression(features), self.geometry(features)


def stage_loss(model, expression, coordinates, neighbors, relative_day):
    """Evaluate one stage using standardized expression and time relative to the reference stage.

    Average this loss over measured stages. Expression is standardized per gene using
    a pool sampled equally from each stage and a standard deviation floor of 0.1.
    """
    latent = model.encode(expression, coordinates, neighbors)
    time = expression.new_full((len(expression), 1), relative_day)
    reconstructed, positions = model.decode(latent, time)
    loss = (reconstructed - expression).square().mean() + (positions - coordinates).square().mean()
    closest = neighbors[:, 0]
    lengths = torch.linalg.vector_norm(coordinates - coordinates[closest], dim=1)
    predicted_lengths = torch.linalg.vector_norm(positions - positions[closest], dim=1)
    loss = loss + 0.1 * (predicted_lengths - lengths).square().mean()
    local_error = reconstructed[neighbors].mean(1) - expression[neighbors].mean(1)
    return loss + (0.1 * local_error.square().mean() + 0.0001 * latent.square().mean())


def transport_plan(early_latent, late_latent, early_coordinates, late_coordinates):
    """Fit a uniform-marginal Sinkhorn coupling between two aligned stages."""
    latent = np.vstack((early_latent, late_latent))
    scale = np.maximum(latent.std(0), 0.1)
    feature_cost = cdist(early_latent / scale, late_latent / scale, "sqeuclidean") / latent.shape[1]
    spatial_cost = cdist(early_coordinates, late_coordinates, "sqeuclidean") / 3
    cost = (feature_cost / max(np.median(feature_cost), 1e-6)
            + 0.5 * spatial_cost / max(np.median(spatial_cost), 1e-6))
    kernel = np.exp(-np.minimum(cost / 0.1, 70))
    early_mass = np.full(len(early_latent), 1 / len(early_latent))
    late_mass = np.full(len(late_latent), 1 / len(late_latent))
    right = np.ones_like(late_mass)
    for _ in range(200):
        left = early_mass / np.maximum(kernel @ right, 1e-100)
        right = late_mass / np.maximum(kernel.T @ left, 1e-100)
    plan = left[:, None] * kernel * right[None, :]
    return plan / plan.sum()


def sample_expression(plan, early_expression, late_expression, count, late_fraction, rng):
    """Sample pairs with replacement and copy one measured profile per pair.

    The two endpoint matrices follow the plan's row and column ordering, respectively,
    and share an ordered gene panel. For a temporal midpoint, use a late fraction of 0.5.
    """
    if plan.shape != (early_expression.shape[0], late_expression.shape[0]):
        raise ValueError("Endpoint rows must match the two axes of the transport plan")
    if early_expression.shape[1] != late_expression.shape[1] or not 0 <= late_fraction <= 1:
        raise ValueError("Expected a shared gene panel and a late fraction between zero and one")
    pairs = rng.choice(plan.size, size=count, replace=True, p=plan.ravel())
    early_rows, late_rows = np.unravel_index(pairs, plan.shape)
    choose_late = rng.random(count) < late_fraction
    result = np.empty((count, early_expression.shape[1]), dtype=np.float32)
    for expression, rows, mask in ((early_expression, early_rows, ~choose_late),
                                   (late_expression, late_rows, choose_late)):
        measured = expression[rows[mask]]
        result[mask] = measured.toarray() if sparse.issparse(measured) else measured
    return result
