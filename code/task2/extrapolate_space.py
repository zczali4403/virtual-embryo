"""Assign a later heart prediction to spatial anchors from measured MERFISH."""

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import issparse
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors


def _expression_array(matrix):
    return np.asarray(matrix.toarray() if issparse(matrix) else matrix, dtype=np.float32)


def _rms_radius(points):
    centered = points - points.mean(axis=0)
    return np.sqrt(np.mean(np.sum(centered**2, axis=1)))


def _select_anchors(source_latent, source_states, centers, predicted_states, rng):
    used = np.zeros(len(source_latent), dtype=bool)
    anchors = np.empty(len(predicted_states), dtype=int)
    blocks = []
    for state in np.unique(predicted_states):
        rows = np.flatnonzero(predicted_states == state)
        pool = np.flatnonzero((source_states == state) & ~used)
        if len(pool) < len(rows):
            # Draw from the nearest remaining cells across states when the state is too small.
            available = np.flatnonzero(~used)
            distances = np.sum((source_latent[available] - centers[state]) ** 2, axis=1)
            pool = available[np.argsort(distances, kind="stable")[: 2 * len(rows)]]
        anchors[rows] = rng.choice(pool, len(rows), replace=False)
        used[anchors[rows]] = True
        blocks.append(rows)
    return anchors, blocks


def extrapolate_space(
    source_expression,
    source_positions,
    source_groups,
    predicted_expression,
    previous_positions,
    previous_cardiomyocytes,
    source_cardiomyocytes,
    *,
    previous_day,
    source_day,
    target_day,
    fit_seed,
    anchor_rng,
    n_components=30,
    n_states=32,
    n_neighbors=32,
    group_cap=800,
    growth_strength=0.5,
):
    """Return centered 3D coordinates in predicted-expression row order.

    The source is the later of the two measured stages. Its broad cell-type
    groups balance the expression fit. Both expression matrices use the same
    ordered genes. Each cardiomyocyte mask indexes its own stage's positions.
    Pass a NumPy random generator for anchor sampling.
    """
    source_expression = _expression_array(source_expression)
    predicted_expression = _expression_array(predicted_expression)
    source_positions = np.asarray(source_positions, dtype=np.float64)
    previous_positions = np.asarray(previous_positions, dtype=np.float64)
    source_groups = np.asarray(source_groups)
    if len(predicted_expression) > len(source_expression):
        raise ValueError("Each predicted cell requires a distinct source anchor.")

    fit_rng = np.random.default_rng(fit_seed)
    fit_rows = []
    for group in np.unique(source_groups):
        rows = np.flatnonzero(source_groups == group)
        fit_rows.extend(fit_rng.choice(rows, min(group_cap, len(rows)), replace=False))
    fit_rows = np.asarray(fit_rows)
    fit_expression = source_expression[fit_rows]
    gene_scale = np.maximum(fit_expression.std(axis=0), 0.5)
    pca = PCA(n_components=n_components, svd_solver="randomized", random_state=fit_seed)
    pca.fit(fit_expression / gene_scale)
    source_latent = pca.transform(source_expression / gene_scale)
    predicted_latent = pca.transform(predicted_expression / gene_scale)
    states = KMeans(n_clusters=n_states, n_init=5, random_state=fit_seed)
    states.fit(source_latent[fit_rows])
    anchors, blocks = _select_anchors(
        source_latent,
        states.predict(source_latent),
        states.cluster_centers_,
        states.predict(predicted_latent),
        anchor_rng,
    )

    neighbors = NearestNeighbors(n_neighbors=n_neighbors).fit(source_positions)
    anchor_positions = source_positions[anchors]
    nearby = neighbors.kneighbors(anchor_positions, return_distance=False)
    neighborhood_latent = source_latent[nearby].mean(axis=1)
    latent_scale = np.maximum(source_latent.std(axis=0), 1.0)
    assignment = np.empty(len(anchors), dtype=int)
    for rows in blocks:
        queries = predicted_latent[rows].astype(float)
        profiles = neighborhood_latent[rows].astype(float)
        queries = (queries - queries.mean(axis=0)) / latent_scale
        profiles = (profiles - profiles.mean(axis=0)) / latent_scale
        _, matched = linear_sum_assignment(cdist(queries, profiles, metric="sqeuclidean"))
        assignment[rows] = rows[matched]

    source_radius = _rms_radius(source_positions[np.asarray(source_cardiomyocytes, dtype=bool)])
    previous_radius = _rms_radius(previous_positions[np.asarray(previous_cardiomyocytes, dtype=bool)])
    if previous_radius <= 0 or not np.isfinite(previous_radius + source_radius):
        raise ValueError("Growth extrapolation requires valid cardiomyocyte radii at both stages.")
    elapsed = (target_day - source_day) / (source_day - previous_day)
    factor = np.clip(1 + growth_strength * elapsed * (source_radius / previous_radius - 1), 0.8, 2.0)
    centered = anchor_positions - anchor_positions.mean(axis=0)
    return (centered * factor).astype(np.float32)[assignment]
