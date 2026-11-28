"""Reconstruct an intermediate embryo layout from two measured spatial stages.

The right-handed PCA normalization in canonical() follows VECKIT.
"""

import numpy as np
import ot
from scipy import sparse
from scipy.optimize import linear_sum_assignment
from scipy.sparse.csgraph import laplacian, minimum_spanning_tree, shortest_path
from scipy.sparse.linalg import spsolve
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.neighbors import NearestNeighbors


def rms_radius(points):
    return np.sqrt(np.mean(np.sum((points - points.mean(0)) ** 2, axis=1)))


def restore_layout_scale(points, original):
    centered = points - points.mean(0)
    return centered * (rms_radius(original) / rms_radius(centered)) + original.mean(0)


def support_template(early, late, early_points, late_points, supported, count, fraction, rng):
    early_points = (early_points - early_points.mean(0)) / rms_radius(early_points)
    late_points = (late_points - late_points.mean(0)) / rms_radius(late_points)
    early_signal = early[:, supported]
    late_signal = late[:, supported]
    early_centroids = early_signal.T @ early_points / early_signal.sum(0)[:, None]
    late_centroids = late_signal.T @ late_points / late_signal.sum(0)[:, None]

    left, _, right_t = np.linalg.svd(late_centroids.T @ early_centroids)
    handedness = np.eye(3)
    handedness[-1, -1] = np.sign(np.linalg.det(left @ right_t))
    late_points = late_points @ (left @ handedness @ right_t)

    early_sample = early_points[rng.choice(len(early_points), count, replace=False)]
    late_sample = late_points[rng.choice(len(late_points), count, replace=False)]
    early_sample -= early_sample.mean(0)
    late_sample -= late_sample.mean(0)
    _, matching = linear_sum_assignment(cdist(early_sample, late_sample, "sqeuclidean"))
    take_late = rng.random(count) < fraction
    template = early_sample.copy()
    template[take_late] = late_sample[matching[take_late]]
    return template


def regional_expression(expression, points, seed):
    """Pool expression into spatial regions and measure distances along their graph."""
    points = (points - points.mean(0)) / rms_radius(points)
    regions = MiniBatchKMeans(n_clusters=64, n_init=5, batch_size=1024, random_state=seed).fit(points)
    labels = regions.labels_
    counts = np.bincount(labels, minlength=64)
    mass = np.zeros((64, expression.shape[1]))
    np.add.at(mass, labels, expression)
    means = mass / np.maximum(counts[:, None], 1)
    variation = np.average((means - expression.mean(0)) ** 2, axis=0, weights=counts)
    variation /= np.maximum(expression.var(0), 0.01)

    distance = cdist(regions.cluster_centers_, regions.cluster_centers_)
    neighbors = np.argsort(distance, axis=1)[:, 1:7]
    graph = np.zeros_like(distance)
    np.put_along_axis(graph, neighbors, np.take_along_axis(distance, neighbors, axis=1), axis=1)
    graph = np.maximum(graph, graph.T)
    tree = minimum_spanning_tree(distance).toarray()
    graph = np.maximum(graph, np.maximum(tree, tree.T))
    ground = shortest_path(sparse.csr_matrix(graph), directed=False)
    ground /= np.median(ground[ground > 0])
    return mass, ground, variation


def gene_distances(mass, ground):
    """Earth mover's distances between genes' expression distributions over regions."""
    probability = mass / mass.sum(0)
    distance = np.zeros((mass.shape[1], mass.shape[1]))
    for row in range(len(distance)):
        for col in range(row):
            value = ot.emd2(probability[:, row].copy(), probability[:, col].copy(),
                            ground, numItermax=50_000, numThreads=1)
            distance[row, col] = distance[col, row] = value
    positive = distance[distance > 0]
    if positive.size:
        distance /= max(float(np.median(positive)), 1e-8)
    return distance


def spatial_programs(early, late, early_points, late_points, supported, fraction, seed):
    early_mass, early_ground, early_variation = regional_expression(early, early_points, seed)
    late_mass, late_ground, late_variation = regional_expression(late, late_points, seed)
    quality = np.sqrt(np.maximum(early_variation, 0) * np.maximum(late_variation, 0))
    quality[~supported] = -1
    selected = np.argsort(-quality, kind="stable")[:min(128, int(supported.sum()))]

    distance = ((1 - fraction) * gene_distances(early_mass[:, selected], early_ground)
                + fraction * gene_distances(late_mass[:, selected], late_ground))
    affinity = np.exp(-distance ** 2 / 2)
    degree = np.sqrt(affinity.sum(1))
    _, vectors = np.linalg.eigh(affinity / degree[:, None] / degree[None, :])
    embedding = vectors[:, -13:-1]
    embedding /= np.maximum(np.linalg.norm(embedding, axis=1, keepdims=True), 1e-8)
    labels = KMeans(n_clusters=12, n_init=20, random_state=seed).fit_predict(embedding)
    scale = np.maximum(np.r_[early[:, selected], late[:, selected]].std(0), 0.5)
    weights = np.zeros((early.shape[1], 12))
    weights[selected, labels] = 1 / scale
    weights /= np.maximum((weights > 0).sum(0, keepdims=True), 1)
    return weights


def canonical(points):
    points = np.asarray(points, dtype=float)
    centered = points - points.mean(0)
    radius = np.sqrt((centered ** 2).sum(1).mean())
    _, _, axes = np.linalg.svd(centered - centered.mean(0), full_matrices=False)
    if np.linalg.det(axes) < 0:
        axes[-1] *= -1
    return (centered @ axes.T) / radius


def match_layout(original, template):
    source, target = canonical(original), canonical(template)
    # PCA axes have arbitrary signs. Compare the four right-handed orientations.
    orientations = []
    for signs in ((1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)):
        oriented = target * np.asarray(signs)
        distances = NearestNeighbors(n_neighbors=1).fit(oriented).kneighbors(source)[0]
        orientations.append((float(np.mean(distances ** 2)), oriented))
    _, best = min(orientations, key=lambda item: item[0])
    _, matching = linear_sum_assignment(cdist(source, best, "sqeuclidean"))
    _, _, axes = np.linalg.svd(original - original.mean(0), full_matrices=False)
    if np.linalg.det(axes) < 0:
        axes[-1] *= -1
    return restore_layout_scale(best[matching] @ axes, original)


def smooth_displacements(expression, original, target, weights, regularization):
    neighbors = NearestNeighbors(n_neighbors=16).fit(original).kneighbors(original, return_distance=False)[:, 1:]
    features = expression @ weights
    features /= np.maximum(np.linalg.norm(features, axis=1, keepdims=True), 1e-9)
    similarity = np.einsum("ij,ikj->ik", features, features[neighbors])
    distance = np.maximum(1 - similarity, 0)
    positive = distance[distance > 1e-8]
    bandwidth = max(float(np.median(positive)), 1e-4) if positive.size else 1e-4
    edge_weight = 0.25 + 0.75 * np.exp(-distance / bandwidth)
    edge_weight /= edge_weight.mean()
    edge_weight /= neighbors.shape[1]
    edges = np.repeat(np.arange(len(original)), neighbors.shape[1]), neighbors.ravel()
    graph = sparse.csr_matrix((edge_weight.ravel(), edges), shape=(len(original), len(original)))
    smoothing = laplacian((graph + graph.T) / 2)
    system = sparse.eye(len(original), format="csc") + regularization * smoothing
    displacement = spsolve(system, target - original)
    return restore_layout_scale(original + displacement, original).astype(np.float32)


def interpolate_space(early_expression, early_positions, late_expression, late_positions,
                      expression, initial_positions, *, fraction, seed, regularization=10.0):
    """Return new 3D positions in the original prediction's cell order.

    Supply nonnegative cell-by-gene matrices on the same ordered gene panel.
    Each position matrix is cell-by-3 in the row order of its expression matrix.
    The endpoint stages need at least 64 cells and 12 genes detected in at least
    50 cells of both stages. The initial layout needs at least 16 distinct cells
    and no more cells than either endpoint. Pass an integer seed for sampling
    and clustering; fraction is the target's relative time between the stages.
    """
    early, late, predicted = (
        x.toarray() if sparse.issparse(x) else np.asarray(x)
        for x in (early_expression, late_expression, expression)
    )
    early, late = early.astype(float, copy=False), late.astype(float, copy=False)
    early_points = np.asarray(early_positions, dtype=float)
    late_points = np.asarray(late_positions, dtype=float)
    original = np.asarray(initial_positions, dtype=np.float32)
    for values, points in ((early, early_points), (late, late_points), (predicted, original)):
        if values.ndim != 2 or points.shape != (len(values), 3) or values.shape[1] != early.shape[1]:
            raise ValueError("Expected aligned cell-by-gene matrices with one 3D point per row")
    if not 0 <= fraction <= 1 or regularization < 0:
        raise ValueError("fraction must be in [0, 1] and regularization must be nonnegative")
    supported = ((early > 0).sum(0) >= 50) & ((late > 0).sum(0) >= 50)
    if supported.sum() < 12:
        raise ValueError("At least 12 genes must be detected in 50 or more cells at both stages")
    template = support_template(early, late, early_points, late_points, supported, len(original),
                                fraction, np.random.default_rng(seed))
    weights = spatial_programs(early, late, early_points, late_points, supported, fraction, seed)
    target = match_layout(original, template)
    return smooth_displacements(predicted, original, target, weights, regularization)


# VECKIT license for the coordinate normalization above.
# MIT License
#
# Copyright (c) 2026 Virtual Embryo Challenge organizers
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
