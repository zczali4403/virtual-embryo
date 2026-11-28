"""Match nuclear RNA cells to unpaired MERFISH references on a shared gene panel."""

import numpy as np
from sklearn.decomposition import PCA


def _sample_indices(size, limit, rng):
    if size <= limit:
        return np.arange(size)
    return np.sort(rng.choice(size, limit, replace=False))


def _nearest(query, reference, indices, k):
    count = min(k, len(indices))
    matches = np.empty((len(query), k), dtype=np.int32)
    keys = np.ascontiguousarray(reference.T)
    for start in range(0, len(query), 128):
        similarity = query[start:start + 128] @ keys
        candidates = np.argpartition(-similarity, count - 1, axis=1)[:, :count]
        scores = np.take_along_axis(similarity, candidates, axis=1)
        order = np.argsort(-scores, axis=1, kind="stable")
        ranked = indices[np.take_along_axis(candidates, order, axis=1)]
        if count < k:
            ranked = np.tile(ranked, (1, int(np.ceil(k / count))))[:, :k]
        matches[start:start + len(similarity)] = ranked
    return matches


def build_neighbors(rna_expression, merfish_expression, rna_labels, merfish_labels,
                    compatible_labels, rng, *, fit_limit, per_label_limit,
                    fallback_exclusions=None, k=24, pca_seed=None):
    """Return indices into MERFISH for each RNA cell, using panel-normalized log expression.

    Fit gene scaling separately by assay and PCA on equal numbers from each assay.
    Rank candidate cells by cosine similarity in the variance-weighted PCA space.
    Each annotation mapping takes an RNA label to a collection of MERFISH labels.
    When a compatible population is unavailable, search all candidates except
    any listed in fallback_exclusions for that RNA label. Set pca_seed to control
    randomized PCA independently of cell sampling. By default it is drawn from rng.
    """
    rna_labels = np.asarray(rna_labels, dtype=str)
    merfish_labels = np.asarray(merfish_labels, dtype=str)
    fallback_exclusions = fallback_exclusions or {}
    if rna_expression.shape[1] != merfish_expression.shape[1]:
        raise ValueError("Both assays must use the same ordered gene panel")
    if len(rna_expression) != len(rna_labels) or len(merfish_expression) != len(merfish_labels):
        raise ValueError("Each expression row needs a corresponding assay label")
    if min(len(rna_labels), len(merfish_labels), rna_expression.shape[1]) < 2:
        raise ValueError("Each assay needs at least two cells and two shared genes")
    if min(fit_limit, per_label_limit, k) < 1 or k > len(merfish_labels):
        raise ValueError("Invalid reference sampling limit or neighbor count")

    rna_fit = np.asarray(rna_expression[_sample_indices(len(rna_labels), fit_limit, rng)], np.float32)
    merfish_fit = np.asarray(merfish_expression[_sample_indices(len(merfish_labels), fit_limit, rng)], np.float32)
    support = np.minimum((rna_fit > 0).mean(0), (merfish_fit > 0).mean(0)).astype(np.float32)
    weight = np.sqrt(support / (support + 0.015))

    def scale(values, fit):
        factor = weight / np.maximum(fit.std(0), 0.20)
        return np.clip((values - fit.mean(0)) * factor, -5, 5).astype(np.float32)

    n_fit = min(len(rna_fit), len(merfish_fit))
    fit = np.concatenate([
        scale(values[_sample_indices(len(values), n_fit, rng)], values)
        for values in (rna_fit, merfish_fit)
    ])
    pools = []
    for label in np.unique(merfish_labels):
        rows = np.flatnonzero(merfish_labels == label)
        pools.append(rows[_sample_indices(len(rows), per_label_limit, rng)])
    pool = np.concatenate(pools)
    pool_labels = merfish_labels[pool]

    if pca_seed is None:
        pca_seed = int(rng.integers(2**31))
    pca = PCA(n_components=min(40, len(fit) - 1, fit.shape[1]), svd_solver="randomized",
              random_state=pca_seed).fit(fit)
    pca_weight = np.maximum(pca.explained_variance_, 1e-4) ** -0.20

    def project(values):
        scores = pca.transform(values) * pca_weight
        return scores / np.maximum(np.linalg.norm(scores, axis=1, keepdims=True), 1e-6)

    query = project(scale(rna_expression, rna_fit))
    reference = project(scale(merfish_expression[pool], merfish_fit))
    matches = np.empty((len(query), k), dtype=np.int32)
    for label in np.unique(rna_labels):
        rows = np.flatnonzero(rna_labels == label)
        allowed = np.isin(pool_labels, compatible_labels.get(label, ()))
        if not allowed.any():
            allowed = ~np.isin(pool_labels, fallback_exclusions.get(label, ()))
        if not allowed.any():
            raise ValueError(f"No MERFISH candidates for RNA label {label}")
        matches[rows] = _nearest(query[rows], reference[allowed], pool[allowed], k)
    return matches


def calibration_rows(rna_labels, merfish_labels, compatible_labels, rng, *, limit=None):
    """Sample independent assay rows with identical compatible lineage composition.

    Combine RNA labels that refer to the same MERFISH lineage. For each group,
    sample as many cells as the smaller population in the two assays supplies.
    """
    groups = {}
    for label, targets in compatible_labels.items():
        groups.setdefault(tuple(sorted(targets)), []).append(label)
    rna, merfish = [], []
    for targets, sources in groups.items():
        src = np.flatnonzero(np.isin(rna_labels, sources))
        dst = np.flatnonzero(np.isin(merfish_labels, targets))
        n = min(len(src), len(dst))
        if n:
            rna.append(rng.choice(src, n, replace=False))
            merfish.append(rng.choice(dst, n, replace=False))
    if not rna:
        raise ValueError("Calibration requires at least one shared lineage")
    src, dst = np.concatenate(rna), np.concatenate(merfish)
    if limit is not None:
        ix = rng.choice(len(src), min(limit, len(src)), replace=False)
        src, dst = src[ix], dst[ix]
    return src, dst
