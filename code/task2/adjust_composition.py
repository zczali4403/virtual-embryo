"""Resample translated profiles by cell type and thin their predicted molecule counts."""

import numpy as np
from scipy import sparse


def _type_targets(labels, size):
    """Allocate integer quotas by largest remainder, breaking ties by label."""
    types, counts = np.unique(labels, return_counts=True)
    if not len(types):
        return {}
    products = counts * size
    quotas, remainders = np.divmod(products, counts.sum())
    by_remainder = np.argsort(-remainders, kind="stable")
    quotas[by_remainder[:size - quotas.sum()]] += 1
    return dict(zip(types, quotas))


def composition_donors(broad_types, subtypes, reference_broad_types, reference_subtypes,
                       *, rng, cardiomyocyte_type="Cardiomyocytes"):
    """Return a donor row per output cell. Index expression and counts with the same rows.

    Use the reference labels for broad-type and cardiomyocyte subtype proportions.
    For each other broad type, preserve the subtype mix in the translated cells.
    Labels must align rowwise within each input.
    """
    broad = np.asarray(broad_types)
    fine = np.asarray(subtypes)
    ref_broad = np.asarray(reference_broad_types)
    ref_fine = np.asarray(reference_subtypes)
    if broad.ndim != 1 or fine.shape != broad.shape or not broad.size:
        raise ValueError("Supply one broad type and subtype per predicted cell")
    if ref_broad.ndim != 1 or ref_fine.shape != ref_broad.shape or not ref_broad.size:
        raise ValueError("Supply one broad type and subtype per reference cell")

    targets = _type_targets(ref_broad, len(broad))
    groups = np.unique(broad)
    if set(targets).difference(groups):
        raise ValueError("Reference broad types must be represented among the predicted cells")

    keep = np.zeros(len(broad), dtype=bool)
    extra_donors = []
    for group in groups:
        members = broad == group
        if group == cardiomyocyte_type:
            mix = ref_fine[ref_broad == group]
        else:
            mix = fine[members]
        for subtype, target in _type_targets(mix, targets.get(group, 0)).items():
            pool = rng.permutation(np.flatnonzero(members & (fine == subtype)))
            keep[pool[:target]] = True
            if target > len(pool):
                if not len(pool):
                    raise ValueError(f"No predicted donor for {group} / {subtype}")
                extra_donors.extend(np.resize(pool, target - len(pool)))

    # Retained profiles keep their positions in the row order. Fill the remaining
    # slots by shuffling the extra copies of underrepresented groups.
    donors = np.arange(len(broad))
    donors[~keep] = rng.permutation(extra_donors)
    return donors


def thin_counts(counts, retention_probability, *, rng):
    """Return retained integer counts and log-normalized expression as CSR matrices.

    Each molecule is retained independently with the supplied probability.
    """
    counts = counts.toarray() if sparse.issparse(counts) else np.asarray(counts)
    if counts.ndim != 2 or not np.issubdtype(counts.dtype, np.integer):
        raise ValueError("Expected a cell-by-gene matrix of nonnegative integer counts")
    retained = rng.binomial(counts, retention_probability).astype(counts.dtype, copy=False)
    depth = retained.sum(axis=1, keepdims=True)
    if np.any(depth == 0):
        raise ValueError("Each cell must retain at least one molecule for depth normalization")
    expression = np.log1p(retained * (10_000.0 / depth)).astype(np.float32)
    return sparse.csr_matrix(retained), sparse.csr_matrix(expression)
