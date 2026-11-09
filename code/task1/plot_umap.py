#!/usr/bin/env python3
"""General-purpose Scanpy UMAP for expression, latent, or saved coordinates.

Expression: log1p input (or explicitly counts) -> shared genes -> HVG2000 ->
scale/clip10 -> PCA30 -> neighbors -> UMAP. Latent: selected X/obsm -> neighbors
-> UMAP directly, with no normalization, HVG selection, scaling or PCA.
All cells are retained. Labels are used only for coloring. No batch correction.
Multiple latent inputs MUST already belong to the same model/coordinate space.
The saved umap.h5ad contains coordinates/features, NOT gene expression.
Named E/P stages use a chronological plasma gradient by default (ordered stages,
not elapsed days); mixed/unknown stages remain gray. Existing coordinates can be
recolored without refitting the embedding.
For mixed input scales, --input-scales assigns counts/log1p per file.
--obs-filters optionally selects COLUMN=VALUE per file (use '-' for no filter).
--stages assigns an explicit stage per input when that metadata is absent;
existing nonmissing stage labels must agree, so observations are never relabeled.
For a joint multi-source file, --dataset-key uses an existing obs column as the
plotting dataset, and --celltype-key selects the canonical cell-type annotation.
These metadata aliases never change features or influence the fitted UMAP.
--embedding-filter COLUMN=VALUE selects cells from saved coordinates without
refitting; repeat it for AND conditions. Selected coordinates are saved in a
separate output directory, leaving the full embedding unchanged.
"""
import argparse
from contextlib import contextmanager
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import re
import tempfile
import threading
import time

@contextmanager
def progress(message):
    start = time.monotonic()
    event = threading.Event()
    print(message, flush=True)
    def heartbeat():
        while not event.wait(30):
            print(f"  {message}: {(time.monotonic()-start)/60:.1f} min", flush=True)
    thread = threading.Thread(target=heartbeat, daemon=True)
    thread.start()
    try:
        yield
    finally:
        event.set()
        thread.join()
        print(f"  Finished in {time.monotonic()-start:.1f}s", flush=True)


def identity(path):
    stat = path.stat()
    return dict(path=str(path.resolve()), bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)


def load_inputs(args, report):
    import anndata as ad
    from anndata.io import read_elem
    import h5py
    import numpy as np
    import pandas as pd
    from scipy import sparse
    import scanpy as sc

    labels = args.labels or [p.stem for p in args.inputs]
    if len(labels) != len(args.inputs) or len(set(labels)) != len(labels):
        raise ValueError("Provide one unique --labels value for each input")
    if len({p.resolve() for p in args.inputs}) != len(args.inputs):
        raise ValueError("The same input file was supplied more than once")
    scales = args.input_scales or [args.input_scale] * len(args.inputs)
    filters = args.obs_filters or ['-'] * len(args.inputs)
    stages = getattr(args, 'stages', None) or [None] * len(args.inputs)
    if len(scales) != len(args.inputs) or len(filters) != len(args.inputs):
        raise ValueError("Provide one input scale/filter per file, in input order")
    parts, source_info = [], []
    latent_dim = None
    for path, label, input_scale, obs_filter, supplied_stage in zip(args.inputs, labels, scales, filters, stages):
        stamp = identity(path)
        with progress(f"Loading {label}"):
            with h5py.File(path, "r") as handle:
                obs = read_elem(handle["obs"])
                if args.representation == "latent":
                    node = handle["X"] if args.latent_key == "X" else handle["obsm"][args.latent_key]
                    x = read_elem(node)
                    if sparse.issparse(x):
                        x = x.toarray()
                    x = np.asarray(x, dtype=np.float32)
                    if x.ndim != 2:
                        raise ValueError(f"Latent must be a 2D matrix: {path}")
                    if latent_dim is not None and latent_dim != x.shape[1]:
                        raise ValueError("Latent dimensions differ between inputs")
                    latent_dim = x.shape[1]
                    var = pd.DataFrame(index=[f"latent_{i+1:03d}" for i in range(latent_dim)])
                else:
                    var = read_elem(handle["var"])
                    x = read_elem(handle["layers"][args.layer] if args.layer else handle["X"])
                    x = sparse.csr_matrix(x, dtype=np.float32)
                    x.sum_duplicates()
                    x.eliminate_zeros()
                    x.sort_indices()
            if x.shape != (len(obs), len(var)) or not obs.index.is_unique or not var.index.is_unique:
                raise ValueError(f"Invalid dimensions, duplicate cells or duplicate features: {path}")
            input_cells = len(obs)
            filter_info = None
            if obs_filter != '-':
                if '=' not in obs_filter:
                    raise ValueError("Use COLUMN=VALUE for each --obs-filters entry, or '-' for no filter")
                column, value = obs_filter.split('=', 1)
                if column not in obs or not column or not value:
                    raise ValueError(f"Invalid/missing filter column: {obs_filter} in {path}")
                selected = obs[column].astype('string').eq(value).fillna(False).to_numpy(dtype=bool)
                obs = obs.loc[selected].copy()
                x = x[selected].copy()
                filter_info = dict(column=column, value=value)
                print(f"  Selected {len(obs):,}/{input_cells:,} cells: {obs_filter}", flush=True)
            if len(obs) == 0:
                raise ValueError(f"No cells in {path}")
            values = x.data if sparse.issparse(x) else x
            if not np.isfinite(values).all():
                raise ValueError(f"Non-finite input: {path}")
            if args.representation == "expression" and values.size and values.min() < 0:
                raise ValueError("Expression must be nonnegative; centered/scaled data are not log1p input")
            if {"umap_dataset", "umap_original_cell_id"}.intersection(obs.columns):
                raise ValueError("Reserved UMAP columns already exist; use --embedding to replot saved coordinates")
            obs = obs.copy()
            if supplied_stage is not None:
                if 'stage' in obs:
                    known = obs['stage'].dropna().astype(str)
                    if not known.eq(supplied_stage).all():
                        raise ValueError(f'Supplied stage {supplied_stage} conflicts with existing stage metadata in {path}')
                obs['stage'] = supplied_stage
            dataset_key = getattr(args, 'dataset_key', None)
            celltype_key = getattr(args, 'celltype_key', None)
            if dataset_key:
                if dataset_key not in obs or obs[dataset_key].isna().any():
                    raise ValueError(f"Missing dataset annotation: {dataset_key} in {path}")
                obs['umap_dataset'] = obs[dataset_key].astype(str)
            else:
                obs["umap_dataset"] = label
            if celltype_key:
                if celltype_key not in obs:
                    raise ValueError(f"Missing cell-type annotation: {celltype_key} in {path}")
                if celltype_key != 'celltype' and 'celltype' in obs:
                    if 'umap_input_celltype' in obs:
                        raise ValueError('Reserved backup column umap_input_celltype already exists')
                    obs['umap_input_celltype'] = obs['celltype'].copy()
                obs['celltype'] = obs[celltype_key].copy()
            obs["umap_original_cell_id"] = obs.index.astype(str)
            obs.index = pd.Index([f"{label}::{name}" for name in obs.index])
            part = ad.AnnData(x, obs=obs, var=var)
            if args.representation == "expression" and input_scale == "counts":
                if values.size and not np.allclose(values, np.rint(values), rtol=0, atol=1e-5):
                    raise ValueError(f"--input-scale counts received non-integer values: {path}")
                # Normalize on each original full gene panel, BEFORE intersection.
                if (np.asarray(part.X.sum(axis=1)).ravel() <= 0).any():
                    raise ValueError(f"Empty count cell cannot be normalized: {path}")
                sc.pp.normalize_total(part, target_sum=args.target_sum)
                sc.pp.log1p(part)
            parts.append(part)
            source_info.append(dict(**stamp, label=label, cells=part.n_obs, input_cells=input_cells,
                                    input_features=part.n_vars, obs_filter=filter_info,
                                    dataset_key=dataset_key, celltype_key=celltype_key,
                                    supplied_stage=supplied_stage,
                                    dataset_cells=obs.umap_dataset.value_counts().astype(int).to_dict(),
                                    input_scale=input_scale if args.representation == 'expression' else 'latent',
                                    normalized=input_scale == 'counts' and args.representation == 'expression'))
            del values, x
    common = parts[0].var_names
    for part in parts[1:]:
        common = common[common.isin(part.var_names)]
    if len(common) < 3:
        raise ValueError("Fewer than three shared genes/features")
    parts = [part[:, common].copy() for part in parts]
    data = ad.concat(parts, join="outer", merge=None) if len(parts) > 1 else parts[0]
    data = data[:, common].copy()
    dataset_labels = (data.obs.umap_dataset.astype(str).drop_duplicates().tolist()
                      if getattr(args, 'dataset_key', None) else labels)
    data.obs["umap_dataset"] = pd.Categorical(data.obs.umap_dataset, categories=dataset_labels, ordered=True)
    if data.n_obs < 4 or not data.obs_names.is_unique:
        raise ValueError("Need at least four uniquely identified cells")
    report.update(inputs=source_info, cells=data.n_obs, shared_input_features=data.n_vars,
                  all_cells_retained=all(item['cells'] == item['input_cells'] for item in source_info),
                  all_selected_cells_retained=True, annotations_used_for_fit=False, batch_correction=False)
    print(f"Joint input: {data.n_obs:,} cells x {data.n_vars:,} shared features", flush=True)
    return data


def fit_umap(args, report):
    import anndata as ad
    import numpy as np
    import pandas as pd
    import scanpy as sc
    from scipy import sparse
    from pynndescent import PyNNDescentTransformer

    class ScanpyNNTransformer(PyNNDescentTransformer):
        # PyNNDescent 0.7 returns csr_array; Scanpy 1.11 expects getnnz().
        # Preserve graph entries, including the explicitly stored self distances.
        def fit_transform(self, X, y=None, **fit_params):
            return sparse.csr_matrix(super().fit_transform(X, y, **fit_params))
    data = load_inputs(args, report)
    if args.representation == "expression":
        with progress("Selecting HVGs and scaling expression"):
            sc.pp.filter_genes(data, min_cells=args.min_cells)
            report["genes_passing_min_cells"] = data.n_vars
            if data.n_vars < 3:
                raise ValueError("Too few genes after min_cells filtering")
            if args.n_hvg > 0:
                sc.pp.highly_variable_genes(data, flavor="seurat", n_top_genes=min(args.n_hvg, data.n_vars))
                data = data[:, data.var.highly_variable].copy()
            report["selected_genes"] = data.var_names.tolist()
            report["selected_gene_count"] = data.n_vars
            # Dense only after feature selection, not for the full input panel.
            data.X = data.X.toarray() if hasattr(data.X, "toarray") else np.asarray(data.X)
            sc.pp.scale(data, zero_center=True, max_value=args.clip)
        n_pcs = min(args.n_pcs, data.n_obs-1, data.n_vars-1)
        with progress(f"PCA ({n_pcs} components)"):
            sc.pp.pca(data, n_comps=n_pcs, svd_solver="arpack", random_state=args.seed, mask_var=None)
        features = np.asarray(data.obsm["X_pca"], dtype=np.float32)
        report["pca_variance_ratio"] = data.uns["pca"]["variance_ratio"].astype(float).tolist()
        report["pca_explained_variance_total"] = float(sum(report["pca_variance_ratio"]))
        report["actual_n_pcs"] = n_pcs
        feature_names = [f"PC{i+1:02d}" for i in range(n_pcs)]
        print(f"PCA explained variance on selected scaled genes: {100*report['pca_explained_variance_total']:.2f}%", flush=True)
    else:
        features = np.asarray(data.X, dtype=np.float32)
        feature_names = data.var_names.tolist()
        report.update(actual_n_pcs=None, selected_gene_count=None, latent_dimensions=features.shape[1],
                      latent_preprocessing="none: no scaling, PCA, normalization or HVG selection")
    coords = ad.AnnData(features.copy(), obs=data.obs.copy(), var=pd.DataFrame(index=feature_names))
    del data
    if not np.isfinite(coords.X).all():
        raise ValueError("Non-finite PCA or latent features")
    n_neighbors = min(args.neighbors, coords.n_obs-1)
    with progress(f"Scanpy neighbors (k={n_neighbors}, {coords.n_vars} dimensions)"):
        # Explicit X avoids Scanpy automatically fitting another PCA for latent >50D.
        transformer = ScanpyNNTransformer(n_neighbors=n_neighbors, metric=args.metric,
                                          random_state=args.seed, n_jobs=args.threads)
        sc.pp.neighbors(coords, n_neighbors=n_neighbors, use_rep="X", metric=args.metric,
                        random_state=args.seed, transformer=transformer)
    with progress("Scanpy UMAP"):
        sc.tl.umap(coords, min_dist=args.min_dist, spread=1.0, random_state=args.seed, maxiter=args.epochs)
    if coords.obsm["X_umap"].shape != (coords.n_obs, 2) or not np.isfinite(coords.obsm["X_umap"]).all():
        raise ValueError("Invalid UMAP coordinates")
    report["actual_neighbors"] = n_neighbors
    coords.uns.clear()
    coords.obsp.clear()
    # The compact file is for plotting only, not expression or a submission.
    coords.write_h5ad(args.output_dir / "umap.h5ad", compression="gzip")
    return coords


def distinct_colors(n):
    """Deterministic maximin palette in CIELAB, avoiding pale white-like colors."""
    import numpy as np
    from matplotlib.colors import to_hex, to_rgb
    def lab(rgb):
        linear = np.where(rgb <= .04045, rgb/12.92, ((rgb+.055)/1.055)**2.4)
        xyz = linear @ np.array([[.4124564,.3575761,.1804375], [.2126729,.7151522,.0721750], [.0193339,.1191920,.9503041]]).T
        xyz /= np.array([.95047, 1., 1.08883])
        f = np.where(xyz > (6/29)**3, np.cbrt(xyz), xyz/(3*(6/29)**2)+4/29)
        return np.column_stack((116*f[:,1]-16, 500*(f[:,0]-f[:,1]), 200*(f[:,1]-f[:,2])))
    seeds = ["#2878B5", "#D77D22", "#398B76", "#C43B4D", "#7851A9", "#745025"]
    chosen = [np.array(to_rgb(c)) for c in seeds[:n]]
    grid = np.linspace(.03, .96, 20)
    rgb = np.array(np.meshgrid(grid, grid, grid)).reshape(3, -1).T
    labs = lab(rgb)
    valid = (labs[:,0]>30) & (labs[:,0]<73) & (np.linalg.norm(labs[:,1:],axis=1)>35)
    rgb, labs = rgb[valid], labs[valid]
    while len(chosen) < n:
        d = ((labs[:,None,:]-lab(np.array(chosen))[None,:,:])**2).sum(2).min(1)
        chosen.append(rgb[int(d.argmax())])
    return [to_hex(color) for color in chosen]


def ordered_stage_values(field):
    """Ordinal E/P scale, without inventing a gestational age for birth.

    Equivalent labels such as E7 and E7.0 share a color. Only unambiguous E/P
    labels are placed on the color scale; unknown/mixed labels remain NaN.
    Stage spacing is ordinal, not proportional to elapsed developmental time.
    """
    import numpy as np
    labels = field.astype('string').fillna('Unannotated').to_numpy(dtype=str)
    parsed = {}
    for label in np.unique(labels):
        match = re.fullmatch(r'([EP])\s*(\d+(?:\.\d+)?)', label.strip().upper())
        if match:
            day = float(match.group(2))
            if math.isfinite(day):
                parsed[label] = (0 if match.group(1) == 'E' else 1, day)
    ordered = sorted(set(parsed.values()))
    if not ordered:
        raise ValueError('No unambiguous E/P stage labels; use --stage-columns with '
                         'no values to treat this column as categorical instead')
    rank = {key: i for i, key in enumerate(ordered)}
    mapping = {label: rank[key] for label, key in parsed.items()}
    values = np.asarray([mapping.get(label, np.nan) for label in labels], dtype=float)
    unknown, counts = np.unique(labels[~np.isfinite(values)], return_counts=True)
    tick_labels = [('E' if kind == 0 else 'P') + f'{day:g}' for kind, day in ordered]
    return values, dict(scale='chronological_stage_rank_not_elapsed_days',
                        ordered_labels=tick_labels, stage_positions=mapping,
                        unknown_labels=dict(zip(unknown.tolist(), counts.astype(int).tolist())),
                        unknown_cells=int((~np.isfinite(values)).sum()))


def label_celltypes(ax, xy, values, fontsize):
    """Label every present type near a representative observed point.

    Resolve text collisions in display coordinates; use leader lines when a
    label moves. Neither the cell coordinates nor the annotation are changed.
    """
    import numpy as np
    import matplotlib.patheffects as pe
    names = sorted(set(map(str, values)))
    anchors, counts, texts = [], [], []
    for name in names:
        points = xy[values == name]
        median = np.median(points, axis=0)
        anchor = points[np.square(points-median).sum(1).argmin()]
        anchors.append(anchor); counts.append(len(points))
        texts.append(ax.text(*anchor, name, fontsize=fontsize, color='#17263B',
            ha='center', va='center', zorder=20,
            path_effects=[pe.withStroke(linewidth=2.8, foreground='white')]))
    if not texts:
        return []
    ax.figure.canvas.draw()
    renderer = ax.figure.canvas.get_renderer()
    initial = ax.transData.transform(np.asarray(anchors))
    positions = initial.copy()
    boxes = [text.get_window_extent(renderer) for text in texts]
    widths = np.asarray([box.width+7 for box in boxes])
    heights = np.asarray([box.height+7 for box in boxes])
    area = ax.get_window_extent(renderer)
    for iteration in range(400):
        force = (initial-positions)*(.015 if iteration < 200 else 0.)
        overlaps = 0
        for i in range(len(texts)):
            for j in range(i):
                difference = positions[i]-positions[j]
                overlap = np.array([(widths[i]+widths[j])/2,
                                    (heights[i]+heights[j])/2])-np.abs(difference)
                if (overlap > 0).all():
                    overlaps += 1
                    axis = int(np.argmin(overlap))
                    direction = np.sign(difference[axis]) or (1 if i % 2 else -1)
                    shift = direction*(overlap[axis]+.5)*.55
                    force[i, axis] += shift; force[j, axis] -= shift
        positions += np.clip(force, -5., 5.)
        positions[:, 0] = np.clip(positions[:, 0], area.x0+widths/2+2, area.x1-widths/2-2)
        positions[:, 1] = np.clip(positions[:, 1], area.y0+heights/2+2, area.y1-heights/2-2)
        if iteration >= 200 and not overlaps:
            break
    locations = ax.transData.inverted().transform(positions)
    for text, anchor, location, displacement in zip(texts, anchors, locations, positions-initial):
        text.set_position(location)
        if np.linalg.norm(displacement) > 4:
            ax.annotate('', xy=anchor, xytext=location, zorder=19,
                        arrowprops=dict(arrowstyle='-', color='#657384', lw=.55, alpha=.8,
                                        shrinkA=5, shrinkB=2))
    return [dict(celltype=name, cells=count, anchor=anchor.tolist(), label_position=location.tolist())
            for name, count, anchor, location in zip(names, counts, anchors, locations)]


def plot_all(data, args, report):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import colormaps
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    from matplotlib.lines import Line2D
    import numpy as np
    import pandas as pd
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":11,
                         "text.color":"#263449", "axes.labelcolor":"#66788F",
                         "pdf.fonttype":42, "figure.facecolor":"white", "savefig.facecolor":"white"})
    xy = np.asarray(data.obsm["X_umap"])
    limits = [(float(xy[:,i].min()), float(xy[:,i].max())) for i in range(2)]
    order = np.random.default_rng(args.seed).permutation(data.n_obs)
    palettes = {}
    palette_path = getattr(args, 'palette_file', None)
    supplied_palettes = json.loads(palette_path.read_text()) if palette_path else {}
    facet_values = None
    if args.facet_by:
        if args.facet_by not in data.obs:
            raise KeyError(f"Missing facet column: {args.facet_by}")
        facet_values = data.obs[args.facet_by].astype("string").fillna("Unannotated")
    def categories(values):
        if isinstance(values.dtype, pd.CategoricalDtype):
            present = set(values.dropna().astype(str))
            names = [str(x) for x in values.cat.categories if str(x) in present]
        else:
            names = sorted(values.dropna().astype(str).unique())
        if values.isna().any() and "Unannotated" not in names:
            names.append("Unannotated")
        return names
    def decorate(ax):
        for axis, (low, high) in zip((ax.set_xlim, ax.set_ylim), limits):
            pad = max((high-low)*.035, .01)
            axis(low-pad, high+pad)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xticks([]); ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_xlabel("UMAP 1", labelpad=10)
        ax.set_ylabel("UMAP 2", labelpad=10)
    def save(fig, name):
        for suffix in ("png", "pdf"):
            fig.savefig(args.output_dir / f"{name}.{suffix}", dpi=args.dpi, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        print(f"Saved {name}.png / .pdf", flush=True)
    slug_names = set()
    for key in args.color:
        if key not in data.obs:
            raise KeyError(f"Color column not found: {key}. Available: {list(data.obs.columns)}")
        field = data.obs[key]
        numeric = pd.api.types.is_numeric_dtype(field.dtype) and not pd.api.types.is_bool_dtype(field.dtype)
        stage_color = key in args.stage_columns
        stage_info = None
        cmap = args.stage_cmap if stage_color else 'viridis'
        if stage_color and not numeric:
            values, stage_info = ordered_stage_values(field)
            numeric = True
        if numeric:
            if stage_info is None:
                values = pd.to_numeric(field).to_numpy(dtype=float, na_value=np.nan)
            finite = np.isfinite(values)
            if not finite.any():
                raise ValueError(f"No finite coloring values: {key}")
            vmin, vmax = float(values[finite].min()), float(values[finite].max())
            if vmin == vmax:
                vmin, vmax = vmin-.5, vmax+.5
            names, colors = [], {}
            if stage_color:
                report.setdefault('continuous_colors', {})[key] = dict(
                    cmap=cmap, vmin=vmin, vmax=vmax, unknown_color='#9AA3AD',
                    **(stage_info or {'scale': 'native_numeric_values',
                                     'unknown_cells': int((~finite).sum())}))
        else:
            names = categories(field)
            if len(names) > 100:
                raise ValueError(f"Too many categorical values to plot: {key} ({len(names)})")
            colors = dict(zip(names, distinct_colors(len(names))))
            if key in supplied_palettes:
                missing = set(names)-set(supplied_palettes[key])
                if missing:
                    raise ValueError(f'Missing colors for {key}: {sorted(missing)}')
                colors = {name: supplied_palettes[key][name] for name in names}
            values = field.astype("string").fillna("Unannotated").to_numpy()
            palettes[key] = colors
        label = {"umap_dataset":"Dataset", "celltype":getattr(args, 'celltype_label', 'Cell Type')}.get(key, key.replace("_", " ").title())
        slug = re.sub(r"[^a-z0-9_]+", "_", "dataset" if key == "umap_dataset" else key.lower()).strip("_")
        if not slug or slug in slug_names:
            raise ValueError("Color column names produce ambiguous output filenames")
        slug_names.add(slug)
        facet_names = categories(data.obs[args.facet_by]) if args.facet_by else []
        if len(facet_names) > 24:
            raise ValueError("Too many facet groups; choose a categorical --facet-by column")
        layouts = [(None, f"umap_{slug}")]
        if 1 < len(facet_names) <= 24 and key != args.facet_by:
            facet_slug = re.sub(r"[^a-z0-9_]+", "_", args.facet_by.removeprefix('umap_').lower()).strip("_")
            if not facet_slug:
                raise ValueError("Facet column name produces an empty output filename")
            layouts.append((facet_names, f"umap_{slug}_by_{facet_slug}"))
        for facets, filename in layouts:
            panel_count = len(facets) if facets else 1
            cols = min(args.ncols, panel_count)
            rows = math.ceil(panel_count/cols)
            width = max(8.5 if len(names)<15 else 12.5, cols*5.5)
            legend_cols = min(len(names), 5 if width>14 else 4) if names else 1
            legend_height = max(.45, math.ceil(len(names)/legend_cols)*.26+.25) if names else .5
            if stage_color:
                legend_height = 1.05
            fig = plt.figure(figsize=(width, rows*5.4+legend_height+1.1+.6*(rows-1)))
            # A short, single-row figure needs extra room between its two-line
            # heading and facet titles, including annotation-provenance labels.
            top = (.84 if rows == 1 else .88) if getattr(args, 'title', None) else .91
            grid = fig.add_gridspec(rows+2, cols, height_ratios=[5.4]*rows+[.45,legend_height],
                                   hspace=.32 if rows>1 else .16, wspace=.08,
                                   left=.045, right=.98, top=top, bottom=.025)
            title = (f'{args.title}\nColored by {label}' if getattr(args, 'title', None)
                     else f'UMAP by {label}')
            fig.suptitle(title, fontsize=20, fontweight="bold", y=.985)
            for i in range(panel_count):
                ax = fig.add_subplot(grid[i//cols, i%cols])
                mask = np.ones(data.n_obs,dtype=bool) if facets is None else facet_values.eq(facets[i]).to_numpy()
                if facets:
                    ax.scatter(xy[order,0],xy[order,1],s=.8,c="#DCE1E6",alpha=.22,linewidths=0,rasterized=True)
                    ax.set_title(facets[i], fontsize=15, fontweight="bold", pad=14)
                indices = order[mask[order]]
                if numeric:
                    if stage_color:
                        unknown = indices[~np.isfinite(values[indices])]
                        ax.scatter(xy[unknown,0],xy[unknown,1],s=args.point_size,c='#9AA3AD',
                                   alpha=.85,linewidths=0,rasterized=True)
                    indices = indices[np.isfinite(values[indices])]
                    artist = ax.scatter(xy[indices,0],xy[indices,1],s=args.point_size,c=values[indices],
                                        cmap=cmap,vmin=vmin,vmax=vmax,alpha=.85,linewidths=0,rasterized=True)
                else:
                    ax.scatter(xy[indices,0],xy[indices,1],s=args.point_size,c=[colors[v] for v in values[indices]],
                               alpha=.85,linewidths=0,rasterized=True)
                decorate(ax)
                if key == 'celltype' and getattr(args, 'label_celltypes', False):
                    annotations = label_celltypes(ax, xy[indices], values[indices], args.label_size)
                    panel = str(facets[i]) if facets else 'all cells'
                    report.setdefault('on_plot_celltype_labels', {}).setdefault(filename, {})[panel] = annotations
            legend = fig.add_subplot(grid[-1,:])
            legend.axis("off")
            if stage_color:
                has_unknown = bool((~np.isfinite(values)).any())
                cax = legend.inset_axes([.06 if has_unknown else .10, .57,
                                        .70 if has_unknown else .80, .22])
                colorbar = fig.colorbar(ScalarMappable(norm=Normalize(vmin, vmax),
                                                     cmap=colormaps[cmap]),
                                       cax=cax, orientation='horizontal', label=label)
                if stage_info:
                    n = len(stage_info['ordered_labels'])
                    ticks = (np.arange(n) if n <= 25 else
                             np.unique(np.linspace(0, n-1, 12).round().astype(int)))
                    colorbar.set_ticks(ticks, labels=[stage_info['ordered_labels'][i] for i in ticks])
                    colorbar.ax.tick_params(labelsize=8)
                    for tick in colorbar.ax.get_xticklabels():
                        tick.set_rotation(60 if n > 10 else 0)
                        tick.set_ha('right' if n > 10 else 'center')
                colorbar.outline.set_visible(False)
                if has_unknown:
                    handle = Line2D([],[],marker='o',linestyle='',markersize=5,
                                    color='#9AA3AD',label='Mixed / unknown')
                    legend.legend(handles=[handle],loc='upper left',bbox_to_anchor=(.78,.91),
                                  frameon=False,fontsize=8,handletextpad=.4)
            elif numeric:
                fig.colorbar(artist,ax=legend,orientation="horizontal",fraction=.7,shrink=.55,label=label)
            else:
                handles = [Line2D([],[],marker="o",linestyle="",markersize=6,color=colors[name],label=name) for name in names]
                legend.legend(handles=handles,loc="upper center",ncol=legend_cols,frameon=False,
                              fontsize=10,columnspacing=1.8,handletextpad=.5)
            save(fig, filename)
            report.setdefault("figure_layouts", {})[filename] = dict(
                rows=rows, columns=cols, panels=facets if facets else ["all cells"])
    report["palettes"] = palettes


def select_saved_embedding(data, filters, report):
    """Subset observed cells only; preserve their saved latent and UMAP values."""
    import numpy as np
    selected = np.ones(data.n_obs, dtype=bool)
    conditions = []
    for expression in filters:
        column, value = expression.split('=', 1)
        if column not in data.obs:
            raise KeyError(f'Missing saved-embedding filter column: {column}')
        selected &= data.obs[column].astype('string').eq(value).fillna(False).to_numpy(dtype=bool)
        conditions.append(dict(column=column, value=value))
    if not selected.any():
        raise ValueError('Saved-embedding filters selected zero cells')
    result = data[selected].copy()
    if not np.array_equal(result.obsm['X_umap'], data.obsm['X_umap'][selected]):
        raise RuntimeError('Saved coordinates changed during cell selection')
    report.update(input_cells=data.n_obs, cells=result.n_obs, embedding_filters=conditions,
                  coordinates_refitted=False, selected_coordinates_unchanged=True,
                  all_cells_retained=bool(selected.all()), all_selected_cells_retained=True)
    print(f'Selected {result.n_obs:,}/{data.n_obs:,} cells; saved UMAP coordinates unchanged.', flush=True)
    return result


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--inputs", type=Path, nargs="+", help="One or more h5ad files to fit jointly")
    mode.add_argument("--embedding", type=Path, help="Replot a saved h5ad with obsm['X_umap']; no fitting")
    parser.add_argument('--embedding-filter', action='append', default=[], metavar='COLUMN=VALUE',
                        help='Select cells from --embedding without refitting; repeat for AND conditions')
    parser.add_argument("--labels", nargs="+", help="One display label per input, in the same order")
    parser.add_argument('--stages', nargs='+', help='One explicit stage per input; existing nonmissing stage values must agree')
    parser.add_argument("--dataset-key", help="Input obs column defining dataset groups within a joint file, e.g. source")
    parser.add_argument("--celltype-key", help="Input obs column copied to plotting celltype, e.g. celltype_original")
    parser.add_argument('--celltype-label', default='Cell Type', help='Display label explaining cell-type annotation provenance')
    parser.add_argument("--representation", choices=("expression","latent"), default="expression")
    parser.add_argument("--latent-key", default="X", help="X or an obsm key, used only in latent mode")
    parser.add_argument("--input-scale", choices=("log1p","counts"), default="log1p")
    parser.add_argument("--input-scales", choices=("log1p","counts"), nargs="+",
                        help="Optional per-file scales, overriding --input-scale in input order")
    parser.add_argument("--obs-filters", nargs="+",
                        help="Optional per-file COLUMN=VALUE filters; use '-' for an unfiltered file")
    parser.add_argument("--layer", help="Expression layer instead of X")
    parser.add_argument("--target-sum", type=float, default=10000)
    parser.add_argument("--n-hvg", type=int, default=2000, help="Expression only; 0 uses all genes passing min_cells")
    parser.add_argument("--n-pcs", type=int, default=30, help="Expression only")
    parser.add_argument("--min-cells", type=int, default=3)
    parser.add_argument("--clip", type=float, default=10)
    parser.add_argument("--neighbors", type=int, default=15)
    parser.add_argument("--min-dist", type=float, default=.3)
    parser.add_argument("--metric", default="euclidean")
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--color", nargs="+", default=["umap_dataset","celltype"], help="obs columns to color")
    parser.add_argument('--palette-file', type=Path, help='JSON mapping color columns to category/color mappings')
    parser.add_argument('--title', help='Figure title identifying the fitted population')
    parser.add_argument('--label-celltypes', action='store_true', help='Print celltype names on each panel, with overlap avoidance')
    parser.add_argument('--label-size', type=float, default=9.5)
    parser.add_argument("--stage-columns", nargs="*", default=["stage"],
                        help="Columns using chronological E/P gradients; give no values to disable")
    parser.add_argument("--stage-cmap", default="plasma", help="Colormap for stage gradients")
    parser.add_argument("--facet-by", default="umap_dataset", help="obs column for split panels; use none to disable")
    parser.add_argument("--ncols", type=int, default=3, help="Maximum facet columns; 2 gives a 2x2 grid for four groups")
    parser.add_argument("--point-size", type=float, default=2.5)
    parser.add_argument("--dpi", type=int, default=220)
    parser.add_argument("--output-dir", type=Path, required=True, help="New/empty directory, or use --overwrite")
    parser.add_argument("--overwrite", action="store_true", help="Replace existing figures")
    args = parser.parse_args()
    if args.facet_by.lower() == 'none':
        args.facet_by = None
    if args.embedding_filter and not args.embedding:
        parser.error('--embedding-filter requires --embedding')
    if args.stages is not None and len(args.stages) != len(args.inputs or []):
        parser.error('--stages requires one value per input')
    args.output_dir = args.output_dir.resolve()
    if args.output_dir.exists() and any(args.output_dir.iterdir()) and not args.overwrite:
        parser.error('Output directory exists; use --overwrite to replace plots')
    inputs = args.inputs or ([args.embedding] if args.embedding else [])
    if (args.inputs or args.embedding_filter) and args.output_dir/'umap.h5ad' in {p.resolve() for p in inputs}:
        parser.error('Coordinate output would overwrite its input; choose another directory')
    return args


def main():
    args = parse_args()
    for name in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMBA_NUM_THREADS"):
        os.environ[name] = str(args.threads)
    os.environ["MPLBACKEND"] = "Agg"
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="virtual_emb_umap_") as cache:
        os.environ.setdefault("NUMBA_CACHE_DIR", str(Path(cache)/"numba"))
        os.environ.setdefault("MPLCONFIGDIR", str(Path(cache)/"matplotlib"))
        import anndata as ad
        import scanpy as sc
        sc.settings.n_jobs = args.threads
        sc.settings.verbosity = 2
        args.output_dir.mkdir(parents=True, exist_ok=True)
        record_name = 'plot_run.json' if args.embedding and (args.output_dir/'run.json').exists() else 'run.json'
        report = dict(parameters=vars(args).copy(), mode='replot' if args.embedding else args.representation,
                      versions={p: version(p) for p in ('scanpy', 'anndata', 'umap-learn', 'numpy')},
                      output_X='PCA features or latent coordinates')
        if args.embedding:
            data = ad.read_h5ad(args.embedding)
            report.update(cells=data.n_obs, embedding_source=identity(args.embedding))
            if args.embedding_filter:
                data = select_saved_embedding(data, args.embedding_filter, report)
                data.write_h5ad(args.output_dir/'umap.h5ad', compression='gzip')
        else:
            data = fit_umap(args, report)
        plot_all(data, args, report)
        report['elapsed_seconds'] = time.monotonic()-started
        with (args.output_dir/record_name).open('w') as handle:
            json.dump(report, handle, indent=2, default=str)
        print(f'Complete: {args.output_dir}', flush=True)


if __name__ == "__main__":
    main()
