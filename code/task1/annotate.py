"""Review generated-cell clusters, then apply a marker annotation/filter table.

First run with --input, --embedding and --output-dir to produce marker evidence.
After review, rerun with --annotations: a CSV with cluster, celltype_predicted,
celltype_broad, confidence, markers, note, source_urls and action (keep/remove).
Cluster numbers and removal decisions are specific to each prediction.
"""
import argparse
import hashlib
import json
from pathlib import Path

import anndata as ad
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from pynndescent import PyNNDescentTransformer
import scanpy as sc
from scipy import sparse

from plot_umap import distinct_colors, label_celltypes


PANELS = {
    'Cardiomyocyte': ['Tnnt2', 'Actc1', 'Myh6', 'Myh7', 'Myl2'],
    'Endothelial': ['Pecam1', 'Cdh5', 'Nfatc1', 'Npr3', 'Emcn'],
    'Epicardial': ['Wt1', 'Tbx18', 'Aldh1a2', 'Upk3b'],
    'Mesenchyme': ['Postn', 'Sox9', 'Twist1', 'Foxf1', 'Fendrr', 'Osr1'],
    'Mural': ['Rgs5', 'Pdgfrb', 'Prdm6', 'Acta2', 'Myh11'],
    'Neural': ['Sox10', 'Foxd3', 'Plp1', 'Phox2b', 'Ret'],
    'Foregut': ['Epcam', 'Nkx2-1', 'Foxa1', 'Foxa2', 'Shh', 'Sox2'],
    'Hepatic': ['Alb', 'Afp', 'Hnf4a', 'Ttr', 'Fgb', 'Apom'],
    'Myeloid': ['C1qa', 'Csf1r', 'Adgre1', 'Lyz2'],
    'Blood': ['Gata1', 'Alas2', 'Ppbp', 'Treml1'],
    'Cycling': ['Mki67', 'Top2a'],
}
SEED = 2026


class ScanpyNNTransformer(PyNNDescentTransformer):
    def fit_transform(self, X, y=None, **fit_params):
        return sparse.csr_matrix(super().fit_transform(X, y, **fit_params))


def save_figure(fig, path):
    for suffix in ('png', 'pdf'):
        fig.savefig(path.with_suffix('.' + suffix), dpi=180, bbox_inches='tight')
    plt.close(fig)


def plot_evidence(a, out, labels=None):
    groups = {k: [g for g in v if g in a.var_names] for k, v in PANELS.items()}
    genes = [g for v in groups.values() for g in v]
    x = a[:, genes].X.toarray()
    cluster = a.obs.leiden.astype(str)
    ids = sorted(cluster.unique(), key=int)
    means = np.stack([x[cluster.eq(k)].mean(0) for k in ids])
    fractions = np.stack([(x[cluster.eq(k)] > 0).mean(0) for k in ids])
    pd.DataFrame(means, index=ids, columns=genes).rename_axis('cluster').to_csv(out/'marker_means.csv')
    pd.DataFrame(fractions, index=ids, columns=genes).rename_axis('cluster').to_csv(out/'marker_detection.csv')
    span = np.ptp(means, axis=0)
    scaled = np.divide(means-means.min(0), span, out=np.zeros_like(means), where=span > 0)
    fig, ax = plt.subplots(figsize=(24, max(7, len(ids)*.42)))
    xx, yy = np.meshgrid(np.arange(len(genes)), np.arange(len(ids)))
    im = ax.scatter(xx.ravel(), yy.ravel(), s=fractions.ravel()*130,
                    c=scaled.ravel(), cmap='Reds', vmin=0, vmax=1,
                    edgecolors='#aaaaaa', linewidths=.2)
    ax.set_xticks(np.arange(len(genes)), genes, rotation=90)
    names = [f'C{k}' if labels is None else f'C{k}: {labels.loc[k]}' for k in ids]
    ax.set_yticks(np.arange(len(ids)), names)
    ax.set_ylim(len(ids)-.5, -1.8)
    ax.set_xlim(-.6, len(genes)-.4)
    offset = 0
    for name, group in groups.items():
        end = offset+len(group)
        ax.text((offset+end-1)/2, -1.15, name, ha='center', rotation=30, fontsize=9)
        ax.plot([offset-.3, end-.7], [-.8, -.8], color='#555555', lw=1)
        offset = end
    fig.colorbar(im, ax=ax, fraction=.018, pad=.015).set_label('Mean log1p(CP10K), scaled per gene')
    handles = [ax.scatter([], [], s=p*130, color='#999999', label=f'{p:.0%}') for p in (.25, .5, .75, 1)]
    ax.legend(handles=handles, title='Fraction expressing', ncol=4,
              loc='upper center', bbox_to_anchor=(.5, -.24), frameon=False)
    ax.set_title('Generated expression | marker evidence', pad=50)
    save_figure(fig, out/'marker_dotplot')

    features = ['Sox10', 'Plp1', 'Foxd3', 'Tnnt2', 'Wt1', 'Upk3b',
                'Epcam', 'Nkx2-1', 'Foxa2', 'Alb', 'Afp', 'Fgb']
    fig, axes = plt.subplots(3, 4, figsize=(15, 11))
    xy = a.obsm['X_umap']
    for ax, gene in zip(axes.flat, features):
        values = a[:, gene].X.toarray().ravel()
        order = np.argsort(values)
        im = ax.scatter(xy[order, 0], xy[order, 1], c=values[order],
                        s=3, cmap='viridis', linewidths=0, rasterized=True)
        ax.set(title=gene, xticks=[], yticks=[], aspect='equal')
        fig.colorbar(im, ax=ax, fraction=.04, pad=.01)
    fig.suptitle('Generated expression | log1p(CP10K)', fontsize=16)
    fig.tight_layout()
    save_figure(fig, out/'marker_umap')


def plot_clusters(a, out, table=None):
    xy = a.obsm['X_umap']
    cluster = a.obs.leiden.astype(str)
    ids = sorted(cluster.unique(), key=int)
    names = ids if table is None else table.celltype_broad.drop_duplicates().tolist()
    palette = dict(zip(names, distinct_colors(len(names))))
    colors = cluster.map(palette) if table is None else a.obs.celltype_broad.astype(str).map(palette)
    order = np.random.default_rng(SEED).permutation(a.n_obs)
    fig, ax = plt.subplots(figsize=(15, 9))
    ax.scatter(xy[order, 0], xy[order, 1], c=colors.iloc[order], s=5,
               alpha=.85, linewidths=0, rasterized=True)
    label_celltypes(ax, xy, np.array(['C'+k for k in cluster]), 10)
    handles = []
    for k in ids:
        row = None if table is None else table.loc[k]
        name = f'C{k}: {cluster.eq(k).sum():,} cells' if row is None else f'C{k}: {row.celltype_predicted} ({row.cells:,})'
        color = palette[k if row is None else row.celltype_broad]
        handles.append(Line2D([], [], marker='o', linestyle='', color=color, label=name))
    ax.legend(handles=handles, loc='center left', bbox_to_anchor=(1.01, .5), frameon=False, fontsize=9)
    ax.set(xlabel='UMAP 1', ylabel='UMAP 2', xticks=[], yticks=[], aspect='equal')
    for spine in ax.spines.values():
        spine.set_visible(False)
    subtitle = 'Leiden clusters' if table is None else 'Provisional marker annotations'
    ax.set_title(f'Predicted E12.5 | {a.n_obs:,} cells\n{subtitle}', fontsize=16)
    save_figure(fig, out/('umap_clusters' if table is None else 'umap_annotation'))


def prepare(args):
    a = ad.read_h5ad(args.input)
    embedding = ad.read_h5ad(args.embedding)
    rows = pd.Index(embedding.obs.umap_original_cell_id.astype(str)).get_indexer(a.obs_names)
    if (rows < 0).any() or len(np.unique(rows)) != a.n_obs:
        raise ValueError('Embedding cell IDs do not match this prediction.')
    a.obsm['X_pca'] = embedding.X[rows].copy()
    a.obsm['X_umap'] = embedding.obsm['X_umap'][rows].copy()
    a.X = sparse.csr_matrix(a.X)
    a.X.sum_duplicates()
    a.X.eliminate_zeros()
    a.obs['n_genes_detected'] = np.asarray((a.X > 0).sum(1)).ravel()
    run = json.loads(args.embedding.with_name('run.json').read_text())
    neighbors = run['parameters']['neighbors']
    print('Rebuilding neighbors on the saved expression PCs', flush=True)
    sc.pp.neighbors(a, n_neighbors=neighbors, use_rep='X_pca', random_state=SEED,
        transformer=ScanpyNNTransformer(n_neighbors=neighbors, metric='euclidean', random_state=SEED, n_jobs=args.threads))
    sc.tl.leiden(a, resolution=args.resolution, random_state=SEED,
                 flavor='igraph', directed=False, n_iterations=-1, key_added='leiden')
    summary = a.obs.groupby('leiden', observed=True).agg(cells=('leiden', 'size'),
        mean_detected_genes=('n_genes_detected', 'mean'))
    pd.crosstab(a.obs.leiden, a.obs.ancestor_celltype).to_csv(args.output_dir/'cluster_by_ancestor.csv')
    print(summary.to_string(), flush=True)
    print('Ranking descriptive markers from generated expression', flush=True)
    de = a[:, np.asarray((a.X > 0).sum(0)).ravel() >= 3].copy()
    sc.tl.rank_genes_groups(de, 'leiden', method='wilcoxon', use_raw=False,
                           pts=True, tie_correct=True, n_genes=100)
    markers = sc.get.rank_genes_groups_df(de, group=None)
    markers.to_csv(args.output_dir/'cluster_markers_top100.csv', index=False)
    summary['top_markers'] = [', '.join(markers.loc[markers.group.astype(str).eq(str(k)), 'names'].head(15)) for k in summary.index]
    summary.to_csv(args.output_dir/'cluster_summary.csv')
    a.uns['annotation_status'] = 'Unannotated clusters; ancestor_celltype describes the input E10.5 cell only'
    a.write_h5ad(args.output_dir/'clustered.h5ad', compression='gzip')
    record = dict(input=str(args.input.resolve()), input_sha256=hashlib.file_digest(args.input.open('rb'), 'sha256').hexdigest(),
        embedding=str(args.embedding.resolve()), resolution=args.resolution, seed=SEED,
        neighbors=neighbors, pcs=a.obsm['X_pca'].shape[1], clusters=len(summary),
        labels_used_for_clustering=False, umap_refitted=False,
        marker_interpretation='Descriptive generated-cell contrasts, not independent biological replicates')
    (args.output_dir/'clustering_run.json').write_text(json.dumps(record, indent=2))
    plot_clusters(a, args.output_dir)
    plot_evidence(a, args.output_dir)
    print(summary.to_string(), flush=True)


def annotate(args):
    a = ad.read_h5ad(args.output_dir/'clustered.h5ad')
    record = json.loads((args.output_dir/'clustering_run.json').read_text())
    digest = hashlib.file_digest(args.input.open('rb'), 'sha256').hexdigest()
    if digest != record['input_sha256']:
        raise ValueError('Cluster evidence belongs to a different prediction.')
    table = pd.read_csv(args.annotations, dtype={'cluster': str}).set_index('cluster')
    cluster = a.obs.leiden.astype(str)
    if set(table.index) != set(cluster) or not table.action.isin(['keep', 'remove']).all():
        raise ValueError('Review every cluster and mark each action as keep or remove.')
    for col in ('celltype_predicted', 'celltype_broad', 'confidence'):
        a.obs[col if col != 'confidence' else 'annotation_confidence'] = pd.Categorical(cluster.map(table[col]))
    a.obs['annotation_remove'] = cluster.map(table.action).eq('remove')
    table['cells'] = cluster.value_counts().reindex(table.index)
    table['percent'] = table.cells/a.n_obs*100
    table.to_csv(args.output_dir/'cluster_annotations.csv')
    a.obs.to_csv(args.output_dir/'cell_annotations.csv.gz', compression='gzip')
    a.uns['annotation_status'] = 'Provisional marker-based annotation of generated expression'
    a.uns['cluster_annotation_table'] = table.reset_index().to_json(orient='records')
    a.write_h5ad(args.output_dir/'annotated_E12.5.h5ad', compression='gzip')
    plot_clusters(a, args.output_dir, table)
    plot_evidence(a, args.output_dir, table.celltype_predicted)
    removed = table.index[table.action.eq('remove')].tolist()
    if removed:
        filtered = a[~a.obs.annotation_remove].copy()
        suffix = '_'.join('C'+k for k in removed)
        path = args.input.parent/f'predicted_E12.5_otfm_{filtered.n_obs}_filtered_{suffix}.h5ad'
        metadata = dict(input=str(args.input.resolve()), input_sha256=digest,
            cells_before=a.n_obs, cells_after=filtered.n_obs, genes=a.n_vars,
            removed_clusters=removed, removed_cells=int(a.obs.annotation_remove.sum()),
            annotations=table.reset_index().to_dict(orient='records'),
            reason='E12.5 cardiac dissection prior: remove reviewed foregut-like epithelial and hepatic-like clusters; preserve neural crest-like cells.',
            expression_modified=False, ancestor_labels_used_to_assign_types=False,
            restricted_external_expression_used_for_annotation=False,
            annotation_limit='Provisional expression-based identities; no anatomical ground truth.')
        filtered.uns['cell_filtering'] = json.dumps(metadata)
        filtered.write_h5ad(path, compression='gzip')
        metadata['output'] = str(path.resolve())
        (args.output_dir/'filtering_run.json').write_text(json.dumps(metadata, indent=2))
        print(f'Saved {filtered.n_obs:,} cells: {path}', flush=True)
    print(table[['celltype_predicted', 'cells', 'confidence', 'action']].to_string(), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--embedding', type=Path)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--annotations', type=Path)
    p.add_argument('--resolution', type=float, default=.6)
    p.add_argument('--threads', type=int, default=4)
    args = p.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    sc.settings.n_jobs = args.threads
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'pdf.fonttype': 42})
    if args.annotations:
        annotate(args)
    else:
        if args.embedding is None:
            p.error('--embedding is required for clustering')
        prepare(args)


if __name__ == '__main__':
    main()
