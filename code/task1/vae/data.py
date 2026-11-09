"""Load the five datasets, align genes and cache log1p(CP10K) expression."""
import hashlib
import json
import re
import time
from importlib.metadata import version

import anndata as ad
from anndata.io import read_elem
import h5py
import numpy as np
import pandas as pd
from scipy import sparse
import torch


SCHEMA = 'clean_official_baseline68_plus_figshare_all_logcp10k_v1'
EXTERNAL_POLICY = {
    'baseline_sources': 'E <= 9.5 or E > 13.5; explicit P stages; unknown/mixed stages excluded',
    'figshare_29088062': 'ALL cells and stages; no temporal filtering',
}
BATCH_NAMES = ['Official', 'E-MTAB-6967', 'figshare_29088062', 'GSE150817', 'GSE193346']
CACHE_NAME = 'training_input_NOT_FOR_SUBMISSION.h5ad'
EXTERNAL_SPECS = (
    ('E-MTAB-6967', 'stage', 'celltype'),
    ('figshare_29088062', 'time', 'celltype'),
    ('GSE150817', 'stage', 'cell_type'),
    ('GSE193346', 'stage', 'cell_type_spec'),
)

def file_record(path):
    info = path.stat()
    with path.open('rb') as handle:
        digest = hashlib.file_digest(handle, 'sha256').hexdigest()
    return dict(path=str(path.resolve()), bytes=info.st_size, mtime_ns=info.st_mtime_ns, sha256=digest)


def official_stages(cfg):
    return ('E8.5', 'E9.5', 'E10.5')


def allowed_baseline_external_stage(value):
    """Fail closed on unknown/mixed stages; do not infer age from cell type."""
    label = str(value).strip()
    embryonic = re.fullmatch(r'E(\d+(?:\.\d+)?)', label)
    if embryonic:
        day = float(embryonic.group(1))
        return 0 < day <= 9.5 or day > 13.5
    return re.fullmatch(r'P\d+(?:\.\d+)?', label) is not None


class SparseExpression:
    """Keep the large matrix sparse; materialize only requested CPU minibatches."""
    def __init__(self, matrix):
        self.matrix = sparse.csr_matrix(matrix, dtype=np.float32)
        self.matrix.sum_duplicates()
        self.matrix.eliminate_zeros()
        self.matrix.sort_indices()
        self.shape = self.matrix.shape

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, rows):
        if isinstance(rows, torch.Tensor):
            rows = rows.detach().cpu().numpy()
        return torch.from_numpy(self.matrix[rows].toarray())


def h5_metadata(path, node='var'):
    with h5py.File(path, 'r') as handle:
        return read_elem(handle[node])


def select_rows(obs, maximum, seed):
    if not maximum or len(obs) <= maximum:
        return np.arange(len(obs))
    return np.sort(np.random.default_rng(seed).choice(len(obs), maximum, replace=False))


def read_csr_blocks(path, node, rows, block_size=2048):
    """Read CSR rows without loading unrelated .layers/.obsm or dense atlas X."""
    rows = np.asarray(rows, dtype=np.int64)
    if not len(rows) or np.any(np.diff(rows) <= 0):
        raise ValueError('Requested CSR rows must be nonempty, sorted and unique')
    with h5py.File(path, 'r') as handle:
        group = handle[node]
        if group.attrs.get('encoding-type') != 'csr_matrix':
            raise ValueError(f'{path}:{node} must be CSR, never silently substitute normalized X')
        shape = tuple(group.attrs['shape'])
        if rows.min() < 0 or rows.max() >= shape[0]:
            raise ValueError('CSR row out of bounds')
        pointers = group['indptr'][:]
        for start in range(0, len(rows), block_size):
            selected = rows[start:start+block_size]
            if selected[-1]-selected[0]+1 == len(selected):
                first, last = int(pointers[selected[0]]), int(pointers[selected[-1]+1])
                ptr = pointers[selected[0]:selected[-1]+2]-first
                block = sparse.csr_matrix((group['data'][first:last], group['indices'][first:last], ptr),
                                          shape=(len(selected), shape[1]))
            else:
                values, columns, lengths = [], [], [0]
                for row in selected:
                    first, last = int(pointers[row]), int(pointers[row+1])
                    values.append(group['data'][first:last])
                    columns.append(group['indices'][first:last])
                    lengths.append(last-first)
                block = sparse.csr_matrix((np.concatenate(values), np.concatenate(columns), np.cumsum(lengths)),
                                          shape=(len(selected), shape[1]))
            block.sum_duplicates()
            block.eliminate_zeros()
            yield start, selected, block


def projection(source_symbols, official_genes):
    destinations = pd.Index(official_genes).get_indexer(np.asarray(source_symbols, dtype=str))
    valid = destinations >= 0
    matrix = sparse.csr_matrix((np.ones(valid.sum(), np.float64),
        (np.flatnonzero(valid), destinations[valid])), shape=(len(destinations), len(official_genes)))
    measured = np.zeros(len(official_genes), bool)
    measured[destinations[valid]] = True
    return matrix, measured


def normalize_counts(counts, mapping):
    counts = counts.astype(np.float64)
    if not np.isfinite(counts.data).all() or (counts.data < 0).any() or not np.allclose(counts.data, np.rint(counts.data), rtol=0, atol=1e-6):
        raise ValueError('Atlas input must be finite, nonnegative RAW integer counts')
    full_totals = np.asarray(counts.sum(1)).ravel()
    if (full_totals <= 0).any():
        raise ValueError('Atlas contains empty cells')
    # Projection sums duplicate symbols in count space. Full-panel denominator
    # is deliberately computed BEFORE dropping any unmapped genes.
    mapped = (counts @ mapping).tocsr()
    mapped = mapped.multiply((10000./full_totals)[:, None]).tocsr()
    mapped.sum_duplicates()
    mapped.eliminate_zeros()
    panel_totals = np.asarray(mapped.sum(1)).ravel()
    if (panel_totals <= 0).any() or (panel_totals > 10000.0001).any():
        raise ValueError('Invalid retained Atlas gene-panel mass')
    mapped.data = np.log1p(mapped.data).astype(np.float32)
    return mapped, full_totals, panel_totals


def read_sparse_x(path):
    # Read only X once. Backed CSC row indexing can repeatedly load the full file.
    with h5py.File(path, 'r') as handle:
        node = handle['X']
        encoding = node.attrs.get('encoding-type', '')
        if encoding not in ('csr_matrix', 'csc_matrix'):
            raise ValueError(f'Expected sparse RNA X; got {encoding}: {path}')
        constructor = sparse.csr_matrix if encoding == 'csr_matrix' else sparse.csc_matrix
        x = constructor((node['data'][:], node['indices'][:], node['indptr'][:]),
                        shape=tuple(node.attrs['shape'])).tocsr().astype(np.float32, copy=False)
    x.sum_duplicates()
    x.eliminate_zeros()
    x.sort_indices()
    return x


def linear_totals(log_x):
    result = np.empty(log_x.shape[0], dtype=np.float64)
    for start in range(0, len(result), 1024):
        block = log_x[start:start+1024].astype(np.float64)
        block.data = np.expm1(block.data)
        result[start:start+len(block.indptr)-1] = np.asarray(block.sum(1)).ravel()
    return result


def input_paths(cfg):
    paths = {
        'official_E8p5': cfg.official_dir / 'E8.5_RNA.h5ad',
        'official_E9p5': cfg.official_dir / 'E9.5_RNA.h5ad',
        'official_E10p5': cfg.official_dir / 'E10.5_RNA.h5ad',
        'E-MTAB-6967': cfg.emtab,
        'figshare_29088062': cfg.figshare,
        'GSE150817': cfg.gse150817,
        'GSE193346': cfg.gse193346,
    }
    return paths


def symbols_from_var(var):
    # Explicit symbols take precedence over possibly uniquified var_names.
    symbols = (var['gene_symbol'].astype('string').fillna('').astype(str).to_numpy()
               if 'gene_symbol' in var else var.index.astype(str).to_numpy())
    if not np.any(symbols != ''):
        raise ValueError('No gene symbols in this external file')
    return symbols


def annotated_obs(original, rows, source, stage_column, celltype_column, stage=None):
    if not original.index.is_unique:
        raise ValueError(f'Duplicate input cell IDs: {source}')
    selected = original.iloc[rows].copy()
    if stage is None:
        if stage_column not in selected or selected[stage_column].isna().any():
            raise ValueError(f'Missing stage annotation {stage_column}: {source}')
        stages = selected[stage_column].astype(str).to_numpy()
    else:
        stages = np.repeat(stage, len(selected))
    celltypes = (selected[celltype_column].astype('string').fillna('not_available').to_numpy(dtype=str)
                 if celltype_column in selected else np.repeat('not_available', len(selected)))
    ids = selected.index.astype(str).to_numpy()
    # Preserve native metadata if its names collide with standard fields.
    for field in ('source', 'dataset', 'batch', 'stage', 'original_cell_id', 'source_row', 'celltype_original'):
        if field in selected:
            if 'input_' + field in selected:
                raise ValueError(f'Ambiguous native metadata field: input_{field}')
            selected.rename(columns={field: 'input_' + field}, inplace=True)
    selected['original_cell_id'] = ids
    selected['source_row'] = rows
    selected['source'] = source
    selected['dataset'] = 'official_' + stage if source == 'Official' else source
    selected['stage'] = stages
    selected['celltype_original'] = celltypes
    selected['batch'] = source
    prefix = f'Official::{stage}::' if source == 'Official' else source + '::'
    # Some input files already have an obs['cell_id'] column. Do not give the
    # prefixed joint index that same name: AnnData rejects unequal duplicates.
    selected.index = pd.Index([prefix + name for name in ids], name=None)
    return selected


def build_official(cfg, genes):
    matrices, observations, report = [], [], {}
    stages = official_stages(cfg)
    for i, stage in enumerate(stages):
        path = cfg.official_dir / f'{stage}_RNA.h5ad'
        obs, var = h5_metadata(path, 'obs'), h5_metadata(path)
        if var.index.astype(str).tolist() != genes:
            raise ValueError('Official stages must have the same genes AND order')
        # Official is one source. Divide its smoke-test allowance across stages.
        limit = 0 if not cfg.max_cells_per_source else (cfg.max_cells_per_source + len(stages) - 1 - i) // len(stages)
        rows = select_rows(obs, limit, cfg.seed + i)
        full = read_sparse_x(path)  # Official is CSC: convert once, not per minibatch.
        matrix = full[rows].tocsr()
        del full
        if not np.isfinite(matrix.data).all() or (matrix.data < 0).any() or (matrix.data > np.log1p(10000.) + 1e-5).any():
            raise ValueError(f'Invalid official normalized expression: {path}')
        totals = linear_totals(matrix)
        if not np.allclose(totals, 10000., rtol=.003, atol=1):
            raise ValueError('Official X must already be log1p(CP10K); it is never normalized again')
        meta = annotated_obs(obs, rows, 'Official', None, 'celltype', stage)
        meta['raw_full_panel_counts_total'] = np.nan  # Raw UMI counts are unavailable.
        meta['full_panel_cp10k_total'] = totals
        meta['retained_panel_cp10k_total'] = totals
        matrices.append(matrix)
        observations.append(meta)
        report[stage] = {'input_cells': len(obs), 'selected_cells': len(rows)}
        print(f'Official {stage}: {len(rows):,} cells; original log1p(CP10K) unchanged', flush=True)
    return matrices, observations, report


def build_external(cfg, source, path, stage_column, celltype_column, genes, source_index):
    obs, var = h5_metadata(path, 'obs'), h5_metadata(path)
    stage_filter = None
    eligible = np.arange(len(obs))
    if source != 'figshare_29088062':
        if stage_column not in obs:
            raise ValueError(f'Baseline selection needs explicit stage metadata: {source}')
        keep = obs[stage_column].map(allowed_baseline_external_stage).to_numpy(dtype=bool)
        eligible = np.flatnonzero(keep)
        if not len(eligible):
            raise ValueError(f'No cells under the baseline stage policy: {source}')
        stage_filter = dict(
            input_stage_cells=obs[stage_column].astype(str).value_counts().to_dict(),
            retained_stage_cells=obs.iloc[eligible][stage_column].astype(str).value_counts().to_dict(),
            excluded_cells=int((~keep).sum()),
            rule='E <= 9.5 or E > 13.5; explicit P stages allowed; unknown stages excluded')
        print(f'Baseline stage filter {source}: retain {len(eligible):,}/{len(obs):,}; exclude {(~keep).sum():,}', flush=True)
    else:
        stage_filter = dict(input_stage_cells=obs[stage_column].astype(str).value_counts().to_dict(),
                            retained_stage_cells=obs[stage_column].astype(str).value_counts().to_dict(),
                            excluded_cells=0, rule=EXTERNAL_POLICY['figshare_29088062'])
        print(f'Figshare ALL stages: retain {len(eligible):,}/{len(obs):,} cells; RESEARCH experiment.', flush=True)
    # Mixed collections have no unique chronological target; remove before graph/training.
    mixed = obs[stage_column].astype(str).str.contains('mixed', case=False, regex=False).to_numpy()
    eligible = eligible[~mixed[eligible]]
    if not len(eligible):
        raise ValueError(f'No cells remain after mixed-stage removal: {source}')
    stage_filter['mixed_cells_removed'] = int(mixed.sum())
    symbols = symbols_from_var(var)
    mapping, measured = projection(symbols, genes)
    if not measured.any():
        raise ValueError(f'No symbol matches to the official gene panel: {source}')
    rows = eligible[select_rows(obs.iloc[eligible], cfg.max_cells_per_source, cfg.seed + 100 + source_index)]
    chunks, totals, retained = [], [], []
    last_print = time.monotonic()
    for start, selected, raw in read_csr_blocks(path, 'X', rows, cfg.read_block_rows):
        if raw.shape[1] != len(var):
            raise ValueError(f'Matrix/var dimension mismatch: {source}')
        block, full_total, panel_total = normalize_counts(raw, mapping)
        chunks.append(block)
        totals.append(full_total)
        retained.append(panel_total)
        if time.monotonic() - last_print >= 30 or start + len(selected) == len(rows):
            print(f'Normalize/map {source}: {start + len(selected):,}/{len(rows):,} cells', flush=True)
            last_print = time.monotonic()
    meta = annotated_obs(obs, rows, source, stage_column, celltype_column)
    meta['raw_full_panel_counts_total'] = np.concatenate(totals)
    meta['full_panel_cp10k_total'] = 10000.
    meta['retained_panel_cp10k_total'] = np.concatenate(retained)
    report = dict(input_cells=len(obs), selected_cells=len(rows), original_genes=len(var),
                  measured_official_genes=int(measured.sum()),
                  duplicate_symbol_entries=int(len(symbols) - len(set(symbols))),
                  symbol_field='gene_symbol' if 'gene_symbol' in var else 'var_names',
                  stage_field=stage_column, celltype_field=celltype_column,
                  retained_cp10k_median=float(np.median(meta.retained_panel_cp10k_total)))
    if stage_filter is not None:
        report['stage_filter'] = stage_filter
    print(f'{source}: {measured.sum():,}/{len(genes):,} measured official genes; '
          f'{report["duplicate_symbol_entries"]} duplicate symbol entries summed BEFORE log1p', flush=True)
    return sparse.vstack(chunks, format='csr'), meta, measured, report


def prepare_input(cfg):
    paths = input_paths(cfg)
    names = list(BATCH_NAMES)
    specs = [spec for spec in EXTERNAL_SPECS if spec[0] in names]
    schema = SCHEMA
    settings = dict(schema=schema, seed=cfg.seed, max_cells_per_source=cfg.max_cells_per_source,
                    official_stages=list(official_stages(cfg)), batch_names=names,
                    official_input_kind='cleaned observed expression; NOT batch-decoded E10.5',
                    external_stage_policy=EXTERNAL_POLICY, excluded_sources=[], research_only=True)
    cache_dir = cfg.input_cache_dir or cfg.output_dir
    cache = cache_dir / CACHE_NAME
    manifest_path = cache_dir / 'input_manifest.json'
    if cache.exists():
        manifest = json.loads(manifest_path.read_text())
        a = ad.read_h5ad(cache)
        genes = a.var_names.tolist()
        print(f'Reuse normalized cache: {cache}', flush=True)
    else:
        genes = h5_metadata(paths['official_E9p5']).index.astype(str).tolist()
        sources = {name: file_record(path) for name, path in paths.items()}
        print('Load unchanged original official log1p(CP10K)', flush=True)
        pieces, observations, official_report = build_official(cfg, genes)
        reports = {'Official': official_report}
        masks = np.zeros((len(names), len(genes)), dtype=bool)
        masks[0] = True
        for b, (source, stage_column, celltype_column) in enumerate(specs, 1):
            print(f'Read {source} counts; normalize full original panel and map symbols', flush=True)
            matrix, meta, masks[b], reports[source] = build_external(
                cfg, source, paths[source], stage_column, celltype_column, genes, b)
            pieces.append(matrix)
            observations.append(meta)
        obs = pd.concat(observations, sort=False)
        if not obs.index.is_unique:
            raise ValueError('Combined cell IDs must be unique')
        # Native metadata differ between datasets; normalize nonnumeric dtypes.
        for column in obs:
            if not pd.api.types.is_numeric_dtype(obs[column]):
                obs[column] = obs[column].astype('string').fillna('not_available').astype(str)
        var = pd.DataFrame(index=pd.Index(genes, name='gene_symbol'))
        for b, name in enumerate(names):
            var['measured_' + name] = masks[b]
        a = ad.AnnData(sparse.vstack(pieces, format='csr', dtype=np.float32), obs=obs, var=var)
        a.X.sum_duplicates()
        a.X.eliminate_zeros()
        a.X.sort_indices()
        a.uns.clear()
        del pieces, observations, matrix
        print('Write sparse normalized training cache; originals unchanged', flush=True)
        temporary = cache.with_name(cache.name + '.tmp.h5ad')
        a.write_h5ad(temporary, compression='gzip', compression_opts=1)
        temporary.replace(cache)
        manifest = dict(cache=file_record(cache), sources=sources, settings=settings, data_report=reports)
        temporary_manifest = manifest_path.with_suffix('.json.tmp')
        temporary_manifest.write_text(json.dumps(manifest, indent=2, allow_nan=False))
        temporary_manifest.replace(manifest_path)
    masks = np.stack([a.var['measured_' + name].to_numpy(dtype=bool) for name in names])
    batch_array = a.obs.source.astype(str).map({s: i for i, s in enumerate(names)}).to_numpy(dtype=np.int64)
    sources = manifest['sources']
    fingerprint = dict(**manifest['cache'], schema=schema, sources=sources, data_settings=manifest['settings'],
        training_cell_ids_sha256=hashlib.sha256('\n'.join(a.obs_names.astype(str)).encode()).hexdigest(),
        original_official_files=[sources[key] for key in sources if key.startswith('official_')])
    print('Selected cells:', a.obs.source.value_counts().to_dict(), flush=True)
    print('Measured genes:', {name: int(masks[b].sum()) for b, name in enumerate(names)}, flush=True)
    return (SparseExpression(a.X), torch.from_numpy(batch_array), a.obs.copy(), genes,
            names, fingerprint, torch.from_numpy(masks))



def stage_order(values):
    labels = sorted(set(map(str, values)))
    def key(label):
        match = re.fullmatch(r'([EP])(\d+(?:\.\d+)?)', label)
        if match is None:
            raise ValueError(f'Unknown/mixed stage must be removed: {label}')
        return (match[1] == 'P', float(match[2]))
    labels.sort(key=key)
    mapping = {label: i for i, label in enumerate(labels)}
    return labels, np.array([mapping[str(v)] for v in values], dtype=np.int64)


def build_graph(x, obs, genes, gene_mask, fingerprint, cfg):
    # Only source and expression enter HVG/PCA/BBKNN; stage is never consulted.
    import anndata as ad
    import scanpy as sc
    import bbknn
    directory = cfg.output_dir
    settings = dict(input_sha256=fingerprint['sha256'], cells=len(obs), seed=cfg.seed,
                    hvg=cfg.knn_hvg, pcs=cfg.knn_pcs, neighbors_per_dataset=cfg.knn_neighbors,
                    scanpy=version('scanpy'), bbknn=version('bbknn'), stage_used=False)
    manifest = directory/'bbknn_manifest.json'
    graph_path = directory/'bbknn_connectivities.npz'
    if manifest.exists():
        previous = json.loads(manifest.read_text())
        if previous['settings'] != settings:
            raise ValueError('BBKNN settings/input changed; use a new output directory')
        graph = sparse.load_npz(graph_path).tocsr()
        if graph.shape != (len(obs), len(obs)):
            raise ValueError('BBKNN cache shape mismatch')
        return graph
    shared = gene_mask.cpu().numpy().all(0)
    data = ad.AnnData(x.matrix[:, shared].copy(),
                     obs=obs[['source']].copy(), var=pd.DataFrame(index=np.array(genes)[shared]))
    print(f'BBKNN: select {cfg.knn_hvg} HVGs from {shared.sum()} shared measured genes', flush=True)
    sc.pp.highly_variable_genes(data, flavor='seurat', n_top_genes=min(cfg.knn_hvg, data.n_vars), batch_key='source')
    data = data[:, data.var.highly_variable].copy()
    sc.pp.scale(data, zero_center=True, max_value=10)
    pcs = min(cfg.knn_pcs, data.n_vars - 1, data.n_obs - 1)
    print(f'BBKNN: PCA {data.shape} -> {pcs} components', flush=True)
    sc.pp.pca(data, n_comps=pcs, svd_solver='randomized', random_state=cfg.seed)
    print('BBKNN: build dataset-balanced neighbor graph (no stage labels)', flush=True)
    bbknn.bbknn(data, batch_key='source', use_rep='X_pca', n_pcs=pcs,
                neighbors_within_batch=cfg.knn_neighbors, computation='pynndescent',
                pynndescent_random_state=cfg.seed)
    graph = data.obsp['connectivities'].tocsr().astype(np.float32)
    graph.setdiag(0); graph.eliminate_zeros(); graph.sort_indices()
    if not np.isfinite(graph.data).all() or (graph.data <= 0).any():
        raise ValueError('Invalid BBKNN weights')
    sparse.save_npz(graph_path, graph)
    sparse.save_npz(directory/'bbknn_distances.npz', data.obsp['distances'])
    np.save(directory/'bbknn_pca.npy', data.obsm['X_pca'])
    pd.Series(data.var_names).to_csv(directory/'bbknn_hvg.txt', index=False, header=False)
    pd.Series(obs.index).to_csv(directory/'bbknn_cell_ids.txt', index=False, header=False)
    batch = obs.source.astype('category').cat.codes.to_numpy()
    cross = 0
    for start in range(0, len(obs), 4096):
        block = graph[start:start+4096].tocoo()
        cross += int((batch[start+block.row] != batch[block.col]).sum())
    manifest.write_text(json.dumps(dict(settings=settings, edges=int(graph.nnz),
        cross_dataset_edge_fraction=cross/max(1, graph.nnz),
        isolated_cells=int((np.diff(graph.indptr) == 0).sum())), indent=2))
    print(f'BBKNN complete: {graph.nnz:,} directed edges; {cross/max(1, graph.nnz):.1%} cross-dataset', flush=True)
    return graph

