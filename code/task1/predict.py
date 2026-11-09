#!/usr/bin/env python3
"""Roll observed cells forward in latent space and sample their expression."""
import argparse
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--config', type=Path, help='JSON parameter file; command-line options override it')
    p.add_argument('--vae-dir', type=Path, default=ROOT/'output/task1/03.joint_training/vae')
    p.add_argument('--flow-dir', type=Path, default=ROOT/'output/task1/03.joint_training/flow')
    p.add_argument('--output-dir', type=Path, help='Defaults to --flow-dir')
    p.add_argument('--source', default='Official')
    p.add_argument('--start', default='E10.5')
    p.add_argument('--end', default='E12.5')
    p.add_argument('--cells', type=int, default=5118)
    p.add_argument('--rk4-steps-per-unit', type=int, default=16)
    p.add_argument('--seed', type=int, default=2026)
    p.add_argument('--device', default='auto')
    p.add_argument('--threads', type=int, default=4)
    config_path = p.parse_known_args(argv)[0].config
    if config_path:
        p.set_defaults(**json.loads(config_path.read_text()))
    cfg = p.parse_args(argv)
    cfg.output_dir = cfg.output_dir or cfg.flow_dir
    return cfg


def run(cfg):
    import anndata as ad
    from anndata.io import read_elem
    import h5py
    import numpy as np
    import pandas as pd
    from scipy import sparse
    import torch
    from flow.model import VelocityField, rollout
    from vae.model import HurdleVAE

    torch.set_num_threads(cfg.threads)
    device = torch.device(('cuda:0' if torch.cuda.is_available() else 'cpu') if cfg.device == 'auto' else cfg.device)
    selected = torch.load(cfg.flow_dir/'model.pt', map_location='cpu', weights_only=True)
    model_path = cfg.vae_dir/'model.pt'
    embedding_path = cfg.vae_dir/'embeddings_ALL_NOT_FOR_SUBMISSION.h5ad'
    # A flow field only applies to the VAE coordinate system it was trained on.
    expected = {Path(path).name: value for path, value in selected['hashes'].items()}
    for path in (model_path, embedding_path):
        with path.open('rb') as handle:
            digest = hashlib.file_digest(handle, 'sha256').hexdigest()
        if digest != expected[path.name]:
            raise ValueError(f'Flow was trained with a different VAE or embedding: {path.name}')
    saved = torch.load(model_path, map_location='cpu', weights_only=True)
    with h5py.File(embedding_path, 'r') as handle:
        obs = read_elem(handle['obs'])
        latent = np.asarray(handle['obsm']['X_vae'], dtype=np.float32)
    candidates = np.flatnonzero((obs.source.astype(str).eq(cfg.source) & obs.stage.astype(str).eq(cfg.start)).to_numpy())
    rng = np.random.default_rng(cfg.seed+107)
    chosen = rng.choice(candidates, cfg.cells, replace=cfg.cells > len(candidates))
    center, scale = selected['center'].to(device), selected['scale']
    start = (torch.as_tensor(latent[chosen], device=device)-center)/scale
    field = VelocityField(**selected['architecture']).to(device).eval()
    field.load_state_dict(selected['field'])
    t0, t1 = (selected['stage_times'][stage] for stage in (cfg.start, cfg.end))
    with torch.no_grad():
        endpoint = rollout(field, start, t0, t1, cfg.rk4_steps_per_unit)*scale+center
        decoder = HurdleVAE(**saved['architecture']).to(device).eval()
        decoder.load_state_dict(saved['model'])
        batch = saved['batch_names'].index(cfg.source)
        if not decoder.observed_gene_mask[batch].all():
            raise ValueError('Expression export requires a source with the full official gene panel')
        generator = torch.Generator(device=device).manual_seed(cfg.seed+108)
        pieces = []
        for i in range(0, len(endpoint), 256):
            block = endpoint[i:i+256]
            condition = torch.full((len(block),), batch, dtype=torch.long, device=device)
            pieces.append(sparse.csr_matrix(decoder.sample(block, condition, generator=generator).cpu().numpy()))
    metadata = pd.DataFrame(dict(stage=cfg.end, source='Predicted', ancestor_cell_id=obs.index.to_numpy()[chosen],
        ancestor_celltype=obs.iloc[chosen].celltype_original.astype(str).to_numpy()),
        index=[f'OTFM_{cfg.end}_{i:06d}' for i in range(cfg.cells)])
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    expression = ad.AnnData(sparse.vstack(pieces, format='csr'), obs=metadata,
                            var=pd.DataFrame(index=saved['gene_names']))
    path = cfg.output_dir/f'predicted_{cfg.end}_otfm_{cfg.cells}_RESEARCH.h5ad'
    expression.write_h5ad(path, compression='gzip')
    output = ad.AnnData(endpoint.cpu().numpy(), obs=metadata.copy())
    output.obsm['X_vae'] = output.X.copy()
    output.obsm['X_start'] = latent[chosen]
    output.write_h5ad(cfg.output_dir/f'predicted_{cfg.end}_latent.h5ad', compression='gzip')
    (cfg.output_dir/f'prediction_{cfg.end}_run.json').write_text(json.dumps(dict(
        config=vars(cfg), flow_step=selected['step'], stage_times=selected['stage_times']), indent=2, default=str))
    print('Prediction saved:', path, flush=True)


def main():
    cfg = arguments()
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[name] = str(cfg.threads)
    run(cfg)


if __name__ == '__main__':
    main()
