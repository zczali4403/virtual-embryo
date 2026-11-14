#!/usr/bin/env python3
"""Pretrain a Hurdle VAE with BBKNN contrast and ordinal supervision."""
import argparse
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--config', type=Path, help='JSON parameter file; command-line options override it')
    p.add_argument('--official-dir', type=Path, default=ROOT/'data/official_data/task1/cleaned')
    p.add_argument('--emtab', type=Path, default=ROOT/'data/E-MTAB-6967/E-MTAB-6967.h5ad')
    p.add_argument('--p3-validation', action='store_true',
                   help='Include official E10.5 only if already unlocked through the official P3 opt-in')
    p.add_argument('--gse150817', type=Path, default=ROOT/'data/GSE150817/GSE150817.h5ad')
    p.add_argument('--gse193346', type=Path, default=ROOT/'data/GSE193346/GSE193346.h5ad')
    p.add_argument('--output-dir', type=Path)
    p.add_argument('--input-cache-dir', type=Path, help='Reuse a prepared expression cache')
    p.add_argument('--positive-loss', choices=('nll', 'mse'), default='nll')
    p.add_argument('--epochs', type=int, default=50)
    p.add_argument('--warmup-epochs', type=int, default=10)
    p.add_argument('--batch-size', type=int, default=512)
    p.add_argument('--hidden', type=int, default=256)
    p.add_argument('--latent', type=int, default=128)
    p.add_argument('--dropout', type=float, default=.1)
    p.add_argument('--lr', type=float, default=.001)
    p.add_argument('--mass-weight', type=float, default=.05)
    p.add_argument('--composition-weight', type=float, default=.1)
    p.add_argument('--contrastive-weight', type=float, default=.1)
    p.add_argument('--stage-weight', type=float, default=.1)
    p.add_argument('--contrastive-temperature', type=float, default=.2)
    p.add_argument('--contrastive-positives', type=int, default=2)
    p.add_argument('--knn-hvg', type=int, default=2000)
    p.add_argument('--knn-pcs', type=int, default=50)
    p.add_argument('--knn-neighbors', type=int, default=3)
    p.add_argument('--auxiliary-warmup', type=int, default=10)
    p.add_argument('--source-weighting', choices=('equal_source', 'cells'), default='equal_source')
    p.add_argument('--audit-cells-per-stage', type=int, default=2048)
    p.add_argument('--max-cells-per-source', type=int, default=0, help='0 keeps all cells; positive values make small development runs')
    p.add_argument('--read-block-rows', type=int, default=2048)
    p.add_argument('--threads', type=int, default=16)
    p.add_argument('--device', default='auto', help='auto prefers one GPU; or cpu/cuda:N')
    p.add_argument('--seed', type=int, default=2026)
    p.add_argument('--prepare-only', action='store_true')
    p.add_argument('--resume', action='store_true')
    config_path = p.parse_known_args(argv)[0].config
    if config_path:
        p.set_defaults(**json.loads(config_path.read_text()))
    cfg = p.parse_args(argv)
    if cfg.output_dir is None:
        cfg.output_dir = ROOT/'output/task1'/('01.hurdle_mse_vae' if cfg.positive_loss == 'mse' else '01.hurdle_vae')
    if cfg.max_cells_per_source and cfg.max_cells_per_source < 6:
        p.error('--max-cells-per-source must allow at least two cells per official stage')
    return cfg


def run(cfg):
    import torch
    from vae.data import EXTERNAL_POLICY, build_graph, prepare_input, stage_order
    from vae.trainer import train, encode_all, sampled_official_audit

    torch.set_num_threads(cfg.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(cfg.seed)
    cfg.device = ('cuda:0' if torch.cuda.is_available() else 'cpu') if cfg.device == 'auto' else cfg.device
    device = torch.device(cfg.device)
    print('Compute:', device, flush=True)
    (cfg.output_dir/'config.json').write_text(json.dumps(vars(cfg), indent=2, default=str))
    x, batches, obs, genes, names, fingerprint, masks = prepare_input(cfg)
    obs.groupby(['source', 'stage'], observed=True).size().rename('cells').to_csv(cfg.output_dir/'training_populations.csv')
    if cfg.prepare_only:
        print('Prepared input. Run the same command without --prepare-only to train.')
        return
    stage_labels, stage_ranks = stage_order(obs.stage)
    (cfg.output_dir/'stage_order.json').write_text(json.dumps({label: rank+1 for rank, label in enumerate(stage_labels)}, indent=2, default=str))
    graph = build_graph(x, obs, genes, masks, fingerprint, cfg)
    model, history, stage_head = train(x, batches, genes, names, fingerprint, masks, cfg,
                                       graph, stage_labels, stage_ranks)
    embedding = encode_all(model, x, batches, obs, cfg, stage_head)
    embedding_path = cfg.output_dir/'embeddings_ALL_NOT_FOR_SUBMISSION.h5ad'
    embedding.write_h5ad(embedding_path, compression='gzip')
    reconstructed = sampled_official_audit(model, x, batches, embedding, genes, cfg)
    reconstructed.write_h5ad(cfg.output_dir/'reconstructed_Official_SAMPLE_NOT_FOR_SUBMISSION.h5ad', compression='gzip')
    (cfg.output_dir/'summary.json').write_text(json.dumps(dict(
        status='complete', model_type=model.model_type, epochs=history[-1]['epoch'],
        cells=len(obs), genes=len(genes), latent_dimensions=cfg.latent,
        source_cells=obs.source.value_counts().to_dict(), stage_labels=stage_labels,
        input_fingerprint=fingerprint, external_stage_policy=EXTERNAL_POLICY,
        positive_reconstruction_objective=cfg.positive_loss, source_weighting=cfg.source_weighting,
        temporal_holdout=False, embeddings=str(embedding_path)), indent=2, default=str))
    print('VAE complete:', cfg.output_dir, flush=True)


def main():
    cfg = arguments()
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
        os.environ[name] = str(cfg.threads)
    if not cfg.resume and not cfg.prepare_only and (cfg.output_dir/'checkpoint.pt').exists():
        raise FileExistsError('Training checkpoint exists: use --resume or another --output-dir')
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    run(cfg)


if __name__ == '__main__':
    main()
