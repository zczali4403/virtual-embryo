#!/usr/bin/env python3
"""Train adjacent-stage OT Flow Matching on frozen VAE embeddings."""
import argparse
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--config', type=Path, help='JSON parameter file; command-line options override it')
    p.add_argument('--model-dir', type=Path, default=ROOT/'output/task1/01.hurdle_vae')
    p.add_argument('--output-dir', type=Path, default=ROOT/'output/task1/02.ot_flow_matching')
    p.add_argument('--datasets', nargs='+', help='Defaults to every dataset')
    p.add_argument('--pairing', choices=('within_dataset', 'pooled'), default='within_dataset',
                   help='Pair adjacent observed stages within each dataset; pooled combines datasets')
    p.add_argument('--time-map', type=Path, help='Stage-to-time JSON; default is chronological stage rank')
    p.add_argument('--steps', type=int, default=20000)
    p.add_argument('--batch-size', type=int, default=512)
    p.add_argument('--hidden', type=int, default=256)
    p.add_argument('--depth', type=int, default=4)
    p.add_argument('--lr', type=float, default=5e-4)
    p.add_argument('--warmup-steps', type=int, default=500)
    p.add_argument('--ema-decay', type=float, default=.995)
    p.add_argument('--path-noise', type=float, default=0.)
    p.add_argument('--validation-fraction', type=float, default=.1)
    p.add_argument('--eval-cells', type=int, default=256)
    p.add_argument('--eval-every', type=int, default=1000)
    p.add_argument('--checkpoint-every', type=int, default=1000)
    p.add_argument('--log-every', type=int, default=200)
    p.add_argument('--rk4-steps-per-unit', type=int, default=16)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--device', default='auto')
    p.add_argument('--seed', type=int, default=2026)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--stop-after', type=int, default=0, help='Save and stop early for later resume')
    config_path = p.parse_known_args(argv)[0].config
    if config_path:
        p.set_defaults(**json.loads(config_path.read_text()))
    return p.parse_args(argv)


def run(cfg):
    import torch
    import pandas as pd
    from flow.trainer import load_inputs, make_intervals, interval_report, train, rollout_audit, plot_diagnostics
    from flow.model import METHOD

    torch.set_num_threads(cfg.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(cfg.seed)
    cfg.device = ('cuda:0' if torch.cuda.is_available() else 'cpu') if cfg.device == 'auto' else cfg.device
    print('Compute:', cfg.device, flush=True)
    obs, z, _, center, scale, stage_times, hashes = load_inputs(cfg)
    intervals = make_intervals(obs, cfg)
    (cfg.output_dir/'config.json').write_text(json.dumps(vars(cfg), indent=2, default=str))
    (cfg.output_dir/'stage_times.json').write_text(json.dumps(stage_times, indent=2, default=str))
    pd.DataFrame(interval_report(intervals)).to_csv(cfg.output_dir/'intervals.csv', index=False)
    obs.groupby(['source', 'stage', 'split'], observed=True).size().rename('cells').to_csv(cfg.output_dir/'populations.csv')
    field, selected, _, bank = train(z, obs, intervals, center, scale, stage_times, cfg, hashes)
    if field is None:
        return
    records = rollout_audit(field, bank, center, scale, obs, cfg)
    plot_diagnostics(cfg.output_dir)
    (cfg.output_dir/'summary.json').write_text(json.dumps(dict(
        status='complete', method=METHOD, completed_steps=cfg.steps, selected_step=selected['step'],
        cells=len(obs), training_cells=int(obs.split.eq('train').sum()),
        validation_cells=int(obs.split.eq('validation').sum()),
        intervals=len(intervals), evaluated_intervals=len(records),
        rollout_intervals_improved=sum(row['swd_improved'] for row in records),
        temporal_holdout=False, vae_frozen=True), indent=2, default=str))
    print('Flow complete:', cfg.output_dir, flush=True)


def main():
    cfg = arguments()
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[name] = str(cfg.threads)
    os.environ.setdefault('MPLCONFIGDIR', '/tmp/virtual_emb_mpl')
    if not cfg.resume and (cfg.output_dir/'checkpoint.pt').exists():
        raise FileExistsError('Training checkpoint exists: use --resume or another --output-dir')
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    run(cfg)


if __name__ == '__main__':
    main()
