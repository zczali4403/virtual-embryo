#!/usr/bin/env python3
"""Jointly optimize a pretrained VAE and a randomly initialized OT flow."""
import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--config', type=Path, help='JSON parameters; command-line options override them')
    p.add_argument('--vae-dir', type=Path, default=ROOT/'output/task1/01.hurdle_vae')
    p.add_argument('--input-cache-dir', type=Path, help='Defaults to --vae-dir')
    p.add_argument('--output-dir', type=Path, default=ROOT/'output/task1/02.joint_training')
    p.add_argument('--steps', type=int, default=20000)
    p.add_argument('--batch-size', type=int, default=128, help='VAE reconstruction batch')
    p.add_argument('--ot-batch-size', type=int, default=512, help='Cells per OT endpoint')
    p.add_argument('--hidden', type=int, default=256, help='Flow hidden width')
    p.add_argument('--depth', type=int, default=4, help='Flow depth')
    p.add_argument('--vae-lr', type=float, default=5e-5)
    p.add_argument('--flow-lr', type=float, default=5e-4)
    p.add_argument('--warmup-steps', type=int, default=500, help='Learning-rate warmup followed by cosine decay')
    p.add_argument('--ema-decay', type=float, default=.995)
    p.add_argument('--time-map', type=Path, help='Stage-to-time JSON; default is chronological stage rank')
    p.add_argument('--validation-fraction', type=float, default=.1)
    p.add_argument('--fm-weight', type=float, default=1.)
    p.add_argument('--fm-warmup-steps', type=int, default=1000, help='Ramp FM gradients into the encoder; flow gradients keep full weight')
    p.add_argument('--anchor-weight', type=float, default=.1)
    p.add_argument('--eval-cells', type=int, default=64)
    p.add_argument('--eval-every', type=int, default=1000)
    p.add_argument('--checkpoint-every', type=int, default=1000)
    p.add_argument('--log-every', type=int, default=200)
    p.add_argument('--rk4-steps-per-unit', type=int, default=16)
    p.add_argument('--device', default='auto')
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--seed', type=int, default=2026)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--stop-after', type=int, default=0, help='Save and stop before export; resume later')
    config = p.parse_known_args(argv)[0].config
    if config:
        p.set_defaults(**json.loads(config.read_text()))
    return p.parse_args(argv)


def file_hash(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def load_data(cfg):
    import h5py
    from anndata.io import read_elem
    import numpy as np
    from scipy import sparse
    import torch
    from vae.data import CACHE_NAME, SCHEMA, SparseExpression, read_sparse_x, stage_order, flow_stage_times, validate_data_policy
    from flow.model import METHOD

    model_path = cfg.vae_dir/'model.pt'
    vae_saved = torch.load(model_path, map_location='cpu', weights_only=True)
    settings = vae_saved['input_fingerprint']['data_settings']
    if settings.get('schema') != SCHEMA:
        raise ValueError('Pretrained VAE uses the old data policy; train a new permitted-stage VAE first')
    embedding = cfg.vae_dir/'embeddings_ALL_NOT_FOR_SUBMISSION.h5ad'
    with h5py.File(embedding, 'r') as handle:
        obs = read_elem(handle['obs'])[['source', 'stage', 'celltype_original']].copy()
        z = np.asarray(handle['obsm']['X_vae'], dtype=np.float32)
    validate_data_policy(obs, settings)
    identifier_hash = hashlib.sha256('\n'.join(obs.index.astype(str)).encode()).hexdigest()
    if identifier_hash != vae_saved['input_fingerprint']['training_cell_ids_sha256']:
        raise ValueError('Reference embedding cell IDs do not match the pretrained VAE')
    if z.shape != (len(obs), vae_saved['architecture']['latent']) or not np.isfinite(z).all():
        raise ValueError('Invalid reference embeddings')
    obs['embedding_row'] = np.arange(len(obs))
    stage_times = flow_stage_times(vae_saved['stage_labels'])
    if cfg.time_map:
        stage_times = {str(k): float(v) for k, v in json.loads(cfg.time_map.read_text()).items()}
    ordered, _ = stage_order(stage_times)
    times = np.array([stage_times[label] for label in ordered])
    if not np.isfinite(times).all() or not (np.diff(times) > 0).all():
        raise ValueError('Stage times must be finite and strictly chronological')
    if set(obs.stage.astype(str))-set(stage_times):
        raise ValueError('Missing stage times')
    obs['time'] = obs.stage.astype(str).map(stage_times).astype(float)
    # Fixed cell holdout per source/stage. Tiny populations stay in training.
    rng = np.random.default_rng(cfg.seed+102)
    heldout = np.zeros(len(obs), dtype=bool)
    for indices in obs.groupby(['source', 'stage'], observed=True).indices.values():
        if len(indices) >= 20:
            n = max(2, int(round(len(indices)*cfg.validation_fraction)))
            heldout[rng.choice(indices, min(n, len(indices)-2), replace=False)] = True
    obs['split'] = np.where(heldout, 'validation', 'train')
    center = z[~heldout].mean(0, dtype=np.float64).astype(np.float32)
    scale = float(np.sqrt(np.mean((z[~heldout].astype(np.float64)-center)**2)))
    if not math.isfinite(scale) or scale < 1e-6:
        raise ValueError('Degenerate reference latent geometry')
    anchor = torch.from_numpy(z)
    hashes = {str(path): file_hash(path) for path in (model_path, embedding)}
    flow_info = dict(method=METHOD, center=torch.from_numpy(center), scale=scale,
                     stage_times=stage_times, hashes=hashes, settings=dict(pairing='within_dataset'))
    cache = (cfg.input_cache_dir or cfg.vae_dir)/CACHE_NAME
    with h5py.File(cache, 'r') as handle:
        cached_obs, var = read_elem(handle['obs']), read_elem(handle['var'])
    if not cached_obs.index.equals(obs.index) or var.index.tolist() != vae_saved['gene_names']:
        raise ValueError('Expression, reference embeddings and genes must have identical order')
    x = SparseExpression(read_sparse_x(cache))
    batches = torch.tensor(obs.source.astype(str).map(
        {name: i for i, name in enumerate(vae_saved['batch_names'])}).to_numpy(), dtype=torch.long)
    ranks = torch.tensor(obs.stage.astype(str).map(
        {stage: i for i, stage in enumerate(vae_saved['stage_labels'])}).to_numpy(), dtype=torch.long)
    graph_path = cfg.vae_dir/'bbknn_connectivities.npz'
    if file_hash(graph_path) != vae_saved['auxiliary_fingerprint']['graph']['sha256']:
        raise ValueError('BBKNN graph must match the pretrained VAE')
    graph = sparse.load_npz(graph_path).tocsr()
    train_rows = np.flatnonzero(obs.split.eq('train').to_numpy())
    # Exclude validation cells as contrastive partners during joint training.
    graph = graph.multiply(obs.split.eq('train').to_numpy()[None, :]).tocsr()
    graph.eliminate_zeros()
    return x, batches, ranks, obs, anchor, graph, train_rows, vae_saved, flow_info


def make_intervals(obs):
    """Pair adjacent observed stages within each dataset, balancing datasets."""
    from vae.data import stage_order

    groups = obs.groupby('source', observed=True).indices
    intervals = []
    for source, indices in groups.items():
        stages, _ = stage_order(obs.iloc[indices].stage)
        for earlier, later in zip(stages[:-1], stages[1:]):
            endpoints = []
            for stage in (earlier, later):
                selected = indices[obs.iloc[indices].stage.astype(str).eq(stage).to_numpy()]
                endpoints.append({split: selected[obs.iloc[selected].split.eq(split).to_numpy()]
                                  for split in ('train', 'validation')})
            if not all(len(endpoint['train']) for endpoint in endpoints):
                raise ValueError('An adjacent interval has an empty training endpoint')
            intervals.append(dict(name=f'{source}__{earlier}_to_{later}', source=str(source),
                stage0=earlier, stage1=later,
                t0=float(obs.iloc[endpoints[0]['train'][0]].time),
                t1=float(obs.iloc[endpoints[1]['train'][0]].time),
                train0=endpoints[0]['train'], train1=endpoints[1]['train'],
                validation0=endpoints[0]['validation'], validation1=endpoints[1]['validation'],
                weight=1./len(groups)/(len(stages)-1)))
    if not intervals:
        raise ValueError('No adjacent-stage intervals')
    weight_sum = sum(bank['weight'] for bank in intervals)
    for bank in intervals:
        bank['weight'] /= weight_sum
    return intervals


def interval_report(intervals):
    return [{**{key: bank[key] for key in ('name', 'source', 'stage0', 'stage1', 't0', 't1', 'weight')},
             **{key+'_cells': len(bank[key]) for key in ('train0', 'train1', 'validation0', 'validation1')}}
            for bank in intervals]


def flow_objective(vae, field, x0, x1, b0, b1, anchor0, anchor1, center, scale, t0, t1, s,
                   encoder_weight=1.):
    from flow.model import exact_ot_pair, conditional_path

    # Caller disables dropout, not autograd: both endpoints remain trainable.
    mean0, _ = vae.encode(x0, b0)
    mean1, _ = vae.encode(x1, b1)
    z0, z1 = (mean0-center)/scale, (mean1-center)/scale
    # Keep flow learning identical while gradually allowing FM to reshape the VAE.
    z0 = z0.detach()+encoder_weight*(z0-z0.detach())
    z1 = z1.detach()+encoder_weight*(z1-z1.detach())
    paired, _, cost = exact_ot_pair(z0, z1)
    position, timepoint, velocity = conditional_path(z0, paired, s, t0, t1)
    fm = (field(position, timepoint)-velocity).square().mean()
    anchor = .5*(((mean0-anchor0.detach())/scale).square().mean()
                 + ((mean1-anchor1.detach())/scale).square().mean())
    return fm, anchor, cost


def evaluate(vae, field, x, batches, anchor, intervals, center, scale, cfg, step):
    import numpy as np
    import torch
    from flow.model import exact_ot_pair, conditional_path, rollout

    vae.eval(); field.eval()
    device = next(vae.parameters()).device
    # Same cells, times, projection directions and decoder randomness at each check.
    rng = np.random.default_rng(cfg.seed+201)
    generator = torch.Generator(device=device).manual_seed(cfg.seed+202)
    records = []
    with torch.no_grad():
        directions = torch.randn((x.shape[1], 32), device=device, generator=generator)
        for interval in intervals:
            n = min(cfg.eval_cells, len(interval['validation0']), len(interval['validation1']))
            if n < 2:
                continue
            rows0 = rng.choice(interval['validation0'], n, replace=False)
            rows1 = rng.choice(interval['validation1'], n, replace=False)
            x0, x1 = x[rows0].to(device), x[rows1].to(device)
            b0, b1 = batches[rows0].to(device), batches[rows1].to(device)
            m0, _ = vae.encode(x0, b0); m1, _ = vae.encode(x1, b1)
            z0, z1 = (m0-center)/scale, (m1-center)/scale
            paired, _, _ = exact_ot_pair(z0, z1)
            s = torch.tensor(rng.uniform(.01, .99, (n, 1)), device=device, dtype=z0.dtype)
            position, timepoint, velocity = conditional_path(z0, paired, s, interval['t0'], interval['t1'])
            prediction = rollout(field, z0, interval['t0'], interval['t1'], cfg.rk4_steps_per_unit)*scale+center
            # Independent generated/observed populations; OT pairs are not lineage labels.
            generated = vae.sample(prediction, b1, target_sum=x1.expm1().sum(1), generator=generator)
            measured = vae.observed_gene_mask[b1[0]]
            projection = directions*measured[:, None]
            projection = projection/projection.norm(dim=0, keepdim=True).clamp_min(1e-8)
            swd = ((generated@projection).sort(dim=0).values-(x1@projection).sort(dim=0).values).square().mean().sqrt()
            drift = .5*(((m0-anchor[rows0].to(device))/scale).square().mean()
                        + ((m1-anchor[rows1].to(device))/scale).square().mean())
            records.append(dict(step=step, interval=interval['name'], weight=interval['weight'], cells=n,
                expression_swd=float(swd),
                expression_mean_mse=float((generated.mean(0)-x1.mean(0))[measured].square().mean()),
                detection_mse=float(((generated > 0).float().mean(0)-(x1 > 0).float().mean(0))[measured].square().mean()),
                velocity_mse=float((field(position, timepoint)-velocity).square().mean()),
                anchor_mse=float(drift)))
    if not records:
        raise ValueError('No interval has two validation cells at both endpoints')
    total_weight = sum(row['weight'] for row in records)
    metrics = {key: sum(row[key]*row['weight'] for row in records)/total_weight for key in
               ('expression_swd', 'expression_mean_mse', 'detection_mse', 'velocity_mse', 'anchor_mse')}
    print(f'Validation {step}: expression SWD={metrics["expression_swd"]:.5f}; '
          f'FM={metrics["velocity_mse"]:.5f}; anchor={metrics["anchor_mse"]:.5f}', flush=True)
    return dict(step=step, **metrics), records


def export_models(vae, field, stage_head, x, batches, obs, vae_saved, flow_info, cfg, selected):
    from vae.trainer import encode_all, save_checkpoint

    vae_dir, flow_dir = cfg.output_dir/'vae', cfg.output_dir/'flow'
    vae_dir.mkdir(exist_ok=True); flow_dir.mkdir(exist_ok=True)
    details = dict(steps=cfg.steps, selected_step=selected['step'], settings=vars(cfg).copy(),
                   flow_initialization='random', vae_frozen=False,
                   selection='lowest validation expression SWD of paired EMA models, including step zero',
                   validation=selected['validation'], temporal_holdout=False,
                   validation_cells_seen_by_pretrained_vae=True)
    details['settings'] = {k: str(v) if isinstance(v, Path) else v for k, v in details['settings'].items()}
    updated = dict(vae_saved, model=vae.state_dict(), stage_head=stage_head.state_dict(), joint_training=details,
                   latent_warning='Use the matching flow exported by this joint training run')
    save_checkpoint(vae_dir/'model.pt', updated)
    objective = vae_saved['training_signature']
    export_cfg = SimpleNamespace(batch_size=cfg.batch_size, latent=vae.architecture['latent'],
        mass_weight=objective['mass_weight'], composition_weight=objective['composition_weight'])
    vae.eval()
    embedding = encode_all(vae, x, batches, obs, export_cfg, stage_head)
    embedding_path = vae_dir/'embeddings_ALL_NOT_FOR_SUBMISSION.h5ad'
    embedding.write_h5ad(embedding_path, compression='gzip')
    hashes = {str(path): file_hash(path) for path in (vae_dir/'model.pt', embedding_path)}
    updated_flow = dict(flow_info, architecture=field.architecture, field=field.state_dict(),
                       hashes=hashes, joint_training=details, step=selected['step'], completed_steps=cfg.steps,
                       validation=selected['validation'], selection=details['selection'])
    save_checkpoint(flow_dir/'model.pt', updated_flow)
    (flow_dir/'stage_times.json').write_text(json.dumps(flow_info['stage_times'], indent=2))
    (cfg.output_dir/'summary.json').write_text(json.dumps(dict(status='complete', **details), indent=2))
    print(f'Joint models exported: {vae_dir} and {flow_dir}', flush=True)


def run(cfg):
    import numpy as np
    import pandas as pd
    import torch
    from vae.model import HurdleVAE, OrdinalStageHead, loss_components, graph_contrastive_loss
    from vae.trainer import save_checkpoint
    from flow.model import VelocityField

    torch.set_num_threads(cfg.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(cfg.seed)
    cfg.device = ('cuda:0' if torch.cuda.is_available() else 'cpu') if cfg.device == 'auto' else cfg.device
    device = torch.device(cfg.device)
    print(f'Joint training on {device}: pretrained VAE, randomly initialized flow', flush=True)
    x, batches, ranks, obs, anchor, graph, train_rows, vae_saved, flow_info = load_data(cfg)
    intervals = make_intervals(obs)
    # Construct flow first so VAE initialization does not alter its random seed sequence.
    field = VelocityField(vae_saved['architecture']['latent'], cfg.hidden, cfg.depth,
                          float(obs.time.min()), float(obs.time.max())).to(device)
    vae = HurdleVAE(**vae_saved['architecture']).to(device)
    vae.load_state_dict(vae_saved['model'])
    stage_head = OrdinalStageHead(vae.architecture['latent'], len(vae_saved['stage_labels'])).to(device)
    stage_head.load_state_dict(vae_saved['stage_head'])
    ema_vae = copy.deepcopy(vae).eval().requires_grad_(False)
    ema_head = copy.deepcopy(stage_head).eval().requires_grad_(False)
    ema_field = copy.deepcopy(field).eval().requires_grad_(False)
    center, scale = flow_info['center'].to(device), flow_info['scale']
    objective = vae_saved['training_signature']
    vae_parameters = list(vae.parameters())+list(stage_head.parameters())
    flow_parameters = list(field.parameters())
    optimizer = torch.optim.AdamW([
        dict(params=vae_parameters, lr=cfg.vae_lr, weight_decay=1e-5),
        dict(params=flow_parameters, lr=cfg.flow_lr, weight_decay=1e-4)], fused=device.type == 'cuda')
    sizes = torch.bincount(batches[train_rows], minlength=len(vae_saved['batch_names'])).float()
    source_weights = (len(train_rows)/(len(sizes)*sizes) if objective.get('source_weighting', 'cells') == 'equal_source'
                      else torch.ones_like(sizes)).to(device)
    rng = np.random.default_rng(cfg.seed+203)
    graph_rng = np.random.default_rng(cfg.seed+204)
    flow_rng = np.random.default_rng(cfg.seed+104)
    sampler = torch.Generator(device=device).manual_seed(cfg.seed+105)
    pools = [{key: torch.as_tensor(bank[key], device=device) for key in ('train0', 'train1')} for bank in intervals]
    probabilities = np.array([interval['weight'] for interval in intervals])
    settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(cfg).items() if k not in
                ('config', 'vae_dir', 'input_cache_dir', 'output_dir', 'resume', 'stop_after', 'device', 'threads')}
    settings['stage_times'] = flow_info['stage_times']
    origins = {Path(path).name: value for path, value in flow_info['hashes'].items()}
    flow_info['settings'].update(settings)
    history, validation, by_interval = [], [], []
    best_score, first_step = float('inf'), 1

    def snapshot(step, record, averaged=False):
        v, h, f = (ema_vae, ema_head, ema_field) if averaged else (vae, stage_head, field)
        return dict(step=step, vae=v.state_dict(), stage_head=h.state_dict(), field=f.state_dict(),
                    validation=record, settings=settings, origins=origins)

    if cfg.resume:
        saved = torch.load(cfg.output_dir/'checkpoint.pt', map_location='cpu', weights_only=True)
        if saved['settings'] != settings or saved['origins'] != origins:
            raise ValueError('Resume requires the same joint settings and pretrained models')
        vae.load_state_dict(saved['vae']); stage_head.load_state_dict(saved['stage_head'])
        field.load_state_dict(saved['field']); optimizer.load_state_dict(saved['optimizer'])
        ema_vae.load_state_dict(saved['ema_vae']); ema_head.load_state_dict(saved['ema_head'])
        ema_field.load_state_dict(saved['ema_field'])
        rng.bit_generator.state = saved['numpy_rng']; graph_rng.bit_generator.state = saved['graph_rng']
        flow_rng.bit_generator.state = saved['flow_numpy_rng']; sampler.set_state(saved['sampler_rng'])
        torch.set_rng_state(saved['torch_rng'])
        if device.type == 'cuda' and saved['cuda_rng'] is not None:
            torch.cuda.set_rng_state(saved['cuda_rng'], device)
        history, validation, by_interval = saved['history'], saved['validation_history'], saved['by_interval']
        best_score, first_step = saved['best_score'], saved['step']+1
        print(f'Resume joint update {first_step}; encoder, decoder, stage head and flow restored.', flush=True)
    else:
        initial, rows = evaluate(ema_vae, ema_field, x, batches, anchor, intervals, center, scale, cfg, 0)
        validation.append(initial); by_interval.extend(rows)
        best_score = initial['expression_swd']
        save_checkpoint(cfg.output_dir/'best_model.pt', snapshot(0, initial, averaged=True))
    (cfg.output_dir/'config.json').write_text(json.dumps(vars(cfg), indent=2, default=str))
    obs[['source', 'stage', 'split']].to_csv(cfg.output_dir/'cell_splits.csv.gz', compression='gzip')
    pd.DataFrame(interval_report(intervals)).to_csv(cfg.output_dir/'intervals.csv', index=False)
    print(f'{len(train_rows):,} training cells; {len(intervals)} within-dataset intervals; '
          f'VAE lr={cfg.vae_lr:g}, flow lr={cfg.flow_lr:g}.', flush=True)
    print('Validation excludes cells from joint updates, but the pretrained VAE already saw them; '
          'this is not temporal holdout. Latent center/scale stay fixed.', flush=True)
    started = time.monotonic()
    for step in range(first_step, cfg.steps+1):
        vae.train(); stage_head.train(); field.train()
        lr_factor = min(1., step/cfg.warmup_steps)*(.1+.9*.5*(1+math.cos(math.pi*step/cfg.steps)))
        optimizer.param_groups[0]['lr'] = cfg.vae_lr*lr_factor
        optimizer.param_groups[1]['lr'] = cfg.flow_lr*lr_factor
        optimizer.zero_grad(set_to_none=True)
        rows = rng.choice(train_rows, cfg.batch_size, replace=True)
        xb, bb = x[rows].to(device), batches[rows].to(device)
        parameters, mean, logvar = vae(xb, bb)
        components = loss_components(xb, parameters, mean, logvar, vae.observed_gene_mask[bb], 1.,
            mass_weight=objective['mass_weight'], composition_weight=objective['composition_weight'],
            positive_loss=vae.positive_loss)
        ordinal = stage_head.loss(mean, ranks[rows].to(device))
        contrast = (graph_contrastive_loss(vae, x, batches, rows, mean, graph, graph_rng,
                    objective['contrastive_temperature'], objective['contrastive_positives'])
                    if objective['contrastive_weight'] else mean.sum(1)*0)
        reconstruction = (components['loss']*source_weights[bb]).mean()
        ordinal = (ordinal*source_weights[bb]).mean()
        contrast = (contrast*source_weights[bb]).mean()
        vae_loss = reconstruction+objective['stage_weight']*ordinal+objective['contrastive_weight']*contrast
        vae_loss.backward()
        # Release the gene-sized reconstruction graph before the OT pass.
        del components, parameters, mean, logvar, xb
        bank_index = int(flow_rng.choice(len(intervals), p=probabilities))
        interval, pool = intervals[bank_index], pools[bank_index]
        rows0, rows1 = [pool[key][torch.randint(len(pool[key]), (cfg.ot_batch_size,),
                       generator=sampler, device=device)].cpu().numpy() for key in ('train0', 'train1')]
        vae.eval()  # Stable posterior means; gradients are still enabled.
        s = torch.rand((cfg.ot_batch_size, 1), device=device, generator=sampler)
        encoder_weight = min(1., step/max(1, cfg.fm_warmup_steps))
        fm, anchor_loss, cost = flow_objective(vae, field,
            x[rows0].to(device), x[rows1].to(device), batches[rows0].to(device), batches[rows1].to(device),
            anchor[rows0].to(device), anchor[rows1].to(device), center, scale, interval['t0'], interval['t1'], s,
            encoder_weight=encoder_weight)
        dynamics_loss = cfg.fm_weight*fm+cfg.anchor_weight*anchor_loss
        if not torch.isfinite(vae_loss+dynamics_loss):
            raise RuntimeError(f'Nonfinite joint loss at step {step}')
        dynamics_loss.backward()
        vae_norm = torch.nn.utils.clip_grad_norm_(vae_parameters, 10., error_if_nonfinite=True)
        flow_norm = torch.nn.utils.clip_grad_norm_(flow_parameters, 5., error_if_nonfinite=True)
        optimizer.step()
        with torch.no_grad():
            for averaged, current in ((ema_vae, vae), (ema_head, stage_head), (ema_field, field)):
                for target, parameter in zip(averaged.parameters(), current.parameters()):
                    target.lerp_(parameter, 1-cfg.ema_decay)
        ending = step == cfg.steps or step == cfg.stop_after
        if step % cfg.log_every == 0 or ending:
            row = dict(step=step, loss=float((vae_loss+dynamics_loss).detach()),
                reconstruction=float(reconstruction.detach()), ordinal=float(ordinal.detach()),
                contrastive=float(contrast.detach()), fm=float(fm.detach()), anchor=float(anchor_loss.detach()),
                fm_weight=cfg.fm_weight, fm_encoder_weight=encoder_weight, ot_cost=float(cost),
                vae_lr=cfg.vae_lr*lr_factor, flow_lr=cfg.flow_lr*lr_factor, vae_gradient_norm=float(vae_norm),
                flow_gradient_norm=float(flow_norm), elapsed_seconds=time.monotonic()-started)
            history.append(row)
            print(f'Joint {step}/{cfg.steps}: VAE={float(vae_loss.detach()):.5f}, FM={row["fm"]:.5f}, '
                  f'anchor={row["anchor"]:.5f}, FM encoder weight={encoder_weight:.3f}', flush=True)
        if step % cfg.eval_every == 0 or ending:
            record, records = evaluate(ema_vae, ema_field, x, batches, anchor, intervals, center, scale, cfg, step)
            validation.append(record); by_interval.extend(records)
            if record['expression_swd'] < best_score:
                best_score = record['expression_swd']
                save_checkpoint(cfg.output_dir/'best_model.pt', snapshot(step, record, averaged=True))
        if step % cfg.checkpoint_every == 0 or step % cfg.eval_every == 0 or ending:
            payload = snapshot(step, validation[-1])
            payload.update(optimizer=optimizer.state_dict(), best_score=best_score, history=history,
                ema_vae=ema_vae.state_dict(), ema_head=ema_head.state_dict(), ema_field=ema_field.state_dict(),
                validation_history=validation, by_interval=by_interval, numpy_rng=rng.bit_generator.state,
                graph_rng=graph_rng.bit_generator.state, flow_numpy_rng=flow_rng.bit_generator.state,
                sampler_rng=sampler.get_state(), torch_rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state(device) if device.type == 'cuda' else None)
            save_checkpoint(cfg.output_dir/'checkpoint.pt', payload)
            pd.DataFrame(history).to_csv(cfg.output_dir/'training_history.csv', index=False)
            pd.DataFrame(validation).to_csv(cfg.output_dir/'validation_history.csv', index=False)
            pd.DataFrame(by_interval).to_csv(cfg.output_dir/'validation_by_interval.csv', index=False)
        if cfg.stop_after and step >= cfg.stop_after and step < cfg.steps:
            print(f'Stopped at {step}; use --resume to continue.', flush=True)
            return
    selected = torch.load(cfg.output_dir/'best_model.pt', map_location='cpu', weights_only=True)
    print(f'Selected joint update {selected["step"]}: validation expression SWD='
          f'{selected["validation"]["expression_swd"]:.5f}', flush=True)
    vae.load_state_dict(selected['vae']); stage_head.load_state_dict(selected['stage_head'])
    field.load_state_dict(selected['field'])
    export_models(vae, field, stage_head, x, batches, obs, vae_saved, flow_info, cfg, selected)


def main():
    cfg = arguments()
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[name] = str(cfg.threads)
    if cfg.output_dir.resolve() == cfg.vae_dir.resolve():
        raise ValueError('Joint output must use its own directory')
    if not cfg.resume and (cfg.output_dir/'best_model.pt').exists():
        raise FileExistsError('Joint output exists: use --resume or another --output-dir')
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    run(cfg)


if __name__ == '__main__':
    main()
