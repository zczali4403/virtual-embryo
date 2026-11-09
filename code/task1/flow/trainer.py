"""Prepare adjacent-stage populations and train the OT flow field."""
import copy
import hashlib
import json
import math
import re
import time

import anndata as ad
from anndata.io import read_elem
import h5py
import numpy as np
import pandas as pd
import torch

from .model import METHOD, VelocityField, conditional_path, exact_ot_pair, rollout


def save_checkpoint(path, payload):
    temporary = path.with_suffix('.tmp')
    torch.save(payload, temporary)
    temporary.replace(path)

def stage_key(label):
    match = re.fullmatch(r'([EP])(\d+(?:\.\d+)?)', str(label))
    if match is None:
        raise ValueError(f'Unrecognized/mixed stage: {label}')
    return match[1] == 'P', float(match[2])


def load_inputs(cfg):
    model_path = cfg.model_dir/'model.pt'
    embedding_path = cfg.model_dir/'embeddings_ALL_NOT_FOR_SUBMISSION.h5ad'
    saved = torch.load(model_path, map_location='cpu', weights_only=True)
    hashes = {}
    for path in (model_path, embedding_path):
        with path.open('rb') as handle:
            hashes[str(path)] = hashlib.file_digest(handle, 'sha256').hexdigest()
    with h5py.File(embedding_path, 'r') as handle:
        original_obs = read_elem(handle['obs'])
        z = np.asarray(handle['obsm']['X_vae'], dtype=np.float32)
    identifier_hash = hashlib.sha256('\n'.join(original_obs.index.astype(str)).encode()).hexdigest()
    if identifier_hash != saved['input_fingerprint']['training_cell_ids_sha256']:
        raise ValueError('Embedding cell IDs do not match the frozen VAE')
    if z.shape != (len(original_obs), saved['architecture']['latent']) or not np.isfinite(z).all():
        raise ValueError('Invalid VAE latent means')
    obs = original_obs[['source', 'stage', 'celltype_original']].copy()
    obs['embedding_row'] = np.arange(len(obs))
    if cfg.datasets:
        unknown = set(cfg.datasets)-set(obs.source.astype(str))
        if unknown:
            raise ValueError(f'Unknown datasets: {sorted(unknown)}')
        keep = obs.source.astype(str).isin(cfg.datasets).to_numpy()
        obs, z = obs.loc[keep].copy(), z[keep]
    stage_labels = sorted(saved.get('stage_labels', obs.stage.astype(str).unique()), key=stage_key)
    stage_times = {label: float(i) for i, label in enumerate(stage_labels)}
    if cfg.time_map:
        stage_times = {str(k): float(v) for k, v in json.loads(cfg.time_map.read_text()).items()}
    if set(obs.stage.astype(str))-set(stage_times):
        raise ValueError('Missing stage times')
    ordered = sorted(stage_times, key=stage_key)
    times = np.array([stage_times[key] for key in ordered])
    if not np.isfinite(times).all() or not (np.diff(times) > 0).all():
        raise ValueError('Stage times must be finite and strictly chronological')
    obs['time'] = obs.stage.astype(str).map(stage_times).astype(float)
    if not len(obs) or len(obs.stage.unique()) < 2:
        raise ValueError('Need observations at two or more stages')
    # Fixed cell holdout per source/stage. Tiny strata stay in training and are
    # explicitly excluded from held-out evaluation rather than fabricated.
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
        raise ValueError('Degenerate latent geometry')
    z = np.asarray((z-center)/scale, dtype=np.float32)
    return obs, z, saved, center, scale, stage_times, hashes


def make_intervals(obs, cfg):
    groups = (obs.groupby('source', observed=True).indices if cfg.pairing == 'within_dataset'
              else {'pooled': np.arange(len(obs))})
    intervals = []
    for source, indices in groups.items():
        stages = sorted(obs.iloc[indices].stage.astype(str).unique(), key=stage_key)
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
        raise ValueError('No adjacent-stage intervals; inspect selected datasets')
    # Datasets with one stage contribute no intervals; normalize eligible groups.
    weight_sum = sum(bank['weight'] for bank in intervals)
    for bank in intervals:
        bank['weight'] /= weight_sum
    return intervals


def interval_report(intervals):
    return [{**{key: bank[key] for key in ('name', 'source', 'stage0', 'stage1', 't0', 't1', 'weight')},
             **{key+'_cells': len(bank[key]) for key in ('train0', 'train1', 'validation0', 'validation1')}}
            for bank in intervals]


@torch.no_grad()
def validation_bank(z, intervals, cfg):
    rng = np.random.default_rng(cfg.seed+103)
    bank = []
    for interval in intervals:
        n = min(cfg.eval_cells, len(interval['validation0']), len(interval['validation1']))
        if n < 2:
            continue
        rows0 = rng.choice(interval['validation0'], n, replace=False)
        rows1 = rng.choice(interval['validation1'], n, replace=False)
        x0, x1 = z[rows0], z[rows1]
        paired, _, cost = exact_ot_pair(x0, x1)
        s = torch.as_tensor(rng.uniform(.01, .99, (n, 1)), dtype=z.dtype, device=z.device)
        noise = torch.as_tensor(rng.normal(size=x0.shape), dtype=z.dtype, device=z.device)
        x, t, velocity = conditional_path(x0, paired, s, interval['t0'], interval['t1'], noise, cfg.path_noise)
        bank.append(dict(interval=interval, rows0=rows0, rows1=rows1,
                         x0=x0, x1=x1, x=x, t=t, velocity=velocity, ot_cost=float(cost)))
    if not bank:
        raise ValueError('No interval has held-out cells at both endpoints')
    return bank


@torch.no_grad()
def evaluate(field, bank, step):
    field.eval()
    records = []
    weight = sum(item['interval']['weight'] for item in bank)
    mean_loss, zero_baseline = 0., 0.
    for item in bank:
        loss = float((field(item['x'], item['t'])-item['velocity']).square().mean())
        baseline = float(item['velocity'].square().mean())
        mean_loss += item['interval']['weight']*loss/weight
        zero_baseline += item['interval']['weight']*baseline/weight
        records.append(dict(step=step, interval=item['interval']['name'], cells=len(item['x']),
                            velocity_mse=loss, zero_velocity_mse=baseline))
    return dict(step=step, velocity_mse=mean_loss, zero_velocity_mse=zero_baseline), records


def training_settings(cfg):
    return {key: getattr(cfg, key) for key in (
        'steps', 'batch_size', 'hidden', 'depth', 'lr', 'warmup_steps', 'ema_decay',
        'path_noise', 'validation_fraction', 'eval_cells', 'eval_every', 'seed', 'pairing', 'datasets')}


def train(z, obs, intervals, center, scale, stage_times, cfg, hashes):
    device = torch.device(cfg.device)
    z = torch.as_tensor(z, device=device)
    field = VelocityField(z.shape[1], cfg.hidden, cfg.depth, float(obs.time.min()), float(obs.time.max())).to(device)
    ema = copy.deepcopy(field).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(field.parameters(), lr=cfg.lr, weight_decay=1e-4, fused=device.type == 'cuda')
    rng = np.random.default_rng(cfg.seed+104)
    generator = torch.Generator(device=device).manual_seed(cfg.seed+105)
    pools = [{key: torch.as_tensor(bank[key], device=device) for key in ('train0', 'train1')} for bank in intervals]
    probabilities = np.array([bank['weight'] for bank in intervals])
    counts = torch.zeros(len(z), dtype=torch.int64, device=device)
    audit_bank = validation_bank(z, intervals, cfg)
    history, validation, interval_validation = [], [], []
    first_step, best_loss, best_step = 1, math.inf, 0
    if cfg.resume:
        saved = torch.load(cfg.output_dir/'checkpoint.pt', map_location='cpu', weights_only=True)
        # Check the two actual inputs; source-code edits do not invalidate a run.
        previous_hashes = {path.rsplit('/', 1)[-1]: value for path, value in saved['hashes'].items()}
        if any(previous_hashes[path.rsplit('/', 1)[-1]] != value for path, value in hashes.items()):
            raise ValueError('Resume requires the same VAE and embeddings')
        for key, expected in [('method', METHOD), ('settings', training_settings(cfg)), ('stage_times', stage_times),
                              ('architecture', field.architecture)]:
            actual = {k: saved[key][k] for k in expected} if key == 'settings' else saved[key]
            if actual != expected:
                raise ValueError(f'Resume mismatch: {key}')
        field.load_state_dict(saved['field']); ema.load_state_dict(saved['ema'])
        optimizer.load_state_dict(saved['optimizer'])
        rng.bit_generator.state = saved['numpy_rng']
        if torch.device(saved['device']).type == device.type:
            generator.set_state(saved['sampler_rng'])
        torch.set_rng_state(saved['torch_rng'])
        if device.type == 'cuda' and saved['cuda_rng'] is not None:
            torch.cuda.set_rng_state(saved['cuda_rng'], device)
        counts.copy_(saved['draw_counts'])
        history, validation, interval_validation = saved['history'], saved['validation'], saved['interval_validation']
        first_step, best_loss, best_step = saved['step']+1, saved['best_loss'], saved['best_step']
        print(f'Resume after update {saved["step"]}; optimizer and sampling states restored.', flush=True)
    else:
        initial, rows = evaluate(ema, audit_bank, 0)
        validation.append(initial); interval_validation.extend(rows)
    print(f'OT-CFM: {len(z):,} cells, {len(intervals)} adjacent intervals, {z.shape[1]}D; '
          f'pairing={cfg.pairing}; {device}.', flush=True)
    print(f'{len(audit_bank)} intervals have cell-held-out evaluation; no temporal holdout. '
          'VAE is frozen and was fit on these cells.', flush=True)
    print('Exact balanced minibatch OT; shared state/time field; dataset and celltype are not field inputs.', flush=True)
    print('Entire latent matrix resides on the training device; no expression matrix/decoder in the update loop.', flush=True)
    started = last_log = time.monotonic()
    running_loss = running_cost = 0.
    running_steps = 0
    completed = first_step-1
    for step in range(first_step, cfg.steps+1):
        field.train()
        bank_index = int(rng.choice(len(intervals), p=probabilities))
        interval, pool = intervals[bank_index], pools[bank_index]
        rows0, rows1 = [pool[key][torch.randint(len(pool[key]), (cfg.batch_size,),
                         generator=generator, device=device)] for key in ('train0', 'train1')]
        for rows in (rows0, rows1):
            counts.index_add_(0, rows, torch.ones_like(rows))
        x0, target = z[rows0], z[rows1]
        x1, _, cost = exact_ot_pair(x0, target)
        s = torch.rand((len(x0), 1), device=device, generator=generator)
        noise = torch.randn(x0.shape, device=device, generator=generator) if cfg.path_noise else None
        x, t, velocity = conditional_path(x0, x1, s, interval['t0'], interval['t1'], noise, cfg.path_noise)
        learning_rate = cfg.lr*min(1., step/cfg.warmup_steps)*(.1+.9*.5*(1+math.cos(math.pi*step/cfg.steps)))
        optimizer.param_groups[0]['lr'] = learning_rate
        optimizer.zero_grad(set_to_none=True)
        loss = (field(x, t)-velocity).square().mean()
        if not torch.isfinite(loss):
            raise RuntimeError(f'Nonfinite loss at update {step}')
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(field.parameters(), 5., error_if_nonfinite=True)
        optimizer.step()
        with torch.no_grad():
            for averaged, current in zip(ema.parameters(), field.parameters()):
                averaged.lerp_(current, 1-cfg.ema_decay)
        running_loss += float(loss.detach()); running_cost += float(cost); running_steps += 1
        completed = step
        ending = step == cfg.steps or step == cfg.stop_after
        if step % cfg.log_every == 0 or ending:
            elapsed = time.monotonic()-last_log
            row = dict(step=step, loss=running_loss/running_steps, ot_cost=running_cost/running_steps,
                       lr=learning_rate, gradient_norm=float(norm), steps_per_second=running_steps/elapsed,
                       elapsed_seconds=time.monotonic()-started)
            history.append(row)
            print(f'Update {step}/{cfg.steps}: FM={row["loss"]:.5f}; OT cost={row["ot_cost"]:.3f}; '
                  f'{row["steps_per_second"]:.1f} updates/s; {row["elapsed_seconds"]/60:.1f} min', flush=True)
            running_loss = running_cost = 0.; running_steps = 0; last_log = time.monotonic()
        if step % cfg.eval_every == 0 or ending:
            record, rows = evaluate(ema, audit_bank, step)
            validation.append(record); interval_validation.extend(rows)
            print(f'  Held-out FM={record["velocity_mse"]:.5f}; zero-velocity baseline='
                  f'{record["zero_velocity_mse"]:.5f}', flush=True)
            if record['velocity_mse'] < best_loss:
                best_loss, best_step = record['velocity_mse'], step
                save_checkpoint(cfg.output_dir/'best_model.pt', dict(method=METHOD, field=ema.state_dict(),
                    architecture=field.architecture, step=step, validation=record, center=torch.from_numpy(center),
                    scale=scale, stage_times=stage_times, hashes=hashes, settings=training_settings(cfg)))
        if step % cfg.checkpoint_every == 0 or step % cfg.eval_every == 0 or ending:
            save_checkpoint(cfg.output_dir/'checkpoint.pt', dict(method=METHOD, step=step,
                field=field.state_dict(), ema=ema.state_dict(), optimizer=optimizer.state_dict(),
                architecture=field.architecture, settings=training_settings(cfg), hashes=hashes,
                center=torch.from_numpy(center), scale=scale, stage_times=stage_times,
                history=history, validation=validation, interval_validation=interval_validation,
                best_loss=best_loss, best_step=best_step, numpy_rng=rng.bit_generator.state,
                sampler_rng=generator.get_state(), torch_rng=torch.get_rng_state(), cuda_rng=(torch.cuda.get_rng_state(device) if device.type == 'cuda' else None),
                device=str(device), draw_counts=counts))
            pd.DataFrame(history).to_csv(cfg.output_dir/'training_history.csv', index=False)
            pd.DataFrame(validation).to_csv(cfg.output_dir/'validation_history.csv', index=False)
            pd.DataFrame(interval_validation).to_csv(cfg.output_dir/'validation_by_interval.csv', index=False)
        if cfg.stop_after and step >= cfg.stop_after:
            break
    obs = obs.copy(); obs['training_draws'] = counts.cpu().numpy()
    obs.to_csv(cfg.output_dir/'cell_splits_and_coverage.csv.gz', compression='gzip')
    if completed < cfg.steps:
        (cfg.output_dir/'status.json').write_text(json.dumps(dict(status='stopped', step=completed, resumable=True), indent=2, default=str))
        return None, None, z, audit_bank
    selected = torch.load(cfg.output_dir/'best_model.pt', map_location='cpu', weights_only=True)
    selected.update(completed_steps=completed, selection='lowest fixed held-out EMA velocity MSE')
    save_checkpoint(cfg.output_dir/'model.pt', selected)
    field.load_state_dict(selected['field']); field.eval()
    return field, selected, z, audit_bank


@torch.no_grad()
def rollout_audit(field, bank, center, scale, obs, cfg):
    device = next(field.parameters()).device
    generator = torch.Generator(device=device).manual_seed(cfg.seed+106)
    directions = torch.randn((len(center), 64), device=device, generator=generator)
    directions = directions/directions.norm(dim=0, keepdim=True)
    def swd(a, b):
        return float(((a@directions).sort(dim=0).values-(b@directions).sort(dim=0).values).square().mean().sqrt())
    records, metadata, before, after = [], [], [], []
    for item in bank:
        interval = item['interval']
        predicted = rollout(field, item['x0'], interval['t0'], interval['t1'], cfg.rk4_steps_per_unit)
        identity = swd(item['x0'], item['x1']); score = swd(predicted, item['x1'])
        records.append(dict(interval=interval['name'], cells=len(predicted), source_stage=interval['stage0'],
            target_stage=interval['stage1'], identity_swd=identity, predicted_swd=score,
            swd_improved=score < identity,
            centroid_rmse=float((predicted.mean(0)-item['x1'].mean(0)).square().mean().sqrt())))
        meta = obs.iloc[item['rows0']][['source', 'celltype_original']].copy()
        meta['ancestor_cell_id'] = meta.index.astype(str)
        meta['ancestor_celltype'] = meta.pop('celltype_original')
        meta['source_stage'], meta['stage'] = interval['stage0'], interval['stage1']
        meta['interval'] = interval['name']
        meta['output_kind'] = 'heldout_cell_rollout_not_temporal_holdout'
        meta.index = [f'{interval["name"]}::{i}' for i in range(len(meta))]
        metadata.append(meta)
        before.append(item['x0'].cpu().numpy()*scale+center)
        after.append(predicted.cpu().numpy()*scale+center)
    pd.DataFrame(records).to_csv(cfg.output_dir/'rollout_validation.csv', index=False)
    output = ad.AnnData(np.concatenate(after), obs=pd.concat(metadata))
    output.obsm['X_vae'] = output.X.copy()
    output.obsm['X_start'] = np.concatenate(before)
    output.write_h5ad(cfg.output_dir/'validation_rollouts_latent.h5ad', compression='gzip')
    return records


def plot_diagnostics(directory):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    train = pd.read_csv(directory/'training_history.csv')
    valid = pd.read_csv(directory/'validation_history.csv')
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(train.step, train.loss, label='Training minibatch FM', alpha=.7)
    ax.plot(valid.step, valid.velocity_mse, label='Fixed held-out FM (EMA)')
    ax.plot(valid.step, valid.zero_velocity_mse, '--', label='Zero-velocity baseline')
    ax.set(xlabel='Update', ylabel='Velocity MSE', yscale='log')
    ax.legend(frameon=False); fig.tight_layout()
    fig.savefig(directory/'training_curve.png', dpi=200); plt.close(fig)
    scores = pd.read_csv(directory/'rollout_validation.csv')
    fig, ax = plt.subplots(figsize=(11, max(5, len(scores)*.27)))
    y = np.arange(len(scores))
    ax.barh(y-.18, scores.identity_swd, height=.35, label='Unchanged starting cells', color='#A7B1BC')
    ax.barh(y+.18, scores.predicted_swd, height=.35, label='OT-FM rollout', color='#2878B5')
    ax.set_yticks(y, scores.interval.str.replace('__', ': ', regex=False).str.replace('_to_', ' → ', regex=False), fontsize=8)
    ax.set_xlabel('Sliced Wasserstein distance in normalized latent space (lower is better)')
    ax.invert_yaxis(); ax.legend(frameon=False); fig.tight_layout()
    fig.savefig(directory/'rollout_validation.png', dpi=200); plt.close(fig)

