"""Single-device VAE optimization, embedding export and reconstruction diagnostics."""
import hashlib
import json
import time

import numpy as np
import pandas as pd
import torch

from .data import official_stages, stage_order
from .model import HurdleVAE, OrdinalStageHead, graph_contrastive_loss, loss_components


def save_checkpoint(path, payload):
    temporary = path.with_suffix('.tmp')
    torch.save(payload, temporary)
    temporary.replace(path)

@torch.no_grad()
def initialize_from_data(model, x, batch, batch_names):
    probabilities, locations, scales = [], [], []
    for source, name in enumerate(batch_names):
        indices = torch.where(batch == source)[0]
        if not len(indices):
            raise ValueError(f'Empty batch {name}')
        counts = torch.zeros(x.shape[1], dtype=torch.float64)
        sums = torch.zeros_like(counts)
        squares = torch.zeros_like(counts)
        last_print = time.monotonic()
        for start in range(0, len(indices), 256):
            block = x[indices[start:start + 256]]
            detected = block > 0
            log_positive = (block if model.positive_loss == 'mse'
                            else torch.expm1(block).clamp_min(1e-8).log() * detected)
            counts += detected.sum(0)
            sums += log_positive.sum(0, dtype=torch.float64)
            squares += log_positive.square().sum(0, dtype=torch.float64)
            if time.monotonic()-last_print >= 30:
                print(f'Initialize observed statistics {name}: {min(start+256, len(indices)):,}/{len(indices):,} cells', flush=True)
                last_print = time.monotonic()
        probability = (counts + .5) / (len(indices) + 1.)
        location = sums / counts.clamp_min(1)
        variance = (squares / counts.clamp_min(1) - location.square()).clamp_min(0)
        scale = variance.sqrt().clamp(.15, 1.5)
        if model.positive_loss == 'mse':
            # Initialize the predicted positive log1p value at its conditional
            # arithmetic mean, which minimizes MSE (not a geometric mean).
            location = torch.expm1(location).clamp_min(1e-8).log()
        location[counts == 0], scale[counts == 0] = -2., .5
        unmeasured = ~model.observed_gene_mask[source]
        probability[unmeasured], location[unmeasured], scale[unmeasured] = .5, 0., 1.
        probabilities.append(probability.float())
        locations.append(location.float())
        scales.append(scale.float())
        print(f'Initialized {name} from measured data: {len(indices):,} cells; '
              f'{int(model.observed_gene_mask[source].sum()):,} measured genes', flush=True)
    model.initialize_intercepts(torch.stack(probabilities), torch.stack(locations), torch.stack(scales))


def signature(cfg):
    result = {key: getattr(cfg, key) for key in (
        'batch_size', 'lr', 'warmup_epochs', 'seed', 'mass_weight',
        'composition_weight', 'max_cells_per_source',
        'contrastive_weight', 'stage_weight', 'contrastive_temperature', 'contrastive_positives',
        'knn_hvg', 'knn_pcs', 'knn_neighbors', 'auxiliary_warmup',
    )}
    if getattr(cfg, 'source_weighting', 'cells') != 'cells':
        result['source_weighting'] = cfg.source_weighting
    if getattr(cfg, 'positive_loss', 'nll') != 'nll':
        result['positive_loss'] = cfg.positive_loss
    result['representation_objective'] = 'bbknn_weighted_infonce_ordinal_v1'
    return result


def train(x, batches, genes, batch_names, fingerprint, gene_mask, cfg, graph, stage_labels, stage_ranks):
    device = torch.device(cfg.device)
    positive_loss = getattr(cfg, 'positive_loss', 'nll')
    model = HurdleVAE(len(genes), len(batch_names), cfg.latent, cfg.hidden, cfg.dropout,
                      positive_loss=positive_loss)
    model.observed_gene_mask.copy_(gene_mask)
    if not cfg.resume:
        initialize_from_data(model, x, batches, batch_names)
    model.to(device)
    stage_head = OrdinalStageHead(cfg.latent, len(stage_labels)).to(device)
    parameters_to_train = list(model.parameters()) + list(stage_head.parameters())
    optimizer = torch.optim.AdamW(parameters_to_train, lr=cfg.lr, weight_decay=1e-5)
    ranks = torch.as_tensor(stage_ranks, dtype=torch.long, device=device)
    graph_rng = np.random.default_rng(cfg.seed + 40)
    with (cfg.output_dir/'bbknn_connectivities.npz').open('rb') as handle:
        graph_hash = hashlib.file_digest(handle, 'sha256').hexdigest()
    auxiliary_fingerprint = dict(graph={'sha256': graph_hash}, stages=stage_labels)
    rng = np.random.default_rng(cfg.seed)
    history, first_epoch = [], 1
    checkpoint = cfg.output_dir / 'checkpoint.pt'
    if cfg.resume:
        saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
        for field, expected in (
            ('model_type', model.model_type), ('architecture', model.architecture),
            ('input_fingerprint', fingerprint), ('gene_names', genes),
            ('batch_names', batch_names), ('training_signature', signature(cfg)),
        ):
            actual = saved[field]
            if field == 'training_signature':
                actual = {key: value for key, value in actual.items() if key not in ('training_gpus', 'threads')}
            elif field == 'input_fingerprint':
                actual, expected = actual['sha256'], expected['sha256']
            if actual != expected:
                raise ValueError(f'Resume mismatch: {field}')
        if not torch.equal(saved['model']['observed_gene_mask'], gene_mask):
            raise ValueError('Resume measured-gene mask changed')
        if cfg.epochs < saved['epoch']:
            raise ValueError('Cannot resume to an earlier epoch')
        model.load_state_dict(saved['model'])
        previous = saved['auxiliary_fingerprint']
        if previous['graph']['sha256'] != auxiliary_fingerprint['graph']['sha256'] or previous['stages'] != stage_labels:
            raise ValueError('Graph or stage ordering changed since checkpoint')
        stage_head.load_state_dict(saved['stage_head'])
        graph_rng.bit_generator.state = saved['graph_rng']
        optimizer.load_state_dict(saved['optimizer'])
        torch.set_rng_state(saved['torch_rng'])
        if device.type == 'cuda' and saved.get('cuda_rng') is not None:
            torch.cuda.set_rng_state(saved['cuda_rng'], device)
        rng.bit_generator.state = saved['numpy_rng']
        history, first_epoch = saved['history'], saved['epoch'] + 1
        print(f'Resume THIS hurdle model after epoch {saved["epoch"]}; encoder and decoder remain trainable.', flush=True)
    else:
        print('FROM SCRATCH: no previous model weights loaded; encoder and both decoder heads train jointly.', flush=True)
    print(f'Hurdle VAE: {sum(p.numel() for p in model.parameters()):,} parameters; '
          f'{len(x):,} cells x {len(genes):,} genes; latent={cfg.latent}; device={device}.', flush=True)
    expression_objective = 'positive log1p(CP10K) squared error' if positive_loss == 'mse' else 'positive continuous NLL'
    print(f'Objective = detection BCE + {expression_objective} + beta*KL/measured_genes '
          f'+ {cfg.mass_weight:g}*linear-mass calibration + {cfg.composition_weight:g}*positive-composition MSE.', flush=True)
    if positive_loss == 'mse':
        print('Positive MSE is summed on TRUE nonzero entries and divided by measured genes, '
              'matching the previous positive-loss reduction. Per-detected-gene MSE is logged separately. '
              'No learned positive variance or positive-amount noise; Bernoulli support/CP10K budget unchanged.', flush=True)
    print('BBKNN weighted contrast + ordinal E/P supervision on posterior means. Training observations only.', flush=True)
    batch_array = batches.numpy()
    source_weighting = getattr(cfg, 'source_weighting', 'cells')
    sizes = torch.bincount(batches, minlength=len(batch_names)).float()
    if (sizes == 0).any():
        raise ValueError('Empty source batch')
    source_weights = len(x)/(len(batch_names)*sizes) if source_weighting == 'equal_source' else torch.ones_like(sizes)
    source_weights = source_weights.to(device)
    print('Source loss weighting:', source_weighting,
          {name: float(source_weights[b]) for b, name in enumerate(batch_names)}, flush=True)
    for epoch in range(first_epoch, cfg.epochs + 1):
        model.train()
        stage_head.train()
        started = last_print = time.monotonic()
        beta = min(1., epoch / cfg.warmup_epochs)
        order = rng.permutation(len(x))
        totals, source_totals, source_counts = {}, {}, np.zeros(len(batch_names), dtype=np.int64)
        optimization_loss_sum = 0.
        for start in range(0, len(x), cfg.batch_size):
            indices = order[start:start + cfg.batch_size]
            xb, bb = x[indices].to(device), batches[indices].to(device)
            optimizer.zero_grad(set_to_none=True)
            parameters, mean, logvar = model(xb, bb)
            components = loss_components(xb, parameters, mean, logvar, model.observed_gene_mask[bb], beta,
                mass_weight=cfg.mass_weight, composition_weight=cfg.composition_weight, positive_loss=positive_loss)
            components['ordinal'] = stage_head.loss(mean, ranks[torch.as_tensor(indices, device=device)])
            contrast = (graph_contrastive_loss(model, x, batches, indices, mean, graph, graph_rng,
                cfg.contrastive_temperature, cfg.contrastive_positives) if cfg.contrastive_weight else mean.sum(1)*0)
            ordinal = components['ordinal']
            ramp = min(1., epoch/cfg.auxiliary_warmup)
            combined = components['loss'] + ramp*(cfg.contrastive_weight*contrast + cfg.stage_weight*ordinal)
            components.update(contrastive=contrast, ordinal=ordinal)
            weighted = combined*source_weights[bb] if source_weighting == 'equal_source' else combined
            loss = weighted.sum()/len(indices)
            optimization_loss_sum += float(weighted.detach().sum())
            metrics = torch.stack(list(components.values()), dim=1)
            if not torch.isfinite(metrics).all():
                raise RuntimeError(f'Nonfinite training component at epoch {epoch}, row {start}')
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(parameters_to_train, 10., error_if_nonfinite=True)
            optimizer.step()
            arrays = metrics.detach().cpu().numpy()
            for column, key in enumerate(components):
                array = arrays[:, column]
                totals[key] = totals.get(key, 0.) + array.sum(dtype=np.float64)
                if key not in source_totals:
                    source_totals[key] = np.zeros(len(batch_names), dtype=np.float64)
                for b in range(len(batch_names)):
                    source_totals[key][b] += array[batch_array[indices] == b].sum(dtype=np.float64)
            for b in range(len(batch_names)):
                source_counts[b] += (batch_array[indices] == b).sum()
            if time.monotonic() - last_print >= 30:
                print(f'Hurdle VAE epoch {epoch}/{cfg.epochs}: cells {start + len(indices):,}/{len(x):,}; '
                      f'loss={loss.detach().item():.5f}, gradient_norm={float(norm):.3f}', flush=True)
                last_print = time.monotonic()
        record = dict(epoch=epoch, beta=beta, seconds=time.monotonic() - started,
                      **{key: float(value / len(x)) for key, value in totals.items()})
        record['optimization_loss'] = optimization_loss_sum/len(x)
        print(f'Auxiliary: contrast={record["contrastive"]:.5f}; ordinal={record["ordinal"]:.5f}; ramp={ramp:.3f}', flush=True)
        for b, name in enumerate(batch_names):
            for key, values in source_totals.items():
                record[f'{name}_{key}'] = float(values[b] / source_counts[b])
        history.append(record)
        print(f'Hurdle VAE epoch {epoch}/{cfg.epochs}: loss={record["loss"]:.6f}, '
              f'detect_BCE={record["detection_bce"]:.5f}, positive_{positive_loss.upper()}={record["positive_"+positive_loss]:.5f}, '
              f'KL={record["kl"]:.3f}, mass={record["mass_loss"]:.5f}, '
              f'composition_MSE={record["composition_mse"]:.5f}; {record["seconds"]:.1f}s', flush=True)
        if positive_loss == 'mse':
            print('  Positive MSE per detected gene: ' + '; '.join(
                f'{name}={record[name+"_positive_mse_per_detected"]:.5f}' for name in batch_names), flush=True)
        if source_weighting == 'equal_source':
            print(f'  Source-balanced optimization loss={record["optimization_loss"]:.6f}; '
                  'loss above is the unweighted cell-average diagnostic.', flush=True)
        print('  Expected/actual detected genes: ' + '; '.join(
            f'{name}={record[name+"_expected_detected"]:.0f}/{record[name+"_actual_detected"]:.0f}' for name in batch_names), flush=True)
        payload = dict(model_type=model.model_type, model=model.state_dict(), optimizer=optimizer.state_dict(),
                       architecture=model.architecture, epoch=epoch, history=history,
                       stage_head=stage_head.state_dict(), stage_labels=stage_labels,
                       auxiliary_fingerprint=auxiliary_fingerprint, graph_rng=graph_rng.bit_generator.state,
                       gene_names=genes, batch_names=batch_names, input_fingerprint=fingerprint,
                       training_signature=signature(cfg), torch_rng=torch.get_rng_state(), numpy_rng=rng.bit_generator.state,
                       cuda_rng=(torch.cuda.get_rng_state(device) if device.type == 'cuda' else None), training_device=str(device),
                       expression_scale='log1p(CP10K); positive CP10K is continuous, not UMI counts',
                       reconstruction_genes='official', heldout_cells=0,
                       latent_warning='New encoder: retrain dynamics in these coordinates; old dynamics is incompatible')
        save_checkpoint(checkpoint, payload)
        pd.DataFrame(history).to_csv(cfg.output_dir / 'training_history.csv', index=False)
    model.eval()
    save_checkpoint(cfg.output_dir / 'model.pt', dict(
        model_type=model.model_type, model=model.state_dict(), architecture=model.architecture,
        gene_names=genes, batch_names=batch_names, input_fingerprint=fingerprint,
        epoch=history[-1]['epoch'], reconstruction_genes='official',
        stage_head=stage_head.state_dict(), stage_labels=stage_labels,
        auxiliary_fingerprint=auxiliary_fingerprint, training_signature=signature(cfg),
        expression_scale='log1p(CP10K)', output='decode_parameters or sample; not a dense prediction mean',
        latent_warning='Retrain dynamics; do not reuse earlier latent-space models'))
    return model, history, stage_head.eval()


@torch.no_grad()
def encode_all(model, x, batches, obs, cfg, stage_head=None):
    import anndata as ad
    model.eval()
    device = next(model.parameters()).device
    positive_metric = f'positive_{model.positive_loss}'
    means = np.empty((len(x), cfg.latent), dtype=np.float32)
    logvars = np.empty_like(means)
    measured_metrics = {key: np.empty(len(x), dtype=np.float32) for key in
                        ('detection_bce', positive_metric, 'kl', 'brier', 'expected_detected', 'actual_detected')}
    if model.positive_loss == 'mse':
        measured_metrics['positive_mse_per_detected'] = np.empty(len(x), dtype=np.float32)
    last_print = time.monotonic()
    for start in range(0, len(x), cfg.batch_size):
        stop = min(len(x), start + cfg.batch_size)
        xb, bb = x[start:stop].to(device), batches[start:stop].to(device)
        m, lv = model.encode(xb, bb)
        components = loss_components(xb, model.decode_parameters(m, bb), m, lv,
                                     model.observed_gene_mask[bb], 1.,
                                     mass_weight=cfg.mass_weight, composition_weight=cfg.composition_weight,
                                     positive_loss=model.positive_loss)
        means[start:stop], logvars[start:stop] = m.cpu().numpy(), lv.cpu().numpy()
        for key in measured_metrics:
            measured_metrics[key][start:stop] = components[key].cpu().numpy()
        if time.monotonic() - last_print >= 30 or stop == len(x):
            print(f'Encoded/audited {stop:,}/{len(x):,} training cells', flush=True)
            last_print = time.monotonic()
    if not all(np.isfinite(array).all() for array in (means, logvars, *measured_metrics.values())):
        raise RuntimeError('Nonfinite embedding/audit metrics')
    metadata = obs.copy()
    if stage_head is not None:
        labels, ranks = stage_order(obs.stage)
        metadata['stage_rank'] = ranks + 1
        predictions = []
        for start in range(0, len(means), cfg.batch_size):
            z = torch.from_numpy(means[start:start+cfg.batch_size]).to(device)
            predictions.extend((1 + stage_head(z).sigmoid().sum(1)).cpu().numpy())
        metadata['predicted_stage_rank'] = np.asarray(predictions)
        print(f'Training ordinal rank MAE: {np.abs(np.asarray(predictions)-(ranks+1)).mean():.4f}', flush=True)
    for key, values in measured_metrics.items():
        metadata['training_' + key] = values
    out = ad.AnnData(means.copy(), obs=metadata,
                     var=pd.DataFrame(index=[f'latent_{i + 1:03d}' for i in range(cfg.latent)]))
    out.obsm['X_vae'], out.obsm['X_vae_logvar'] = means, logvars
    out.uns.clear()
    for source in obs.source.astype(str).unique():
        selected = obs.source.astype(str).eq(source).to_numpy()
        print(f'Embedding {source}: {selected.sum():,} cells; posterior-mean variance trace='
              f'{means[selected].var(0, dtype=np.float64).sum():.4f}; '
              f'mean KL={measured_metrics["kl"][selected].mean():.4f}', flush=True)
    return out


@torch.no_grad()
def sampled_official_audit(model, x, batches, embedding, genes, cfg):
    import anndata as ad
    from scipy import sparse
    model.eval()
    rng = np.random.default_rng(cfg.seed + 101)
    device = next(model.parameters()).device
    generator = torch.Generator(device=device).manual_seed(cfg.seed + 102)
    obs = embedding.obs
    pieces, metadata, reports = [], [], {}
    for stage in official_stages(cfg):
        candidates = np.flatnonzero((obs.source.astype(str).eq('Official') & obs.stage.astype(str).eq(stage)).to_numpy())
        if not len(candidates):
            continue
        selected = np.sort(rng.choice(candidates, min(len(candidates), cfg.audit_cells_per_stage), replace=False))
        generated = []
        for start in range(0, len(selected), cfg.batch_size):
            rows = selected[start:start + cfg.batch_size]
            z = torch.from_numpy(np.asarray(embedding.obsm['X_vae'][rows], dtype=np.float32)).to(device)
            sampled = model.sample(z, batches[rows].to(device), target_sum=10000., generator=generator)
            generated.append(sparse.csr_matrix(sampled.cpu().numpy()))
        simulated = sparse.vstack(generated, format='csr', dtype=np.float32)
        target = x[selected].numpy()
        prediction_mean = np.asarray(simulated.mean(0, dtype=np.float64)).ravel()
        prediction_variance = np.asarray(simulated.power(2).mean(0, dtype=np.float64)).ravel() - prediction_mean**2
        target_mean, target_variance = target.mean(0, dtype=np.float64), target.var(0, dtype=np.float64)
        predicted_detect = np.asarray(simulated.getnnz(axis=0)) / len(selected)
        target_detect = (target > 0).mean(0)
        pc_counts, real_counts = np.diff(simulated.indptr), (target > 0).sum(1)
        linear = simulated.astype(np.float64)
        linear.data = np.expm1(linear.data)
        budgets = np.asarray(linear.sum(1)).ravel()
        if not np.allclose(budgets, 10000., rtol=0, atol=.02):
            raise RuntimeError('Sampled Official cells are not CP10K normalized')
        columns = np.argsort(target_variance)[-min(256, len(genes)):]
        columns = columns[(target_variance[columns] > 1e-8) & (prediction_variance[columns] > 1e-8)]
        correlation_rmse = None
        if len(columns) >= 2:
            observed_corr = np.corrcoef(target[:, columns], rowvar=False)
            sampled_corr = np.corrcoef(simulated[:, columns].toarray(), rowvar=False)
            offdiag = ~np.eye(len(columns), dtype=bool)
            correlation_rmse = float(np.sqrt(np.square(observed_corr[offdiag] - sampled_corr[offdiag]).mean()))
        report = dict(cells=len(selected), in_sample=True, stage=stage, sample_seed=cfg.seed + 102,
                      true_zero_fraction=float(1 - target_detect.mean()), sampled_zero_fraction=float(1 - predicted_detect.mean()),
                      true_detected_median=float(np.median(real_counts)), sampled_detected_median=float(np.median(pc_counts)),
                      gene_detection_mae=float(np.abs(predicted_detect - target_detect).mean()),
                      gene_mean_log_rmse=float(np.sqrt(np.square(prediction_mean - target_mean).mean())),
                      gene_variance_rmse=float(np.sqrt(np.square(prediction_variance - target_variance).mean())),
                      true_gene_variance_trace=float(target_variance.sum()), sampled_gene_variance_trace=float(prediction_variance.sum()),
                      correlation_genes=len(columns), correlation_offdiag_rmse=correlation_rmse,
                      sampled_linear_total_median=float(np.median(budgets)),
                      note='Single normalized observation draw at posterior mean; training-cell diagnostic, NOT held-out or future validation')
        reports[stage] = report
        print('Official sampled-reconstruction audit:', json.dumps(report), flush=True)
        meta = obs.iloc[selected].copy()
        meta['input_embedding_cell_id'] = meta.index.astype(str)
        meta.index = [f'hurdle_reconstruction::{name}' for name in meta.index]
        meta['output_kind'] = 'observed_stage_sampled_reconstruction_NOT_FORECAST'
        pieces.append(simulated)
        metadata.append(meta)
        del target, linear
    if not pieces:
        raise ValueError('No official stages available for audit')
    out = ad.AnnData(sparse.vstack(pieces, format='csr'), obs=pd.concat(metadata), var=pd.DataFrame(index=genes))
    out.uns.clear()
    (cfg.output_dir / 'official_sampled_reconstruction_audit.json').write_text(json.dumps(reports, indent=2, allow_nan=False))
    return out

