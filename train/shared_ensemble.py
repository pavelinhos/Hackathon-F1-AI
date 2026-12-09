"""Fixed 50/50 ensemble of archived split decoder and three shared decoders.

Shared architecture and frozen epochs come from the historical June 1-15 study.
June 16-30 is evaluation only; no epoch selection or weight fitting occurs here.
"""
from pathlib import Path
import argparse
import ast
import gc
import hashlib
import json
import os
import platform

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from wind_analysis import require, sha256, save_json, find_data, load_prediction, physical_prediction, rmse, score, wind_fields, wind_metrics, submission_values
from terrain_t2 import WindNet, make_grid, windows, validate_checkpoint, device_stats, prepare, predict


PROTOCOL = 'split39_shared64_fixed_half_families_v1'
BASE_PROTOCOL = 'split39_three_seeds_frozen_epochs_v1'
HISTORICAL_DECODER_BLOB = 'ab44323c993aeb80fac5fb4f6cae345d4ed79384'
BASE_EPOCHS = {0: 23, 1: 21, 2: 22}
SHARED_EPOCHS = {0: 21, 1: 23, 2: 22}
SEEDS = (0, 1, 2)
VARS = ['RH', 'T', 'U', 'V']
UNITS = ['%', 'K', 'm/s', 'm/s']
FAMILY_WEIGHTS = (0.5, 0.5)
DEFAULTS = dict(shared_epochs={str(s): SHARED_EPOCHS[s] for s in SEEDS},
                schedule_epochs=25, max_lr=0.002, weight_decay=0.0001,
                batch_size=32, predict_batch_size=64, reuse_checkpoints=True,
                validation_edges=['2024061600', '2024062400', '2024070100'],
                min_times=16, min_extreme_points=100, min_score_gain=0.0001,
                max_rt_degradation=0.01, max_calm_degradation=0.01,
                reconstruction_atol=0.0005, run_submission_if_accepted=True)


class SharedNet(nn.Module):
    """Historical 14->64 encoder, 73->64->64->4 shared decoder (143956 params)."""
    def __init__(self, grid, dem):
        super().__init__()
        self.enc = nn.Sequential(nn.Conv2d(14, 64, 3, padding=1), nn.GELU(),
                                 nn.Conv2d(64, 64, 3, padding=1), nn.GELU())
        self.static = nn.Parameter(torch.zeros(1, 8, *dem.shape))
        self.dec = nn.Sequential(nn.Conv2d(73, 64, 3, padding=1), nn.GELU(),
                                 nn.Conv2d(64, 64, 3, padding=1), nn.GELU(), nn.Conv2d(64, 4, 1))
        require(float(np.std(dem)) > 0, 'DEM constante')
        self.register_buffer('grid', torch.as_tensor(grid, dtype=torch.float32), persistent=False)
        self.register_buffer('dem', torch.as_tensor((dem-dem.mean())/dem.std(), dtype=torch.float32)[None, None], persistent=False)

    def forward(self, x, hours):
        b = len(x)
        x = x.permute(0, 1, 4, 2, 3).reshape(b, 12, 17, 13)
        angle = 2*np.pi*hours/24
        hh = torch.stack([torch.sin(angle), torch.cos(angle)], 1)[..., None, None].expand(b, 2, 17, 13)
        features = F.grid_sample(self.enc(torch.cat([x, hh], 1)), self.grid.expand(b, -1, -1, -1),
                                 mode='bilinear', padding_mode='zeros', align_corners=True)
        features = torch.cat([features, self.dem.expand(b, -1, -1, -1), self.static.expand(b, -1, -1, -1)], 1)
        return self.dec(features).permute(0, 2, 3, 1)


def mix_predictions(baseline_raw, shared_raw):
    require(baseline_raw.shape == shared_raw.shape and baseline_raw.ndim == 4
            and baseline_raw.shape[-1] == 4 and all(np.isfinite(a).all() for a in [baseline_raw, shared_raw]),
            'Predicciones de familias incompatibles')
    # Blend all four variables in physical units BEFORE clipping or rounding.
    raw = FAMILY_WEIGHTS[0]*baseline_raw.astype(np.float64)+FAMILY_WEIGHTS[1]*shared_raw.astype(np.float64)
    return raw, physical_prediction(raw)


def fit_shared(model, w, y, times, stats, seed, config, device):
    epochs = config['shared_epochs'][str(seed)]
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['max_lr'], weight_decay=config['weight_decay'])
    steps = int(np.ceil(len(times)/config['batch_size']))
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=config['max_lr'],
                                                   total_steps=config['schedule_epochs']*steps)
    # RandomState reproduces the historical np.random.seed/shuffle sequence locally.
    rng, indices, history = np.random.RandomState(seed), np.arange(len(times)), []
    for epoch in range(epochs):
        model.train(); rng.shuffle(indices); total = 0.
        for start in range(0, len(indices), config['batch_size']):
            batch = indices[start:start+config['batch_size']]
            x, h = prepare(w[batch], times[batch], stats, device)
            target = (torch.as_tensor(y[batch], device=device, dtype=torch.float32)-stats['CLIM'][h])/stats['ASD']
            loss = F.mse_loss(model(x, h.float()), target)
            require(torch.isfinite(loss).item(), 'Pérdida no finita')
            optimizer.zero_grad(); loss.backward(); optimizer.step(); scheduler.step()
            total += loss.item()*len(batch)
        history.append(dict(epoch=epoch+1, normalized_mse=total/len(times), learning_rate=float(scheduler.get_last_lr()[0])))
        print(f'  shared seed {seed} epoch {epoch+1:02d}/{epochs}: {history[-1]["normalized_mse"]:.6f}', flush=True)
    return history


def optimization_config(config):
    return {k: v for k, v in config.items() if k != 'run_submission_if_accepted'}


def train_or_reuse(model, normalization, stage, seed, context, config, directory, source_sha, device):
    mask = context['ttr'] < '2024061600' if stage == 'temporal' else np.ones(len(context['ttr']), dtype=bool)
    specification = dict(protocol=PROTOCOL, architecture='shared64', seed=seed, stage=stage,
                         config=optimization_config(config), source_sha256=source_sha,
                         epoch_selection='frozen_from_June_01_15_historical_study', historical_blob=HISTORICAL_DECODER_BLOB,
                         family_weights=list(FAMILY_WEIGHTS), data_sha256=context['data_hashes'],
                         baseline_checkpoint_sha256=context['input_hashes'][f'{stage}_model{seed}'],
                         n_train=int(mask.sum()), train_times_sha256=hashlib.sha256(''.join(context['ttr'][mask]).encode()).hexdigest())
    signature = hashlib.sha256(json.dumps(specification, sort_keys=True).encode()).hexdigest()
    path = directory/'modelos'/f'{stage}_shared_seed{seed}.pt'
    if path.is_file() and config['reuse_checkpoints']:
        payload = torch.load(path, map_location='cpu', weights_only=True)
        require(payload['signature'] == signature and payload['specification'] == specification, 'Checkpoint shared incompatible')
        require(all(torch.equal(payload['normalization'][k], v) for k, v in normalization.items()), 'Normalización shared incompatible')
        model.load_state_dict(payload['state_dict'], strict=True)
        history, origin = payload['history'], 'reused'
        print('Checkpoint shared reutilizado:', path, flush=True)
    else:
        history = fit_shared(model, context['wtr'][mask], context['ytr'][mask], context['ttr'][mask],
                             device_stats(normalization, device), seed, config, device)
        payload = dict(signature=signature, specification=specification, history=history, normalization=normalization,
                       state_dict={k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                       variables=VARS, units=UNITS)
        temporary = path.with_suffix('.partial')
        torch.save(payload, temporary); os.replace(temporary, path)
        origin = 'trained_from_scratch'
    return dict(stage=stage, seed=seed, epochs=config['shared_epochs'][str(seed)], n_train=int(mask.sum()),
                origin=origin, checkpoint=str(path), checkpoint_sha256=sha256(path), signature=signature, history=history)


def run_stage(stage, context, config, directory, source_sha, device):
    mask = context['ttr'] < '2024061600' if stage == 'temporal' else np.ones(len(context['ttr']), dtype=bool)
    out_times = context['eval_times'] if stage == 'temporal' else context['submission_times']
    w = context['wtr'][context['eval_mask']] if stage == 'temporal' else context['wsubmission']
    shared_raw = np.zeros((len(out_times),)+context['static']['dem'].shape+(4,), dtype=np.float64)
    records = []
    for seed in SEEDS:
        cache = torch.load(context['inputs'][f'{stage}_model{seed}'], map_location='cpu', weights_only=True)
        normalization = validate_checkpoint(cache, stage, seed, mask, context['ttr'], context['data_hashes'], context['static']['dem'].shape)
        stats = device_stats(normalization, device)
        reference = WindNet(context['grid'], context['static']['dem'], np.zeros((3,)+context['static']['dem'].shape, dtype=np.float32)).to(device)
        reference.load_state_dict(cache['state_dict'], strict=True)
        reconstructed = predict(reference, w, out_times, stats, device, config['predict_batch_size'])
        saved, _ = load_prediction(context['inputs'][f'{stage}_pred{seed}'], context['static']['dem'].shape, stage, out_times, seed)
        error = float(np.max(np.abs(reconstructed.astype(np.float64)-saved)))
        require(error <= config['reconstruction_atol'], f'No se reproduce baseline {stage}/seed{seed}: {error}')
        # Initialize from scratch with the SAME seed, not from a split checkpoint.
        torch.manual_seed(seed)
        model = SharedNet(context['grid'], context['static']['dem']).to(device)
        print(f'{stage} / shared / semilla {seed}', flush=True)
        record = train_or_reuse(model, normalization, stage, seed, context, config, directory, source_sha, device)
        prediction = predict(model, w, out_times, stats, device, config['predict_batch_size'])
        shared_raw += prediction.astype(np.float64)/len(SEEDS)
        np.savez_compressed(directory/f'pred_{stage}_shared_seed{seed}.npz', pred=prediction, times=out_times,
                            seed=seed, stage=stage, variables=np.array(VARS), units=np.array(UNITS), quick=False,
                            architecture='shared64', protocol=PROTOCOL, postprocessing='none')
        record['baseline_reconstruction_max_error'] = error
        records.append(record)
        save_json(directory/f'registro_{stage}.json', records)
        del cache, stats, reference, reconstructed, saved, model, prediction
        gc.collect()
        if device == 'cuda': torch.cuda.empty_cache()
    raw = context[f'{stage}_raw']
    mixture_raw, mixture = mix_predictions(raw, shared_raw)
    for name, value in [('shared', shared_raw), ('mixture', mixture_raw)]:
        families = ['shared64'] if name == 'shared' else ['split39', 'shared64']
        members = [f'{family}_seed{seed}' for family in families for seed in SEEDS]
        metadata = dict(families=np.array(families), member_names=np.array(members),
                        member_weights=np.array([1/len(members)]*len(members)),
                        family_weights=np.array([1.] if name == 'shared' else FAMILY_WEIGHTS))
        np.savez_compressed(directory/f'ensamble_{stage}_{name}_sin_recorte.npz', pred=value, times=out_times,
                            seeds=np.array(SEEDS), weights=np.array([1/3]*3), **metadata,
                            stage=stage, variables=np.array(VARS), units=np.array(UNITS), quick=False,
                            protocol=PROTOCOL, postprocessing='none')
        np.savez_compressed(directory/f'ensamble_{stage}_{name}.npz', pred=physical_prediction(value), times=out_times,
                            stage=stage, variables=np.array(VARS), units=np.array(UNITS), protocol=PROTOCOL,
                            **metadata, postprocessing='rh_clip_0_100_after_ensemble_v1')
    return dict(baseline=physical_prediction(raw), shared=physical_prediction(shared_raw), mixture=mixture), shared_raw, records


def metric_row(pred, truth, climatology, q90, **labels):
    value, errors = score(pred, truth, rmse(climatology, truth))
    fields = wind_fields(pred, truth)
    intense = fields['truth_speed'] >= q90
    return dict(**labels, n_times=len(truth), score=value,
                **{f'rmse_{v}': float(e) for v, e in zip(VARS, errors)},
                **{f'intense_{k}': v for k, v in wind_metrics(fields, intense).items()},
                **{f'calm_{k}': v for k, v in wind_metrics(fields, ~intense).items()})


def compare_predictions(predictions, truth, times, climatology, q90, config):
    require(set(predictions) == {'baseline', 'shared', 'mixture'}, 'Familias de comparación incorrectas')
    edges = config['validation_edges']
    require(len(edges) >= 3 and edges == sorted(set(edges)), 'Se requieren al menos dos bloques ordenados')
    masks = [(times >= start) & (times < end) for start, end in zip(edges, edges[1:])]
    require(np.array_equal(np.sum(masks, axis=0), np.ones(len(times))), 'Cobertura de validación incorrecta')
    rows, checks = [], []
    for (start, end), mask in zip(zip(edges, edges[1:]), masks):
        require(int(mask.sum()) >= config['min_times'], 'Bloque con pocos timestamps')
        metrics = {n: metric_row(p[mask], truth[mask], climatology[mask], q90, model=n, start=start, end_exclusive=end)
                   for n, p in predictions.items()}
        rows.extend(metrics.values())
        b, m = metrics['baseline'], metrics['mixture']
        enough = m['intense_n_points'] >= config['min_extreme_points'] and m['calm_n_points'] > 0
        check = dict(start=start, end_exclusive=end,
                     score=m['score']-b['score'] >= config['min_score_gain'],
                     uv=all(m[f'rmse_{v}'] <= b[f'rmse_{v}'] for v in ['U', 'V']),
                     intense_vector=bool(enough and m['intense_rmse_vector'] < b['intense_rmse_vector']),
                     intense_speed=bool(enough and m['intense_rmse_speed'] <= b['intense_rmse_speed']
                                        and abs(m['intense_bias_speed']) <= abs(b['intense_bias_speed'])),
                     calm=bool(enough and m['calm_rmse_vector'] <= b['calm_rmse_vector']*(1+config['max_calm_degradation'])),
                     rh_temperature=all(m[f'rmse_{v}'] <= b[f'rmse_{v}']*(1+config['max_rt_degradation']) for v in ['RH', 'T']))
        check['passed'] = all(check[k] for k in ['score', 'uv', 'intense_vector', 'intense_speed', 'calm', 'rh_temperature'])
        checks.append(check)
    return dict(accepted=all(c['passed'] for c in checks), primary_candidate='mixture', family_weights=list(FAMILY_WEIGHTS),
                per_model_weights=[1/6]*6, block_checks=checks, q90_from_training=q90,
                global_metrics=[metric_row(p, truth, climatology, q90, model=n) for n, p in predictions.items()],
                criterion='Fixed 50/50 mixture versus archived baseline in every block; shared score does not gate acceptance'), pd.DataFrame(rows)


def error_diversity(baseline_raw, shared_raw, truth, times, q90, edges):
    """Uncentered cross-error includes bias; Pearson correlation alone does not."""
    rows = []
    partitions = [('global', np.ones(len(times), dtype=bool))]+[(start, (times >= start) & (times < end)) for start, end in zip(edges, edges[1:])]
    for block, mask in partitions:
        for band in ['all', 'P90']:
            y, a, b = truth[mask].astype(np.float64), baseline_raw[mask].astype(np.float64), shared_raw[mask].astype(np.float64)
            selected = np.ones(y.shape[:-1], dtype=bool) if band == 'all' else np.hypot(y[..., 2], y[..., 3]) >= q90
            for j, variable in enumerate(VARS):
                ea, eb = (a[..., j]-y[..., j])[selected], (b[..., j]-y[..., j])[selected]
                if not len(ea):
                    rows.append(dict(block=block, band=band, variable=variable, n_points=0)); continue
                mse_a, mse_b, cross = float(np.mean(ea**2)), float(np.mean(eb**2)), float(np.mean(ea*eb))
                disagreement = float(np.mean((ea-eb)**2))
                mixture_mse = float(np.mean(((ea+eb)/2)**2))
                covariance = cross-float(ea.mean()*eb.mean())
                denominator = float(ea.std()*eb.std())
                rows.append(dict(block=block, band=band, variable=variable, n_points=len(ea),
                                 mse_baseline=mse_a, mse_shared=mse_b, cross_error_mean=cross,
                                 centered_covariance=covariance, residual_correlation=covariance/denominator if denominator > 0 else None,
                                 disagreement_mse=disagreement, mixture_mse_before_RH_clip=mixture_mse,
                                 ambiguity_gain_over_mean_mse=disagreement/4,
                                 gain_vs_baseline_mse=mse_a-mixture_mse,
                                 decomposition_error=mixture_mse-((mse_a+mse_b)/2-disagreement/4)))
    return pd.DataFrame(rows)


def load_context(artifact_dir, data_dir):
    directory = Path(artifact_dir).resolve()
    require((directory/'manifiesto.json').is_file(), 'Falta manifiesto.json; usa completo del baseline')
    manifest = json.loads((directory/'manifiesto.json').read_text(encoding='utf-8'))
    require(manifest['protocol'] == BASE_PROTOCOL and manifest['postprocessing'] == 'rh_clip_0_100_after_ensemble_v1'
            and not manifest['quick'] and manifest['temporal_check_enabled'] and manifest['temporal_check'] is not None
            and manifest['seeds'] == list(SEEDS) and np.allclose(manifest['weights'], [1/3]*3, rtol=0, atol=1e-12),
            'Baseline completo incompatible')
    paths = {name: find_data(name, data_dir) for name in ['train.npz', 'test.npz', 'static.npz', 'sample_submission.csv']}
    hashes = {name: sha256(path) for name, path in paths.items()}
    require(all(hashes[k] == manifest['source_sha256'][k] for k in hashes), 'Datos distintos de los hashes del baseline')
    with np.load(paths['train.npz'], allow_pickle=False) as archive:
        xtr, ytr, ttr = archive['X'], archive['Y'], archive['times'].astype(str)
    with np.load(paths['test.npz'], allow_pickle=False) as archive:
        xte, tte = archive['X'], archive['times'].astype(str)
    with np.load(paths['static.npz'], allow_pickle=False) as archive:
        static = {key: archive[key] for key in archive.files}
    require(static['vars'].astype(str).tolist() == VARS and xtr.shape == (len(ttr), 17, 13, 4)
            and xte.shape == (len(tte), 17, 13, 4) and ytr.shape == (len(ttr),)+static['dem'].shape+(4,), 'Dimensiones incompatibles')
    require(all(np.isfinite(a).all() for a in [xtr, xte, ytr, static['dem']]) and np.all(ttr[1:] > ttr[:-1])
            and np.all(tte[1:] > tte[:-1]) and max(ttr) < min(tte), 'Datos no finitos o fechas desordenadas')
    eval_mask = (ttr >= '2024061600') & np.isin([int(t[-2:]) for t in ttr], range(0, 24, 3))
    test_mask = np.isin([int(t[-2:]) for t in tte], range(0, 24, 3))
    train_mask = ttr < '2024061600'
    require(train_mask.any() and eval_mask.any() and test_mask.any(), 'Particiones vacías')
    eval_times, submission_times = ttr[eval_mask], tte[test_mask]
    inputs = dict(manifest=directory/'manifiesto.json', baseline_csv=directory/'submission.csv')
    for stage in ['temporal', 'submission']:
        inputs[stage] = directory/f'ensamble_{stage}_sin_recorte.npz'
        for seed in SEEDS:
            inputs[f'{stage}_model{seed}'] = directory/'modelos'/f'{stage}_seed{seed}.pt'
            inputs[f'{stage}_pred{seed}'] = directory/f'pred_{stage}_seed{seed}.npz'
    require(all(p.is_file() for p in inputs.values()), 'Faltan checkpoints o NPZ del baseline completo')
    input_hashes = {name: sha256(path) for name, path in inputs.items()}
    require(input_hashes['baseline_csv'] == manifest['submission_sha256'], 'CSV baseline distinto al manifiesto')
    raw, first_normalization = {}, None
    for stage, stamps in [('temporal', eval_times), ('submission', submission_times)]:
        raw[stage], _ = load_prediction(inputs[stage], static['dem'].shape, stage, stamps)
        archived = []
        for seed in SEEDS:
            archived.append(load_prediction(inputs[f'{stage}_pred{seed}'], static['dem'].shape, stage, stamps, seed)[0])
            payload = torch.load(inputs[f'{stage}_model{seed}'], map_location='cpu', weights_only=True)
            stats = validate_checkpoint(payload, stage, seed, train_mask if stage == 'temporal' else np.ones(len(ttr), dtype=bool),
                                        ttr, hashes, static['dem'].shape)
            if stage == 'temporal' and seed == 0: first_normalization = stats
        require(np.allclose(np.mean(archived, axis=0, dtype=np.float64), raw[stage], rtol=0, atol=1e-5), 'Ensamble y semillas archivadas no coinciden')
    climatology = first_normalization['CLIM'].numpy()[[int(t[-2:]) for t in eval_times]]
    baseline_score, _ = score(physical_prediction(raw['temporal']), ytr[eval_mask], rmse(climatology, ytr[eval_mask]))
    require(abs(baseline_score-manifest['temporal_check']['score']) <= 1e-7, 'No se reproduce score baseline')
    q90 = float(np.float32(np.quantile(np.hypot(ytr[train_mask, ..., 2], ytr[train_mask, ..., 3]), 0.9)))
    wtr = windows(xtr, ttr)
    wsubmission = windows(np.concatenate([xtr, xte]), np.concatenate([ttr, tte]))[len(ttr):][test_mask].copy()
    return dict(directory=directory, paths=paths, data_hashes=hashes, inputs=inputs, input_hashes=input_hashes,
                static=static, grid=make_grid(static), ttr=ttr, ytr=ytr, wtr=wtr, wsubmission=wsubmission,
                eval_mask=eval_mask, eval_times=eval_times, submission_times=submission_times,
                temporal_raw=raw['temporal'], submission_raw=raw['submission'], q90=q90,
                climatology=climatology, baseline_score=baseline_score)


def export_submission(prediction, context, directory):
    sample = pd.read_csv(context['paths']['sample_submission.csv'], dtype={'id': str})
    original = pd.read_csv(context['inputs']['baseline_csv'], dtype={'id': str})
    require(sample.columns.tolist() == original.columns.tolist() == ['id']+VARS and sample['id'].equals(original['id']), 'Plantilla incompatible')
    expected = np.round(submission_values(physical_prediction(context['submission_raw']), context['submission_times'], sample['id']), 3)
    require(np.allclose(original[VARS].to_numpy(), expected, rtol=0, atol=5e-7), 'CSV baseline inconsistente')
    values = np.round(submission_values(prediction, context['submission_times'], sample['id']), 3)
    out = pd.DataFrame(values, columns=VARS); out.insert(0, 'id', sample['id'].to_numpy())
    path = directory/'submission_ensamble_compartido_candidato.csv'
    require(path.resolve() != context['inputs']['baseline_csv'].resolve(), 'No sobrescribir baseline')
    out.to_csv(path, index=False, float_format='%.3f')
    checked = pd.read_csv(path, dtype={'id': str})
    require(checked.columns.tolist() == ['id']+VARS and checked['id'].equals(sample['id'])
            and checked['RH'].between(0, 100).all() and np.isfinite(checked[VARS].to_numpy()).all()
            and np.allclose(checked[VARS].to_numpy(), values, rtol=0, atol=5e-7), 'CSV candidato inválido')
    return dict(path=str(path), sha256=sha256(path), rows=len(out), baseline_sha256=context['input_hashes']['baseline_csv'])


def implementation_source():
    path = Path(__file__)
    body = path.read_text(encoding='utf-8').split('\nif __name__ == ')[0]
    imports = [n for n in ast.parse(body).body if isinstance(n, ast.ImportFrom) and n.module in ['wind_analysis', 'terrain_t2']]
    helpers = []
    for node in imports:
        names = {alias.name for alias in node.names}
        source = path.with_name(node.module+'.py').read_text(encoding='utf-8')
        definitions = [ast.get_source_segment(source, n) for n in ast.parse(source).body
                       if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names]
        require(len(definitions) == len(names), 'Faltan auxiliares del notebook')
        helpers.extend(definitions)
    excluded = {i for n in imports for i in range(n.lineno, n.end_lineno+1)}
    body = ''.join(line for i, line in enumerate(body.splitlines(keepends=True), 1) if i not in excluded)
    return body+'\n\n'+'\n\n'.join(helpers)+'\n'


def run_experiment(artifact_dir, data_dir=None, config=None, source_sha=None):
    config = json.loads(json.dumps(DEFAULTS if config is None else config))
    require(set(config['shared_epochs']) == {'0', '1', '2'} and config['schedule_epochs'] >= 2
            and all(isinstance(e, int) and 1 <= e <= config['schedule_epochs'] for e in config['shared_epochs'].values())
            and config['max_lr'] > 0 and config['weight_decay'] >= 0 and config['batch_size'] >= 1
            and config['predict_batch_size'] >= 1 and config['min_times'] > 0 and config['min_extreme_points'] > 0
            and config['min_score_gain'] > 0 and config['max_rt_degradation'] >= 0
            and config['max_calm_degradation'] >= 0 and config['reconstruction_atol'] > 0, 'Configuración inválida')
    if source_sha is None:
        require('__file__' in globals(), 'Notebook debe proporcionar el hash del código ejecutado')
        source_sha = hashlib.sha256(implementation_source().encode()).hexdigest()
    require(isinstance(source_sha, str) and len(source_sha) == 64 and all(c in '0123456789abcdef' for c in source_sha), 'Hash de código inválido')
    context = load_context(artifact_dir, data_dir)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    environment = dict(python=platform.python_version(), numpy=str(np.__version__), pandas=str(pd.__version__),
                       torch=str(torch.__version__), device=device, gpu=torch.cuda.get_device_name(0) if device == 'cuda' else None)
    identity = dict(protocol=PROTOCOL, config=optimization_config(config), family_weights=list(FAMILY_WEIGHTS),
                    source_sha256=source_sha, data_sha256=context['data_hashes'], input_sha256=context['input_hashes'], environment=environment)
    run_id = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]
    directory = context['directory']/'experimentos_ensamble_compartido'/run_id
    (directory/'modelos').mkdir(parents=True, exist_ok=True)
    save_json(directory/'protocolo.json', identity)
    np.savez_compressed(directory/'geografia_inferencia.npz', **{k: context['static'][k] for k in ['dem', 'gfs_lats', 'gfs_lons', 'wrf_lats', 'wrf_lons', 'vars']})
    print('Dispositivo:', device, '| Score baseline reproducido:', context['baseline_score'], flush=True)
    print('Mezcla fija 50/50; tres shared nuevos; épocas:', config['shared_epochs'], '| OneCycle:', config['schedule_epochs'], flush=True)
    predictions, shared_raw, records = run_stage('temporal', context, config, directory, source_sha, device)
    truth = context['ytr'][context['eval_mask']]
    report, blocks = compare_predictions(predictions, truth, context['eval_times'], context['climatology'], context['q90'], config)
    global_metrics = pd.DataFrame(report['global_metrics'])
    diversity = error_diversity(context['temporal_raw'], shared_raw, truth, context['eval_times'], context['q90'], config['validation_edges'])
    daily_rows = []
    for day in sorted(set(t[:8] for t in context['eval_times'])):
        mask = np.array([t.startswith(day) for t in context['eval_times']])
        for name, prediction in predictions.items():
            daily_rows.append(metric_row(prediction[mask], truth[mask], context['climatology'][mask], context['q90'], model=name, day_UTC=day))
    daily = pd.DataFrame(daily_rows)
    global_metrics.to_csv(directory/'comparacion_global.csv', index=False)
    blocks.to_csv(directory/'comparacion_bloques.csv', index=False)
    diversity.to_csv(directory/'diversidad_errores.csv', index=False)
    daily.to_csv(directory/'comparacion_por_dia.csv', index=False)
    report.update(identity=identity, training_records=records, exported_submission=None,
                  architecture=dict(shared_decoder=[73, 64, 64, 4], parameters_official_grid=143956,
                                    historical_blob=HISTORICAL_DECODER_BLOB, frozen_shared_epochs=SHARED_EPOCHS),
                  inference=dict(lags_hours=[2, 1, 0], missing_history='repeat_current_hour', family_weights=list(FAMILY_WEIGHTS),
                                 seed_weights=[1/3]*3, mixed_variables=VARS, clip_RH_after_all_six_models=True),
                  limitations=['Junio ya fue consultado: no es prueba ciega ni significación estadística.',
                               'No se seleccionan pesos, épocas ni variables usando estos bloques o leaderboard.',
                               'El score individual de shared es diagnóstico; se acepta o rechaza la mezcla fija.',
                               'La inferencia candidata requiere seis modelos en lugar de tres.'])
    report['submission_status'] = 'not_started' if report['accepted'] else 'rejected_no_export'
    save_json(directory/'resultado_ensamble.json', report)
    if report['accepted'] and config['run_submission_if_accepted']:
        final, _, final_records = run_stage('submission', context, config, directory, source_sha, device)
        report['training_records'].extend(final_records)
        report['exported_submission'] = export_submission(final['mixture'], context, directory)
        report['submission_status'] = 'candidate_exported_baseline_preserved'
    elif report['accepted']:
        report['submission_status'] = 'accepted_export_disabled'
    require(context['input_hashes'] == {k: sha256(p) for k, p in context['inputs'].items()}
            and context['data_hashes'] == {k: sha256(p) for k, p in context['paths'].items()}, 'Se alteraron archivos de origen')
    save_json(directory/'resultado_ensamble.json', report)
    print('Decisión:', report['submission_status'], '| Resultados:', directory, flush=True)
    return dict(output_dir=directory, summary=report, global_metrics=global_metrics, blocks=blocks, diversity=diversity, daily=daily)


def build_notebook(destination=None):
    source = implementation_source()
    def cell(kind, text):
        value = dict(cell_type=kind, metadata={}, source=text.splitlines(keepends=True))
        if kind == 'code': value.update(execution_count=None, outputs=[])
        return value
    cells = [cell('markdown', '# Ensamble: baseline + decoder compartido\n\n'
                  'Prueba fija: 50 % del ensamble oficial split y 50 % del ensamble shared. Cada familia tiene '
                  'tres semillas 0/1/2 con pesos 1/3: seis modelos con peso 1/6. El baseline sigue como entrega oficial.\n\n'
                  'Shared reproduce el decoder histórico 73→64→64→4, con 143956 parámetros. Se entrena desde cero '
                  'con épocas congeladas 21/23/22, seleccionadas previamente el 1–15 de junio. No se reutilizan '
                  'sus predicciones de selección como validación del 16–30. GPU recomendada.\n'),
             cell('code', 'import hashlib\nSHARED_IMPLEMENTATION = '+repr(source)+'\n'
                  'SHARED_CODE_SHA256 = hashlib.sha256(SHARED_IMPLEMENTATION.encode("utf-8")).hexdigest()\n'
                  'exec(compile(SHARED_IMPLEMENTATION, "shared_ensemble_embedded", "exec"), globals())\n'),
             cell('markdown', '## Configurar\n\n'
                  'Se necesitan los cuatro datos y la carpeta completo del baseline con manifiesto, NPZ y seis checkpoints. '
                  'No requiere ejecutar calibración, T1, T2 ni temporal_context. Conservar CONFIG para la comparación principal. '
                  'Se lee y escribe directamente en Drive; los checkpoints compatibles se reutilizan al reanudar.\n'),
             cell('code', "try:\n    from google.colab import drive\nexcept ImportError:\n    pass\nelse:\n"
                  "    if not Path('/content/drive/MyDrive').is_dir():\n        drive.mount('/content/drive')\n\n"
                  "drive_artifacts = Path('/content/drive/MyDrive/hackaton/completo')\n"
                  "ARTIFACT_DIR = drive_artifacts if drive_artifacts.is_dir() else Path('resultado_final/completo')\n"
                  "DATA_DIR = Path('/content') if Path('/content/train.npz').is_file() else None\n"
                  "CONFIG = json.loads(json.dumps(DEFAULTS))\n"
                  "print('Baseline:', ARTIFACT_DIR, '| Configuración:', CONFIG)\n"),
             cell('code', 'result_shared = run_experiment(ARTIFACT_DIR, DATA_DIR, CONFIG, source_sha=SHARED_CODE_SHA256)\n'),
             cell('code', "from IPython.display import display\n"
                  "with pd.option_context('display.max_rows', None, 'display.max_columns', None):\n"
                  "    display(result_shared['global_metrics'].round(6))\n"
                  "    display(result_shared['blocks'].round(6))\n"
                  "    display(result_shared['diversity'].round(6))\n"
                  "    display(result_shared['daily'].round(6))\n"
                  "print(json.dumps({k:v for k,v in result_shared['summary'].items() if k not in ['identity','training_records']}, indent=2, ensure_ascii=False))\n"),
             cell('markdown', '## Evaluación y entrega\n\n'
                  'Se mantienen historia t−2/t−1/t, DEM, encoder de 64, MSE de anomalías normalizadas, AdamW LR máximo '
                  '0.002 y weight decay 0.0001. OneCycle conserva horizonte de 25 épocas aunque cada semilla termine antes. '
                  'Normalización y climatología se toman del checkpoint baseline de la misma etapa, validado por hashes y fechas. '
                  'La fase temporal usa solo entrenamiento anterior al 16 de junio. No se ajustan pesos con leaderboard.\n\n'
                  'Se mezclan las cuatro variables en unidades físicas; RH se recorta después del promedio total y se redondea '
                  'solo al exportar. La mezcla debe mejorar el score del baseline al menos 0.0001 en ambos bloques '
                  '(16–23 y 24–30 de junio), no empeorar U/V, mejorar el vector intenso sin empeorar rapidez ni magnitud '
                  'del sesgo intenso, y limitar a 1 % el deterioro de RH/T y viento no intenso. No necesita superar '
                  'el score individual de shared. Junio ya fue consultado; no es prueba ciega.\n\n'
                  'El reporte de diversidad incluye correlación de residuos, producto cruzado de errores (incluyendo sesgo), '
                  'desacuerdo y descomposición exacta del MSE antes del recorte RH. No se usa para buscar pesos.\n\n'
                  'Resultados persistentes en ARTIFACT_DIR/experimentos_ensamble_compartido/<id>. Si pasa, se entrenan '
                  'tres shared full-train y se genera submission_ensamble_compartido_candidato.csv por separado. '
                  'Los datos, modelos, predicciones y CSV oficiales no se sobrescriben. Inferencia candidata: seis modelos. '
                  'Guardar el notebook ejecutado con sus salidas para revisar el resultado real.\n')]
    output = Path(destination) if destination else Path(__file__).with_name('shared_ensemble.ipynb')
    notebook = dict(cells=cells, metadata=dict(kernelspec=dict(display_name='Python 3', language='python', name='python3'), language_info=dict(name='python')), nbformat=4, nbformat_minor=4)
    output.write_bytes((json.dumps(notebook, ensure_ascii=False, indent=2)+'\n').encode())
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--artifacts', default='resultado_final/completo')
    parser.add_argument('--data-dir', default=None)
    parser.add_argument('--build-notebook', action='store_true')
    args = parser.parse_args()
    print(build_notebook()) if args.build_notebook else run_experiment(args.artifacts, args.data_dir)
