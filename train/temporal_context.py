"""Matched temporal-history ablation; the archived submission remains official.

Four warm-started models receive identical full-network fine-tuning. The primary
candidate is fixed in advance: history_mask. Stress tests never choose a model.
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
from terrain_t2 import make_grid, validate_checkpoint, device_stats


PROTOCOL = 'temporal_5lags_mask_matched_full_network_v1'
BASE_PROTOCOL = 'split39_three_seeds_frozen_epochs_v1'
BASE_EPOCHS = {0: 23, 1: 21, 2: 22}
SEEDS = (0, 1, 2)
VARS = ['RH', 'T', 'U', 'V']
VARIANTS = {
    'control': dict(lags=[2, 1, 0], mask=False),
    'mask': dict(lags=[2, 1, 0], mask=True),
    'history': dict(lags=[6, 3, 2, 1, 0], mask=False),
    'history_mask': dict(lags=[6, 3, 2, 1, 0], mask=True),
}
PRIMARY = 'history_mask'
DEFAULTS = dict(epochs=5, learning_rate=0.0001, weight_decay=0.0001,
                batch_size=32, predict_batch_size=64, reuse_checkpoints=True,
                validation_edges=['2024061600', '2024062400', '2024070100'],
                min_times=16, min_extreme_points=100, min_score_gain=0.0001,
                max_calm_degradation=0.01, max_rt_degradation=0.01,
                reconstruction_atol=0.0005, run_stress_tests=True,
                run_submission_if_accepted=True,
                operational_history_verified=False, operational_evidence='')


def windows(x, times, lags, targets=None, segment_hours=None, hidden_times=None):
    """Exact valid-time lookup, current-frame imputation, one availability bit/lag.

    segment_hours is a synthetic cache reset, NOT actual issue-time metadata.
    Hidden current fields cannot be forecast inputs and are excluded by callers.
    """
    require(lags in ([2, 1, 0], [6, 3, 2, 1, 0]), 'Ventana temporal no admitida')
    stamps = pd.to_datetime(times, format='%Y%m%d%H', errors='raise')
    require(len(x) == len(stamps) and len(set(stamps)) == len(stamps)
            and np.isfinite(x).all(), 'Campos no finitos o fechas duplicadas')
    positions = {t: i for i, t in enumerate(stamps)}
    requested = stamps if targets is None else pd.to_datetime(targets, format='%Y%m%d%H', errors='raise')
    require(len(requested) > 0 and len(set(requested)) == len(requested), 'Objetivos vacíos/duplicados')
    hidden = set(pd.to_datetime([] if hidden_times is None else list(hidden_times), format='%Y%m%d%H'))
    require(segment_hours is None or segment_hours == 24, 'Reinicio simulado debe ser diario')
    out = np.empty((len(requested), len(lags)) + x.shape[1:], dtype=np.float32)
    available = np.zeros((len(requested), len(lags)), dtype=bool)
    for i, stamp in enumerate(requested):
        require(stamp in positions and stamp not in hidden, 'Falta el campo actual del objetivo')
        for j, lag in enumerate(lags):
            previous = stamp - pd.Timedelta(hours=lag)
            present = previous in positions and previous not in hidden
            if segment_hours is not None:
                present = present and previous.normalize() == stamp.normalize()
            available[i, j] = present
            out[i, j] = x[positions[previous] if present else positions[stamp]]
    require(available[:, -1].all(), 'El tiempo actual siempre debe estar disponible')
    return out, available


class TemporalNet(nn.Module):
    def __init__(self, grid, dem, variant='control'):
        super().__init__()
        require(variant in VARIANTS, 'Variante desconocida')
        self.variant = variant
        self.lags, self.use_mask = VARIANTS[variant]['lags'], VARIANTS[variant]['mask']
        channels = 4 * len(self.lags) + 2 + (len(self.lags)-1 if self.use_mask else 0)
        self.enc = nn.Sequential(nn.Conv2d(channels, 64, 3, padding=1), nn.GELU(),
                                 nn.Conv2d(64, 64, 3, padding=1), nn.GELU())
        self.static = nn.Parameter(torch.zeros(1, 8, *dem.shape))
        def head():
            return nn.Sequential(nn.Conv2d(73, 39, 3, padding=1), nn.GELU(),
                                 nn.Conv2d(39, 39, 3, padding=1), nn.GELU(), nn.Conv2d(39, 2, 1))
        self.dec_rt, self.dec_wind = head(), head()
        require(float(np.std(dem)) > 0, 'DEM constante')
        self.register_buffer('grid', torch.as_tensor(grid, dtype=torch.float32), persistent=False)
        self.register_buffer('dem', torch.as_tensor((dem-dem.mean())/dem.std(), dtype=torch.float32)[None, None],
                             persistent=False)

    def forward(self, x, hours, available):
        b, n, height, width, _ = x.shape
        require(n == len(self.lags) and tuple(available.shape) == (b, n), 'Máscara/ventana incompatible')
        fields = x.permute(0, 1, 4, 2, 3).reshape(b, 4*n, height, width)
        angle = 2*np.pi*hours/24
        hh = torch.stack([torch.sin(angle), torch.cos(angle)], 1)[..., None, None].expand(b, 2, height, width)
        inputs = [fields, hh]
        if self.use_mask:
            inputs.append(available[:, :-1].to(x.dtype)[..., None, None].expand(b, n-1, height, width))
        features = F.grid_sample(self.enc(torch.cat(inputs, 1)), self.grid.expand(b, -1, -1, -1),
                                 mode='bilinear', padding_mode='zeros', align_corners=True)
        features = torch.cat([features, self.dem.expand(b, -1, -1, -1), self.static.expand(b, -1, -1, -1)], 1)
        return torch.cat([self.dec_rt(features), self.dec_wind(features)], 1).permute(0, 2, 3, 1)


def initialize_from_baseline(model, state):
    destination = model.state_dict()
    require(set(destination) == set(state), 'Claves baseline incompatibles')
    with torch.no_grad():
        for name, value in state.items():
            if name == 'enc.0.weight':
                require(tuple(value.shape) == (64, 14, 3, 3), 'Encoder baseline incompatible')
                destination[name].zero_()
                for old_index, lag in enumerate([2, 1, 0]):
                    new_index = model.lags.index(lag)
                    destination[name][:, 4*new_index:4*new_index+4].copy_(value[:, 4*old_index:4*old_index+4])
                hour_index = 4*len(model.lags)
                destination[name][:, hour_index:hour_index+2].copy_(value[:, 12:14])
            else:
                require(destination[name].shape == value.shape, f'Forma incompatible: {name}')
                destination[name].copy_(value)
    # All four variants train the same parts, including the new encoder inputs.
    for p in model.parameters():
        p.requires_grad_(True)
    return model


def prepare(w, times, available, stats, device):
    x = torch.as_tensor(w, device=device, dtype=torch.float32)
    h = torch.tensor([int(t[-2:]) for t in times], device=device, dtype=torch.long)
    a = torch.as_tensor(available, device=device, dtype=torch.bool)
    return (x-stats['mu_x'])/stats['sd_x'], h, a


def predict(model, w, times, available, stats, device, batch_size):
    model.eval()
    output = []
    with torch.no_grad():
        for start in range(0, len(times), batch_size):
            sl = slice(start, start+batch_size)
            x, h, a = prepare(w[sl], times[sl], available[sl], stats, device)
            output.append((stats['CLIM'][h]+model(x, h.float(), a)*stats['ASD']).cpu().numpy())
    result = np.concatenate(output)
    require(np.isfinite(result).all(), 'Inferencia no finita')
    return result


def fit(model, w, y, times, available, stats, seed, config, device):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['learning_rate'], weight_decay=config['weight_decay'])
    history = []
    for epoch in range(config['epochs']):
        model.train()
        indices, total = rng.permutation(len(times)), 0.
        for start in range(0, len(indices), config['batch_size']):
            batch = indices[start:start+config['batch_size']]
            x, h, a = prepare(w[batch], times[batch], available[batch], stats, device)
            target = (torch.as_tensor(y[batch], device=device, dtype=torch.float32)-stats['CLIM'][h])/stats['ASD']
            loss = F.mse_loss(model(x, h.float(), a), target)
            require(torch.isfinite(loss).item(), 'Pérdida no finita')
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item()*len(batch)
        history.append(dict(epoch=epoch+1, normalized_mse=total/len(times)))
        print(f'  seed {seed} epoch {epoch+1}/{config["epochs"]}: {history[-1]["normalized_mse"]:.6f}')
    return history


def optimization_config(config):
    # A later operational review must not force twelve identical retrainings.
    return {k: v for k, v in config.items() if k not in
            ['operational_history_verified', 'operational_evidence', 'run_submission_if_accepted']}


def training_signature(stage, variant, seed, context, config, source_sha, train_mask):
    spec = dict(protocol=PROTOCOL, stage=stage, variant=variant, seed=seed,
                variant_spec=VARIANTS[variant], config=optimization_config(config), source_sha256=source_sha,
                base_checkpoint_sha256=context['input_hashes'][f'{stage}_model{seed}'],
                source_data=context['data_hashes'],
                train_times_sha256=hashlib.sha256(''.join(context['ttr'][train_mask]).encode()).hexdigest())
    return spec, hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()


def train_or_reuse(model, cache, stage, variant, seed, context, config, directory, source_sha, device):
    mask = context['ttr'] < '2024061600' if stage == 'temporal' else np.ones(len(context['ttr']), dtype=bool)
    spec, signature = training_signature(stage, variant, seed, context, config, source_sha, mask)
    path = directory/'modelos'/f'{stage}_{variant}_seed{seed}.pt'
    if path.is_file() and config['reuse_checkpoints']:
        payload = torch.load(path, map_location='cpu', weights_only=True)
        require(payload['signature'] == signature and payload['specification'] == spec, 'Checkpoint experimental incompatible')
        require(all(torch.equal(payload['normalization'][k], v) for k, v in cache['normalization'].items()),
                'Checkpoint experimental cambió la normalización')
        model.load_state_dict(payload['state_dict'], strict=True)
        history, origin = payload['history'], 'reused'
    else:
        w, available = context['train_windows'][variant]
        history = fit(model, w[mask], context['ytr'][mask], context['ttr'][mask], available[mask],
                      device_stats(cache['normalization'], device), seed, config, device)
        payload = dict(signature=signature, specification=spec, normalization=cache['normalization'],
                       state_dict={k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, history=history)
        temporary = path.with_suffix('.partial')
        torch.save(payload, temporary)
        os.replace(temporary, path)
        origin = 'trained'
    return dict(stage=stage, variant=variant, seed=seed, signature=signature, origin=origin,
                checkpoint=str(path), history=history)


def stress_windows(x, times, eval_times):
    """Prespecified input-only stress; valid-time scenarios are explicitly synthetic."""
    parsed = pd.to_datetime(times, format='%Y%m%d%H')
    hidden = times[np.isin(parsed.hour, [9, 10, 11])].tolist()
    gap_targets = np.array([t for t in eval_times if t not in set(hidden)])
    definitions = [('actual', eval_times, {}),
                   ('synthetic_daily_reset_no_cache', eval_times, dict(segment_hours=24)),
                   ('synthetic_gap_09_11', gap_targets, dict(hidden_times=hidden))]
    scenarios = {}
    for name, targets, options in definitions:
        if not len(targets):
            continue
        scenarios[name] = dict(times=targets, windows={})
        for variant, setting in VARIANTS.items():
            scenarios[name]['windows'][variant] = windows(x, times, setting['lags'], targets, **options)
    return scenarios


def run_stage(stage, variants, context, config, directory, source_sha, device):
    temporal = stage == 'temporal'
    mask = context['ttr'] < '2024061600' if temporal else np.ones(len(context['ttr']), dtype=bool)
    out_times = context['eval_times'] if temporal else context['submission_times']
    scenarios = context['scenarios'] if temporal else {'actual': context['submission_scenario']}
    ensembles = {scenario: {v: np.zeros((len(s['times']),)+context['static']['dem'].shape+(4,), dtype=np.float64)
                            for v in variants} for scenario, s in scenarios.items()}
    if temporal:
        for values in ensembles.values():
            values['baseline'] = np.zeros_like(next(iter(values.values())))
    records = []
    for seed in SEEDS:
        cache = torch.load(context['inputs'][f'{stage}_model{seed}'], map_location='cpu', weights_only=True)
        stats_cpu = validate_checkpoint(cache, stage, seed, mask, context['ttr'], context['data_hashes'], context['static']['dem'].shape)
        stats = device_stats(stats_cpu, device)
        reference = initialize_from_baseline(TemporalNet(context['grid'], context['static']['dem']), cache['state_dict']).to(device)
        w0, a0 = scenarios['actual']['windows']['control']
        reproduced = predict(reference, w0, out_times, a0, stats, device, config['predict_batch_size'])
        saved, _ = load_prediction(context['inputs'][f'{stage}_pred{seed}'], context['static']['dem'].shape, stage, out_times, seed)
        error = float(np.max(np.abs(reproduced.astype(np.float64)-saved)))
        require(error <= config['reconstruction_atol'], f'No se reproduce baseline: {stage}/seed{seed}, {error}')
        if temporal:
            for scenario, s in scenarios.items():
                w, a = s['windows']['control']
                ensembles[scenario]['baseline'] += predict(reference, w, s['times'], a, stats, device, config['predict_batch_size']).astype(np.float64)/len(SEEDS)
        for variant in variants:
            print(f'{stage} / {variant} / semilla {seed}')
            model = initialize_from_baseline(TemporalNet(context['grid'], context['static']['dem'], variant), cache['state_dict']).to(device)
            w, a = scenarios['actual']['windows'][variant]
            initial = predict(model, w[:2], out_times[:2], a[:2], stats, device, config['predict_batch_size'])
            require(np.allclose(initial, reproduced[:2], rtol=0, atol=config['reconstruction_atol']), 'La ampliación cambió la predicción inicial')
            record = train_or_reuse(model, cache, stage, variant, seed, context, config, directory, source_sha, device)
            for scenario, s in scenarios.items():
                sw, sa = s['windows'][variant]
                prediction = predict(model, sw, s['times'], sa, stats, device, config['predict_batch_size'])
                ensembles[scenario][variant] += prediction.astype(np.float64)/len(SEEDS)
                np.savez_compressed(directory/f'pred_{stage}_{variant}_{scenario}_seed{seed}.npz',
                                    pred=prediction, times=s['times'], available=sa, lags=VARIANTS[variant]['lags'],
                                    seed=seed, variant=variant, stage=stage, scenario=scenario, protocol=PROTOCOL,
                                    variables=np.array(VARS), units=np.array(['%', 'K', 'm/s', 'm/s']),
                                    quick=False)
            record['baseline_reconstruction_max_error'] = error
            records.append(record)
            del model
            gc.collect()
        del reference, cache, stats, reproduced, saved
        if device == 'cuda':
            torch.cuda.empty_cache()
    for scenario, values in ensembles.items():
        for variant, raw in list(values.items()):
            values[variant] = physical_prediction(raw)
            np.savez_compressed(directory/f'ensamble_{stage}_{variant}_{scenario}.npz', pred=values[variant],
                                times=scenarios[scenario]['times'], variables=np.array(VARS), protocol=PROTOCOL,
                                postprocessing='rh_clip_0_100_after_ensemble_v1', stage=stage, scenario=scenario)
    return ensembles, records


def metric_row(pred, truth, climatology, q90, **labels):
    value, errors = score(pred, truth, rmse(climatology, truth))
    fields = wind_fields(pred, truth)
    intense = fields['truth_speed'] >= q90
    return dict(**labels, n_times=len(truth), score=value,
                **{f'rmse_{v}': float(e) for v, e in zip(VARS, errors)},
                **{f'intense_{k}': v for k, v in wind_metrics(fields, intense).items()},
                **{f'calm_{k}': v for k, v in wind_metrics(fields, ~intense).items()})


def compare_predictions(predictions, truth, times, climatology, q90, config):
    edges = config['validation_edges']
    require(len(edges) >= 3 and edges == sorted(set(edges)), 'Se requieren dos bloques ordenados como mínimo')
    masks = [(times >= start) & (times < end) for start, end in zip(edges, edges[1:])]
    require(np.array_equal(np.sum(masks, axis=0), np.ones(len(times))), 'Cobertura temporal incorrecta')
    rows, checks = [], []
    for (start, end), mask in zip(zip(edges, edges[1:]), masks):
        require(mask.sum() >= config['min_times'], 'Bloque temporal insuficiente')
        metrics = {}
        for name, pred in predictions.items():
            metrics[name] = metric_row(pred[mask], truth[mask], climatology[mask], q90,
                                       model=name, start=start, end_exclusive=end)
            rows.append(metrics[name])
        candidate, baseline = metrics[PRIMARY], metrics['baseline']
        controls = [metrics[n] for n in ['baseline', 'control', 'mask']]
        enough = candidate['intense_n_points'] >= config['min_extreme_points'] and candidate['calm_n_points'] > 0
        check = dict(start=start, end_exclusive=end,
                     score=all(candidate['score']-m['score'] >= config['min_score_gain'] for m in controls),
                     uv=all(candidate[f'rmse_{v}'] <= m[f'rmse_{v}'] for v in ['U', 'V'] for m in controls),
                     intense_vector=bool(enough and all(candidate['intense_rmse_vector'] < m['intense_rmse_vector'] for m in controls)),
                     intense_speed=bool(enough and candidate['intense_rmse_speed'] <= baseline['intense_rmse_speed']
                                        and abs(candidate['intense_bias_speed']) <= abs(baseline['intense_bias_speed'])),
                     calm=bool(enough and candidate['calm_rmse_vector'] <= baseline['calm_rmse_vector']*(1+config['max_calm_degradation'])),
                     rh_temperature=all(candidate[f'rmse_{v}'] <= baseline[f'rmse_{v}']*(1+config['max_rt_degradation']) for v in ['RH', 'T']))
        check['passed'] = all(check[k] for k in ['score', 'uv', 'intense_vector', 'intense_speed', 'calm', 'rh_temperature'])
        checks.append(check)
    global_rows = [metric_row(p, truth, climatology, q90, model=n) for n, p in predictions.items()]
    return dict(primary_candidate=PRIMARY, metric_gate_passed=all(c['passed'] for c in checks),
                block_checks=checks, global_metrics=global_rows, q90_from_training=q90,
                criterion='history_mask versus baseline, matched control and matched mask in every block; history is diagnostic'), pd.DataFrame(rows)


def diagnose_history(ensembles, scenarios, truth, times, climatology, q90):
    """Separate real missingness and synthetic cold starts/gaps, without selecting."""
    lookup = {t: i for i, t in enumerate(times)}
    rows = []
    for scenario, predictions in ensembles.items():
        s = scenarios[scenario]
        ids = np.array([lookup[t] for t in s['times']])
        available = s['windows'][PRIMARY][1]
        parsed = pd.to_datetime(s['times'], format='%Y%m%d%H')
        groups = {'all': np.ones(len(ids), dtype=bool), 'complete': available.all(axis=1),
                  'incomplete': ~available.all(axis=1), 'first_6h_UTC_day': parsed.hour < 6}
        for group, mask in groups.items():
            for name, pred in predictions.items():
                if not mask.any():
                    rows.append(dict(scenario=scenario, group=group, model=name, n_times=0))
                    continue
                rows.append(metric_row(pred[mask], truth[ids][mask], climatology[ids][mask], q90,
                                       scenario=scenario, group=group, model=name))
    return pd.DataFrame(rows)


def implementation_source():
    """Embed the exact imported helpers, so Colab needs no repository checkout."""
    path = Path(__file__)
    body = path.read_text(encoding='utf-8').split('\nif __name__ == ')[0]
    nodes = [n for n in ast.parse(body).body if isinstance(n, ast.ImportFrom) and n.module in ['wind_analysis', 'terrain_t2']]
    helpers = []
    for node in nodes:
        names = {alias.name for alias in node.names}
        text = path.with_name(node.module+'.py').read_text(encoding='utf-8')
        definitions = [ast.get_source_segment(text, n) for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name in names]
        require(len(definitions) == len(names), 'Faltan auxiliares para notebook')
        helpers.extend(definitions)
    excluded = {i for n in nodes for i in range(n.lineno, n.end_lineno+1)}
    body = ''.join(line for i, line in enumerate(body.splitlines(keepends=True), 1) if i not in excluded)
    return body+'\n\n'+'\n\n'.join(helpers)+'\n'


def load_context(artifact_dir, data_dir, config):
    directory = Path(artifact_dir).resolve()
    require((directory/'manifiesto.json').is_file(), 'Falta manifiesto.json en la carpeta completo del baseline')
    manifest = json.loads((directory/'manifiesto.json').read_text(encoding='utf-8'))
    require(manifest['protocol'] == BASE_PROTOCOL and manifest['postprocessing'] == 'rh_clip_0_100_after_ensemble_v1'
            and not manifest['quick'] and manifest['temporal_check_enabled'] and manifest['temporal_check'] is not None
            and manifest['seeds'] == list(SEEDS) and np.allclose(manifest['weights'], [1/3]*3, rtol=0, atol=1e-12),
            'Se requiere baseline completo con recorte RH y validación temporal')
    paths = {name: find_data(name, data_dir) for name in ['train.npz', 'test.npz', 'static.npz', 'sample_submission.csv']}
    hashes = {name: sha256(path) for name, path in paths.items()}
    require(all(hashes[k] == manifest['source_sha256'][k] for k in hashes), 'Datos distintos a los del baseline')
    with np.load(paths['train.npz'], allow_pickle=False) as archive:
        xtr, ytr, ttr = archive['X'], archive['Y'], archive['times'].astype(str)
    with np.load(paths['test.npz'], allow_pickle=False) as archive:
        xte, tte = archive['X'], archive['times'].astype(str)
    with np.load(paths['static.npz'], allow_pickle=False) as archive:
        static = {k: archive[k] for k in archive.files}
    require(static['vars'].astype(str).tolist() == VARS and xtr.shape == (len(ttr), 17, 13, 4)
            and xte.shape == (len(tte), 17, 13, 4) and ytr.shape == (len(ttr),)+static['dem'].shape+(4,), 'Dimensiones incompatibles')
    require(all(np.isfinite(v).all() for v in [xtr, xte, ytr, static['dem']]) and np.all(ttr[1:] > ttr[:-1])
            and np.all(tte[1:] > tte[:-1]) and max(ttr) < min(tte), 'Datos no finitos o desordenados')
    eval_mask = (ttr >= '2024061600') & np.isin([int(t[-2:]) for t in ttr], range(0, 24, 3))
    test_mask = np.isin([int(t[-2:]) for t in tte], range(0, 24, 3))
    require((ttr < '2024061600').any() and eval_mask.any() and test_mask.any(), 'Particiones vacías')
    eval_times, submission_times = ttr[eval_mask], tte[test_mask]
    inputs = dict(manifest=directory/'manifiesto.json', baseline_csv=directory/'submission.csv')
    for stage in ['temporal', 'submission']:
        inputs[stage] = directory/f'ensamble_{stage}_sin_recorte.npz'
        for seed in SEEDS:
            inputs[f'{stage}_model{seed}'] = directory/'modelos'/f'{stage}_seed{seed}.pt'
            inputs[f'{stage}_pred{seed}'] = directory/f'pred_{stage}_seed{seed}.npz'
    require(all(p.is_file() for p in inputs.values()), 'Faltan checkpoints o predicciones del baseline completo')
    input_hashes = {name: sha256(path) for name, path in inputs.items()}
    require(input_hashes['baseline_csv'] == manifest['submission_sha256'], 'CSV baseline diferente del manifiesto')
    temporal_raw, _ = load_prediction(inputs['temporal'], static['dem'].shape, 'temporal', eval_times)
    submission_raw, _ = load_prediction(inputs['submission'], static['dem'].shape, 'submission', submission_times)
    archived = [load_prediction(inputs[f'temporal_pred{s}'], static['dem'].shape, 'temporal', eval_times, s)[0] for s in SEEDS]
    require(np.allclose(np.mean(archived, axis=0, dtype=np.float64), temporal_raw, rtol=0, atol=1e-5), 'Ensamble temporal inconsistente')
    cache = torch.load(inputs['temporal_model0'], map_location='cpu', weights_only=True)
    stats = validate_checkpoint(cache, 'temporal', 0, ttr < '2024061600', ttr, hashes, static['dem'].shape)
    climatology = stats['CLIM'].numpy()[[int(t[-2:]) for t in eval_times]]
    baseline = physical_prediction(temporal_raw)
    value, _ = score(baseline, ytr[eval_mask], rmse(climatology, ytr[eval_mask]))
    require(abs(value-manifest['temporal_check']['score']) <= 1e-7, 'No se reproduce score del baseline')
    q90 = float(np.float32(np.quantile(np.hypot(ytr[ttr < '2024061600', ..., 2], ytr[ttr < '2024061600', ..., 3]), 0.9)))
    scenarios = stress_windows(xtr, ttr, eval_times)
    if not config['run_stress_tests']:
        scenarios = {'actual': scenarios['actual']}
    train_windows, submission_windows = {}, {}
    all_x, all_times = np.concatenate([xtr, xte]), np.concatenate([ttr, tte])
    for variant, spec in VARIANTS.items():
        # Share arrays between the masked and unmasked versions of each window.
        match = 'history' if len(spec['lags']) == 5 else 'control'
        if match in train_windows:
            train_windows[variant] = train_windows[match]
            submission_windows[variant] = submission_windows[match]
        else:
            train_windows[variant] = windows(xtr, ttr, spec['lags'])
            submission_windows[variant] = windows(all_x, all_times, spec['lags'], submission_times)
    return dict(directory=directory, paths=paths, inputs=inputs, data_hashes=hashes, input_hashes=input_hashes,
                static=static, grid=make_grid(static), ttr=ttr, ytr=ytr, eval_mask=eval_mask,
                eval_times=eval_times, submission_times=submission_times, baseline=baseline,
                submission_baseline=physical_prediction(submission_raw), reference_score=value,
                climatology=climatology, q90=q90, train_windows=train_windows, scenarios=scenarios,
                submission_scenario=dict(times=submission_times, windows=submission_windows))


def export_submission(prediction, context, output_dir):
    sample = pd.read_csv(context['paths']['sample_submission.csv'], dtype={'id': str})
    existing = pd.read_csv(context['inputs']['baseline_csv'], dtype={'id': str})
    require(sample.columns.tolist() == existing.columns.tolist() == ['id']+VARS and existing['id'].equals(sample['id']), 'Plantilla/CSV inválidos')
    expected = np.round(submission_values(context['submission_baseline'], context['submission_times'], sample['id']), 3)
    require(np.allclose(existing[VARS].to_numpy(), expected, rtol=0, atol=5e-7), 'CSV baseline inconsistente')
    values = np.round(submission_values(prediction, context['submission_times'], sample['id']), 3)
    out = pd.DataFrame(values, columns=VARS)
    out.insert(0, 'id', sample['id'].to_numpy())
    path = output_dir/'submission_temporal_candidato.csv'
    require(path.resolve() != context['inputs']['baseline_csv'].resolve(), 'No sobrescribir baseline')
    out.to_csv(path, index=False, float_format='%.3f')
    checked = pd.read_csv(path, dtype={'id': str})
    require(checked.columns.tolist() == ['id']+VARS and checked['id'].equals(sample['id']) and checked['RH'].between(0, 100).all()
            and np.isfinite(checked[VARS].to_numpy()).all() and np.allclose(checked[VARS].to_numpy(), values, rtol=0, atol=5e-7), 'CSV candidato inválido')
    return dict(path=str(path), sha256=sha256(path), rows=len(out), official_baseline_unchanged=True)


def run_experiment(artifact_dir, data_dir=None, config=None, source_sha=None):
    config = json.loads(json.dumps(DEFAULTS if config is None else config))
    require(config['epochs'] >= 1 and config['batch_size'] >= 1 and config['predict_batch_size'] >= 1
            and config['learning_rate'] > 0 and config['weight_decay'] >= 0 and config['min_score_gain'] > 0
            and config['min_times'] > 0 and config['min_extreme_points'] > 0 and config['reconstruction_atol'] > 0
            and config['max_calm_degradation'] >= 0 and config['max_rt_degradation'] >= 0, 'Configuración inválida')
    require(not config['operational_history_verified'] or bool(config['operational_evidence'].strip()), 'Describir evidencia operativa antes de habilitar exportación')
    if source_sha is None:
        require('__file__' in globals(), 'Notebook debe proporcionar hash del código ejecutado')
        source_sha = hashlib.sha256(implementation_source().encode('utf-8')).hexdigest()
    require(isinstance(source_sha, str) and len(source_sha) == 64 and all(c in '0123456789abcdef' for c in source_sha), 'Hash de código inválido')
    context = load_context(artifact_dir, data_dir, config)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    environment = dict(python=platform.python_version(), numpy=str(np.__version__), pandas=str(pd.__version__),
                       torch=str(torch.__version__), device=device, gpu=torch.cuda.get_device_name(0) if device == 'cuda' else None)
    identity = dict(protocol=PROTOCOL, variants=VARIANTS, config=config, source_sha256=source_sha,
                    data_sha256=context['data_hashes'], input_sha256=context['input_hashes'], environment=environment)
    run_identity = dict(identity, config=optimization_config(config))
    run_id = hashlib.sha256(json.dumps(run_identity, sort_keys=True).encode()).hexdigest()[:16]
    output_dir = context['directory']/'experimentos_temporales'/run_id
    (output_dir/'modelos').mkdir(parents=True, exist_ok=True)
    save_json(output_dir/'protocolo.json', identity)
    print('Dispositivo:', device, '| Score baseline reproducido:', context['reference_score'])
    print('Entrenamiento de toda la red:', config['epochs'], 'épocas por variante y semilla; GPU recomendada.')
    ensembles, records = run_stage('temporal', list(VARIANTS), context, config, output_dir, source_sha, device)
    actual = ensembles['actual']
    require(np.allclose(actual['baseline'], context['baseline'], rtol=0, atol=config['reconstruction_atol']), 'Baseline reconstruido inconsistente')
    actual['baseline'] = context['baseline']  # Use the exact archived ensemble for primary metrics.
    np.savez_compressed(output_dir/'ensamble_temporal_baseline_actual.npz', pred=context['baseline'],
                        times=context['eval_times'], variables=np.array(VARS), protocol=PROTOCOL,
                        postprocessing='rh_clip_0_100_after_ensemble_v1', stage='temporal', scenario='actual')
    truth = context['ytr'][context['eval_mask']]
    report, blocks = compare_predictions(actual, truth, context['eval_times'], context['climatology'], context['q90'], config)
    diagnostics = diagnose_history(ensembles, context['scenarios'], truth, context['eval_times'], context['climatology'], context['q90'])
    blocks.to_csv(output_dir/'comparacion_bloques.csv', index=False)
    metrics = pd.DataFrame(report['global_metrics'])
    metrics.to_csv(output_dir/'comparacion_global.csv', index=False)
    diagnostics.to_csv(output_dir/'diagnostico_historia.csv', index=False)
    availability = []
    for name, pair in [('train', context['train_windows'][PRIMARY]), ('validation', context['scenarios']['actual']['windows'][PRIMARY]),
                       ('submission', context['submission_scenario']['windows'][PRIMARY])]:
        a = pair[1]
        availability.append(dict(dataset=name, n_times=len(a), incomplete=int((~a.all(axis=1)).sum()),
                                 missing_by_lag={str(lag): int((~a[:, i]).sum()) for i, lag in enumerate(VARIANTS[PRIMARY]['lags'])}))
    report.update(identity=identity, training_records=records, history_availability=availability,
                  operational_history_verified=config['operational_history_verified'], operational_evidence=config['operational_evidence'],
                  accepted=bool(report['metric_gate_passed'] and config['operational_history_verified'] and config['run_stress_tests']),
                  exported_submission=None, limitations=[
                      'Junio ya fue consultado: estos bloques no constituyen prueba ciega ni significación estadística.',
                      'Reinicio diario y hueco 09-11 son escenarios sintéticos de tiempo válido; no son descargas reales.',
                      'NPZ no contiene issue_time/model_run; la disponibilidad real al emitir debe verificarse en la app.',
                      'Pocos timestamps con historia incompleta limitan la evaluación de la máscara.',
                      'El candidato primario se fija como history_mask; los diagnósticos no seleccionan otro modelo.'])
    report['submission_status'] = ('rejected_no_export' if not report['metric_gate_passed'] else
                                   'metrics_passed_operational_or_stress_review_pending' if not report['accepted'] else 'not_started')
    save_json(output_dir/'resultado_temporal.json', report)
    if report['accepted'] and config['run_submission_if_accepted']:
        final, final_records = run_stage('submission', [PRIMARY], context, config, output_dir, source_sha, device)
        report['exported_submission'] = export_submission(final['actual'][PRIMARY], context, output_dir)
        report['training_records'].extend(final_records)
        report['submission_status'] = 'candidate_exported_baseline_preserved'
    elif report['accepted']:
        report['submission_status'] = 'accepted_export_disabled'
    require(context['input_hashes'] == {k: sha256(p) for k, p in context['inputs'].items()}
            and context['data_hashes'] == {k: sha256(p) for k, p in context['paths'].items()}, 'Se alteraron archivos de origen')
    save_json(output_dir/'resultado_temporal.json', report)
    print('Mejora temporal:', report['metric_gate_passed'], '| Estado:', report['submission_status'])
    print('Resultados:', output_dir)
    return dict(output_dir=output_dir, summary=report, global_metrics=metrics, blocks=blocks, history=diagnostics)


def build_notebook(destination=None):
    source = implementation_source()
    def cell(kind, text):
        value = dict(cell_type=kind, metadata={}, source=text.splitlines(keepends=True))
        if kind == 'code':
            value.update(execution_count=None, outputs=[])
        return value
    cells = [cell('markdown', '# Contexto temporal: cinco tiempos y máscara de historia\n\n'
                  'El baseline sigue como entrega oficial. Se comparan control [t−2,t−1,t], control con máscara, '
                  'historia [t−6,t−3,t−2,t−1,t] y esa historia con máscara. El candidato primario es history_mask. '
                  'Las cuatro variantes parten de los mismos checkpoints y entrenan toda la red cinco épocas, '
                  'LR 0.0001, mismas semillas y orden de batches. Se evalúan RH/T/U/V. GPU recomendada.\n\n'
                  'No requiere ejecutar T1, T2 ni calibración. Sí requiere la carpeta completo del baseline y los cuatro datos.\n'),
             cell('code', 'import hashlib\nTEMPORAL_IMPLEMENTATION = '+repr(source)+'\n'
                  'TEMPORAL_CODE_SHA256 = hashlib.sha256(TEMPORAL_IMPLEMENTATION.encode("utf-8")).hexdigest()\n'
                  'exec(compile(TEMPORAL_IMPLEMENTATION, "temporal_context_embedded", "exec"), globals())\n'),
             cell('markdown', '## Configuración\n\n'
                  'Se lee y escribe directamente en Drive. Conservar la configuración para la comparación primaria. '
                  'operational_history_verified queda False: ejecutar el experimento no demuestra que la app tenga '
                  'seis horas de historia disponibles al emitir. Solo habilitarlo con evidencia de la app documentada '
                  'en operational_evidence, tras revisar los diagnósticos de primeras horas y huecos.\n'),
             cell('code', "try:\n    from google.colab import drive\nexcept ImportError:\n    pass\nelse:\n"
                  "    if not Path('/content/drive/MyDrive').is_dir():\n        drive.mount('/content/drive')\n\n"
                  "drive_artifacts = Path('/content/drive/MyDrive/hackaton/completo')\n"
                  "ARTIFACT_DIR = drive_artifacts if drive_artifacts.is_dir() else Path('resultado_final/completo')\n"
                  "DATA_DIR = Path('/content') if Path('/content/train.npz').is_file() else None\n"
                  "CONFIG = json.loads(json.dumps(DEFAULTS))\n"
                  "print('Baseline:', ARTIFACT_DIR, '| Configuración:', CONFIG)\n"),
             cell('code', 'result_temporal = run_experiment(ARTIFACT_DIR, DATA_DIR, CONFIG, source_sha=TEMPORAL_CODE_SHA256)\n'),
             cell('code', "from IPython.display import display\n"
                  "with pd.option_context('display.max_rows', None, 'display.max_columns', None):\n"
                  "    display(result_temporal['global_metrics'].round(6))\n"
                  "    display(result_temporal['blocks'].round(6))\n"
                  "    display(result_temporal['history'].round(6))\n"
                  "print(json.dumps({k:v for k,v in result_temporal['summary'].items() if k not in ['identity','training_records']}, indent=2, ensure_ascii=False))\n"),
             cell('markdown', '## Interpretación y operación\n\n'
                  'Los lags se buscan por timestamp exacto. Una hora ausente se sustituye por el campo actual y '
                  'su máscara vale 0; una disponible vale 1. La máscara no se normaliza. Nunca se usa un campo futuro. '
                  'Los canales nuevos empiezan con pesos cero y se comprueba paridad con el baseline antes de entrenar.\n\n'
                  'history_mask debe ganar al baseline, control y máscara sin historia al menos 0.0001 en cada bloque '
                  '(16-23 y 24-30 de junio), mejorar U/V y vector intenso, no empeorar rapidez/sesgo intenso frente al baseline, '
                  'ni deteriorar más de 1 % RH/T o viento no intenso. history sin máscara es una ablación diagnóstica. '
                  'Las simulaciones no cambian la selección ni son prueba de disponibilidad operativa. Junio ya fue consultado.\n\n'
                  'La app debe mantener un buffer por tiempo válido, aplicar los mismos lags, relleno y máscara, '
                  'y definir cómo maneja issue_time/model_run, reinicios de descarga y huecos; el NPZ no aporta esa procedencia. '
                  'Incluso pasando las métricas, sin evidencia operativa no se entrena ni exporta el candidato full-train.\n\n'
                  'Resultados persistentes: ARTIFACT_DIR/experimentos_temporales/<id>. Incluyen CSV global, bloques e historia, '
                  'predicciones por semilla, máscaras, checkpoints, hashes y resultado_temporal.json. '
                  'Un eventual submission_temporal_candidato.csv se guarda por separado; no sustituye la entrega oficial. '
                  'Guardar este notebook ejecutado con sus salidas para revisar los resultados.\n')]
    notebook = dict(cells=cells, metadata=dict(kernelspec=dict(display_name='Python 3', language='python', name='python3'),
                                             language_info=dict(name='python')), nbformat=4, nbformat_minor=4)
    output = Path(destination) if destination else Path(__file__).with_name('temporal_context.ipynb')
    output.write_bytes((json.dumps(notebook, ensure_ascii=False, indent=2)+'\n').encode('utf-8'))
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--artifacts', default='resultado_final/completo')
    parser.add_argument('--data-dir', default=None)
    parser.add_argument('--build-notebook', action='store_true')
    args = parser.parse_args()
    print(build_notebook()) if args.build_notebook else run_experiment(args.artifacts, args.data_dir)
