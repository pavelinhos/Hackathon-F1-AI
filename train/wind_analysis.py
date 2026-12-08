"""Diagnose saved wind predictions and validate a scalar calibration in time.

No CNN training and no modification of the baseline submission or checkpoints.
The companion notebook embeds this file's definitions for standalone Colab use.
"""
from pathlib import Path
import argparse
import hashlib
import json
import platform

import numpy as np
import pandas as pd


VERSION = 'wind_scalar_forward_checks_v1'
VARS = ['RH', 'T', 'U', 'V']
DEFAULTS = dict(
    factors=[0.95, 0.975, 1.0, 1.025, 1.05, 1.075, 1.10],
    calibration_end='2024062100',
    validation_ends=['2024062600', '2024070100'],
    min_times=16,
    min_extreme_points=100,
    min_score_gain=0.0001,
    max_calm_vector_rmse_increase=0.01,
    direction_min_speed=0.5,
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def save_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    allow_nan=False) + '\n', encoding='utf-8')


def find_data(name, data_dir=None):
    if data_dir is not None:
        path = Path(data_dir) / name
        require(path.is_file(), f'Falta {path}')
        return path.resolve()
    candidates = [Path(name), Path('data') / name, Path('../data') / name,
                  Path('sample_data') / name]
    if Path('/kaggle/input').is_dir():
        candidates.extend(Path('/kaggle/input').rglob(name))
    hits = sorted({p.resolve() for p in candidates if p.is_file()})
    require(len(hits) == 1, f'Define DATA_DIR para {name}; encontrados: {hits}')
    return hits[0]


def load_prediction(path, spatial_shape, expected_stage, expected_times=None,
                    expected_seed=None):
    with np.load(path, allow_pickle=False) as data:
        pred, times = data['pred'].copy(), data['times'].astype(str)
        require(data['variables'].astype(str).tolist() == VARS,
                f'Orden de variables incompatible: {path}')
        require(data['units'].astype(str).tolist() == ['%', 'K', 'm/s', 'm/s'],
                f'Unidades incompatibles: {path}')
        require(str(data['stage'].item()) == expected_stage, f'Etapa incorrecta: {path}')
        require(not bool(data['quick'].item()), f'Archivo QUICK no admitido: {path}')
        if expected_seed is not None:
            require(int(data['seed'].item()) == expected_seed, f'Semilla incorrecta: {path}')
        else:
            require(data['seeds'].tolist() == [0, 1, 2], f'Semillas incompatibles: {path}')
            require(np.allclose(data['weights'], [1/3] * 3, rtol=0, atol=1e-12),
                    f'Pesos incompatibles: {path}')
            require(str(data['postprocessing'].item()) == 'none',
                    f'Se necesita el ensamble SIN recorte: {path}')
    require(pred.shape == (len(times),) + tuple(spatial_shape) + (4,),
            f'Dimensiones incorrectas: {path}')
    require(len(times) > 0 and len(set(times)) == len(times), f'Fechas duplicadas o vacías: {path}')
    require(np.all(times[1:] > times[:-1]), f'Fechas sin ordenar: {path}')
    pd.to_datetime(times, format='%Y%m%d%H', errors='raise')
    require(np.isfinite(pred).all(), f'Predicciones no finitas: {path}')
    if expected_times is not None:
        require(np.array_equal(times, expected_times), f'Fechas incompatibles: {path}')
    return pred, times


def physical_prediction(pred, factor=1.0):
    require(np.isfinite(factor) and factor > 0, 'El factor debe ser finito y positivo')
    require(pred.ndim == 4 and pred.shape[-1] == 4 and np.isfinite(pred).all(),
            'Predicción inválida')
    out = pred.astype(np.float64, copy=True)
    out[..., 0] = np.clip(out[..., 0], 0, 100)
    out[..., 2:4] *= factor
    return out


def rmse(pred, truth):
    require(pred.shape == truth.shape and len(pred) > 0, 'Objetivo incompatible o vacío')
    return np.sqrt(np.mean((pred.astype(np.float64) - truth.astype(np.float64)) ** 2,
                           axis=(0, 1, 2)))


def score(pred, truth, reference):
    require(np.shape(reference) == (4,) and np.isfinite(reference).all()
            and np.all(reference > 0), 'Referencia RMSE inválida')
    errors = rmse(pred, truth)
    return float(1 - np.mean(errors / reference)), errors


def wind_fields(pred, truth, direction_min_speed=0.5):
    require(direction_min_speed > 0, 'El mínimo de rapidez angular debe ser positivo')
    p, y = pred[..., 2:4].astype(np.float64), truth[..., 2:4].astype(np.float64)
    ps, ys = np.linalg.norm(p, axis=-1), np.linalg.norm(y, axis=-1)
    valid = (ps >= direction_min_speed) & (ys >= direction_min_speed)
    cosine = np.divide(np.sum(p * y, axis=-1), ps * ys,
                       out=np.ones_like(ps), where=valid)
    angle = np.degrees(np.arccos(np.clip(cosine, -1, 1)))
    return dict(u_error=p[..., 0] - y[..., 0], v_error=p[..., 1] - y[..., 1],
                speed_error=ps - ys, truth_speed=ys, pred_speed=ps,
                direction_valid=valid, angle=angle)


def wind_metrics(fields, mask):
    mask = np.broadcast_to(mask, fields['truth_speed'].shape)
    n = int(mask.sum())
    keys = ['rmse_u', 'rmse_v', 'rmse_vector', 'rmse_speed', 'bias_speed', 'mae_direction_deg']
    if n == 0:
        return dict(n_points=0, n_direction_valid=0, **dict.fromkeys(keys))
    eu, ev, es = (fields[k][mask] for k in ['u_error', 'v_error', 'speed_error'])
    valid = mask & fields['direction_valid']
    return dict(
        n_points=n, n_direction_valid=int(valid.sum()),
        rmse_u=float(np.sqrt(np.mean(eu ** 2))),
        rmse_v=float(np.sqrt(np.mean(ev ** 2))),
        rmse_vector=float(np.sqrt(np.mean(eu ** 2 + ev ** 2))),
        rmse_speed=float(np.sqrt(np.mean(es ** 2))), bias_speed=float(np.mean(es)),
        mae_direction_deg=float(fields['angle'][valid].mean()) if valid.any() else None)


def intensity_masks(speed, quantiles):
    return {'todos': np.ones(speed.shape, dtype=bool),
            'menor_P90': speed < quantiles['P90'],
            **{f'desde_{key}': speed >= value for key, value in quantiles.items()}}


def diagnostic_tables(predictions, truth, times, static, quantiles, min_speed):
    """P95/P99 bands are nested, not mutually exclusive categories."""
    rows, time_rows, pixel_rows, zone_rows = [], [], [], []
    altitude = np.digitize(static['dem'], [1000, 2500, 4000])
    zones = ['menor_1000m', '1000_a_2500m', '2500_a_4000m', 'desde_4000m']
    for model_name, pred in predictions.items():
        fields = wind_fields(pred, truth, min_speed)
        bands = intensity_masks(fields['truth_speed'], quantiles)
        for band, mask in bands.items():
            rows.append(dict(model=model_name, band=band, **wind_metrics(fields, mask)))
        if model_name != 'ensamble':
            continue
        for i, stamp in enumerate(times):
            one = {k: v[i:i+1] for k, v in fields.items()}
            for band in ['todos', 'desde_P90']:
                time_rows.append(dict(time=stamp, band=band,
                                      **wind_metrics(one, bands[band][i:i+1])))
        for r, latitude in enumerate(static['wrf_lats']):
            for c, longitude in enumerate(static['wrf_lons']):
                one = {k: v[:, r:r+1, c:c+1] for k, v in fields.items()}
                for band in ['todos', 'desde_P90']:
                    mask = bands[band][:, r:r+1, c:c+1]
                    pixel_rows.append(dict(row=r, col=c, latitude=float(latitude),
                                           longitude=float(longitude),
                                           elevation_m=float(static['dem'][r, c]), band=band,
                                           **wind_metrics(one, mask)))
        for zi, label in enumerate(zones):
            for band in ['todos', 'desde_P90']:
                zone_rows.append(dict(zone=label, band=band,
                                      **wind_metrics(fields, bands[band] & (altitude == zi))))
    return dict(modelos=pd.DataFrame(rows), fechas=pd.DataFrame(time_rows),
                pixeles=pd.DataFrame(pixel_rows), zonas=pd.DataFrame(zone_rows))


def direction_cancellation(seed_predictions, ensemble, truth, quantiles):
    mean_speed = np.mean([np.linalg.norm(p[..., 2:4], axis=-1)
                          for p in seed_predictions], axis=0)
    ensemble_speed = np.linalg.norm(ensemble[..., 2:4], axis=-1)
    gap = mean_speed - ensemble_speed
    require(float(gap.min()) >= -1e-5, 'Ensamble incompatible con la media de semillas')
    speed = np.linalg.norm(truth[..., 2:4].astype(np.float64), axis=-1)
    return pd.DataFrame([
        dict(band=band, n_points=int(mask.sum()),
             mean_seed_speed_minus_ensemble=float(gap[mask].mean()) if mask.any() else None)
        for band, mask in intensity_masks(speed, quantiles).items()])


def forward_blocks(times, config):
    ends = [config['calibration_end']] + list(config['validation_ends'])
    require(len(ends) >= 3 and ends == sorted(set(ends)),
            'Se requieren calibración y al menos dos validaciones en orden')
    pd.to_datetime(ends, format='%Y%m%d%H', errors='raise')
    require(len(times) > 0 and np.all(times[1:] > times[:-1]) and config['min_times'] >= 1,
            'Fechas vacías, repetidas, sin ordenar o mínimo de instantes inválido')
    blocks, start = [], str(min(times))
    for end in ends:
        mask = (times >= start) & (times < end)
        require(int(mask.sum()) >= config['min_times'],
                f'Bloque {start} a {end}: menos de {config["min_times"]} instantes')
        blocks.append((start, end, mask))
        start = end
    require(np.array_equal(np.sum([b[2] for b in blocks], axis=0), np.ones(len(times))),
            'Los bloques deben cubrir todas las fechas una sola vez')
    return blocks


def calibrate_forward(raw, truth, times, climatology, quantiles, config):
    """Select once on the first block; the later labels never select a factor."""
    factors = np.asarray(config['factors'], dtype=np.float64)
    require(factors.ndim == 1 and len(factors) > 0 and np.isfinite(factors).all()
            and np.all(factors > 0) and np.any(factors == 1.0)
            and len(np.unique(factors)) == len(factors), 'Grilla de factores inválida')
    blocks = forward_blocks(times, config)
    _, _, fit_mask = blocks[0]
    fit_reference = rmse(climatology[fit_mask], truth[fit_mask])
    candidates = []
    for factor in factors:
        value, errors = score(physical_prediction(raw[fit_mask], factor),
                              truth[fit_mask], fit_reference)
        candidates.append(dict(factor=float(factor), score=value,
                               **{f'rmse_{v}': float(e) for v, e in zip(VARS, errors)}))
    best = min(candidates, key=lambda row: (-row['score'], abs(row['factor'] - 1), row['factor']))
    factor = best['factor']
    rows, reasons = [], []
    if factor == 1.0:
        reasons.append('La calibración eligió el baseline a=1.')
    for start, end, mask in blocks[1:]:
        target = truth[mask]
        baseline = physical_prediction(raw[mask])
        candidate = physical_prediction(raw[mask], factor)
        reference = rmse(climatology[mask], target)
        before, errors_before = score(baseline, target, reference)
        after, errors_after = score(candidate, target, reference)
        fields_before = wind_fields(baseline, target, config['direction_min_speed'])
        fields_after = wind_fields(candidate, target, config['direction_min_speed'])
        extreme = fields_before['truth_speed'] >= quantiles['P90']
        b_ext, a_ext = wind_metrics(fields_before, extreme), wind_metrics(fields_after, extreme)
        b_calm, a_calm = wind_metrics(fields_before, ~extreme), wind_metrics(fields_after, ~extreme)
        enough_extreme = b_ext['n_points'] >= config['min_extreme_points']
        enough_calm = b_calm['n_points'] > 0
        score_ok = after - before >= config['min_score_gain']
        extreme_ok = (enough_extreme and a_ext['rmse_vector'] < b_ext['rmse_vector']
                      and a_ext['rmse_speed'] <= b_ext['rmse_speed'])
        calm_ok = (enough_calm and a_calm['rmse_vector'] <=
                   b_calm['rmse_vector'] * (1 + config['max_calm_vector_rmse_increase']))
        accepted = bool(score_ok and extreme_ok and calm_ok)
        if not accepted:
            reasons.append(f'Bloque {start}-{end}: score={bool(score_ok)}, '
                           f'intensos={bool(extreme_ok)}, no_intensos={bool(calm_ok)}.')
        rows.append(dict(
            start=start, end_exclusive=end, n_times=int(mask.sum()), factor=factor,
            score_baseline=before, score_candidate=after, score_gain=after-before,
            n_extreme=b_ext['n_points'],
            extreme_vector_rmse_before=b_ext['rmse_vector'],
            extreme_vector_rmse_after=a_ext['rmse_vector'],
            extreme_speed_rmse_before=b_ext['rmse_speed'],
            extreme_speed_rmse_after=a_ext['rmse_speed'],
            calm_vector_rmse_before=b_calm['rmse_vector'],
            calm_vector_rmse_after=a_calm['rmse_vector'],
            rmse_u_before=float(errors_before[2]), rmse_u_after=float(errors_after[2]),
            rmse_v_before=float(errors_before[3]), rmse_v_after=float(errors_after[3]),
            passed=accepted))
    passed = factor != 1.0 and all(row['passed'] for row in rows)
    summary = dict(
        factor_selected=factor, factor_applied=factor if passed else 1.0,
        accepted=bool(passed), reasons=reasons,
        fitted_first=str(min(times[fit_mask])), fitted_last=str(max(times[fit_mask])),
        fitted_n_times=int(fit_mask.sum()), validated_blocks=rows,
        no_refit_after_validation=True,
        limitations=[
            'Los periodos de junio ya se consultaron durante el proyecto; no son prueba ciega.',
            'La comprobación usa modelos temporal; transferir el factor a modelos full-train no garantiza mejora.',
            'Los umbrales de aceptación son operativos y no prueban significación estadística.'])
    return summary, pd.DataFrame(candidates), pd.DataFrame(rows)


def submission_values(pred, times, ids):
    lookup = {str(stamp): i for i, stamp in enumerate(times)}
    require(len(lookup) == len(times), 'Fechas de submission duplicadas')
    positions, rows, cols = [], [], []
    for value in ids:
        parts = str(value).split('_')
        require(len(parts) == 3 and len(parts[0]) == 10 and parts[0].isdigit()
                and len(parts[1]) == len(parts[2]) == 2
                and parts[1].isdigit() and parts[2].isdigit(), f'ID inválido: {value}')
        stamp, row, col = parts[0], int(parts[1]), int(parts[2])
        require(stamp in lookup and 0 <= row < pred.shape[1] and 0 <= col < pred.shape[2],
                f'ID fuera del ensamble: {value}')
        positions.append(lookup[stamp]); rows.append(row); cols.append(col)
    require(len(set(ids)) == len(ids) == len(times) * pred.shape[1] * pred.shape[2],
            'IDs duplicados o cobertura incompleta')
    return pred[np.array(positions), np.array(rows), np.array(cols), :]


def export_candidate(raw, times, sample, baseline_csv, output_dir, factor):
    before_hash = sha256(baseline_csv)
    existing = pd.read_csv(baseline_csv, dtype={'id': str})
    require(existing.columns.tolist() == ['id'] + VARS, 'Columnas del baseline incorrectas')
    require(existing['id'].equals(sample['id']), 'IDs del baseline diferentes de la plantilla')
    baseline = np.round(submission_values(physical_prediction(raw), times, sample['id']), 3)
    require(np.isfinite(existing[VARS].to_numpy()).all()
            and np.allclose(existing[VARS].to_numpy(), baseline, rtol=0, atol=5e-7),
            'El CSV baseline no corresponde a este ensamble; detener antes de exportar')
    values = np.round(submission_values(physical_prediction(raw, factor), times, sample['id']), 3)
    out = pd.DataFrame(values, columns=VARS)
    out.insert(0, 'id', sample['id'].to_numpy())
    path = Path(output_dir) / 'submission_viento_calibrado.csv'
    require(path.resolve() != Path(baseline_csv).resolve(), 'No sobrescribir el baseline')
    out.to_csv(path, index=False, float_format='%.3f')
    check = pd.read_csv(path, dtype={'id': str})
    require(check.columns.tolist() == ['id'] + VARS and check['id'].equals(sample['id'])
            and check['RH'].between(0, 100).all()
            and np.isfinite(check[VARS].to_numpy()).all()
            and np.allclose(check[VARS].to_numpy(), values, rtol=0, atol=5e-7),
            'CSV candidato no pasó la comprobación')
    require(np.array_equal(check[['RH', 'T']].to_numpy(), existing[['RH', 'T']].to_numpy()),
            'RH/T modificadas al calibrar viento')
    require(sha256(baseline_csv) == before_hash, 'El baseline cambió durante la exportación')
    return dict(path=str(path.resolve()), sha256=sha256(path),
                baseline_sha256=before_hash, rows=len(check))


def run_experiment(artifact_dir='resultado_final/completo', data_dir=None, config=None):
    config = json.loads(json.dumps(DEFAULTS if config is None else config))
    artifact_dir = Path(artifact_dir).resolve()
    manifest_path = artifact_dir / 'manifiesto.json'
    require(manifest_path.is_file(), 'Ejecuta primero submission_notebook.ipynb o extrae completo.zip')
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    require(not manifest['quick'] and manifest['temporal_check_enabled']
            and manifest['temporal_check'] is not None, 'Se requiere ejecución completa con evaluación temporal')
    require(manifest['protocol'] == 'split39_three_seeds_frozen_epochs_v1'
            and manifest['postprocessing'] == 'rh_clip_0_100_after_ensemble_v1',
            'Protocolo baseline incompatible')
    require(manifest['seeds'] == [0, 1, 2] and np.allclose(manifest['weights'], [1/3]*3),
            'Ensamble baseline incompatible')
    paths = {name: find_data(name, data_dir) for name in
             ['train.npz', 'test.npz', 'static.npz', 'sample_submission.csv']}
    for name, path in paths.items():
        require(sha256(path) == manifest['source_sha256'][name], f'Datos distintos al baseline: {name}')
    with np.load(paths['train.npz'], allow_pickle=False) as data:
        y_all, t_all = data['Y'], data['times'].astype(str)
    with np.load(paths['test.npz'], allow_pickle=False) as data:
        t_test = data['times'].astype(str)
    with np.load(paths['static.npz'], allow_pickle=False) as data:
        static = {k: data[k] for k in ['dem', 'wrf_lats', 'wrf_lons', 'vars']}
    require(static['vars'].astype(str).tolist() == VARS and np.isfinite(y_all).all(),
            'Etiquetas o variables inválidas')
    require(len(set(t_all)) == len(t_all) and np.all(t_all[1:] > t_all[:-1])
            and len(set(t_test)) == len(t_test) and np.all(t_test[1:] > t_test[:-1])
            and max(t_all) < min(t_test), 'Fechas train/test incompatibles')
    height, width = static['dem'].shape
    require(static['wrf_lats'].shape == (height,) and static['wrf_lons'].shape == (width,)
            and np.isfinite(static['dem']).all(), 'Geografía incompatible')
    inputs = {'manifest': manifest_path}
    for stage in ['temporal', 'submission']:
        inputs[stage] = artifact_dir / f'ensamble_{stage}_sin_recorte.npz'
    inputs.update({f'seed{s}': artifact_dir / f'pred_temporal_seed{s}.npz' for s in [0, 1, 2]})
    inputs['baseline_csv'] = artifact_dir / 'submission.csv'
    require(all(path.is_file() for path in inputs.values()),
            'Faltan NPZ, predicciones por semilla o submission.csv del respaldo completo')
    raw, times = load_prediction(inputs['temporal'], (height, width), 'temporal')
    expected_eval = t_all[(t_all >= '2024061600') & np.isin([int(t[-2:]) for t in t_all], range(0,24,3))]
    require(np.array_equal(times, expected_eval), 'Cobertura temporal distinta del protocolo baseline')
    train_mask = t_all < '2024061600'
    records = [r for r in manifest['training_records'] if r['stage'] == 'temporal']
    require(sorted(r['seed'] for r in records) == [0, 1, 2]
            and all(r['n_train'] == int(train_mask.sum()) for r in records),
            'No se acredita entrenamiento anterior al bloque temporal')
    positions = {stamp: i for i, stamp in enumerate(t_all)}
    truth = y_all[[positions[t] for t in times]]
    hours = np.array([int(t[-2:]) for t in t_all])
    require(all(np.any(train_mask & (hours == h)) for h in range(24)),
            'Faltan horas de entrenamiento para reconstruir climatología')
    clim = np.stack([y_all[train_mask & (hours == h)].mean(0) for h in range(24)])
    climatology = clim[[int(t[-2:]) for t in times]]
    base = physical_prediction(raw)
    baseline_score, _ = score(base, truth, rmse(climatology, truth))
    require(abs(baseline_score - manifest['temporal_check']['score']) <= 1e-7,
            'No se reproduce el score temporal del manifiesto; revisar datos y predicciones')
    train_speed = np.hypot(y_all[train_mask, ..., 2], y_all[train_mask, ..., 3])
    quantiles = {f'P{q}': float(np.float32(np.quantile(train_speed, q/100))) for q in [90,95,99]}
    del train_speed, y_all
    seed_raw = [load_prediction(inputs[f'seed{s}'], (height,width), 'temporal', times, s)[0]
                for s in [0,1,2]]
    require(np.allclose(np.mean(seed_raw, axis=0, dtype=np.float64), raw, rtol=0, atol=1e-5),
            'Las semillas guardadas no reproducen el ensamble temporal')
    predictions = {f'semilla{s}': physical_prediction(p) for s,p in enumerate(seed_raw)}
    predictions['ensamble'] = base
    input_hashes = {name: sha256(path) for name, path in inputs.items()}
    environment = dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__)
    identity = dict(version=VERSION, config=config, inputs=input_hashes, environment=environment,
                    implementation_sha256=hashlib.sha256(MODULE_SOURCE.encode('utf-8')).hexdigest())
    run_id = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]
    output_dir = artifact_dir / 'experimentos_viento' / run_id
    output_dir.mkdir(parents=True, exist_ok=True)
    tables = diagnostic_tables(predictions, truth, times, static, quantiles, config['direction_min_speed'])
    for name, table in tables.items():
        table.to_csv(output_dir / f'diagnostico_{name}.csv', index=False)
    cancellation = direction_cancellation(seed_raw, raw, truth, quantiles)
    cancellation.to_csv(output_dir / 'atenuacion_ensamble.csv', index=False)
    summary, candidates, validation = calibrate_forward(raw, truth, times, climatology, quantiles, config)
    candidates.to_csv(output_dir / 'calibracion_candidatos.csv', index=False)
    validation.to_csv(output_dir / 'calibracion_validacion.csv', index=False)
    require(input_hashes == {name: sha256(path) for name, path in inputs.items()},
            'Los archivos de entrada cambiaron durante el análisis')
    summary.update(identity=identity, quantiles_from_training=quantiles,
                   baseline_temporal_score=baseline_score, exported_submission=None)
    if summary['accepted']:
        expected_test = t_test[np.isin([int(t[-2:]) for t in t_test], range(0,24,3))]
        submission_raw, submission_times = load_prediction(inputs['submission'], (height,width),
                                                           'submission', expected_test)
        sample = pd.read_csv(paths['sample_submission.csv'], dtype={'id':str})
        require(sample.columns.tolist() == ['id'] + VARS, 'Plantilla incompatible')
        summary['exported_submission'] = export_candidate(
            submission_raw, submission_times, sample, inputs['baseline_csv'],
            output_dir, summary['factor_applied'])
    save_json(output_dir / 'calibracion_viento.json', summary)
    print('Score baseline reproducido:', baseline_score)
    print('Factor elegido en calibración:', summary['factor_selected'])
    print('Validación:', 'APROBADA; CSV candidato separado' if summary['accepted']
          else 'RECHAZADA; se conserva el baseline')
    print('Reportes:', output_dir)
    return dict(output_dir=output_dir, summary=summary, diagnostics=tables,
                candidates=candidates, validation=validation, cancellation=cancellation)


# This variable is embedded verbatim in the standalone notebook by build_notebook.
MODULE_SOURCE = (Path(__file__).read_text(encoding='utf-8').split('\nif __name__ == ')[0]
                 if '__file__' in globals() else '')


def build_notebook(destination=None):
    source = Path(__file__).read_text(encoding='utf-8').split('\nif __name__ == ' )[0]
    imports_and_functions = source + '\nMODULE_SOURCE = ' + repr(source) + '\n'
    def cell(kind, text):
        result = dict(cell_type=kind, metadata={}, source=text.splitlines(keepends=True))
        if kind == 'code':
            result.update(execution_count=None, outputs=[])
        return result
    cells = [
        cell('markdown', '# Viento: diagnóstico y calibración temporal\n\n'
             'Ejecutar después de submission_notebook.ipynb con RUN_TEMPORAL_CHECK=True y QUICK=False. '
             'Se necesitan los cuatro datos y resultado_final/completo (también puede extraerse completo.zip). '
             'No requiere GPU ni reentrena modelos. Este cuaderno incluye sus funciones y funciona solo en Colab.\n\n'
             'El factor se elige con 16–20 de junio. Se congela y comprueba en 21–25 y 26–30 de junio. '
             'Estos periodos ya se consultaron en el proyecto: son comprobaciones, no prueba ciega. '
             'P90/P95/P99 salen exclusivamente del entrenamiento anterior al 16 de junio.\n'),
        cell('code', imports_and_functions),
        cell('markdown', '## Configurar y ejecutar\n\n'
             'Si los archivos están en otra carpeta, ajusta ARTIFACT_DIR y DATA_DIR. '
             'Los límites de aceptación son operativos, no evidencia de significación estadística. '
             'Si la calibración falla en cualquiera de los dos bloques, no se exporta candidato.\n'),
        cell('code', "ARTIFACT_DIR = Path('resultado_final/completo')\nDATA_DIR = None\n"
             "CONFIG = json.loads(json.dumps(DEFAULTS))\n"
             "result = run_experiment(ARTIFACT_DIR, DATA_DIR, CONFIG)\n"),
        cell('code', "from IPython.display import display\n"
             "display(result['diagnostics']['modelos'].round(6))\n"
             "display(result['cancellation'].round(6))\n"
             "display(result['candidates'].round(6))\n"
             "display(result['validation'].round(6))\n"),
        cell('markdown', '## Interpretación y siguiente experimento\n\n'
             'Los CSV incluyen error angular (solo cuando referencia y predicción superan 0.5 m/s), '
             'cobertura angular, RMSE de U/V, rapidez y vector por intensidad, fecha, píxel y altitud. '
             'P95/P99 son subconjuntos del grupo P90; no deben sumarse. '
             'La diferencia entre rapidez media de semillas y rapidez del vector medio cuantifica '
             'atenuación por desacuerdo, sin demostrar por sí sola peor predicción.\n\n'
             'La exportación aprobada se llama submission_viento_calibrado.csv, dentro del directorio '
             'del experimento. submission.csv y sus checkpoints se conservan. El factor no se reajusta '
             'después de mirar los dos bloques; su transferencia a modelos entrenados con todo train '
             'debe comprobarse con el resultado de Kaggle.\n\n'
             'La ponderación de extremos y el ajuste de dec_wind son un experimento posterior: '
             'este cuaderno no cambia pérdidas, épocas, arquitectura ni pesos de las CNN.\n')]
    nb = dict(cells=cells, metadata=dict(
        kernelspec=dict(display_name='Python 3', language='python', name='python3'),
        language_info=dict(name='python')), nbformat=4, nbformat_minor=4)
    destination = Path(destination) if destination else Path(__file__).with_name('wind_experiments.ipynb')
    destination.write_bytes((json.dumps(nb, ensure_ascii=False, indent=2) + '\n').encode('utf-8'))
    return destination


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--artifacts', default='resultado_final/completo')
    parser.add_argument('--data-dir', default=None)
    parser.add_argument('--build-notebook', action='store_true')
    args = parser.parse_args()
    MODULE_SOURCE = Path(__file__).read_text(encoding='utf-8').split('\nif __name__ == ')[0]
    if args.build_notebook:
        print(build_notebook())
    else:
        run_experiment(args.artifacts, args.data_dir)
